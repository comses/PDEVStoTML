"""Convert a model set trained by the paper's original notebooks into a devs-forecast run directory.

The SIMPAT 2026 experiments were run with two Jupyter notebooks (discrete-event and
discrete-time).  Each notebook run saved its scalers (`preprocessors.pkl`), the
selected Keras and NeuralForecast models (`model_artifacts/`), the configuration
split and the test predictions.  This script

1. rebuilds the sequences from the full simulation output with devs-forecast,
2. re-fits the scalers on the notebook's training configurations and checks them
   against the notebook's scalers (the notebook's scalers are then used as they are),
3. copies the Keras models, and re-saves the NeuralForecast models with
   devs-forecast column names and without the training machine's logger and
   callbacks, so they load on any machine,
4. forecasts the full test set with every model and checks the forecasts and the
   mean MASE against the notebook's own outputs, and
5. writes a run directory that `devs-forecast infer` accepts, with
   `verification.json` recording every check.

It needs the paper environment (TensorFlow, keras-tcn, PyTorch, NeuralForecast).

Example:
    python scripts/import_notebook_run.py --notebook-run <artifacts dir> --kind event --target throughput \
        --train "Discrete Event Data/Training/all_folders_overall_throughput_data.csv" \
        --test "Discrete Event Data/Testing/all_folders_overall_throughput_data.csv" \
        --out pretrained/minifab/event_throughput_L20_H10
"""
from __future__ import annotations

import argparse
import ast
import json
import pickle
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))

from devsforecast.utils.runtime import configure_environment  # noqa: E402

configure_environment("cpu")

import devsforecast  # noqa: E402
from devsforecast.config import config_from_dict, dump_config  # noqa: E402
from devsforecast.data.blocks import build_series_map  # noqa: E402
from devsforecast.data.io import CONFIG_ID, format_static_value, load_simulation_files  # noqa: E402
from devsforecast.data.representation import build_sequences  # noqa: E402
from devsforecast.data.scaling import (HISTORY_AVAILABLE, TARGET_SCALED, TIME_SCALED, Preprocessors,  # noqa: E402
                                       static_scaled_name)
from devsforecast.metrics.aggregate import (metric_rankings, metric_winners, scenario_tables, score_predictions,  # noqa: E402
                                            summarize_models, weighted_summaries)
from devsforecast.models.base import ModelContext  # noqa: E402
from devsforecast.models.registry import family_of, load_model  # noqa: E402
from devsforecast.pipeline.rolling import rolling_block_forecast  # noqa: E402
from devsforecast.report import artifacts as A  # noqa: E402
from devsforecast.utils.hashing import sha256_json  # noqa: E402
from devsforecast.utils.runtime import environment_versions  # noqa: E402

MINIFAB_COLUMNS = {"time": "time", "run": "sourceRunFolder", "scenario": "sourceTopFolder",
                   "static": ["pa", "pb", "tw", "lotSize", "repairType", "sine", "ramp"]}
TARGET_LABELS = {"throughput": "Throughput (wafers/min)", "turnaroundTime": "Turnaround time (min)"}
MODELS = ["Naive", "TCNA", "TCN", "LSTM", "TFT", "Autoformer", "FEDformer", "NBEATSx"]


def _install_notebook_stubs():
    """The notebooks pickled their training-history callback into the NeuralForecast
    checkpoints; a stub with the same name lets the checkpoints be unpickled."""
    import __main__
    from pytorch_lightning.callbacks import Callback

    class NFTrainHistory(Callback):  # noqa: D401 - stub
        def __setstate__(self, state):
            self.__dict__.update(state)

    __main__.NFTrainHistory = NFTrainHistory


def _normalise_id(text: str) -> str:
    return "|".join(format_static_value(part) for part in str(text).split("|"))


def _max_rel(a, b) -> float:
    a, b = np.asarray(a, float).ravel(), np.asarray(b, float).ravel()
    return float(np.max(np.abs(a - b) / np.maximum(np.abs(b), 1e-300)))


def convert(args) -> Path:
    started = time.time()
    legacy = Path(args.notebook_run)
    out = Path(args.out)
    if out.exists():
        shutil.rmtree(out)
    (out / A.MODELS_DIR).mkdir(parents=True)
    checks = {}

    legacy_pp = pickle.load(open(legacy / "preprocessors.pkl", "rb"))
    lock = json.loads((legacy / "protocol_lock.json").read_text())
    L, H = int(legacy_pp["lookback"]), int(legacy_pp["horizon"])
    delta_t = int(legacy_pp["time_delta"]) if args.kind == "time" else None
    target = args.target
    cfg = config_from_dict({
        "name": f"minifab_{args.kind}_{'throughput' if target == 'throughput' else 'turnaround_time'}",
        "data": {"train": [args.train], "test": [args.test], "columns": {**MINIFAB_COLUMNS, "target": target},
                 "duplicate_policy": "first", "initial_value": 0.0, "target_label": TARGET_LABELS[target]},
        "representation": {"kind": args.kind, "delta_t": delta_t if delta_t else "auto",
                           "evaluation_steps": "all" if args.kind == "event" else "change"},
        "protocol": {"lookback": L, "horizon": H, "seed": 42, "split_seed": 42, "validation_fraction": 0.2,
                     "stratify_by_scenario": args.kind == "time", "evaluation_mode": "development"},
        "models": {"include": MODELS[1:], "tcna_variant": lock.get("tcna_variant", "full"),
                   "keras": {"parameter_budget": int(lock["controlled_parameter_budget"]), "trials": int(lock["keras_trials_per_model"]),
                             "tuning_epochs": int(lock["keras_tuning_epochs"])},
                   "neuralforecast": {"max_steps": int(lock["nf_max_steps"]), "trials": int(lock["nf_trials_per_model"])}},
        "output": {"root": "outputs", "tag": "paper"},
    })
    cols = cfg.data.columns

    # 1. sequences ---------------------------------------------------------------
    raw_train, train_manifest = load_simulation_files(cfg.data.train, cols)
    raw_test, test_manifest = load_simulation_files(cfg.data.test, cols)
    if args.kind == "event":
        checks["training_file_sha256_matches_notebook"] = train_manifest[0]["sha256"] == lock["training_sha256"]
        checks["test_file_sha256_matches_notebook"] = test_manifest[0]["sha256"] == lock["final_test_sha256"]
    # The stored config points at the repository's documented layout of the full logs (data/README.md).
    stem = "throughput" if target == "throughput" else "turnaround_time"
    cfg.data.train = [f"data/minifab/full/training/{stem}.csv*"]
    cfg.data.test = [f"data/minifab/full/testing/{stem}.csv*"]
    cfg.output.root = "outputs"
    seq_train = build_sequences(raw_train, cols.static, args.kind, delta_t, "first", 0.0)
    seq_test = build_sequences(raw_test, cols.static, args.kind, delta_t, "first", 0.0)

    # 2. split and scalers -------------------------------------------------------
    split = pd.read_csv(legacy / "configuration_split_manifest.csv")
    split[CONFIG_ID] = split[CONFIG_ID].map(_normalise_id)
    ids = {name: set(split.loc[split["split"] == name, CONFIG_ID]) for name in ("train", "validation", "test")}
    checks["split_matches_sequences"] = (ids["train"] | ids["validation"]) == set(seq_train.frame[CONFIG_ID]) and \
        ids["test"] == set(seq_test.frame[CONFIG_ID])
    pp = Preprocessors(kind=args.kind, lookback=L, horizon=H, stride=H, static_cols=list(cols.static), target_name=target,
                       columns={"time": cols.time, "target": target, "run": cols.run, "scenario": cols.scenario,
                                "static": list(cols.static)},
                       duplicate_policy="first", initial_value=0.0, delta_t=delta_t)
    pp.fit(seq_train.frame, ids["train"])
    refit = {
        "target_min_max": _max_rel([pp.target_scaler.data_min_, pp.target_scaler.data_max_],
                                   [legacy_pp["target_scaler"].data_min_, legacy_pp["target_scaler"].data_max_]),
        "static_mean_scale": _max_rel([pp.static_scaler.mean_, pp.static_scaler.scale_],
                                      [legacy_pp["static_scaler"].mean_, legacy_pp["static_scaler"].scale_]),
        "residual_mean_std": _max_rel([pp.residual_mean, pp.residual_std],
                                      [legacy_pp["residual_scaler"].mean_[0], legacy_pp["residual_scaler"].scale_[0]]),
    }
    if args.kind == "event":
        refit["time_mean_scale"] = _max_rel([pp.time_scaler.mean_, pp.time_scaler.scale_],
                                            [legacy_pp["time_scaler"].mean_, legacy_pp["time_scaler"].scale_])
    checks["refit_scalers_max_relative_difference"] = refit
    # Use the notebook's scalers as they are.
    pp.target_scaler = legacy_pp["target_scaler"]
    pp.static_scaler = legacy_pp["static_scaler"]
    pp.residual_mean = float(legacy_pp["residual_scaler"].mean_[0])
    pp.residual_std = float(legacy_pp["residual_scaler"].scale_[0])
    pp.zero_target_scaled = float(legacy_pp["zero_target_scaled"])
    if args.kind == "event":
        pp.time_scaler = legacy_pp["time_scaler"]
        pp.time_zero_scaled = float(legacy_pp["time_zero_scaled"])
    pp.extra["evaluation_steps"] = cfg.evaluation_steps
    pp.extra["source"] = "imported from the paper's notebook run " + legacy.name
    pp.save(out / A.PREPROCESSORS)
    pp = Preprocessors.load(out / A.PREPROCESSORS)           # use exactly what was written

    test_frame = pp.transform(seq_test.frame)
    test_series = build_series_map(test_frame, pp)
    ctx = ModelContext(lookback=L, horizon=H, stride=H, n_dynamic=len(pp.dynamic_cols), n_static=len(cols.static),
                       has_future_time=pp.has_time_channel, seed=42, dynamic_cols=pp.dynamic_cols,
                       static_scaled_cols=pp.static_scaled_cols, zero_residual_standardized=pp.zero_residual_standardized,
                       tcna_variant=cfg.models.tcna_variant, keras=cfg.models.keras, neuralforecast=cfg.models.neuralforecast)

    # 3. models ------------------------------------------------------------------
    tuning = pd.read_csv(legacy / "hyperparameter_tuning_results.csv")
    selected = tuning[tuning["selected"].astype(str).str.lower() == "true"].set_index("model")
    rename = {f"{target}_scaled": TARGET_SCALED, "simulation_time_scaled": TIME_SCALED,
              "history_available": HISTORY_AVAILABLE, **{f"{c}_scaled": static_scaled_name(c) for c in cols.static}}
    model_info = {}
    for name in MODELS:
        directory = out / A.MODELS_DIR / name
        directory.mkdir(parents=True)
        family = family_of(name)
        config = ast.literal_eval(selected.loc[name, "config"]) if name in selected.index else {}
        payload = {"name": name, "family": family, "config": config, "context": ctx.to_dict(),
                   "imported_from": f"{legacy.name}/model_artifacts"}
        (directory / "model_config.json").write_text(json.dumps(payload, indent=2, default=list))
        if family == "keras":
            shutil.copy2(legacy / "model_artifacts" / "keras" / f"{name.lower()}_best.keras", directory / f"{name.lower()}_best.keras")
        elif family == "neuralforecast":
            _install_notebook_stubs()
            import torch
            from neuralforecast import NeuralForecast
            nf = NeuralForecast.load(str(legacy / "model_artifacts" / "neuralforecast" / f"nf_{name.lower()}_best"),
                                     map_location=torch.device("cpu"))
            for model in nf.models:
                for attr in ("hist_exog_list", "futr_exog_list", "stat_exog_list"):
                    names = [rename.get(c, c) for c in (getattr(model, attr) or [])]
                    setattr(model, attr, names)
                    if attr in model.hparams:
                        model.hparams[attr] = names
                for key in ("logger", "callbacks"):
                    model.hparams.pop(key, None)
                    model.trainer_kwargs.pop(key, None)
            nf.save(path=str(directory / f"nf_{name.lower()}"), overwrite=True, save_dataset=False)
        loaded = load_model(name, directory, ctx)
        info = {"family": family, "config": config,
                "num_parameters": float(loaded.num_parameters()),
                "artifact": str((directory / (f"{name.lower()}_best.keras" if family == "keras" else
                                              (f"nf_{name.lower()}" if family == "neuralforecast" else "model_config.json")))
                                .relative_to(out)).replace("\\", "/")}
        if name in selected.index:
            info["validation_mase"] = float(selected.loc[name, "validation_mase"])
        model_info[name] = {"model": loaded, **info}

    # 4. forecasts and checks ----------------------------------------------------
    frames = []
    for name in MODELS:
        t0 = time.time()
        frames.append(rolling_block_forecast(model_info[name]["model"], test_series, pp))
        print(f"  {name}: forecast in {time.time() - t0:.0f}s", flush=True)
    predictions = pd.concat(frames, ignore_index=True)
    notebook = pd.read_csv(legacy / "rolling_block_test_predictions.csv")
    actual_col = target
    merged = predictions.merge(
        notebook.rename(columns={"sourceRunFolder": "run", "row_index": "step", "prediction": "notebook_prediction",
                                 actual_col: "notebook_actual"})[["run", "step", "model", "notebook_actual", "notebook_prediction"]],
        on=["run", "step", "model"], how="outer", indicator=True)
    checks["forecast_rows_matched"] = bool((merged["_merge"] == "both").all())
    both = merged[merged["_merge"] == "both"]
    checks["actual_values_max_abs_difference"] = float(np.max(np.abs(both["actual"] - both["notebook_actual"])))
    scale = float(pp.train_target_range)
    per_model = both.assign(diff=np.abs(both["prediction"] - both["notebook_prediction"])).groupby("model")["diff"].max()
    checks["forecast_max_abs_difference_relative_to_training_range"] = {m: float(v / scale) for m, v in per_model.items()}
    evaluation_steps = cfg.evaluation_steps
    denominator = pp.mase_denominator(evaluation_steps)
    per_config = score_predictions(predictions, ["model", CONFIG_ID], denominator, pp.mape_floor, evaluation_steps,
                                   cfg.metrics.transition_threshold_ratio)
    summary = summarize_models(per_config)
    ours = summary.set_index("model")["mean_mase"]

    def _compare(mine, theirs):
        return {m: {"devs_forecast": float(mine[m]), "notebook": float(theirs[m]),
                    "relative_difference": float(abs(mine[m] - theirs[m]) / theirs[m])} for m in MODELS}

    if args.kind == "event":
        notebook_summary = pd.read_csv(legacy / "model_summary.csv").set_index("model")["mean_mase"]
        checks["mean_mase"] = _compare(ours, notebook_summary)
    else:
        # Primary basis of Problem description 2: change steps, change-step MASE scale
        # (the notebook's per_config_test_metrics_change_instant.csv) ...
        change = pd.read_csv(legacy / "per_config_test_metrics_change_instant.csv").groupby("model")["mase"].mean()
        checks["mean_mase"] = _compare(ours, change)
        # ... and the secondary all-steps basis (the notebook's model_summary.csv).
        secondary = score_predictions(predictions, ["model", CONFIG_ID], pp.mase_denominator_all, pp.mape_floor, "all",
                                      cfg.metrics.transition_threshold_ratio)
        secondary.to_csv(out / A.METRICS_CONFIG_SECONDARY, index=False)
        summarize_models(secondary).to_csv(out / A.MODEL_SUMMARY_SECONDARY, index=False)
        notebook_summary = pd.read_csv(legacy / "model_summary.csv").set_index("model")["mean_mase"]
        checks["mean_mase_all_steps"] = _compare(summarize_models(secondary).set_index("model")["mean_mase"], notebook_summary)

    # 5. run directory -----------------------------------------------------------
    per_config.to_csv(out / A.METRICS_CONFIG, index=False)
    summary.to_csv(out / A.MODEL_SUMMARY, index=False)
    weighted_summaries(per_config).to_csv(out / A.WEIGHTED_SUMMARY, index=False)
    rankings = metric_rankings(per_config)
    rankings.to_csv(out / A.RANKINGS, index=False)
    metric_winners(rankings).to_csv(out / A.WINNERS, index=False)
    per_scenario = score_predictions(predictions, ["model", "scenario"], denominator, pp.mape_floor, evaluation_steps,
                                     cfg.metrics.transition_threshold_ratio)
    per_scenario.to_csv(out / A.METRICS_SCENARIO, index=False)
    table = pd.DataFrame([{CONFIG_ID: cid, "split": name} for name in ("train", "validation", "test") for cid in sorted(ids[name])])
    scenarios = pd.concat([seq_train.frame, seq_test.frame])[[CONFIG_ID, "scenario"]].drop_duplicates(CONFIG_ID)
    table.merge(scenarios, on=CONFIG_ID, how="left").to_csv(out / A.SPLIT_MANIFEST, index=False)
    tuning.to_csv(out / A.TUNING, index=False)
    dump_config(cfg, out / A.CONFIG_FILE)
    ranked = summary.sort_values("mean_mase").reset_index(drop=True)
    protocol = {"representation": args.kind, "delta_t": delta_t, "lookback": L, "horizon": H, "stride": H,
                "evaluation_steps": evaluation_steps, "duplicate_policy": "first", "initial_value": 0.0, "seed": 42,
                "split_seed": 42, "validation_fraction": 0.2, "stratified": args.kind == "time",
                "evaluation_mode": "development", "models": MODELS, "tcna_variant": cfg.models.tcna_variant,
                "search_design_version": lock.get("search_design_version"),
                "training_sha256": [f["sha256"] for f in train_manifest], "test_sha256": [f["sha256"] for f in test_manifest],
                "notebook_protocol_lock_sha256": lock.get("lock_sha256")}
    protocol["lock_sha256"] = sha256_json(protocol)
    (out / A.PROTOCOL_LOCK).write_text(json.dumps(protocol, indent=2))
    models_manifest = {m: {k: v for k, v in info.items() if k != "model"} for m, info in model_info.items()}
    for m in MODELS:
        models_manifest[m]["test_mean_mase"] = float(ours[m])
    manifest = {
        "framework_version": devsforecast.__version__, "created": datetime.now().isoformat(timespec="seconds"),
        "run_id": out.name, "name": cfg.name, "config": cfg.to_dict(), "protocol": protocol,
        "data": {"train_files": [{**f, "path": Path(f["path"]).name} for f in train_manifest],
                 "test_files": [{**f, "path": Path(f["path"]).name} for f in test_manifest],
                 "train_sequences": seq_train.summary, "test_sequences": seq_test.summary},
        "split": {k: len(v) for k, v in ids.items()}, "preprocessors": pp.summary(), "models": models_manifest,
        "best_model": {"model": ranked.loc[0, "model"], "mean_mase": float(ranked.loc[0, "mean_mase"])},
        "naive": {"mean_mase": float(ours["Naive"])},
        "imported_from_notebook_run": legacy.name, "environment": environment_versions(),
        "timing_seconds": {"total": round(time.time() - started, 1)},
    }
    (out / A.RUN_MANIFEST).write_text(json.dumps(manifest, indent=2, default=str))
    (out / "verification.json").write_text(json.dumps(checks, indent=2))
    lines = [f"Target: {target} | representation: {'discrete-event' if args.kind == 'event' else 'discrete-time'}"
             + (f" (Delta t = {delta_t})" if delta_t else ""),
             f"Setting: L={L} H={H} seed=42 (imported from the paper's notebook run {legacy.name})",
             f"Evaluation steps: {evaluation_steps} | test configurations: {len(ids['test'])}",
             f"Best model (mean MASE): {ranked.loc[0, 'model']} = {ranked.loc[0, 'mean_mase']:.4f}",
             "Mean per model: " + ", ".join(f"{r.model} {r.mean_mase:.4f}" for r in ranked.itertuples())]
    (out / A.BEST_MODEL).write_text("\n".join(lines) + "\n")
    print(json.dumps(checks, indent=2))
    print(f"Wrote {out} in {time.time() - started:.0f}s")
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--notebook-run", required=True)
    parser.add_argument("--kind", choices=["event", "time"], required=True)
    parser.add_argument("--target", required=True, choices=["throughput", "turnaroundTime"])
    parser.add_argument("--train", required=True)
    parser.add_argument("--test", required=True)
    parser.add_argument("--out", required=True)
    convert(parser.parse_args())


if __name__ == "__main__":
    main()
