"""Training mode: Algorithm 1 of the paper for one target, one representation rho
and one look-back/horizon setting (L, H) in Omega^rho.

    1. load the simulation output files and convert every run into a sequence
       (discrete-event, Problem description 1, or time segments of duration
       Delta t, Problem description 2),
    2. split the lot configurations into R_train, R_val and R_test,
    3. fit the scalers and MASE scales on R_train,
    4. build the forecast blocks W_train and W_val,
    5. for every model m, train one candidate per hyperparameter combination
       phi_{m,k}, select theta* by the validation MASE and retrain it,
    6. forecast the test runs block by block, score the accuracy measures A on
       the evaluation steps J_r, benchmark size and latency, and write the run
       directory.
"""
from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

import devsforecast
from devsforecast.config import FrameworkConfig, dump_config
from devsforecast.data.blocks import build_series_map, build_training_blocks, long_frame_for_neuralforecast
from devsforecast.data.io import CANONICAL_SCENARIO, CONFIG_ID, load_simulation_files
from devsforecast.data.representation import KIND_LABEL, build_sequences, recommend_delta_t
from devsforecast.data.scaling import Preprocessors
from devsforecast.data.splits import make_split
from devsforecast.metrics.aggregate import (lead_metrics, metric_rankings, metric_winners, scenario_tables,
                                   score_predictions, summarize_models, weighted_summaries)
from devsforecast.metrics.ranking import DEFAULT_PROFILE_METRICS, measure_agreement_with_primary, model_ranks, radar_scores
from devsforecast.metrics.suite import METRIC_COLUMNS
from devsforecast.models.base import BlockInputs, ModelContext, TrainingData
from devsforecast.models.registry import family_of, search_space
from devsforecast.pipeline.efficiency import (artifact_size, benchmark_rolling_inference, controlled_batch_latency,
                                     pareto_front)
from devsforecast.pipeline.rolling import rolling_block_forecast
from devsforecast.pipeline.tuning import tune_and_train
from devsforecast.report import artifacts as A
from devsforecast.report import figures
from devsforecast.utils.hashing import sha256_json
from devsforecast.utils.logging import close_log_files, configure_logging, get_logger
from devsforecast.utils.runtime import environment_versions, seed_everything

log = get_logger(__name__)


class _Timer:
    def __init__(self):
        self.started = time.time()
        self.phases: Dict[str, float] = {}
        self._last = self.started

    def mark(self, phase: str) -> float:
        now = time.time()
        self.phases[phase] = round(now - self._last, 1)
        self._last = now
        return self.phases[phase]

    def total(self) -> float:
        return round(time.time() - self.started, 1)


def _sanitize(text: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in str(text))


def build_run_id(cfg: FrameworkConfig, delta_t: Optional[int], epoch: Optional[int] = None) -> str:
    """<target>_<event|time>[_dt<Delta t>]_L<L>_H<H>_seed<seed>_<tag>_<epoch>"""
    epoch = int(time.time()) if epoch is None else epoch
    parts = [_sanitize(cfg.data.columns.target), cfg.representation.kind]
    if cfg.representation.kind == "time" and delta_t is not None:
        parts.append(f"dt{int(delta_t)}")
    parts += [f"L{cfg.protocol.lookback}", f"H{cfg.protocol.horizon}", f"seed{cfg.protocol.seed}",
              _sanitize(cfg.output.tag), str(epoch)]
    return "_".join(parts)


class TrainRunner:
    def __init__(self, cfg: FrameworkConfig, run_dir: Optional[Path] = None):
        cfg.validate()
        self.cfg = cfg
        self.root = Path(cfg.output.root).expanduser()
        self.run_dir = Path(run_dir) if run_dir is not None else None
        self.timer = _Timer()

    # ------------------------------------------------------------------ run
    def run(self) -> Path:
        try:
            return self._run()
        finally:
            close_log_files()

    def _run(self) -> Path:
        cfg = self.cfg
        cols = cfg.data.columns
        seed_everything(cfg.protocol.seed)

        # 1. Data and sequences -------------------------------------------------
        raw_train, train_manifest = load_simulation_files(cfg.data.train, cols)
        raw_test, test_manifest = (load_simulation_files(cfg.data.test, cols) if cfg.data.test else (None, []))
        if cfg.protocol.evaluation_mode == "final":
            known = set(cfg.data.known_development_test_sha256)
            if raw_test is None:
                raise RuntimeError("Final mode requires genuinely unseen test files (data.test)")
            seen = [m["path"] for m in test_manifest if m["sha256"] in known]
            if seen:
                raise RuntimeError(f"Final mode rejected previously inspected test files: {seen}")
        delta = None                      # time-segment duration Delta t (discrete-time only)
        delta_info = None
        if not cfg.is_event:
            if isinstance(cfg.representation.delta_t, str) and cfg.representation.delta_t == "auto":
                delta_info = recommend_delta_t(raw_train, cols.static, cfg.data.duplicate_policy)
                delta = int(delta_info["recommended_delta_t"])
            else:
                delta = int(float(cfg.representation.delta_t))
        if self.run_dir is None:
            self.run_dir = self.root / _sanitize(cfg.name) / build_run_id(cfg, delta)
        run_dir = self.run_dir
        for sub in (A.MODELS_DIR, A.PLOTS_DIR, A.HISTORIES_DIR, A.SCENARIO_DIR, A.LOGS_DIR):
            (run_dir / sub).mkdir(parents=True, exist_ok=True)
        configure_logging(run_dir / "train.log")
        log.info("Run directory: %s", run_dir)
        log.info("Target %s | %s representation%s | L=%d H=%d | seed %d | models %s",
                 cols.target, KIND_LABEL[cfg.representation.kind], f" (Delta t={delta:d})" if delta else "",
                 cfg.protocol.lookback, cfg.protocol.horizon, cfg.protocol.seed, ",".join(cfg.models.include))
        dump_config(cfg, run_dir / A.CONFIG_FILE)
        if cfg.protocol.evaluation_mode == "development":
            log.info("DEVELOPMENT MODE: the test set may have been inspected before; not a locked final evaluation")

        seq_train = build_sequences(raw_train, cols.static, cfg.representation.kind, delta,
                                    cfg.data.duplicate_policy, cfg.data.initial_value)
        seq_test = (build_sequences(raw_test, cols.static, cfg.representation.kind, delta,
                                    cfg.data.duplicate_policy, cfg.data.initial_value) if raw_test is not None else None)
        log.info("Train %s", seq_train.describe())
        if seq_test is not None:
            log.info("Test  %s", seq_test.describe())
        stats = seq_train.run_stats.assign(split_file="train")
        if seq_test is not None:
            stats = pd.concat([stats, seq_test.run_stats.assign(split_file="test")], ignore_index=True)
        stats.to_csv(run_dir / A.RUN_STATS, index=False)
        self.timer.mark("load_and_represent")

        # 2. Split -------------------------------------------------------------
        split, train_frame, test_frame = make_split(
            seq_train.frame, seq_test.frame if seq_test is not None else None, cfg.protocol.validation_fraction,
            cfg.protocol.split_seed, cfg.stratify, cfg.data.test_fraction)
        split.table.to_csv(run_dir / A.SPLIT_MANIFEST, index=False)
        log.info("Split (%s): %s configurations", "stratified by scenario" if split.stratified else "random by configuration", split.counts())

        # 3. Scalers -----------------------------------------------------------
        pp = Preprocessors(kind=cfg.representation.kind, lookback=cfg.protocol.lookback, horizon=cfg.protocol.horizon,
                           stride=cfg.stride, static_cols=list(cols.static), target_name=cols.target,
                           columns={"time": cols.time, "target": cols.target, "run": cols.run, "scenario": cols.scenario,
                                    "static": list(cols.static)},
                           duplicate_policy=cfg.data.duplicate_policy, initial_value=cfg.data.initial_value, delta_t=delta,
                           mape_floor_fraction=cfg.metrics.mape_floor_fraction,
                           transition_threshold_ratio=cfg.metrics.transition_threshold_ratio)
        pp.fit(train_frame, split.train_ids)
        pp.extra["evaluation_steps"] = cfg.evaluation_steps
        pp.save(run_dir / A.PREPROCESSORS)
        train_frame = pp.transform(train_frame)
        test_frame = pp.transform(test_frame)
        evaluation_steps = cfg.evaluation_steps
        denominator = pp.mase_denominator(evaluation_steps)
        log.info("MASE denominators: all steps %.6g, change steps %.6g; evaluation steps = %s",
                 pp.mase_denominator_all, pp.mase_denominator_change, evaluation_steps)

        # 4. Blocks ------------------------------------------------------------
        train_series = build_series_map(train_frame, pp, split.train_ids)
        validation_series = build_series_map(train_frame, pp, split.validation_ids)
        test_series = build_series_map(test_frame, pp)
        train_blocks = build_training_blocks(train_series, pp)
        validation_blocks = build_training_blocks(validation_series, pp)
        nf_long, nf_static = long_frame_for_neuralforecast(train_series, pp)
        minimum_length = min(len(s) for s in train_series.values())
        nf_val_size = min(max(pp.lookback, pp.horizon), minimum_length - 1)
        if cfg.nf_models and nf_val_size < pp.horizon:
            raise ValueError("Training series are too short for the NeuralForecast internal validation window")
        data = TrainingData(train_blocks, validation_blocks, nf_long, nf_static, nf_val_size)
        log.info("Blocks: train %s, validation %s (past shape %s)", len(train_blocks), len(validation_blocks), train_blocks.past.shape[1:])
        ctx = ModelContext(lookback=pp.lookback, horizon=pp.horizon, stride=pp.stride, n_dynamic=len(pp.dynamic_cols),
                           n_static=len(cols.static), has_future_time=pp.has_time_channel, seed=cfg.protocol.seed,
                           dynamic_cols=pp.dynamic_cols, static_scaled_cols=pp.static_scaled_cols,
                           zero_residual_standardized=pp.zero_residual_standardized, tcna_variant=cfg.models.tcna_variant,
                           keras=cfg.models.keras, neuralforecast=cfg.models.neuralforecast, log_dir=run_dir / A.LOGS_DIR)
        self.timer.mark("split_scale_blocks")

        # 5. Models ------------------------------------------------------------
        model_names = ["Naive"] + [m for m in cfg.models.include if m != "Naive"]
        trained: Dict[str, Any] = {}
        model_info: Dict[str, Dict[str, Any]] = {}
        tuning_tables: List[pd.DataFrame] = []
        keras_histories: Dict[str, Dict] = {}
        nf_histories: Dict[str, pd.DataFrame] = {}
        for name in model_names:
            log.info("=== %s ===", name)
            started = time.time()
            family = family_of(name)
            trials = cfg.models.keras.trials if family == "keras" else cfg.models.neuralforecast.trials if family == "neuralforecast" else 1
            candidates = search_space(name, cfg.models.search_spaces, trials)
            model, table, info = tune_and_train(name, candidates, ctx, data, validation_series, pp, evaluation_steps,
                                                cfg.models.keras.parameter_budget)
            model_dir = run_dir / A.MODELS_DIR / name
            artifact = model.save(model_dir)
            info.update({"family": family, "artifact": str(artifact.relative_to(run_dir)),
                         "artifact_size_mb": artifact_size(artifact), "seconds": round(time.time() - started, 1)})
            trained[name], model_info[name] = model, info
            tuning_tables.append(table)
            if family == "keras":
                keras_histories[name] = {k: v for k, v in model.history.items() if isinstance(v, list)}
                (run_dir / A.HISTORIES_DIR / f"{name.lower()}_history.json").write_text(json.dumps(keras_histories[name]))
            elif family == "neuralforecast":
                frame = model.history.get("history_frame")
                if frame is not None and not frame.empty:
                    nf_histories[name] = frame
                    frame.to_csv(run_dir / A.HISTORIES_DIR / f"{name.lower()}_history.csv", index=False)
            log.info("%s done in %.0fs: %s parameters, validation MASE %.4f", name, info["seconds"],
                     f"{info['num_parameters']:,.0f}" if np.isfinite(info["num_parameters"]) else "n/a", info["validation_mase"])
        tuning = pd.concat(tuning_tables, ignore_index=True)
        tuning.to_csv(run_dir / A.TUNING, index=False)
        self.timer.mark("tuning_and_training")

        # 6. Test forecasts and measures -----------------------------------------
        predictions = pd.concat([rolling_block_forecast(trained[name], test_series, pp) for name in model_names], ignore_index=True)
        coverage = predictions.groupby("model")["prediction"].apply(lambda s: 100 * s.notna().mean())
        if (coverage < 100 - 1e-9).any():
            raise AssertionError(f"Rolling forecasts did not cover every test step: {coverage.to_dict()}")
        predictions.to_csv(run_dir / A.PREDICTIONS, index=False)
        has_scenario = predictions["scenario"].notna().any()
        m = cfg.metrics
        per_config = score_predictions(predictions, ["model", CONFIG_ID], denominator, pp.mape_floor, evaluation_steps, m.transition_threshold_ratio)
        per_config.to_csv(run_dir / A.METRICS_CONFIG, index=False)
        summary = summarize_models(per_config)
        summary.to_csv(run_dir / A.MODEL_SUMMARY, index=False)
        weighted_summaries(per_config).to_csv(run_dir / A.WEIGHTED_SUMMARY, index=False)
        rankings = metric_rankings(per_config)
        rankings.to_csv(run_dir / A.RANKINGS, index=False)
        winners = metric_winners(rankings)
        winners.to_csv(run_dir / A.WINNERS, index=False)
        lead_metrics(predictions, pp.horizon, denominator, pp.mape_floor, evaluation_steps).to_csv(run_dir / A.METRICS_LEAD, index=False)
        agreement = measure_agreement_with_primary(summary, METRIC_COLUMNS, m.primary)
        agreement.to_csv(run_dir / "measure_agreement_with_primary.csv", index=False)
        radar_scores(summary, DEFAULT_PROFILE_METRICS).to_csv(run_dir / "radar_scores.csv", index=False)
        model_ranks(summary, [c for c in METRIC_COLUMNS]).to_csv(run_dir / "model_ranks.csv", index=False)
        if has_scenario:
            per_scenario = score_predictions(predictions, ["model", "scenario"], denominator, pp.mape_floor, evaluation_steps, m.transition_threshold_ratio)
            per_scenario.to_csv(run_dir / A.METRICS_SCENARIO, index=False)
            for stem, table in scenario_tables(per_scenario, m.primary).items():
                table.to_csv(run_dir / A.SCENARIO_DIR / f"{stem}.csv", index=False)
        if not cfg.is_event:
            secondary = score_predictions(predictions, ["model", CONFIG_ID], pp.mase_denominator_all, pp.mape_floor, "all", m.transition_threshold_ratio)
            secondary.to_csv(run_dir / A.METRICS_CONFIG_SECONDARY, index=False)
            summarize_models(secondary).to_csv(run_dir / A.MODEL_SUMMARY_SECONDARY, index=False)
            if has_scenario:
                score_predictions(predictions, ["model", "scenario"], pp.mase_denominator_all, pp.mape_floor, "all",
                                  m.transition_threshold_ratio).to_csv(run_dir / A.METRICS_SCENARIO_SECONDARY, index=False)
            n_steps = int(len(test_frame))
            n_change = int(test_frame["is_change_step"].astype(bool).sum())
            pd.DataFrame([{"lookback_time_segments": pp.lookback, "horizon_time_segments": pp.horizon, "delta_t": delta,
                           "test_time_segments": n_steps, "test_change_steps": n_change,
                           "repeated_segments_percent": (1 - n_change / n_steps) * 100,
                           "time_segments_per_change_event": n_steps / n_change,
                           "change_events_per_lookback": pp.lookback * n_change / n_steps,
                           "change_events_per_horizon": pp.horizon * n_change / n_steps}]).to_csv(run_dir / A.WINDOW_DISCLOSURE, index=False)
        ranked = summary.sort_values(f"mean_{m.primary}").reset_index(drop=True)
        log.info("Test %s per model: %s", m.primary.upper(),
                 ", ".join(f"{r.model} {getattr(r, f'mean_{m.primary}'):.4f}" for r in ranked.itertuples()))
        self.timer.mark("test_forecasts_and_metrics")

        # 7. Efficiency --------------------------------------------------------
        efficiency = pd.DataFrame()
        accuracy_efficiency = pd.DataFrame()
        if cfg.efficiency.enabled:
            e = cfg.efficiency
            rows = []
            for name in model_names:
                family = model_info[name]["family"]
                repeats = e.rolling_repeats_keras if family in ("keras", "naive") else e.rolling_repeats_nf
                timing = benchmark_rolling_inference(trained[name], test_series, pp, repeats=repeats, warmup=1 if family != "neuralforecast" else 0)
                rows.append({"model": name, "family": family, "num_parameters": model_info[name]["num_parameters"],
                             "artifact_size_mb": model_info[name]["artifact_size_mb"], **timing})
            efficiency = pd.DataFrame(rows)
            fastest = efficiency.loc[efficiency["model"] != "Naive", "latency_per_prediction_ms"].min()
            efficiency["relative_latency"] = efficiency["latency_per_prediction_ms"] / fastest
            efficiency.to_csv(run_dir / A.EFFICIENCY, index=False)
            keras_names = [n for n in model_names if model_info[n]["family"] == "keras"]
            if keras_names:
                sample = BlockInputs(past=validation_blocks.past[:1], static=validation_blocks.static[:1],
                                     future_time=(validation_blocks.future_time[:1] if validation_blocks.future_time is not None else None),
                                     residual_history=np.zeros((1, pp.lookback), np.float32))
                latency_rows = []
                for name in keras_names:
                    latency_rows.extend(controlled_batch_latency(trained[name], sample, e.latency_batch_sizes, e.latency_warmup_runs, e.latency_timed_runs))
                pd.DataFrame(latency_rows).to_csv(run_dir / A.BATCH_LATENCY, index=False)
            accuracy_cols = ["model"] + [c for c in summary.columns if c.startswith("mean_")]
            accuracy_efficiency = summary[accuracy_cols].merge(efficiency, on="model", how="outer")
            learned = accuracy_efficiency[(accuracy_efficiency["model"] != "Naive") & accuracy_efficiency["num_parameters"].gt(0)].copy()
            if len(learned):
                learned_index = learned.index
                front = pareto_front(learned, f"mean_{m.primary}", "num_parameters")
                accuracy_efficiency["accuracy_parameter_pareto"] = False
                accuracy_efficiency.loc[learned_index, "accuracy_parameter_pareto"] = front.values
            accuracy_efficiency.to_csv(run_dir / A.ACCURACY_EFFICIENCY, index=False)
            log.info("Efficiency: %s", ", ".join(f"{r.model} {r.num_parameters:,.0f} params / {r.latency_per_prediction_ms:.3f} ms"
                                                 for r in efficiency.itertuples() if np.isfinite(r.num_parameters)))
            self.timer.mark("efficiency")

        # 8. Figures -----------------------------------------------------------
        if cfg.output.plots:
            plots = run_dir / A.PLOTS_DIR
            label = cfg.data.target_label or cols.target
            figures.plot_trajectories(predictions, plots / "trajectories", label, cfg.representation.kind, pp.lookback, pp.horizon)
            figures.plot_metric_bars(per_config, plots / "metrics", METRIC_COLUMNS)
            figures.plot_keras_histories(keras_histories, plots)
            figures.plot_nf_histories(nf_histories, plots)
            if not accuracy_efficiency.empty:
                figures.plot_efficiency(accuracy_efficiency, plots, f"mean_{m.primary}")
            figures.plot_radar(radar_scores(summary, DEFAULT_PROFILE_METRICS), plots / "radar_profile.png", DEFAULT_PROFILE_METRICS,
                               f"{label}: performance profile (L={pp.lookback}, H={pp.horizon})")
            figures.plot_box_by_model(per_config, plots / "box_by_configuration.png", DEFAULT_PROFILE_METRICS,
                                      "Distribution over test configurations")
            self.timer.mark("figures")

        # 9. Manifests ---------------------------------------------------------
        for name in model_names:
            model_info[name]["test_mean_" + m.primary] = float(summary.set_index("model").loc[name, f"mean_{m.primary}"])
        best = ranked.iloc[0]
        naive_row = summary[summary["model"] == "Naive"]
        protocol = {"representation": cfg.representation.kind, "delta_t": delta, "lookback": pp.lookback, "horizon": pp.horizon,
                    "stride": pp.stride, "evaluation_steps": evaluation_steps, "duplicate_policy": cfg.data.duplicate_policy,
                    "initial_value": cfg.data.initial_value, "seed": cfg.protocol.seed, "split_seed": cfg.protocol.split_seed,
                    "validation_fraction": cfg.protocol.validation_fraction, "stratified": split.stratified,
                    "evaluation_mode": cfg.protocol.evaluation_mode, "models": model_names,
                    "keras": cfg.models.keras.__dict__, "neuralforecast": cfg.models.neuralforecast.__dict__,
                    "tcna_variant": cfg.models.tcna_variant, "search_design_version": cfg.search_design_version,
                    "training_sha256": [f["sha256"] for f in train_manifest], "test_sha256": [f["sha256"] for f in test_manifest]}
        protocol["lock_sha256"] = sha256_json(protocol)
        (run_dir / A.PROTOCOL_LOCK).write_text(json.dumps(protocol, indent=2, default=str))
        manifest = {
            "framework_version": devsforecast.__version__, "created": datetime.now().isoformat(timespec="seconds"),
            "run_id": run_dir.name, "run_dir": str(run_dir), "name": cfg.name, "config": cfg.to_dict(),
            "protocol": protocol, "delta_t_recommendation": delta_info,
            "data": {"train_files": train_manifest, "test_files": test_manifest,
                     "train_sequences": seq_train.summary, "test_sequences": (seq_test.summary if seq_test is not None else None)},
            "split": {**split.counts(), "stratified": split.stratified},
            "preprocessors": pp.summary(), "models": model_info,
            "best_model": {"model": best["model"], f"mean_{m.primary}": float(best[f"mean_{m.primary}"])},
            "naive": {f"mean_{m.primary}": float(naive_row[f"mean_{m.primary}"].iloc[0]) if len(naive_row) else None},
            "environment": environment_versions(), "timing_seconds": {**self.timer.phases, "total": self.timer.total()},
        }
        (run_dir / A.RUN_MANIFEST).write_text(json.dumps(manifest, indent=2, default=str))
        lines = [f"Target: {cols.target} | representation: {KIND_LABEL[cfg.representation.kind]}" + (f" (Delta t = {delta:d})" if delta else ""),
                 f"Setting: L={pp.lookback} H={pp.horizon} seed={cfg.protocol.seed} mode={cfg.protocol.evaluation_mode} tag={cfg.output.tag}",
                 f"Evaluation steps: {evaluation_steps} | test configurations: {len(split.test_ids)}",
                 f"Best model (mean {m.primary.upper()}): {best['model']} = {best[f'mean_{m.primary}']:.4f}"]
        if len(ranked) > 1:
            lines.append(f"Runner-up: {ranked.iloc[1]['model']} = {ranked.iloc[1][f'mean_{m.primary}']:.4f}")
        lines.append("Mean per model: " + ", ".join(f"{r.model} {getattr(r, f'mean_{m.primary}'):.4f}" for r in ranked.itertuples()))
        (run_dir / A.BEST_MODEL).write_text("\n".join(lines) + "\n")
        A.append_runs_index(self.root, {
            "run_dir": str(run_dir), "name": cfg.name, "target": cols.target, "representation": cfg.representation.kind,
            "delta_t": delta, "lookback": pp.lookback, "horizon": pp.horizon, "seed": cfg.protocol.seed, "tag": cfg.output.tag,
            "evaluation_steps": evaluation_steps, "models": ",".join(model_names), "best_model": best["model"],
            f"best_{m.primary}": float(best[f"mean_{m.primary}"]),
            f"naive_{m.primary}": manifest["naive"][f"mean_{m.primary}"], "total_seconds": self.timer.total(),
            "created": manifest["created"]})
        for model in trained.values():
            release = getattr(model, "release", None)
            if release is not None:
                release()
        log.info("Finished in %.0fs. %s", self.timer.total(), (run_dir / A.BEST_MODEL).read_text().strip().replace("\n", " | "))
        return run_dir
