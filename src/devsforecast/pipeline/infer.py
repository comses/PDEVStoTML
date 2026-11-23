"""Inference mode: apply the models of a run directory to new simulation output files.

The run directory supplies the representation (discrete-event, or time segments of duration Delta t; duplicate
policy), the scalers, the protocol (L, H) and the saved models.  New files are
converted with exactly the same rules, forecast block by block (rolling,
re-anchored on observed history) or recursively (open loop after the first L
observations), and scored on the evaluation steps when the target is present.
"""
from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import pandas as pd

from devsforecast.config import ColumnsConfig, FrameworkConfig, config_from_dict
from devsforecast.data.blocks import build_series_map
from devsforecast.data.io import CONFIG_ID, load_simulation_files
from devsforecast.data.representation import build_sequences
from devsforecast.data.scaling import Preprocessors
from devsforecast.metrics.aggregate import (metric_rankings, metric_winners, scenario_tables, score_predictions,
                                   summarize_models, weighted_summaries)
from devsforecast.metrics.suite import METRIC_COLUMNS
from devsforecast.models.base import ModelContext
from devsforecast.models.registry import load_model
from devsforecast.pipeline.rolling import recursive_forecast, rolling_block_forecast
from devsforecast.report import artifacts as A
from devsforecast.report import figures
from devsforecast.utils.logging import close_log_files, configure_logging, get_logger
from devsforecast.utils.runtime import seed_everything

log = get_logger(__name__)


class InferenceRunner:
    def __init__(self, run_dir: Path):
        self.run_dir = Path(run_dir)
        if not A.is_inference_ready(self.run_dir):
            missing = [n for n in A.INFERENCE_FILES if not (self.run_dir / n).exists()]
            raise FileNotFoundError(f"{self.run_dir} is not a trained run directory (missing {missing})")
        self.manifest = A.read_manifest(self.run_dir)
        self.cfg: FrameworkConfig = config_from_dict(self.manifest["config"])
        self.pp: Preprocessors = Preprocessors.load(self.run_dir / A.PREPROCESSORS)
        self.model_order: List[str] = list(self.manifest["models"].keys())
        self.ctx = ModelContext(
            lookback=self.pp.lookback, horizon=self.pp.horizon, stride=self.pp.stride,
            n_dynamic=len(self.pp.dynamic_cols), n_static=len(self.pp.static_cols), has_future_time=self.pp.has_time_channel,
            seed=self.cfg.protocol.seed, dynamic_cols=self.pp.dynamic_cols, static_scaled_cols=self.pp.static_scaled_cols,
            zero_residual_standardized=self.pp.zero_residual_standardized, tcna_variant=self.cfg.models.tcna_variant,
            keras=self.cfg.models.keras, neuralforecast=self.cfg.models.neuralforecast)
        self.models: Dict[str, object] = {}

    @property
    def columns(self) -> ColumnsConfig:
        return self.cfg.data.columns

    @property
    def evaluation_steps(self) -> str:
        return self.pp.extra.get("evaluation_steps", self.cfg.evaluation_steps)

    def load_models(self, names: Optional[Iterable[str]] = None) -> Dict[str, object]:
        wanted = list(names) if names else list(self.model_order)
        unknown = [n for n in wanted if n not in self.model_order]
        if unknown:
            raise KeyError(f"Models {unknown} are not in this run; available: {self.model_order}")
        for name in wanted:
            if name not in self.models:
                started = time.time()
                self.models[name] = load_model(name, self.run_dir / A.MODELS_DIR / name, self.ctx)
                log.info("Loaded %s (%.1fs)", name, time.time() - started)
        return {name: self.models[name] for name in wanted}

    def prepare(self, input_paths: Iterable[str]):
        raw, manifest = load_simulation_files(list(input_paths), self.columns)
        sequences = build_sequences(raw, self.pp.static_cols, self.pp.kind, self.pp.delta_t, self.pp.duplicate_policy,
                                    self.pp.initial_value)
        frame = self.pp.transform(sequences.frame)
        series = build_series_map(frame, self.pp)
        return sequences, frame, series, manifest

    def run(self, input_paths: Iterable[str], models: Optional[Iterable[str]] = None, mode: str = "rolling",
            steps: Optional[int] = None, output_dir: Optional[Path] = None, plots: bool = True,
            tag: Optional[str] = None) -> Path:
        try:
            return self._run(input_paths, models, mode, steps, output_dir, plots, tag)
        finally:
            close_log_files()

    def _run(self, input_paths: Iterable[str], models: Optional[Iterable[str]] = None, mode: str = "rolling",
             steps: Optional[int] = None, output_dir: Optional[Path] = None, plots: bool = True,
             tag: Optional[str] = None) -> Path:
        if mode not in ("rolling", "recursive"):
            raise ValueError("mode must be 'rolling' or 'recursive'")
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_dir = Path(output_dir) if output_dir else self.run_dir / "inference" / (f"{stamp}_{tag}" if tag else stamp)
        output_dir.mkdir(parents=True, exist_ok=True)
        configure_logging(output_dir / "inference.log")
        seed_everything(self.cfg.protocol.seed)
        started = time.time()
        log.info("Inference from run %s | mode %s | models %s", self.run_dir.name, mode, ",".join(models or self.model_order))
        sequences, frame, series, file_manifest = self.prepare(input_paths)
        log.info("Input %s", sequences.describe())
        seen = sorted(set(frame[CONFIG_ID].unique()) & set(self.pp.fit_configuration_ids))
        if seen:
            log.warning("%d input configuration(s) were used to fit this run's models/scalers: %s%s", len(seen), seen[:3], " ..." if len(seen) > 3 else "")
        loaded = self.load_models(models)
        frames = []
        for name, model in loaded.items():
            t0 = time.time()
            forecast = rolling_block_forecast(model, series, self.pp) if mode == "rolling" else recursive_forecast(model, series, self.pp, steps)
            frames.append(forecast)
            log.info("%s: %d forecast values in %.1fs", name, int(forecast["prediction"].notna().sum()), time.time() - t0)
        predictions = pd.concat(frames, ignore_index=True)
        predictions.to_csv(output_dir / "predictions.csv", index=False)
        evaluation_steps = self.evaluation_steps
        denominator = self.pp.mase_denominator(evaluation_steps)
        m = self.cfg.metrics
        per_config = score_predictions(predictions, ["model", CONFIG_ID], denominator, self.pp.mape_floor, evaluation_steps, m.transition_threshold_ratio)
        per_config.to_csv(output_dir / A.METRICS_CONFIG, index=False)
        summary = summarize_models(per_config)
        summary.to_csv(output_dir / A.MODEL_SUMMARY, index=False)
        weighted_summaries(per_config).to_csv(output_dir / A.WEIGHTED_SUMMARY, index=False)
        rankings = metric_rankings(per_config)
        rankings.to_csv(output_dir / A.RANKINGS, index=False)
        metric_winners(rankings).to_csv(output_dir / A.WINNERS, index=False)
        if predictions["scenario"].notna().any():
            per_scenario = score_predictions(predictions, ["model", "scenario"], denominator, self.pp.mape_floor, evaluation_steps, m.transition_threshold_ratio)
            per_scenario.to_csv(output_dir / A.METRICS_SCENARIO, index=False)
            scenario_dir = output_dir / A.SCENARIO_DIR
            scenario_dir.mkdir(exist_ok=True)
            for stem, table in scenario_tables(per_scenario, m.primary).items():
                table.to_csv(scenario_dir / f"{stem}.csv", index=False)
        if plots:
            label = self.cfg.data.target_label or self.columns.target
            figures.plot_trajectories(predictions, output_dir / A.PLOTS_DIR / "trajectories", label, self.pp.kind, self.pp.lookback, self.pp.horizon)
            figures.plot_metric_bars(per_config, output_dir / A.PLOTS_DIR / "metrics", ["mase", "mae", "dtw", "itae", "slope_mae", "r2"])
        ranked = summary.sort_values(f"mean_{m.primary}")
        manifest = {"created": datetime.now().isoformat(timespec="seconds"), "run_dir": str(self.run_dir), "mode": mode,
                    "steps": steps, "models": list(loaded), "input_files": file_manifest, "input_sequences": sequences.summary,
                    "evaluation_steps": evaluation_steps, "mase_denominator": denominator,
                    "configurations": int(frame[CONFIG_ID].nunique()), "configurations_seen_in_training": seen,
                    "summary": ranked[["model", f"mean_{m.primary}", "mean_mae", "mean_r2"]].to_dict(orient="records"),
                    "seconds": round(time.time() - started, 1)}
        (output_dir / "inference_manifest.json").write_text(json.dumps(manifest, indent=2, default=str))
        log.info("Inference finished in %.0fs: %s", manifest["seconds"],
                 ", ".join(f"{r.model} {m.primary.upper()} {getattr(r, f'mean_{m.primary}'):.4f}" for r in ranked.itertuples()))
        log.info("Outputs: %s", output_dir)
        return output_dir
