"""Run-directory layout shared by training, inference and reporting."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd

RUN_MANIFEST = "run_manifest.json"
PROTOCOL_LOCK = "protocol_lock.json"
CONFIG_FILE = "config.yaml"
PREPROCESSORS = "preprocessors.json"
SPLIT_MANIFEST = "configuration_split_manifest.csv"
RUN_STATS = "sequence_run_stats.csv"
TUNING = "hyperparameter_tuning_results.csv"
PREDICTIONS = "predictions_test.csv"
METRICS_CONFIG = "metrics_per_configuration.csv"
METRICS_CONFIG_SECONDARY = "metrics_per_configuration_all_steps.csv"
METRICS_SCENARIO = "metrics_per_scenario.csv"
METRICS_SCENARIO_SECONDARY = "metrics_per_scenario_all_steps.csv"
METRICS_LEAD = "metrics_per_lead.csv"
MODEL_SUMMARY = "model_summary.csv"
MODEL_SUMMARY_SECONDARY = "model_summary_all_steps.csv"
WEIGHTED_SUMMARY = "weighted_summary.csv"
RANKINGS = "metric_rankings.csv"
WINNERS = "metric_winners.csv"
EFFICIENCY = "efficiency_metrics.csv"
BATCH_LATENCY = "controlled_batch_latency.csv"
ACCURACY_EFFICIENCY = "accuracy_efficiency_summary.csv"
WINDOW_DISCLOSURE = "window_activity_disclosure.csv"
BEST_MODEL = "best_model_summary.txt"
MODELS_DIR = "models"
PLOTS_DIR = "plots"
SCENARIO_DIR = "scenario_reports"
HISTORIES_DIR = "training_histories"
LOGS_DIR = "logs"
RUNS_INDEX = "RUNS_INDEX.csv"

# Files a run directory needs for inference (trained models and their preprocessors) ...
INFERENCE_FILES = (RUN_MANIFEST, PREPROCESSORS, MODELS_DIR)
# ... and for the cross-run report (test scores of the training run).
REQUIRED_RUN_FILES = (RUN_MANIFEST, PREPROCESSORS, MODEL_SUMMARY, METRICS_CONFIG)


def read_manifest(run_dir: Path) -> Dict:
    return json.loads((Path(run_dir) / RUN_MANIFEST).read_text())


def is_inference_ready(run_dir: Path) -> bool:
    run_dir = Path(run_dir)
    return all((run_dir / name).exists() for name in INFERENCE_FILES)


def is_complete_run(run_dir: Path) -> bool:
    run_dir = Path(run_dir)
    return all((run_dir / name).exists() for name in REQUIRED_RUN_FILES)


def find_runs(root: Path) -> List[Path]:
    root = Path(root)
    if is_complete_run(root):
        return [root]
    return sorted(p.parent for p in root.rglob(RUN_MANIFEST) if is_complete_run(p.parent))


def append_runs_index(root: Path, row: Dict) -> Path:
    path = Path(root) / RUNS_INDEX
    frame = pd.DataFrame([row])
    if path.exists():
        existing = pd.read_csv(path)
        existing = existing[existing["run_dir"] != row["run_dir"]]
        frame = pd.concat([existing, frame], ignore_index=True)
    frame.to_csv(path, index=False)
    return path


def read_csv_if_exists(path: Path) -> Optional[pd.DataFrame]:
    path = Path(path)
    return pd.read_csv(path) if path.exists() else None
