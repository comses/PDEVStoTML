"""The MiniFab sample files, the shipped configs and a full Naive pipeline on the sample."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from devsforecast.config import ColumnsConfig, load_config
from devsforecast.data.io import CANONICAL_RUN, load_simulation_files
from devsforecast.data.representation import build_sequences, recommend_delta_t
from devsforecast.pipeline.infer import InferenceRunner
from devsforecast.pipeline.train import TrainRunner
from tests.conftest import CONFIGS, MINIFAB_COLUMNS, SAMPLE, sample_file

SAMPLE_CONFIGS = sorted((CONFIGS / "minifab" / "sample").glob("*.yaml"))
PAPER_CONFIGS = sorted((CONFIGS / "minifab").glob("*.yaml"))


def _sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_sample_files_match_their_manifest():
    manifest = json.loads((SAMPLE / "manifest.json").read_text())
    assert len(manifest["files"]) == 4
    for relative, entry in manifest["files"].items():
        path = SAMPLE / relative
        assert path.exists(), relative
        assert _sha256(path) == entry["sha256"], f"{relative} changed; rebuild with scripts/make_minifab_sample.py"
        assert entry["runs"] == 4


@pytest.mark.parametrize("split", ["training", "testing"])
@pytest.mark.parametrize("target", ["throughput", "turnaroundTime"])
def test_sample_files_load_and_have_four_runs(split, target):
    cols = ColumnsConfig(target=target, **MINIFAB_COLUMNS)
    raw, manifest = load_simulation_files([str(sample_file(split, target))], cols)
    assert raw[CANONICAL_RUN].nunique() == 4
    assert raw["scenario"].nunique() in (2, 4)
    # MiniFab logs leave throughput empty before the first completion; those rows are dropped.
    text = pd.read_csv(sample_file(split, target), dtype=str, keep_default_na=False)
    assert manifest[0]["dropped_non_numeric_rows"] == int((text[target] == "").sum())


def test_turnaround_time_gives_delta_t_32_on_the_sample():
    cols = ColumnsConfig(target="turnaroundTime", **MINIFAB_COLUMNS)
    raw, _ = load_simulation_files([str(sample_file("training", "turnaroundTime"))], cols)
    rec = recommend_delta_t(raw, cols.static)
    assert rec["min_inter_event_time"] >= 32          # Delta t = 32 is below every inter-event time
    seq = build_sequences(raw, cols.static, "time", 32)
    assert seq.summary["lost_change_events_pct"] < 1.0   # the full data loses 0.25% at Delta t = 32


@pytest.mark.parametrize("path", SAMPLE_CONFIGS + PAPER_CONFIGS, ids=lambda p: f"{p.parent.name}/{p.name}")
def test_shipped_configs_validate(path):
    cfg = load_config(path)
    cfg.validate()
    assert cfg.data.columns.target in ("throughput", "turnaroundTime")
    if path.parent.name == "sample":
        for item in cfg.data.train + cfg.data.test:
            assert Path(item).exists(), item


@pytest.mark.parametrize("config_name", ["event_throughput.yaml", "time_turnaround_time.yaml"])
def test_naive_pipeline_on_the_sample(tmp_path, config_name):
    cfg = load_config(CONFIGS / "minifab" / "sample" / config_name)
    cfg.models.include = ["Naive"]
    cfg.output.root = str(tmp_path / "outputs")
    cfg.output.plots = False
    cfg.efficiency.enabled = False
    run_dir = TrainRunner(cfg).run()
    summary = pd.read_csv(run_dir / "model_summary.csv")
    assert list(summary["model"]) == ["Naive"]
    assert np.isfinite(summary["mean_mase"]).all()
    predictions = pd.read_csv(run_dir / "predictions_test.csv")
    assert {"last_observed_step", "lead"} <= set(predictions.columns)
    assert predictions["lead"].between(1, cfg.protocol.horizon).all()
    assert (predictions["step"] == predictions["last_observed_step"] + predictions["lead"]).all()
    out = InferenceRunner(run_dir).run([str(p) for p in cfg.data.test], plots=False, tag="sample")
    again = pd.read_csv(out / "model_summary.csv")
    assert again["mean_mase"].iloc[0] == pytest.approx(summary["mean_mase"].iloc[0], rel=1e-12)
