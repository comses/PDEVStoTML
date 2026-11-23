"""The pretrained MiniFab model sets load on this machine and reproduce their own scores.

Every sample test run belongs to the full test set the models were scored on, and a
rolling forecast of one run does not depend on the other runs, so the MASE of every
sample configuration must equal the stored per-configuration MASE of the full test.
"""
import json

import pandas as pd
import pytest

from devsforecast.pipeline.infer import InferenceRunner
from devsforecast.report import artifacts as A
from tests.conftest import PRETRAINED, requires_keras, requires_nf, sample_file

SETS = sorted(p for p in PRETRAINED.glob("*") if (p / A.RUN_MANIFEST).exists())
# Across CPUs, GPUs and library builds float32 results differ slightly; the notebooks ran on a GPU.
# Autoformer is the most sensitive: its auto-correlation picks the top-k delays, a discrete choice
# that rounding can flip, so a few of its forecasts move noticeably.
RELATIVE_TOLERANCE = 1e-3
AUTOFORMER_TOLERANCE = 3e-2


def tolerance(model):
    return AUTOFORMER_TOLERANCE if model == "Autoformer" else RELATIVE_TOLERANCE


def test_four_pretrained_sets_are_present():
    names = {p.name for p in SETS}
    assert names == {"event_throughput_L20_H10", "event_turnaround_time_L20_H10",
                     "time_throughput_dt32_L20_H10", "time_turnaround_time_dt32_L20_H10"}


@pytest.mark.parametrize("run_dir", SETS, ids=lambda p: p.name)
def test_pretrained_set_is_complete_and_was_verified(run_dir):
    assert A.is_inference_ready(run_dir) and A.is_complete_run(run_dir)
    manifest = A.read_manifest(run_dir)
    assert list(manifest["models"]) == ["Naive", "TCNA", "TCN", "LSTM", "TFT", "Autoformer", "FEDformer", "NBEATSx"]
    checks = json.loads((run_dir / "verification.json").read_text())
    assert checks["split_matches_sequences"] and checks["forecast_rows_matched"]
    assert checks["actual_values_max_abs_difference"] == 0.0
    for model, values in checks["mean_mase"].items():
        assert values["relative_difference"] < tolerance(model), model


@pytest.mark.slow
@requires_keras
@requires_nf
@pytest.mark.parametrize("run_dir", SETS, ids=lambda p: p.name)
def test_pretrained_models_reproduce_their_scores_on_the_sample(run_dir, tmp_path):
    runner = InferenceRunner(run_dir)
    target = runner.columns.target
    out = runner.run([str(sample_file("testing", target))], output_dir=tmp_path / "inference", plots=False)
    ours = pd.read_csv(out / A.METRICS_CONFIG).set_index(["model", "configuration_id"])["mase"]
    stored = pd.read_csv(run_dir / A.METRICS_CONFIG).set_index(["model", "configuration_id"])["mase"]
    assert len(ours) == 8 * 4
    for key, value in ours.items():
        assert value == pytest.approx(stored.loc[key], rel=tolerance(key[0])), key
