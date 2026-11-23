"""Training and reloading the deep-learning models with tiny budgets (CPU, synthetic data)."""
import pandas as pd
import pytest

from devsforecast.config import config_from_dict
from devsforecast.pipeline.infer import InferenceRunner
from devsforecast.pipeline.train import TrainRunner
from tests.conftest import requires_keras, requires_nf
from tests.synthetic import COLUMNS, write_split_logs

pytestmark = pytest.mark.slow


def _train(tmp_path, kind, models):
    train_path, test_path = write_split_logs(tmp_path / "logs")
    cfg = config_from_dict({
        "name": f"smoke_{kind}", "data": {"train": [str(train_path)], "test": [str(test_path)], "columns": COLUMNS},
        "representation": {"kind": kind, "delta_t": 32}, "protocol": {"lookback": 6, "horizon": 3},
        "models": {"include": models,
                   "keras": {"trials": 1, "tuning_epochs": 2, "final_epochs": 2, "tuning_patience": 1, "final_patience": 1},
                   "neuralforecast": {"trials": 1, "max_steps": 6, "val_check_steps": 3}},
        "efficiency": {"latency_warmup_runs": 1, "latency_timed_runs": 2, "latency_batch_sizes": [1]},
        "output": {"root": str(tmp_path / "out"), "plots": True}})
    run_dir = TrainRunner(cfg).run()
    return run_dir, test_path


def _assert_round_trip(run_dir, test_path, tmp_path):
    trained = pd.read_csv(run_dir / "model_summary.csv").set_index("model")["mean_mase"]
    out = InferenceRunner(run_dir).run([str(test_path)], output_dir=tmp_path / "inference", plots=False)
    again = pd.read_csv(out / "model_summary.csv").set_index("model")["mean_mase"]
    for model in trained.index:
        assert again[model] == pytest.approx(trained[model], rel=1e-4), model
    assert (run_dir / "plots").exists()


@requires_keras
@pytest.mark.parametrize("kind", ["event", "time"])
def test_keras_models_train_save_and_reload(tmp_path, kind):
    run_dir, test_path = _train(tmp_path, kind, ["TCNA", "TCN", "LSTM"])
    _assert_round_trip(run_dir, test_path, tmp_path)


@requires_nf
@pytest.mark.parametrize("kind", ["event", "time"])
def test_neuralforecast_models_train_save_and_reload(tmp_path, kind):
    run_dir, test_path = _train(tmp_path, kind, ["TFT", "Autoformer", "FEDformer", "NBEATSx"])
    _assert_round_trip(run_dir, test_path, tmp_path)
