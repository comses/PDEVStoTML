"""Runs that can move between machines: JSON preprocessors, relocatable run directories,
config-relative paths and the command-line interface."""
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from devsforecast import __version__
from devsforecast.cli import main
from devsforecast.config import ColumnsConfig, config_from_dict, load_config
from devsforecast.data.io import load_simulation_files
from devsforecast.data.representation import build_sequences
from devsforecast.data.scaling import Preprocessors
from devsforecast.data.splits import make_split
from devsforecast.pipeline.infer import InferenceRunner
from devsforecast.pipeline.train import TrainRunner
from tests.synthetic import COLUMNS, write_split_logs


@pytest.fixture(scope="module")
def logs(tmp_path_factory):
    return write_split_logs(tmp_path_factory.mktemp("logs"))


@pytest.mark.parametrize("kind", ["event", "time"])
def test_preprocessors_json_round_trip_is_exact(tmp_path, logs, kind):
    train_path, test_path = logs
    cols = ColumnsConfig(**COLUMNS)
    raw, _ = load_simulation_files([str(train_path)], cols)
    seq = build_sequences(raw, cols.static, kind, 32 if kind == "time" else None)
    split, frame, _ = make_split(seq.frame, None, 0.2, 42, test_fraction=0.3)
    pp = Preprocessors(kind=kind, lookback=5, horizon=3, stride=3, static_cols=cols.static, target_name="throughput",
                       columns={}, delta_t=32 if kind == "time" else None).fit(frame, split.train_ids)
    pp.save(tmp_path / "preprocessors.json")
    text = (tmp_path / "preprocessors.json").read_text()
    assert "pickle" not in text and json.loads(text)["format_version"] == 1
    loaded = Preprocessors.load(tmp_path / "preprocessors.json")
    a, b = pp.transform(frame), loaded.transform(frame)
    for col in pp.dynamic_cols + pp.static_scaled_cols + ["residual_standardized"]:
        np.testing.assert_array_equal(a[col].to_numpy(), b[col].to_numpy())
    values = np.linspace(0, 1, 7)
    np.testing.assert_array_equal(pp.inverse_target(values), loaded.inverse_target(values))


def test_run_directory_can_be_moved(tmp_path, logs):
    train_path, test_path = logs
    cfg = config_from_dict({"name": "moved", "data": {"train": [str(train_path)], "test": [str(test_path)], "columns": COLUMNS},
                            "representation": {"kind": "event"}, "protocol": {"lookback": 5, "horizon": 3},
                            "models": {"include": ["Naive"]}, "efficiency": {"enabled": False},
                            "output": {"root": str(tmp_path / "a"), "plots": False}})
    run_dir = TrainRunner(cfg).run()
    moved = tmp_path / "elsewhere" / "run"
    shutil.copytree(run_dir, moved)
    shutil.rmtree(tmp_path / "a")
    out = InferenceRunner(moved).run([str(test_path)], plots=False)
    assert pd.read_csv(out / "model_summary.csv")["mean_mase"].notna().all()


def test_relative_data_paths_resolve_against_the_config_folder(tmp_path, logs, monkeypatch):
    train_path, test_path = logs
    folder = tmp_path / "project" / "configs"
    data = tmp_path / "project" / "data"
    folder.mkdir(parents=True)
    data.mkdir()
    shutil.copy(train_path, data / "train.csv")
    shutil.copy(test_path, data / "test.csv")
    (folder / "c.yaml").write_text(json.dumps({"data": {"train": ["../data/train*.csv"], "test": ["../data/test.csv"],
                                                        "columns": COLUMNS}}))
    monkeypatch.chdir(tmp_path)                 # run from an unrelated folder
    cfg = load_config(folder / "c.yaml")
    raw, manifest = load_simulation_files(cfg.data.train, cfg.data.columns)
    assert len(manifest) == 1 and Path(manifest[0]["path"]).name == "train.csv"
    assert Path(cfg.data.test[0]).is_absolute()


def test_compressed_input_is_read(tmp_path, logs):
    train_path, _ = logs
    frame = pd.read_csv(train_path)
    frame.to_csv(tmp_path / "train.csv.gz", index=False)
    cols = ColumnsConfig(**COLUMNS)
    a, _ = load_simulation_files([str(train_path)], cols)
    b, _ = load_simulation_files([str(tmp_path / "train.csv.gz")], cols)
    pd.testing.assert_frame_equal(a.drop(columns="source_file"), b.drop(columns="source_file"))


def test_cli_version_info_inspect_and_train(tmp_path, logs, capsys):
    train_path, test_path = logs
    with pytest.raises(SystemExit):
        main(["--version"])
    assert __version__ in capsys.readouterr().out
    assert main(["--device", "cpu", "info"]) == 0
    assert "Models available" in capsys.readouterr().out
    static = ",".join(COLUMNS["static"])
    assert main(["inspect", "--input", str(train_path), "--target", "throughput", "--run", "sourceRunFolder",
                 "--scenario", "sourceTopFolder", "--static", static, "--delta-ts", "16,32"]) == 0
    assert "Recommended time-segment duration" in capsys.readouterr().out
    config = tmp_path / "c.yaml"
    config.write_text(json.dumps({"name": "cli", "data": {"train": [str(train_path)], "test": [str(test_path)],
                                                           "columns": COLUMNS},
                                  "representation": {"kind": "time", "delta_t": 32}}))
    assert main(["--device", "cpu", "train", "--config", str(config), "-L", "5", "-H", "3", "--models", "Naive",
                 "--output-root", str(tmp_path / "out"), "--no-plots", "--no-efficiency"]) == 0
    run_line = [line for line in capsys.readouterr().out.splitlines() if line.startswith("RUN_DIR:")][0]
    run_dir = Path(run_line.split(":", 1)[1].strip())
    assert "_dt32_L5_H3_" in run_dir.name
    assert main(["infer", "--run-dir", str(run_dir), "--input", str(test_path), "--no-plots"]) == 0
    assert main(["sweep", "--config", str(config), "--lookbacks", "5", "--horizons", "2,3", "--dry-run"]) == 0
