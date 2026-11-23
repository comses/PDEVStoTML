"""Shared fixtures: repository paths, the MiniFab sample and optional-library checks."""
import importlib.util
import os
from pathlib import Path

import pytest

os.environ.setdefault("DEVS_FORECAST_DEVICE", "cpu")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("MPLBACKEND", "Agg")

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "data" / "minifab" / "sample"
CONFIGS = ROOT / "configs"
PRETRAINED = ROOT / "pretrained" / "minifab"
MINIFAB_COLUMNS = {"time": "time", "run": "sourceRunFolder", "scenario": "sourceTopFolder",
                   "static": ["pa", "pb", "tw", "lotSize", "repairType", "sine", "ramp"]}
TARGET_FILES = {"throughput": "throughput", "turnaroundTime": "turnaround_time"}


def has_module(*names):
    return all(importlib.util.find_spec(n) is not None for n in names)


HAS_KERAS = has_module("tensorflow", "tcn")
HAS_NF = has_module("torch", "neuralforecast")
requires_keras = pytest.mark.skipif(not HAS_KERAS, reason="needs TensorFlow and keras-tcn (pip install '.[keras]')")
requires_nf = pytest.mark.skipif(not HAS_NF, reason="needs PyTorch and NeuralForecast (pip install '.[neuralforecast]')")


@pytest.fixture(scope="session")
def repo_root():
    return ROOT


@pytest.fixture(scope="session")
def sample_dir():
    return SAMPLE


def sample_file(split: str, target: str) -> Path:
    return SAMPLE / split / f"{TARGET_FILES[target]}.csv.gz"
