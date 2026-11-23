"""Common interface of the forecasting models (the G_theta of the paper).

Every model consumes a batch of forecast blocks (`BlockInputs`) and returns the
H standardized residuals of each block.  Training data is passed as
`TrainingData`, which carries both the windowed arrays used by the Keras models
and the long frames used by NeuralForecast, so that each family can pick what
it needs while the tuning and rolling-forecast code stays model-agnostic.
"""
from __future__ import annotations

import json
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from devsforecast.config import KerasConfig, NeuralForecastConfig
from devsforecast.data.blocks import Blocks


@dataclass
class ModelContext:
    lookback: int
    horizon: int
    stride: int
    n_dynamic: int
    n_static: int
    has_future_time: bool
    seed: int
    dynamic_cols: List[str]
    static_scaled_cols: List[str]
    zero_residual_standardized: float
    tcna_variant: str = "full"
    keras: KerasConfig = field(default_factory=KerasConfig)
    neuralforecast: NeuralForecastConfig = field(default_factory=NeuralForecastConfig)
    log_dir: Optional[Path] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "lookback": self.lookback, "horizon": self.horizon, "stride": self.stride,
            "n_dynamic": self.n_dynamic, "n_static": self.n_static, "has_future_time": self.has_future_time,
            "seed": self.seed, "dynamic_cols": list(self.dynamic_cols),
            "static_scaled_cols": list(self.static_scaled_cols),
            "zero_residual_standardized": self.zero_residual_standardized, "tcna_variant": self.tcna_variant,
        }


@dataclass
class BlockInputs:
    past: np.ndarray                      # (N, L, c)
    static: np.ndarray                    # (N, S)
    future_time: Optional[np.ndarray]     # (N, H, 1) or None
    residual_history: np.ndarray          # (N, L) standardized residuals of the look-back

    def __len__(self) -> int:
        return int(len(self.past))

    def keras_inputs(self) -> List[np.ndarray]:
        if self.future_time is not None:
            return [self.past, self.future_time, self.static]
        return [self.past, self.static]


@dataclass
class TrainingData:
    train_blocks: Blocks
    validation_blocks: Blocks
    nf_train_long: Optional[pd.DataFrame] = None
    nf_train_static: Optional[pd.DataFrame] = None
    nf_val_size: int = 0


class ForecastModel(ABC):
    family: str = "abstract"

    def __init__(self, name: str, config: Dict[str, Any], ctx: ModelContext):
        self.name = name
        self.config = dict(config)
        self.ctx = ctx
        self.history: Dict[str, Any] = {}

    # ---------------------------------------------------------------- core
    @abstractmethod
    def fit(self, data: TrainingData, final: bool = False) -> Dict[str, Any]:
        """Train on the complete blocks of the training runs; return a history dict."""

    @abstractmethod
    def predict_residuals(self, inputs: BlockInputs) -> np.ndarray:
        """Return the (N, H) standardized residuals for a batch of blocks."""

    def within_budget(self) -> bool:
        return True

    def num_parameters(self) -> float:
        return float("nan")

    # ------------------------------------------------------------- storage
    @abstractmethod
    def save(self, directory: Path) -> Path:
        """Persist the trained model under `directory`; return the artifact path."""

    @classmethod
    @abstractmethod
    def load(cls, name: str, directory: Path, ctx: ModelContext) -> "ForecastModel":
        """Restore a model saved by `save`."""

    def artifact_path(self, directory: Path) -> Path:
        return Path(directory)

    def write_config(self, directory: Path) -> None:
        payload = {"name": self.name, "family": self.family, "config": _jsonable(self.config),
                   "context": self.ctx.to_dict()}
        (Path(directory) / "model_config.json").write_text(json.dumps(payload, indent=2))

    @staticmethod
    def read_config(directory: Path) -> Dict[str, Any]:
        return json.loads((Path(directory) / "model_config.json").read_text())


def _jsonable(obj):
    if isinstance(obj, dict):
        return {k: _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    return obj
