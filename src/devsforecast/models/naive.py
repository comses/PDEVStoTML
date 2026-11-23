"""Persistence baseline: every lead repeats the last observed level (zero residual)."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from devsforecast.models.base import BlockInputs, ForecastModel, ModelContext, TrainingData


class NaiveModel(ForecastModel):
    family = "naive"

    def fit(self, data: TrainingData, final: bool = False):
        self.history = {"note": "persistence baseline, nothing to fit"}
        return self.history

    def predict_residuals(self, inputs: BlockInputs) -> np.ndarray:
        # A zero residual in original scale is `zero_residual_standardized` after standardization.
        return np.full((len(inputs), self.ctx.horizon), self.ctx.zero_residual_standardized, dtype=np.float32)

    def num_parameters(self) -> float:
        return 0.0

    def save(self, directory: Path) -> Path:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        self.write_config(directory)
        return directory / "model_config.json"

    @classmethod
    def load(cls, name: str, directory: Path, ctx: ModelContext) -> "NaiveModel":
        payload = cls.read_config(directory)
        return cls(name, payload.get("config", {}), ctx)
