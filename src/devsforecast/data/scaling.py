"""Training-only scaling and the scale constants of the protocol.

`Preprocessors` holds everything a trained run needs to turn a new simulation
log into model inputs and to rebuild forecasts in the original units:

* the min-max scaler of the target y, the standard scaler of log(1 + t) (event
  times, discrete-event representation only), the standard scaler of the static
  covariates c_r, and the mean and standard deviation of the scaled one-step
  residual d_{r,j} = y_{r,j} - y_{r,j-1}, which give the standardized residual
  d~_{r,j} the models are trained on;
* the MASE denominators (mean absolute one-step change over the training runs,
  on all steps and on change steps) and the MAPE floor (1% of the training range);
* the representation (kind, Delta t, duplicate policy, initial value), the
  column mapping and the protocol (L, H, stride).

All of it is fitted on the training runs R_train alone (Algorithm 1, line 3) and
stored as plain JSON (`preprocessors.json`), so a trained run can be used on any
machine and with any scikit-learn version.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from devsforecast.data.io import CANONICAL_RUN, CANONICAL_TARGET, CANONICAL_TIME, CONFIG_ID

TARGET_SCALED = "target_scaled"
TIME_SCALED = "time_scaled"
HISTORY_AVAILABLE = "history_available"
RESIDUAL_SCALED = "residual_scaled"
RESIDUAL_STD = "residual_standardized"


def static_scaled_name(col: str) -> str:
    return f"{col}_scaled"


@dataclass
class Preprocessors:
    kind: str
    lookback: int
    horizon: int
    stride: int
    static_cols: List[str]
    target_name: str
    columns: Dict[str, Any]
    duplicate_policy: str = "first"
    initial_value: float = 0.0
    delta_t: Optional[int] = None
    mape_floor_fraction: float = 0.01
    transition_threshold_ratio: float = 0.05
    target_scaler: Any = None
    time_scaler: Any = None
    static_scaler: Any = None
    residual_mean: float = 0.0
    residual_std: float = 1.0
    zero_target_scaled: float = 0.0
    time_zero_scaled: float = 0.0
    train_target_range: float = 1.0
    mape_floor: float = 1e-12
    mase_denominator_all: float = 1.0
    mase_denominator_change: float = 1.0
    mase_denominator_scaled_all: float = 1.0
    fit_configuration_ids: List[str] = field(default_factory=list)
    extra: Dict[str, Any] = field(default_factory=dict)

    # ------------------------------------------------------------ properties
    @property
    def has_time_channel(self) -> bool:
        return self.kind == "event"

    @property
    def dynamic_cols(self) -> List[str]:
        if self.has_time_channel:
            return [TARGET_SCALED, TIME_SCALED, HISTORY_AVAILABLE]
        return [TARGET_SCALED, HISTORY_AVAILABLE]

    @property
    def static_scaled_cols(self) -> List[str]:
        return [static_scaled_name(c) for c in self.static_cols]

    @property
    def pad_row(self) -> np.ndarray:
        if self.has_time_channel:
            return np.array([self.zero_target_scaled, self.time_zero_scaled, 0.0], dtype=np.float32)
        return np.array([self.zero_target_scaled, 0.0], dtype=np.float32)

    @property
    def zero_residual_standardized(self) -> float:
        return float((0.0 - self.residual_mean) / self.residual_std)

    def mase_denominator(self, evaluation_steps: str) -> float:
        return self.mase_denominator_change if evaluation_steps == "change" else self.mase_denominator_all

    # ------------------------------------------------------------------- fit
    def fit(self, frame: pd.DataFrame, fit_ids: Set[str]) -> "Preprocessors":
        mask = frame[CONFIG_ID].isin(set(fit_ids))
        fit_frame = frame.loc[mask]
        if fit_frame.empty:
            raise ValueError("No rows available to fit the preprocessors")
        self.fit_configuration_ids = sorted(set(fit_ids))
        self.target_scaler = MinMaxScaler().fit(fit_frame[[CANONICAL_TARGET]].to_numpy(float))
        self.static_scaler = StandardScaler().fit(fit_frame[self.static_cols].to_numpy(float))
        self.zero_target_scaled = float(self.target_scaler.transform([[self.initial_value]])[0, 0])
        if self.has_time_channel:
            self.time_scaler = StandardScaler().fit(np.log1p(fit_frame[[CANONICAL_TIME]].to_numpy(float)))
            self.time_zero_scaled = float(self.time_scaler.transform([[np.log1p(0.0)]])[0, 0])
        # Residual statistics on the scaled target, previous level of the first row = initial value.
        scaled = self.target_scaler.transform(fit_frame[[CANONICAL_TARGET]].to_numpy(float)).ravel()
        work = pd.DataFrame({CANONICAL_RUN: fit_frame[CANONICAL_RUN].to_numpy(), "s": scaled})
        previous = work.groupby(CANONICAL_RUN, sort=False)["s"].shift().fillna(self.zero_target_scaled)
        residual = work["s"] - previous
        self.residual_mean = float(residual.mean())
        self.residual_std = float(residual.std(ddof=0))
        if self.residual_std <= np.finfo(np.float64).eps:
            raise ValueError("Training residual standard deviation must be positive")
        # Scale constants for the measures.
        target = fit_frame[CANONICAL_TARGET].to_numpy(float)
        self.train_target_range = float(target.max() - target.min())
        self.mape_floor = max(self.mape_floor_fraction * self.train_target_range, np.finfo(np.float64).eps)
        ordered = fit_frame.sort_values([CANONICAL_RUN, "step"])
        diffs = ordered.groupby(CANONICAL_RUN)[CANONICAL_TARGET].diff().abs().dropna()
        self.mase_denominator_all = float(diffs.mean())
        change_rows = ordered[ordered["is_change_step"].astype(bool)]
        change_diffs = change_rows.groupby(CANONICAL_RUN)[CANONICAL_TARGET].diff().abs().dropna()
        self.mase_denominator_change = float(change_diffs.mean()) if len(change_diffs) else self.mase_denominator_all
        scaled_diffs = pd.Series(self.target_scaler.transform(ordered[[CANONICAL_TARGET]].to_numpy(float)).ravel(),
                                 index=ordered.index).groupby(ordered[CANONICAL_RUN]).diff().abs().dropna()
        self.mase_denominator_scaled_all = float(scaled_diffs.mean())
        for name, value in (("all-steps", self.mase_denominator_all), ("change-step", self.mase_denominator_change)):
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"The {name} training MASE denominator must be positive (got {value})")
        return self

    # ------------------------------------------------------------- transform
    def transform(self, frame: pd.DataFrame) -> pd.DataFrame:
        out = frame.copy()
        out[TARGET_SCALED] = self.target_scaler.transform(out[[CANONICAL_TARGET]].to_numpy(float)).ravel()
        if self.has_time_channel:
            out[TIME_SCALED] = self.time_scaler.transform(np.log1p(out[[CANONICAL_TIME]].to_numpy(float))).ravel()
        out[HISTORY_AVAILABLE] = 1.0
        out[self.static_scaled_cols] = self.static_scaler.transform(out[self.static_cols].to_numpy(float))
        previous = out.groupby(CANONICAL_RUN, sort=False)[TARGET_SCALED].shift().fillna(self.zero_target_scaled)
        out[RESIDUAL_SCALED] = out[TARGET_SCALED] - previous
        out[RESIDUAL_STD] = (out[RESIDUAL_SCALED] - self.residual_mean) / self.residual_std
        return out

    def inverse_target(self, scaled: np.ndarray) -> np.ndarray:
        scaled = np.asarray(scaled, dtype=np.float64).reshape(-1, 1)
        return self.target_scaler.inverse_transform(scaled).ravel()

    def scale_target(self, values) -> np.ndarray:
        return self.target_scaler.transform(np.asarray(values, dtype=np.float64).reshape(-1, 1)).ravel()

    def scale_time(self, times) -> np.ndarray:
        return self.time_scaler.transform(np.log1p(np.asarray(times, dtype=np.float64).reshape(-1, 1))).ravel()

    def scale_static(self, values) -> np.ndarray:
        return self.static_scaler.transform(np.asarray(values, dtype=np.float64).reshape(1, -1)).ravel()

    # --------------------------------------------------------------- storage
    FORMAT_VERSION = 1

    def to_dict(self) -> Dict[str, Any]:
        return {
            "format_version": self.FORMAT_VERSION,
            "kind": self.kind, "lookback": self.lookback, "horizon": self.horizon, "stride": self.stride,
            "static_cols": list(self.static_cols), "target_name": self.target_name, "columns": self.columns,
            "duplicate_policy": self.duplicate_policy, "initial_value": float(self.initial_value),
            "delta_t": self.delta_t, "mape_floor_fraction": self.mape_floor_fraction,
            "transition_threshold_ratio": self.transition_threshold_ratio,
            "target_scaler": scaler_to_dict(self.target_scaler),
            "time_scaler": scaler_to_dict(self.time_scaler),
            "static_scaler": scaler_to_dict(self.static_scaler),
            "residual_mean": self.residual_mean, "residual_std": self.residual_std,
            "zero_target_scaled": self.zero_target_scaled, "time_zero_scaled": self.time_zero_scaled,
            "train_target_range": self.train_target_range, "mape_floor": self.mape_floor,
            "mase_denominator_all": self.mase_denominator_all,
            "mase_denominator_change": self.mase_denominator_change,
            "mase_denominator_scaled_all": self.mase_denominator_scaled_all,
            "fit_configuration_ids": list(self.fit_configuration_ids), "extra": self.extra,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Preprocessors":
        data = dict(data)
        version = data.pop("format_version", 1)
        if version > cls.FORMAT_VERSION:
            raise ValueError(f"preprocessors format {version} is newer than this package supports")
        for key in ("target_scaler", "time_scaler", "static_scaler"):
            data[key] = scaler_from_dict(data.get(key))
        return cls(**data)

    def save(self, path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2))

    @classmethod
    def load(cls, path) -> "Preprocessors":
        return cls.from_dict(json.loads(Path(path).read_text()))

    def summary(self) -> Dict[str, Any]:
        return {
            "kind": self.kind, "delta_t": self.delta_t, "lookback": self.lookback, "horizon": self.horizon,
            "stride": self.stride, "dynamic_cols": self.dynamic_cols, "static_cols": self.static_cols,
            "target_name": self.target_name, "initial_value": self.initial_value,
            "duplicate_policy": self.duplicate_policy,
            "zero_target_scaled": self.zero_target_scaled, "time_zero_scaled": self.time_zero_scaled,
            "residual_mean_scaled": self.residual_mean, "residual_std_scaled": self.residual_std,
            "train_target_range": self.train_target_range, "mape_floor": self.mape_floor,
            "mase_denominator_all_steps": self.mase_denominator_all,
            "mase_denominator_change_steps": self.mase_denominator_change,
            "fit_configurations": len(self.fit_configuration_ids),
        }


# ------------------------------------------------------- scaler (de)serialisation
def scaler_to_dict(scaler) -> Optional[Dict[str, Any]]:
    """Fitted MinMaxScaler / StandardScaler -> JSON-safe dict of its parameters."""
    if scaler is None:
        return None
    if isinstance(scaler, MinMaxScaler):
        return {"type": "minmax", "feature_range": list(scaler.feature_range),
                **{k: np.asarray(getattr(scaler, k), dtype=np.float64).tolist()
                   for k in ("min_", "scale_", "data_min_", "data_max_", "data_range_")},
                "n_samples_seen_": int(np.asarray(scaler.n_samples_seen_).max())}
    if isinstance(scaler, StandardScaler):
        return {"type": "standard",
                **{k: np.asarray(getattr(scaler, k), dtype=np.float64).tolist() for k in ("mean_", "var_", "scale_")},
                "n_samples_seen_": int(np.asarray(scaler.n_samples_seen_).max())}
    raise TypeError(f"cannot serialise scaler of type {type(scaler).__name__}")


def scaler_from_dict(data: Optional[Dict[str, Any]]):
    """Rebuild a fitted scikit-learn scaler that transforms exactly like the original."""
    if data is None:
        return None
    kind = data["type"]
    if kind == "minmax":
        scaler = MinMaxScaler(feature_range=tuple(data["feature_range"]))
        for key in ("min_", "scale_", "data_min_", "data_max_", "data_range_"):
            setattr(scaler, key, np.asarray(data[key], dtype=np.float64))
    elif kind == "standard":
        scaler = StandardScaler()
        for key in ("mean_", "var_", "scale_"):
            setattr(scaler, key, np.asarray(data[key], dtype=np.float64))
    else:
        raise ValueError(f"unknown scaler type {kind!r}")
    scaler.n_features_in_ = len(data["scale_"])
    scaler.n_samples_seen_ = int(data.get("n_samples_seen_", 0))
    return scaler
