"""Rolling block forecasts (evaluation protocol) and open-loop recursive forecasts.

`rolling_block_forecast` walks every run r in non-overlapping blocks of H steps.
For a block whose last observed step is N, the look-back window is built from
the observed values y_{r,N-L+1}, ..., y_{r,N}, the model returns the H
standardized residuals, and the forecast values are rebuilt by cumulative sum
from the last observed value (paper Eq. 1):

    y^_{r,N+i} = y_{r,N} + sum_{l=1}^{i} d^_{r,N+l},   i = 1, ..., H.

Every block is predicted from observed values only, never from earlier
forecasts.  The shorter last block of a run is predicted as well, so every step
is predicted exactly once.  Each prediction row records its last observed step
N (`last_observed_step`) and its lead i (`lead`).
"""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import pandas as pd

from devsforecast.data.blocks import (SeriesData, left_padded_past, padded_future_time,
                                      padded_residual_history)
from devsforecast.data.io import CANONICAL_RUN, CONFIG_ID
from devsforecast.data.scaling import Preprocessors
from devsforecast.models.base import BlockInputs, ForecastModel

PREDICTION_COLUMNS = [CANONICAL_RUN, CONFIG_ID, "scenario", "step", "time", "actual", "is_change_step",
                      "last_observed_step", "lead", "model", "prediction"]


def _assemble(series_map: Dict[str, SeriesData], predictions_scaled: Dict[str, np.ndarray],
              origins: Dict[str, np.ndarray], pp: Preprocessors, model_name: str) -> pd.DataFrame:
    frames = []
    for run, series in series_map.items():
        scaled = predictions_scaled[run]
        prediction = np.full(len(series), np.nan, dtype=np.float64)
        valid = ~np.isnan(scaled)
        if valid.any():
            prediction[valid] = pp.inverse_target(scaled[valid])
        origin = origins[run]
        missing = origin == -2                               # steps that were not forecast
        last_observed = pd.array(origin, dtype="Int64")
        last_observed[missing] = pd.NA
        lead = pd.array(series.step - origin, dtype="Int64")
        lead[missing] = pd.NA
        frames.append(pd.DataFrame({
            CANONICAL_RUN: run, CONFIG_ID: series.configuration_id, "scenario": series.scenario,
            "step": series.step, "time": series.time, "actual": series.actual,
            "is_change_step": series.is_change, "last_observed_step": last_observed, "lead": lead,
            "model": model_name, "prediction": prediction,
        }))
    return pd.concat(frames, ignore_index=True)[PREDICTION_COLUMNS]


def rolling_block_forecast(model: ForecastModel, series_map: Dict[str, SeriesData], pp: Preprocessors) -> pd.DataFrame:
    L, H, stride = pp.lookback, pp.horizon, pp.stride
    pad_row, zero_res = pp.pad_row, pp.zero_residual_standardized
    predictions = {run: np.full(len(s), np.nan, dtype=np.float64) for run, s in series_map.items()}
    origins = {run: np.full(len(s), -2, dtype=np.int64) for run, s in series_map.items()}
    maximum_length = max(len(s) for s in series_map.values())
    for first in range(0, maximum_length, stride):          # first forecast step N + 1
        active = [(run, s) for run, s in series_map.items() if first < len(s)]
        if not active:
            break
        past, future, static, residual_history, used_counts = [], [], [], [], []
        for run, series in active:
            block_end = min(first + H, len(series))
            used_counts.append(block_end - first)
            past.append(left_padded_past(series, first, L, pad_row))
            static.append(series.static_scaled)
            residual_history.append(padded_residual_history(series, first, L, zero_res))
            if pp.has_time_channel:
                future.append(padded_future_time(series, first, block_end, H))
        inputs = BlockInputs(
            past=np.asarray(past, np.float32), static=np.asarray(static, np.float32),
            future_time=(np.asarray(future, np.float32) if pp.has_time_channel else None),
            residual_history=np.asarray(residual_history, np.float32))
        residual_std = np.asarray(model.predict_residuals(inputs), np.float64)
        residual_scaled = residual_std * pp.residual_std + pp.residual_mean
        for row, ((run, series), used) in enumerate(zip(active, used_counts)):
            last_value = float(past[row][-1, 0])             # y_{r,N}, scaled
            predictions[run][first:first + used] = last_value + np.cumsum(residual_scaled[row, :used])
            origins[run][first:first + used] = first - 1
    return _assemble(series_map, predictions, origins, pp, model.name)


def recursive_forecast(model: ForecastModel, series_map: Dict[str, SeriesData], pp: Preprocessors,
                       steps: Optional[int] = None) -> pd.DataFrame:
    """Open-loop forecast: the first L observed steps seed the look-back window and
    later blocks consume the model's own forecasts.  Event times and static
    covariates stay known inputs; the forecast values replace the observed ones.
    The last observed step of every prediction is N = L - 1."""
    L, H = pp.lookback, pp.horizon
    predictions = {run: np.full(len(s), np.nan, dtype=np.float64) for run, s in series_map.items()}
    origins = {run: np.full(len(s), -2, dtype=np.int64) for run, s in series_map.items()}
    for run, series in series_map.items():
        n = len(series)
        if n <= L:
            continue
        end = n if steps is None else min(n, L + int(steps))
        levels = list(series.target_scaled[:L].astype(np.float64))
        residuals = list(series.residual_std[:L].astype(np.float64))
        cursor = L
        while cursor < end:
            block_end = min(cursor + H, end)
            used = block_end - cursor
            dyn_cols = [np.asarray(levels[-L:], np.float32)]
            if pp.has_time_channel:
                dyn_cols.append(series.time_scaled[cursor - L:cursor].astype(np.float32))
            dyn_cols.append(np.ones(L, np.float32))
            past = np.column_stack(dyn_cols)[None, :, :]
            future = None
            if pp.has_time_channel:
                future = padded_future_time(series, cursor, block_end, H)[None, :, :]
            inputs = BlockInputs(past=past, static=series.static_scaled[None, :],
                                 future_time=future, residual_history=np.asarray(residuals[-L:], np.float32)[None, :])
            residual_std = np.asarray(model.predict_residuals(inputs), np.float64)[0]
            residual_scaled = residual_std * pp.residual_std + pp.residual_mean
            block = levels[-1] + np.cumsum(residual_scaled)
            for lead in range(used):
                predictions[run][cursor + lead] = block[lead]
                levels.append(float(block[lead]))
                residuals.append(float(residual_std[lead]))
            origins[run][cursor:block_end] = L - 1
            cursor = block_end
    return _assemble(series_map, predictions, origins, pp, model.name)


def mean_per_configuration_mase(predictions: pd.DataFrame, mase_denominator: float, evaluation_steps: str = "all") -> float:
    """Validation score used for candidate selection: MASE per configuration, averaged equally."""
    mask = predictions["prediction"].notna()
    if evaluation_steps == "change":
        mask &= predictions["is_change_step"].astype(bool)
    scored = predictions[mask]
    if scored.empty:
        raise RuntimeError("Validation predictions contained no finite forecast points")
    per_config = scored.groupby(CONFIG_ID, sort=False).apply(
        lambda g: float(np.mean(np.abs(g["actual"].to_numpy() - g["prediction"].to_numpy())) / mase_denominator),
        include_groups=False)
    return float(per_config.mean())
