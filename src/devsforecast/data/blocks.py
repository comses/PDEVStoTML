"""Per-run series, left-padded look-back windows and non-overlapping forecast blocks.

`SeriesData` is the numpy view of one run r after scaling.  A forecast block is
given by a run and its last observed step N: it covers steps N+1, ..., N+H and
its look-back window is y_{r,N-L+1}, ..., y_{r,N}.  Blocks start at steps
0, H, 2H, ... (non-overlapping); look-back positions before step 0 are filled
with the initial value and marked by the validity channel `history_available`.
`build_training_blocks` pairs the look-back inputs with the standardized
residual targets d~_{r,N+1}, ..., d~_{r,N+H} of every complete block (the set
W_train of Algorithm 1, line 5).  The rolling forecast in
`devsforecast.pipeline.rolling` reuses `left_padded_past`, so training and
evaluation see identical inputs.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional

import numpy as np
import pandas as pd

from devsforecast.data.io import CANONICAL_RUN, CANONICAL_SCENARIO, CANONICAL_TARGET, CANONICAL_TIME, CONFIG_ID
from devsforecast.data.scaling import HISTORY_AVAILABLE, RESIDUAL_STD, TARGET_SCALED, TIME_SCALED, Preprocessors


@dataclass
class SeriesData:
    run: str
    configuration_id: str
    scenario: Optional[str]
    step: np.ndarray
    time: np.ndarray
    actual: np.ndarray
    is_change: np.ndarray
    dyn: np.ndarray                 # (n, c) standardized dynamic channels
    static_scaled: np.ndarray       # (S,)
    target_scaled: np.ndarray       # (n,)
    residual_std: np.ndarray        # (n,)
    time_scaled: Optional[np.ndarray]

    def __len__(self) -> int:
        return int(len(self.step))


def build_series_map(frame: pd.DataFrame, pp: Preprocessors, configuration_ids: Optional[Iterable[str]] = None) -> Dict[str, SeriesData]:
    """Return an ordered mapping run -> SeriesData (order of first appearance)."""
    allowed = set(configuration_ids) if configuration_ids is not None else None
    series: Dict[str, SeriesData] = {}
    dyn_cols = pp.dynamic_cols
    for run, group in frame.groupby(CANONICAL_RUN, sort=False):
        config_id = group[CONFIG_ID].iloc[0]
        if allowed is not None and config_id not in allowed:
            continue
        group = group.sort_values("step").reset_index(drop=True)
        series[run] = SeriesData(
            run=run, configuration_id=config_id,
            scenario=(group[CANONICAL_SCENARIO].iloc[0] if CANONICAL_SCENARIO in group.columns else None),
            step=group["step"].to_numpy(np.int64),
            time=group[CANONICAL_TIME].to_numpy(np.float64),
            actual=group[CANONICAL_TARGET].to_numpy(np.float64),
            is_change=group["is_change_step"].to_numpy(bool),
            dyn=group[dyn_cols].to_numpy(np.float32),
            static_scaled=group[pp.static_scaled_cols].iloc[0].to_numpy(np.float32),
            target_scaled=group[TARGET_SCALED].to_numpy(np.float32),
            residual_std=group[RESIDUAL_STD].to_numpy(np.float32),
            time_scaled=(group[TIME_SCALED].to_numpy(np.float32) if TIME_SCALED in group.columns else None),
        )
    if not series:
        raise ValueError("No series matched the requested configurations")
    return series


def left_padded_past(series: SeriesData, target_start: int, lookback: int, pad_row: np.ndarray) -> np.ndarray:
    history_start = max(0, target_start - lookback)
    available = series.dyn[history_start:target_start]
    padding = lookback - len(available)
    if padding:
        available = np.vstack([np.tile(pad_row.astype(np.float32), (padding, 1)), available])
    return available.astype(np.float32)


def padded_residual_history(series: SeriesData, target_start: int, lookback: int, zero_residual_std: float) -> np.ndarray:
    history_start = max(0, target_start - lookback)
    history = series.residual_std[history_start:target_start]
    if len(history) < lookback:
        history = np.pad(history, (lookback - len(history), 0), mode="constant", constant_values=zero_residual_std)
    return history.astype(np.float32)


def padded_future_time(series: SeriesData, target_start: int, block_end: int, horizon: int) -> np.ndarray:
    future = series.time_scaled[target_start:block_end]
    used = block_end - target_start
    if used < horizon:
        future = np.pad(future, (0, horizon - used), mode="edge")
    return future.astype(np.float32)[:, None]


@dataclass
class Blocks:
    past: np.ndarray                    # (N, L, c)
    static: np.ndarray                  # (N, S)
    y: np.ndarray                       # (N, H) standardized residuals
    future_time: Optional[np.ndarray]   # (N, H, 1) or None
    meta: pd.DataFrame                  # run, configuration_id, last_observed_step N, first_forecast_step N+1

    def __len__(self) -> int:
        return int(len(self.y))

    def inputs(self) -> List[np.ndarray]:
        return [self.past, self.future_time, self.static] if self.future_time is not None else [self.past, self.static]


def build_training_blocks(series_map: Dict[str, SeriesData], pp: Preprocessors) -> Blocks:
    L, H, stride = pp.lookback, pp.horizon, pp.stride
    pad = pp.pad_row
    past_parts, future_parts, static_parts, target_parts, meta = [], [], [], [], []
    for run, series in series_map.items():
        n = len(series)
        for target_start in range(0, n - H + 1, stride):
            target_end = target_start + H
            past = left_padded_past(series, target_start, L, pad)
            past_parts.append(past)
            if pp.has_time_channel:
                future_parts.append(series.time_scaled[target_start:target_end].astype(np.float32)[:, None])
            static_parts.append(series.static_scaled)
            future_levels = series.target_scaled[target_start:target_end].astype(np.float32)
            last_observed_level = np.float32(past[-1, 0])
            previous_levels = np.concatenate([[last_observed_level], future_levels[:-1]])
            residual_scaled = future_levels - previous_levels
            target_parts.append((residual_scaled - pp.residual_mean) / pp.residual_std)
            meta.append({"run": run, CONFIG_ID: series.configuration_id,
                         "last_observed_step": target_start - 1, "first_forecast_step": target_start})
    if not target_parts:
        raise ValueError(f"No complete block of horizon {H} could be built; sequences are too short")
    return Blocks(
        past=np.asarray(past_parts, dtype=np.float32),
        static=np.asarray(static_parts, dtype=np.float32),
        y=np.asarray(target_parts, dtype=np.float32),
        future_time=(np.asarray(future_parts, dtype=np.float32) if pp.has_time_channel else None),
        meta=pd.DataFrame(meta),
    )


def long_frame_for_neuralforecast(series_map: Dict[str, SeriesData], pp: Preprocessors) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Long (unique_id, ds, y, exog...) frame and static frame for NeuralForecast training."""
    frames, statics = [], []
    static_cols = pp.static_scaled_cols
    for run, series in series_map.items():
        n = len(series)
        data = {"unique_id": run, "ds": np.arange(n, dtype=np.int64), "y": series.residual_std.astype(np.float32),
                TARGET_SCALED: series.target_scaled.astype(np.float32),
                HISTORY_AVAILABLE: np.ones(n, dtype=np.float32)}
        if pp.has_time_channel:
            data[TIME_SCALED] = series.time_scaled.astype(np.float32)
        frame = pd.DataFrame(data)
        for col, value in zip(static_cols, series.static_scaled):
            frame[col] = np.float32(value)
        frames.append(frame)
        statics.append({"unique_id": run, **{c: float(v) for c, v in zip(static_cols, series.static_scaled)}})
    return pd.concat(frames, ignore_index=True), pd.DataFrame(statics)
