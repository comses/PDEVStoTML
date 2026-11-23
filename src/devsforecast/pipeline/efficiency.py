"""Model size, artifact size and inference latency (paper Sec. 5.3)."""
from __future__ import annotations

import time
from typing import Dict, List, Sequence

import numpy as np
import pandas as pd

from devsforecast.data.blocks import SeriesData
from devsforecast.data.scaling import Preprocessors
from devsforecast.models.base import BlockInputs, ForecastModel
from devsforecast.pipeline.rolling import rolling_block_forecast
from devsforecast.utils.hashing import file_size_mb


def _sync_gpu():
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.synchronize()
    except Exception:
        pass


def benchmark_rolling_inference(model: ForecastModel, series_map: Dict[str, SeriesData], pp: Preprocessors,
                                repeats: int = 1, warmup: int = 0) -> Dict[str, float]:
    for _ in range(warmup):
        rolling_block_forecast(model, series_map, pp)
    seconds, points = [], []
    for _ in range(repeats):
        _sync_gpu()
        start = time.perf_counter()
        frame = rolling_block_forecast(model, series_map, pp)
        _sync_gpu()
        seconds.append(time.perf_counter() - start)
        points.append(int(frame["prediction"].notna().sum()))
    seconds, points = np.asarray(seconds), np.asarray(points, dtype=float)
    return {
        "inference_total_seconds_mean": float(seconds.mean()),
        "inference_total_seconds_std": float(seconds.std()),
        "latency_per_prediction_ms": float(np.mean(seconds / np.maximum(points, 1)) * 1000.0),
        "throughput_predictions_per_second": float(np.mean(points / np.maximum(seconds, 1e-12))),
        "predicted_points": int(points.mean()),
        "repeats": int(repeats),
    }


def controlled_batch_latency(model: ForecastModel, sample: BlockInputs, batch_sizes: Sequence[int],
                             warmup_runs: int, timed_runs: int) -> List[Dict[str, float]]:
    """Identical synthetic batch shapes for the Keras models, with warm-up, median and p95."""
    rows = []
    for batch_size in batch_sizes:
        batch = BlockInputs(
            past=np.repeat(sample.past[:1], batch_size, axis=0), static=np.repeat(sample.static[:1], batch_size, axis=0),
            future_time=(np.repeat(sample.future_time[:1], batch_size, axis=0) if sample.future_time is not None else None),
            residual_history=np.repeat(sample.residual_history[:1], batch_size, axis=0))
        for _ in range(warmup_runs):
            model.predict_residuals(batch)
        _sync_gpu()
        samples_ms = []
        for _ in range(timed_runs):
            start = time.perf_counter()
            out = model.predict_residuals(batch)
            float(np.sum(out))
            samples_ms.append((time.perf_counter() - start) * 1000.0)
        rows.append({"model": model.name, "batch_size": int(batch_size), "warmup_runs": warmup_runs,
                     "timed_runs": timed_runs, "median_batch_latency_ms": float(np.median(samples_ms)),
                     "p95_batch_latency_ms": float(np.percentile(samples_ms, 95)),
                     "median_per_item_latency_ms": float(np.median(samples_ms) / batch_size),
                     "throughput_items_per_second": float(batch_size * 1000 / np.median(samples_ms))})
    return rows


def pareto_front(frame: pd.DataFrame, accuracy_col: str = "mean_mase", cost_col: str = "num_parameters") -> pd.Series:
    """True where no other model is both more accurate and cheaper."""
    def dominated(row):
        others = frame.drop(row.name)
        return bool(((others[accuracy_col] <= row[accuracy_col]) & (others[cost_col] <= row[cost_col]) &
                     ((others[accuracy_col] < row[accuracy_col]) | (others[cost_col] < row[cost_col]))).any())
    return ~frame.apply(dominated, axis=1)


def artifact_size(path) -> float:
    return file_size_mb(path)
