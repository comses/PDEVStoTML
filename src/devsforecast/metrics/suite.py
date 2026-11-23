"""The twenty accuracy measures of the paper (Table "Accuracy measures", App. C).

For one test configuration the forecasts of all rolling blocks are joined into
one sequence aligned with the observed values on the evaluation steps.  Every
function below works on those two 1-D arrays in original units.

    point accuracy      mae, mase, mse, mape (floored), wape, r2
    accumulated error   iae, ise, itae (position-weighted)
    shape / alignment   dtw, slope_mse, slope_mae, lag, max_correlation
    peaks / transitions peak_value_error, peak_time_error,
                        transition_count_error, average_transition_time_error
    frequency           fft_mse, fft_mae
"""
from __future__ import annotations

from typing import Dict, List

import numpy as np

METRIC_COLUMNS: List[str] = [
    "mae", "mse", "r2", "mape", "wape", "mase", "dtw", "slope_mse", "slope_mae",
    "iae", "ise", "itae", "lag", "max_correlation",
    "peak_value_error", "peak_time_error",
    "transition_count_error", "average_transition_time_error",
    "fft_mse", "fft_mae",
]
HIGHER_IS_BETTER = {"r2", "max_correlation"}
CLOSER_TO_ZERO_IS_BETTER = {"lag"}
UNRANKED = {"lag", "max_correlation"}        # no preferred direction in the paper
METRIC_GROUPS = {
    "point accuracy": ["mae", "mase", "mse", "mape", "wape", "r2"],
    "accumulated error": ["iae", "ise", "itae"],
    "shape and alignment": ["dtw", "slope_mse", "slope_mae", "lag", "max_correlation"],
    "peaks and transitions": ["peak_value_error", "peak_time_error", "transition_count_error",
                              "average_transition_time_error"],
    "frequency": ["fft_mse", "fft_mae"],
}


def metric_direction(metric: str) -> str:
    if metric in HIGHER_IS_BETTER:
        return "higher is better"
    if metric in CLOSER_TO_ZERO_IS_BETTER:
        return "closer to zero is better"
    return "lower is better"


def dtw_distance_reference(actual, predicted) -> float:
    """Plain O(n*m) recursion, kept as the executable definition for tests."""
    actual = np.asarray(actual, dtype=np.float64).reshape(-1)
    predicted = np.asarray(predicted, dtype=np.float64).reshape(-1)
    previous = np.full(len(predicted) + 1, np.inf)
    previous[0] = 0.0
    for actual_value in actual:
        current = np.full(len(predicted) + 1, np.inf)
        for j, predicted_value in enumerate(predicted, start=1):
            cost = abs(actual_value - predicted_value)
            current[j] = cost + min(current[j - 1], previous[j], previous[j - 1])
        previous = current
    return float(previous[-1])


def dtw_distance(actual, predicted) -> float:
    """Same recursion as `dtw_distance_reference`, evaluated along anti-diagonals.

    D(i, j) = |a_i - b_j| + min(D(i-1, j), D(i, j-1), D(i-1, j-1)), D(0, 0) = 0,
    D(i, 0) = D(0, j) = inf.  Cells of anti-diagonal d = i + j depend only on
    diagonals d-1 and d-2, so each diagonal is one vectorised numpy step.
    """
    a = np.asarray(actual, dtype=np.float64).reshape(-1)
    b = np.asarray(predicted, dtype=np.float64).reshape(-1)
    n, m = len(a), len(b)
    if n == 0 or m == 0:
        return float("nan")
    prev2 = np.full(n + 1, np.inf)      # diagonal d - 2, indexed by i
    prev2[0] = 0.0                      # D(0, 0)
    prev1 = np.full(n + 1, np.inf)      # diagonal d - 1 (d = 1: D(1,0), D(0,1) are inf)
    for d in range(2, n + m + 1):
        i_lo, i_hi = max(1, d - m), min(n, d - 1)
        idx = np.arange(i_lo, i_hi + 1)
        cost = np.abs(a[idx - 1] - b[d - idx - 1])
        current = np.full(n + 1, np.inf)
        current[idx] = cost + np.minimum(np.minimum(prev1[idx - 1], prev1[idx]), prev2[idx - 1])
        prev2, prev1 = prev1, current
    return float(prev1[n])


def derivative_metrics(actual, predicted):
    actual_slope = np.diff(actual)
    predicted_slope = np.diff(predicted)
    if len(actual_slope) == 0:
        return np.nan, np.nan
    difference = actual_slope - predicted_slope
    return float(np.mean(difference ** 2)), float(np.mean(np.abs(difference)))


def integral_error_metrics(actual, predicted):
    error = actual - predicted
    weight = np.arange(len(error), dtype=np.float64)
    return float(np.sum(np.abs(error))), float(np.sum(error ** 2)), float(np.sum(weight * np.abs(error)))


def lag_metrics(actual, predicted):
    actual_centered = actual - np.mean(actual)
    predicted_centered = predicted - np.mean(predicted)
    correlation = np.correlate(predicted_centered, actual_centered, mode="full")
    lag_values = np.arange(-len(actual) + 1, len(actual))
    best = int(np.argmax(correlation))
    return int(lag_values[best]), float(correlation[best])


def peak_metrics(actual, predicted):
    actual_peak = int(np.argmax(actual))
    predicted_peak = int(np.argmax(predicted))
    return float(abs(actual[actual_peak] - predicted[predicted_peak])), int(abs(actual_peak - predicted_peak))


def transition_metrics(actual, predicted, threshold_ratio=0.05):
    actual_difference = np.abs(np.diff(actual))
    predicted_difference = np.abs(np.diff(predicted))
    if len(actual_difference) == 0:
        return 0, np.nan
    threshold = threshold_ratio * max(float(np.max(actual_difference)), 1e-12)
    actual_transitions = np.where(actual_difference >= threshold)[0]
    predicted_transitions = np.where(predicted_difference >= threshold)[0]
    count_error = int(abs(len(actual_transitions) - len(predicted_transitions)))
    if len(actual_transitions) == 0 or len(predicted_transitions) == 0:
        return count_error, np.nan
    timing = [abs(t - predicted_transitions[np.argmin(np.abs(predicted_transitions - t))]) for t in actual_transitions]
    return count_error, float(np.mean(timing))


def frequency_metrics(actual, predicted):
    difference = np.abs(np.fft.rfft(actual)) - np.abs(np.fft.rfft(predicted))
    return float(np.mean(difference ** 2)), float(np.mean(np.abs(difference)))


def r2_score(actual, predicted) -> float:
    if np.unique(actual).size <= 1:
        return np.nan
    residual = float(np.sum((actual - predicted) ** 2))
    total = float(np.sum((actual - np.mean(actual)) ** 2))
    return float(1.0 - residual / total) if total > 0 else np.nan


def regression_metrics(actual, predicted, mase_denominator: float, mape_floor: float,
                       transition_threshold_ratio: float = 0.05) -> Dict[str, float]:
    actual = np.asarray(actual, dtype=np.float64).reshape(-1)
    predicted = np.asarray(predicted, dtype=np.float64).reshape(-1)
    if len(actual) != len(predicted):
        raise ValueError("actual and predicted must have the same length")
    if len(actual) == 0:
        return {metric: np.nan for metric in METRIC_COLUMNS}
    absolute_error = np.abs(actual - predicted)
    robust_denominator = np.maximum(np.abs(actual), mape_floor)
    slope_mse, slope_mae = derivative_metrics(actual, predicted)
    iae, ise, itae = integral_error_metrics(actual, predicted)
    lag, max_correlation = lag_metrics(actual, predicted)
    peak_value_error, peak_time_error = peak_metrics(actual, predicted)
    transition_count_error, average_transition_time_error = transition_metrics(
        actual, predicted, transition_threshold_ratio)
    fft_mse, fft_mae = frequency_metrics(actual, predicted)
    return {
        "mae": float(np.mean(absolute_error)),
        "mse": float(np.mean((actual - predicted) ** 2)),
        "r2": r2_score(actual, predicted),
        "mape": float(np.mean(absolute_error / robust_denominator) * 100),
        "wape": float(np.sum(absolute_error) / max(np.sum(np.abs(actual)), np.finfo(np.float64).eps) * 100),
        "mase": float(np.mean(absolute_error) / mase_denominator),
        "dtw": dtw_distance(actual, predicted),
        "slope_mse": slope_mse,
        "slope_mae": slope_mae,
        "iae": iae,
        "ise": ise,
        "itae": itae,
        "lag": lag,
        "max_correlation": max_correlation,
        "peak_value_error": peak_value_error,
        "peak_time_error": peak_time_error,
        "transition_count_error": transition_count_error,
        "average_transition_time_error": average_transition_time_error,
        "fft_mse": fft_mse,
        "fft_mae": fft_mae,
    }
