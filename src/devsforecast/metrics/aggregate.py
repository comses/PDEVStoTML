"""Scoring prediction frames and aggregating per-configuration scores.

A prediction frame has one row per (model, step) with the columns written by
`devsforecast.pipeline.rolling`: run, configuration_id, [scenario], step, time,
actual, is_change_step, last_observed_step, lead, model, prediction.  Scores are
computed per group on the evaluation steps J_r, where the groups are
configurations (primary), scenarios (pooled: all configurations of a scenario
form one scored series) or any other key.  `summarize_models` gives the mean
score S_a(m) and the median of every measure per model (model_summary.csv) and
`weighted_summaries` the magnitude-aware, point-weighted statistics.
"""
from __future__ import annotations

import warnings
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np
import pandas as pd

from devsforecast.data.io import CANONICAL_RUN, CONFIG_ID
from devsforecast.metrics.suite import (CLOSER_TO_ZERO_IS_BETTER, HIGHER_IS_BETTER, METRIC_COLUMNS,
                               metric_direction, regression_metrics)

NON_METRIC = {"model", CONFIG_ID, "scenario", "prediction_points", "coverage_percent", "mase_denominator"}


def evaluation_mask(predictions: pd.DataFrame, evaluation_steps: str) -> pd.Series:
    if evaluation_steps == "all":
        return pd.Series(True, index=predictions.index)
    if evaluation_steps == "change":
        return predictions["is_change_step"].astype(bool)
    raise ValueError(f"unknown evaluation_steps {evaluation_steps!r}")


def score_predictions(predictions: pd.DataFrame, group_cols: Sequence[str], mase_denominator: float,
                      mape_floor: float, evaluation_steps: str = "all",
                      transition_threshold_ratio: float = 0.05) -> pd.DataFrame:
    """One row of the twenty measures per group (Algorithm 1 line 17)."""
    group_cols = list(group_cols)
    mask = evaluation_mask(predictions, evaluation_steps)
    rows = []
    for keys, group in predictions.groupby(group_cols, sort=False):
        keys = keys if isinstance(keys, tuple) else (keys,)
        group_mask = mask.loc[group.index]
        scored = group[group["prediction"].notna() & group_mask].sort_values([CANONICAL_RUN, "step"])
        denominator_rows = int(group_mask.sum())
        row = {**dict(zip(group_cols, keys)), "prediction_points": int(len(scored)),
               "coverage_percent": (100.0 * len(scored) / denominator_rows) if denominator_rows else np.nan}
        row.update(regression_metrics(scored["actual"].to_numpy(), scored["prediction"].to_numpy(),
                                      mase_denominator, mape_floor, transition_threshold_ratio))
        row["mase_denominator"] = mase_denominator
        rows.append(row)
    return pd.DataFrame(rows)


def lead_metrics(predictions: pd.DataFrame, horizon: int, mase_denominator: float, mape_floor: float,
                 evaluation_steps: str = "all") -> pd.DataFrame:
    """Pointwise measures by forecast lead (position within the block)."""
    work = predictions[predictions["prediction"].notna() & evaluation_mask(predictions, evaluation_steps)].copy()
    # Lead i of y^_{r,N+i}; older prediction files without a `lead` column use the block position.
    work["forecast_lead"] = (work["lead"].astype(int) if "lead" in work.columns else work["step"] % horizon + 1)
    rows = []
    for (model, lead), group in work.groupby(["model", "forecast_lead"], sort=False):
        actual = group["actual"].to_numpy(np.float64)
        predicted = group["prediction"].to_numpy(np.float64)
        error = np.abs(actual - predicted)
        total = float(np.sum((actual - actual.mean()) ** 2))
        rows.append({
            "model": model, "forecast_lead": int(lead), "points": int(len(group)),
            "mae": float(error.mean()), "mse": float(np.mean(error ** 2)),
            "r2": (1 - float(np.sum(error ** 2)) / total) if total > 0 else np.nan,
            "mape": float(np.mean(error / np.maximum(np.abs(actual), mape_floor)) * 100),
            "mase": float(error.mean() / mase_denominator),
        })
    return pd.DataFrame(rows).sort_values(["model", "forecast_lead"]).reset_index(drop=True)


def metric_columns_in(frame: pd.DataFrame) -> List[str]:
    return [c for c in METRIC_COLUMNS if c in frame.columns]


def summarize_models(per_group: pd.DataFrame, group_label: str = CONFIG_ID) -> pd.DataFrame:
    """Unweighted mean and median of every measure per model (equal weight per configuration)."""
    rows = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for model, group in per_group.groupby("model", sort=False):
            summary = {"model": model, "groups": int(group[group_label].nunique()) if group_label in group else len(group),
                       "prediction_points": int(group["prediction_points"].sum())}
            for metric in metric_columns_in(per_group):
                summary[f"mean_{metric}"] = float(group[metric].mean())
                summary[f"median_{metric}"] = float(group[metric].median())
            rows.append(summary)
    return pd.DataFrame(rows)


def _weighted_quantile(values: np.ndarray, weights: np.ndarray, q: float) -> float:
    order = np.argsort(values)
    values, weights = values[order], weights[order]
    cumulative = np.cumsum(weights) - 0.5 * weights
    cumulative /= weights.sum()
    return float(np.interp(q, cumulative, values))


def weighted_summaries(per_group: pd.DataFrame) -> pd.DataFrame:
    """Point-weighted mean, median, |mean|, RMS, p90 and max of each measure per model."""
    rows = []
    for model, group in per_group.groupby("model", sort=False):
        row = {"model": model, "prediction_points": int(group["prediction_points"].sum())}
        for metric in metric_columns_in(per_group):
            values = group[metric].to_numpy(np.float64)
            weights = group["prediction_points"].to_numpy(np.float64)
            ok = np.isfinite(values) & (weights > 0)
            if not ok.any():
                for stat in ("mean", "median", "absmean", "rms", "p90", "max"):
                    row[f"{stat}_{metric}"] = np.nan
                continue
            v, w = values[ok], weights[ok]
            row[f"mean_{metric}"] = float(np.average(v, weights=w))
            row[f"median_{metric}"] = _weighted_quantile(v, w, 0.5)
            row[f"absmean_{metric}"] = float(np.average(np.abs(v), weights=w))
            row[f"rms_{metric}"] = float(np.sqrt(np.average(v ** 2, weights=w)))
            row[f"p90_{metric}"] = _weighted_quantile(np.abs(v) if metric == "lag" else v, w, 0.9)
            row[f"max_{metric}"] = float(np.max(np.abs(v))) if metric == "lag" else float(np.max(v)) if metric not in HIGHER_IS_BETTER else float(np.min(v))
        rows.append(row)
    return pd.DataFrame(rows)


def metric_rankings(per_group: pd.DataFrame) -> pd.DataFrame:
    """Per-measure model table (mean, median, std, min, max, rank) with the paper's direction rule."""
    reports = []
    for metric in metric_columns_in(per_group):
        report = per_group.groupby("model", as_index=False).agg(
            mean=(metric, "mean"), median=(metric, "median"), std=(metric, "std"),
            minimum=(metric, "min"), maximum=(metric, "max"), groups=(metric, "count"))
        if metric in HIGHER_IS_BETTER:
            report["ranking_value"] = report["mean"]
            report = report.sort_values("ranking_value", ascending=False)
        elif metric in CLOSER_TO_ZERO_IS_BETTER:
            absolute = per_group.assign(_abs=per_group[metric].abs()).groupby("model")["_abs"].mean()
            report["ranking_value"] = report["model"].map(absolute)
            report = report.sort_values("ranking_value")
        else:
            report["ranking_value"] = report["mean"]
            report = report.sort_values("ranking_value")
        report.insert(0, "metric", metric)
        report.insert(1, "interpretation", metric_direction(metric))
        report["rank"] = np.arange(1, len(report) + 1)
        reports.append(report)
    return pd.concat(reports, ignore_index=True)


def metric_winners(rankings: pd.DataFrame) -> pd.DataFrame:
    return rankings[rankings["rank"] == 1][["metric", "interpretation", "model", "mean", "median", "std"]].reset_index(drop=True)


def scenario_tables(per_scenario: pd.DataFrame, primary: str = "mase") -> Dict[str, pd.DataFrame]:
    """Scenario x model matrix on the primary measure, best model per scenario, one table per measure."""
    if "scenario" not in per_scenario.columns:
        return {}
    lower = primary not in HIGHER_IS_BETTER
    matrix = per_scenario.pivot(index="scenario", columns="model", values=primary).sort_index()
    matrix = matrix.dropna(how="all")
    if matrix.empty:
        return {}
    pick = matrix.idxmin(axis=1) if lower else matrix.idxmax(axis=1)
    best = matrix.min(axis=1) if lower else matrix.max(axis=1)
    runner = matrix.apply(lambda row: (row.drop(pick[row.name]).min() if lower else row.drop(pick[row.name]).max())
                          if len(row) > 1 else np.nan, axis=1)
    best_per_scenario = pd.DataFrame({"best_model": pick, f"best_{primary}": best,
                                      f"runner_up_{primary}": runner, "margin": (runner - best).abs()}).reset_index()
    tables = {f"scenario_model_matrix_{primary}": matrix.reset_index(), "best_model_per_scenario": best_per_scenario}
    for metric in metric_columns_in(per_scenario):
        tables[f"{metric}_by_scenario"] = per_scenario.pivot(index="scenario", columns="model", values=metric).sort_index().reset_index()
    return tables
