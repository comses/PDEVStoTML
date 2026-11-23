"""Rankings, rank correlations and multi-measure profiles (paper Sec. 4.5, 5)."""
from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from devsforecast.metrics.suite import HIGHER_IS_BETTER, UNRANKED

DEFAULT_PROFILE_METRICS = ["mase", "itae", "dtw", "slope_mae"]
DEFAULT_RANK_METRICS = ["mase", "mape", "r2", "itae", "dtw", "slope_mae", "peak_value_error"]


def rank_models(values: pd.Series, metric: str) -> pd.Series:
    """Rank 1 = best in the preferred direction (lag and max_correlation are not ranked)."""
    if metric in UNRANKED:
        return pd.Series(np.nan, index=values.index)
    ascending = metric not in HIGHER_IS_BETTER
    return values.rank(ascending=ascending, method="min")


def model_ranks(summary: pd.DataFrame, metrics: Sequence[str], value_prefix: str = "mean_") -> pd.DataFrame:
    """Rank table: one row per model, one column per measure."""
    indexed = summary.set_index("model")
    out = pd.DataFrame(index=indexed.index)
    for metric in metrics:
        column = f"{value_prefix}{metric}" if f"{value_prefix}{metric}" in indexed.columns else metric
        if column in indexed.columns:
            out[metric] = rank_models(indexed[column], metric)
    return out.reset_index()


def spearman_rank_correlation(a: pd.Series, b: pd.Series) -> float:
    joined = pd.concat([a, b], axis=1, join="inner").dropna()
    if len(joined) < 3 or joined.iloc[:, 0].nunique() < 2 or joined.iloc[:, 1].nunique() < 2:
        return np.nan
    result = spearmanr(joined.iloc[:, 0], joined.iloc[:, 1])
    rho = getattr(result, "statistic", None)
    if rho is None:
        rho = result[0]
    return float(rho)


def measure_agreement_with_primary(summary: pd.DataFrame, metrics: Sequence[str], primary: str = "mase",
                                   value_prefix: str = "mean_") -> pd.DataFrame:
    """Spearman rho between each measure's model ordering and the primary one.

    Higher-is-better measures are sign-flipped so that +1 always means "agrees".
    """
    indexed = summary.set_index("model")
    primary_col = f"{value_prefix}{primary}"
    rows = []
    for metric in metrics:
        column = f"{value_prefix}{metric}"
        if column not in indexed.columns or metric == primary:
            continue
        values = indexed[column]
        if metric in HIGHER_IS_BETTER:
            values = -values
        rows.append({"metric": metric, "spearman_vs_" + primary: spearman_rank_correlation(indexed[primary_col], values),
                     "best_model": (indexed[column].idxmax() if metric in HIGHER_IS_BETTER else indexed[column].idxmin())
                     if metric not in UNRANKED else None,
                     f"best_model_{primary}": indexed[primary_col].idxmin()})
    return pd.DataFrame(rows)


def best_model_per_setting(cell_table: pd.DataFrame, cell_keys: Sequence[str], metric: str) -> pd.DataFrame:
    """Best model in every setting (cell) under `metric`."""
    rows = []
    for keys, group in cell_table.groupby(list(cell_keys), sort=True):
        keys = keys if isinstance(keys, tuple) else (keys,)
        finite = group.dropna(subset=[metric])
        if finite.empty or metric in UNRANKED:
            continue
        idx = finite[metric].idxmax() if metric in HIGHER_IS_BETTER else finite[metric].idxmin()
        rows.append({**dict(zip(cell_keys, keys)), "metric": metric, "best_model": finite.loc[idx, "model"],
                     "best_value": float(finite.loc[idx, metric])})
    return pd.DataFrame(rows)


def winner_agreement_counts(cell_table: pd.DataFrame, cell_keys: Sequence[str], metrics: Sequence[str],
                            primary: str = "mase") -> pd.DataFrame:
    """Number of settings in which a measure selects the same best model as the primary measure."""
    primary_best = best_model_per_setting(cell_table, cell_keys, primary).set_index(list(cell_keys))["best_model"]
    rows = []
    for metric in metrics:
        if metric == primary or metric in UNRANKED:
            continue
        other = best_model_per_setting(cell_table, cell_keys, metric)
        if other.empty:
            continue
        other = other.set_index(list(cell_keys))["best_model"]
        joined = pd.concat([primary_best.rename("primary"), other.rename("other")], axis=1, join="inner")
        rows.append({"metric": metric, "settings": int(len(joined)),
                     "same_best_model": int((joined["primary"] == joined["other"]).sum())})
    return pd.DataFrame(rows)


def radar_scores(summary: pd.DataFrame, metrics: Sequence[str] = DEFAULT_PROFILE_METRICS,
                 value_prefix: str = "mean_") -> pd.DataFrame:
    """Log min-max normalised scores s = (log vmax - log v) / (log vmax - log vmin), 1 = best.

    Higher-is-better measures are inverted first; non-positive values fall back
    to a linear normalisation.
    """
    indexed = summary.set_index("model")
    out = pd.DataFrame(index=indexed.index)
    for metric in metrics:
        column = f"{value_prefix}{metric}"
        if column not in indexed.columns:
            continue
        values = indexed[column].astype(float)
        if metric in HIGHER_IS_BETTER:
            values = -values
        if (values > 0).all():
            transformed = np.log(values)
        else:
            transformed = values
        vmax, vmin = transformed.max(), transformed.min()
        out[metric] = 1.0 if vmax == vmin else (vmax - transformed) / (vmax - vmin)
    return out.reset_index()
