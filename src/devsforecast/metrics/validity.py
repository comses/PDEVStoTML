"""Metric validity audit (docs/METRIC_VALIDITY.md, Metric_Validity_Audit.ipynb).

Given a cell table with one row per (cell, model) holding the measures, where a
cell is one setting (target, representation, lookback, horizon, ...), it reports

* how often naive persistence is the best "forecaster" under each measure,
* how much the models separate within a cell (relative spread),
* the Spearman agreement of each measure's ordering with the primary measure,

and classifies every measure as PRIMARY / DEGENERATE / NON-DISCRIMINATING /
MISLEADING / UNRELATED / CONSTANT / usable.
"""
from __future__ import annotations

from typing import List, Sequence

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from devsforecast.metrics.suite import HIGHER_IS_BETTER, METRIC_COLUMNS

BASELINE = "Naive"


def _rho(a, b):
    result = spearmanr(a, b)
    rho = getattr(result, "statistic", None)
    return float(result[0] if rho is None else rho)


def metric_validity(cell_table: pd.DataFrame, cell_keys: Sequence[str], primary: str = "mase",
                    metrics: Sequence[str] = METRIC_COLUMNS, baseline: str = BASELINE) -> pd.DataFrame:
    cell_keys = list(cell_keys)
    metrics = [m for m in metrics if m in cell_table.columns]
    cells = list(cell_table.groupby(cell_keys, sort=True))
    n_cells = len(cells)
    rows = []
    for metric in metrics:
        better_min = metric not in HIGHER_IS_BETTER
        wins = top3 = 0
        spreads: List[float] = []
        rhos: List[float] = []
        for _, group in cells:
            scores = group.set_index("model")[metric].dropna()
            if scores.empty:
                continue
            order = scores.sort_values(ascending=better_min).index.tolist()
            wins += order[0] == baseline
            top3 += baseline in order[:3]
            learned = group[group["model"] != baseline]
            v = learned[metric].to_numpy(float)
            v = v[np.isfinite(v)]
            if len(v) >= 2:
                scale = float(np.abs(np.median(v)))
                if scale > 1e-12:
                    spreads.append((v.max() - v.min()) / scale * 100)
            if metric != primary:
                a = learned[primary].to_numpy(float)
                b = learned[metric].to_numpy(float)
                ok = np.isfinite(a) & np.isfinite(b)
                if ok.sum() >= 3 and np.std(a[ok]) > 0 and np.std(b[ok]) > 0:
                    bb = -b[ok] if metric in HIGHER_IS_BETTER else b[ok]
                    r = _rho(a[ok], bb)
                    if np.isfinite(r):
                        rhos.append(r)
        rows.append({
            "metric": metric,
            "naive_win_pct": 100 * wins / n_cells if n_cells else np.nan,
            "naive_top3_pct": 100 * top3 / n_cells if n_cells else np.nan,
            "spread_pct_median": float(np.median(spreads)) if spreads else np.nan,
            "spread_pct_min": float(np.min(spreads)) if spreads else np.nan,
            "mean_rho_vs_primary": float(np.mean(rhos)) if rhos else np.nan,
            "pct_negative_rho": 100 * float(np.mean(np.array(rhos) < 0)) if rhos else np.nan,
            "cells": n_cells,
        })
    table = pd.DataFrame(rows)

    def classify(r):
        if r["metric"] == primary:
            return "PRIMARY"
        if pd.isna(r["spread_pct_median"]):
            return "CONSTANT (no variation across models)"
        if r["naive_win_pct"] >= 50:
            return "DEGENERATE (persistence wins)"
        if r["spread_pct_median"] < 2:
            return "NON-DISCRIMINATING"
        if pd.isna(r["mean_rho_vs_primary"]):
            return "UNDETERMINED (rank agreement needs at least three learned models)"
        if r["mean_rho_vs_primary"] < -0.10:
            return "MISLEADING (inverts ranking)"
        if r["mean_rho_vs_primary"] < 0.30:
            return "UNRELATED to accuracy"
        return "usable"

    table["verdict"] = table.apply(classify, axis=1)
    return table.sort_values(["verdict", "metric"]).reset_index(drop=True)
