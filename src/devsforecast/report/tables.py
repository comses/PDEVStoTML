"""Cross-run tables and LaTeX export for the paper."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np
import pandas as pd

from devsforecast.metrics.suite import HIGHER_IS_BETTER, UNRANKED
from devsforecast.report.figures import ordered_models

PAPER_MEASURES = ["mase", "mape", "r2", "itae", "dtw", "slope_mae", "peak_value_error"]


def _fmt(value, digits=3):
    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        return "--"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    magnitude = abs(float(value))
    if magnitude != 0 and (magnitude < 10 ** -(digits) or magnitude >= 10 ** 6):
        return f"{value:.{digits - 1}e}"
    return f"{value:.{digits}f}"


def to_latex_booktabs(frame: pd.DataFrame, caption: str, label: str, index: bool = False, digits: int = 3,
                      bold: Optional[Dict[str, str]] = None, column_format: Optional[str] = None) -> str:
    """Minimal booktabs table.  `bold` maps column -> 'min'|'max' to embolden the best value per column,
    or the special key '__row__' -> 'min'|'max' to embolden the best value within each row."""
    table = frame.reset_index() if index else frame.copy()
    bold = bold or {}
    body = []
    numeric_cols = [c for c in table.columns if pd.api.types.is_numeric_dtype(table[c])]
    col_best = {c: (table[c].min() if rule == "min" else table[c].max()) for c, rule in bold.items() if c in table.columns}
    row_rule = bold.get("__row__")
    for _, row in table.iterrows():
        cells = []
        row_values = row[numeric_cols] if numeric_cols else pd.Series(dtype=float)
        row_best = (row_values.min() if row_rule == "min" else row_values.max()) if row_rule and len(row_values) else None
        for col in table.columns:
            value = row[col]
            text = _fmt(value, digits) if col in numeric_cols else str(value).replace("_", "\\_").replace("%", "\\%")
            is_best = (col in col_best and pd.notna(value) and np.isclose(value, col_best[col])) or \
                      (row_best is not None and col in numeric_cols and pd.notna(value) and np.isclose(value, row_best))
            cells.append(f"\\textbf{{{text}}}" if is_best else text)
        body.append(" & ".join(cells) + " \\\\")
    header = " & ".join(str(c).replace("_", "\\_") for c in table.columns) + " \\\\"
    fmt = column_format or ("l" + "c" * (len(table.columns) - 1))
    lines = ["\\begin{table}[htbp]", "\\centering", f"\\caption{{{caption}}}", f"\\label{{{label}}}", "\\small",
             f"\\begin{{tabular}}{{{fmt}}}", "\\toprule", header, "\\midrule", *body, "\\bottomrule", "\\end{tabular}",
             "\\end{table}", ""]
    return "\n".join(lines)


def means_per_model(summaries: pd.DataFrame, measures: Sequence[str] = PAPER_MEASURES) -> pd.DataFrame:
    """Mean of each measure per model over test configurations and settings (paper Tables 'Mean of each measure')."""
    cols = [f"mean_{m}" for m in measures if f"mean_{m}" in summaries.columns]
    table = summaries.groupby("model")[cols].mean()
    table.columns = [c.replace("mean_", "") for c in table.columns]
    table = table.loc[ordered_models(table.index)]
    table.insert(0, "settings", summaries.groupby("model")["run_dir"].nunique().loc[table.index].astype(int))
    return table.reset_index()


def metric_by_setting(summaries: pd.DataFrame, metric: str = "mase") -> pd.DataFrame:
    """(H, L) x model table of the mean measure (paper Tables 'Mean MASE ... in each setting')."""
    col = f"mean_{metric}"
    table = summaries.pivot_table(index=["horizon", "lookback"], columns="model", values=col, aggfunc="mean")
    table = table[ordered_models(table.columns)]
    best = table.idxmin(axis=1) if metric not in HIGHER_IS_BETTER else table.idxmax(axis=1)
    table["best_model"] = best
    return table.reset_index()


def metric_by_scenario(per_scenario: pd.DataFrame, metric: str = "mase") -> pd.DataFrame:
    if per_scenario is None or per_scenario.empty or "scenario" not in per_scenario.columns:
        return pd.DataFrame()
    table = per_scenario.pivot_table(index="scenario", columns="model", values=metric, aggfunc="mean")
    table = table[ordered_models(table.columns)]
    table["best_model"] = table.idxmin(axis=1) if metric not in HIGHER_IS_BETTER else table.idxmax(axis=1)
    return table.reset_index()


def efficiency_medians(efficiency: pd.DataFrame) -> pd.DataFrame:
    """Median parameters, artifact size and relative latency over the tuned instances of each model."""
    if efficiency is None or efficiency.empty:
        return pd.DataFrame()
    learned = efficiency[efficiency["model"] != "Naive"]
    table = learned.groupby("model").agg(settings=("run_dir", "nunique"), parameters_median=("num_parameters", "median"),
                                         parameters_min=("num_parameters", "min"), parameters_max=("num_parameters", "max"),
                                         size_mb_median=("artifact_size_mb", "median"),
                                         relative_latency_median=("relative_latency", "median"),
                                         latency_ms_median=("latency_per_prediction_ms", "median"))
    table = table.loc[ordered_models(table.index)]
    return table.reset_index()


def accuracy_size_front(means: pd.DataFrame, medians: pd.DataFrame, metric: str = "mase") -> pd.DataFrame:
    if means.empty or medians.empty:
        return pd.DataFrame()
    merged = means[["model", metric]].merge(medians[["model", "parameters_median", "relative_latency_median"]], on="model")
    merged = merged[merged["model"] != "Naive"].reset_index(drop=True)

    def dominated(row, cost):
        others = merged.drop(row.name)
        return bool(((others[metric] <= row[metric]) & (others[cost] <= row[cost]) &
                     ((others[metric] < row[metric]) | (others[cost] < row[cost]))).any())
    merged["pareto_size"] = ~merged.apply(lambda r: dominated(r, "parameters_median"), axis=1)
    merged["pareto_latency"] = ~merged.apply(lambda r: dominated(r, "relative_latency_median"), axis=1)
    return merged


def spearman_between(a: pd.DataFrame, b: pd.DataFrame, metric: str = "mase") -> float:
    from devsforecast.metrics.ranking import spearman_rank_correlation
    left = a.set_index("model")[metric]
    right = b.set_index("model")[metric]
    common = [m for m in left.index if m in right.index and m != "Naive"]
    if len(common) < 3:
        return np.nan
    return spearman_rank_correlation(left.loc[common], right.loc[common])
