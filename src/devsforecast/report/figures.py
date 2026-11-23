"""Figures for a run and for cross-run reports (matplotlib, Agg backend).

Design rules followed throughout: one fixed colour per model (identity, never
rank), the Naive baseline as a dashed neutral reference, a legend whenever more
than one series is drawn, markers and line styles as a second encoding, one
y-axis per panel, thin marks and recessive grids.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from devsforecast.data.io import CONFIG_ID  # noqa: E402
from devsforecast.metrics.suite import HIGHER_IS_BETTER, metric_direction  # noqa: E402

MODEL_ORDER = ["TCNA", "TCN", "LSTM", "TFT", "Autoformer", "FEDformer", "NBEATSx", "Naive"]
MODEL_COLORS = {"Naive": "#4D4D4D", "TCNA": "#D55E00", "TCN": "#0072B2", "LSTM": "#009E73", "TFT": "#E69F00",
                "Autoformer": "#56B4E9", "FEDformer": "#7B2CBF", "NBEATSx": "#CC79A7"}
MODEL_MARKERS = {"Naive": "X", "TCNA": "o", "TCN": "s", "LSTM": "^", "TFT": "D", "Autoformer": "P", "FEDformer": "v", "NBEATSx": "*"}
MODEL_LINESTYLES = {"Naive": "--", "TCNA": "-", "TCN": "-.", "LSTM": ":", "TFT": "-", "Autoformer": "--", "FEDformer": "-.", "NBEATSx": ":"}
GRID_KW = dict(alpha=0.25, linewidth=0.6)
INK = "#1f2937"
LABEL_METRICS = {"mase": "MASE", "mae": "MAE", "mse": "MSE", "mape": "MAPE (%)", "wape": "WAPE (%)", "r2": "R²",
                 "dtw": "DTW", "slope_mae": "Slope MAE", "slope_mse": "Slope MSE", "iae": "IAE", "ise": "ISE", "itae": "ITAE",
                 "peak_value_error": "Peak value error", "peak_time_error": "Peak position error",
                 "transition_count_error": "Transition count error", "average_transition_time_error": "Transition position error",
                 "fft_mae": "FFT MAE", "fft_mse": "FFT MSE", "lag": "Lag", "max_correlation": "Max cross-correlation"}


def model_color(name: str) -> str:
    return MODEL_COLORS.get(name, "#6b7280")


def ordered_models(names: Iterable[str]) -> List[str]:
    names = list(dict.fromkeys(names))
    return [m for m in MODEL_ORDER if m in names] + [m for m in names if m not in MODEL_ORDER]


def metric_label(metric: str) -> str:
    return LABEL_METRICS.get(metric, metric)


def _style(axis, title=None, xlabel=None, ylabel=None):
    if title:
        axis.set_title(title, fontsize=11, color=INK)
    if xlabel:
        axis.set_xlabel(xlabel, fontsize=9.5, color=INK)
    if ylabel:
        axis.set_ylabel(ylabel, fontsize=9.5, color=INK)
    axis.grid(**GRID_KW)
    for spine in ("top", "right"):
        axis.spines[spine].set_visible(False)
    axis.tick_params(labelsize=8.5, colors=INK)


def _save(fig, path: Path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=170, bbox_inches="tight")
    plt.close(fig)
    return path


# ------------------------------------------------------------ per-run plots
def plot_trajectories(predictions: pd.DataFrame, out_dir: Path, target_label: str, kind: str,
                      lookback: int, horizon: int, max_configs: Optional[int] = None) -> List[Path]:
    """One figure per test configuration: observed step trajectory and every model's forecast."""
    paths = []
    config_ids = list(predictions[CONFIG_ID].drop_duplicates())
    if max_configs:
        config_ids = config_ids[:max_configs]
    models = ordered_models(predictions["model"].drop_duplicates())
    x_label = "Step j (change event)" if kind == "event" else "Time segment k"
    for number, config_id in enumerate(config_ids, start=1):
        subset = predictions[predictions[CONFIG_ID] == config_id]
        runs = list(subset["run"].drop_duplicates())
        fig, axes = plt.subplots(len(runs), 1, figsize=(11, 4.6 * len(runs)), squeeze=False)
        for axis, run in zip(axes[:, 0], runs):
            run_rows = subset[subset["run"] == run]
            actual = run_rows.drop_duplicates("step").sort_values("step")
            axis.step(actual["step"], actual["actual"], where="post", color="black", linewidth=1.6, label="Simulation (observed)")
            for model in models:
                rows = run_rows[(run_rows["model"] == model) & run_rows["prediction"].notna()].sort_values("step")
                if rows.empty:
                    continue
                axis.step(rows["step"], rows["prediction"], where="post", linewidth=1.1, alpha=0.9,
                          color=model_color(model), linestyle=MODEL_LINESTYLES.get(model, "-"),
                          marker=MODEL_MARKERS.get(model, "o"), markersize=2.6, markevery=max(1, len(rows) // 18), label=model)
            if kind == "time":
                change = actual[actual["is_change_step"].astype(bool)]
                axis.scatter(change["step"], change["actual"], s=9, color="black", zorder=4, label="change steps")
            _style(axis, f"Test configuration {number}: {config_id}" + (f" ({run})" if len(runs) > 1 else "") +
                   f"\nL={lookback}, H={horizon}", x_label, target_label)
            axis.legend(fontsize=7.5, ncol=3, loc="best", frameon=False)
        paths.append(_save(fig, Path(out_dir) / f"trajectory_{number:02d}.png"))
    return paths


def plot_metric_bars(per_config: pd.DataFrame, out_dir: Path, metrics: Sequence[str]) -> List[Path]:
    """Mean of each measure per model, with the 90th percentile and worst configuration marked."""
    paths = []
    for metric in metrics:
        if metric not in per_config.columns:
            continue
        grouped = per_config.groupby("model")[metric]
        if metric == "lag":
            stats = per_config.assign(v=per_config[metric].abs()).groupby("model")["v"].agg(["mean", lambda s: s.quantile(0.9), "max"])
        else:
            stats = grouped.agg(["mean", lambda s: s.quantile(0.9), "max"])
        stats.columns = ["mean", "p90", "max"]
        models = ordered_models(stats.index)
        stats = stats.loc[models]
        fig, axis = plt.subplots(figsize=(8.5, 4.2))
        x = np.arange(len(models))
        axis.bar(x, stats["mean"], width=0.62, color=[model_color(m) for m in models], edgecolor="white", linewidth=1)
        axis.scatter(x, stats["p90"], marker="_", s=260, color=INK, linewidths=1.4, label="90th percentile configuration", zorder=3)
        axis.scatter(x, stats["max"], marker="x", s=28, color=INK, linewidths=1.0, label="worst configuration", zorder=3)
        axis.set_xticks(x, models, rotation=25, ha="right")
        _style(axis, f"{metric_label(metric)} per model ({metric_direction(metric)})", None, metric_label(metric))
        axis.legend(fontsize=8, frameon=False)
        paths.append(_save(fig, Path(out_dir) / f"metric_{metric}.png"))
    return paths


def plot_keras_histories(histories: Dict[str, Dict], out_dir: Path) -> Optional[Path]:
    rows = {m: h for m, h in histories.items() if h and "loss" in h}
    if not rows:
        return None
    fig, axis = plt.subplots(figsize=(8, 4))
    for model, history in rows.items():
        color = model_color(model)
        axis.plot(history["loss"], color=color, linewidth=1.3, label=f"{model} train")
        axis.plot(history["val_loss"], color=color, linewidth=1.3, linestyle="--", label=f"{model} validation")
    _style(axis, "Keras training: standardized residual MAE", "Epoch", "MAE")
    axis.legend(fontsize=8, ncol=2, frameon=False)
    return _save(fig, Path(out_dir) / "training_keras.png")


def plot_nf_histories(histories: Dict[str, pd.DataFrame], out_dir: Path) -> Optional[Path]:
    rows = {m: h for m, h in histories.items() if h is not None and not h.empty}
    if not rows:
        return None
    fig, axis = plt.subplots(figsize=(8, 4))
    for model, history in rows.items():
        color = model_color(model)
        train = history[["optimizer_step", "train_scaled_mae"]].dropna()
        if not train.empty:
            window = max(1, min(20, len(train) // 10))
            axis.plot(train["optimizer_step"], train["train_scaled_mae"].rolling(window, min_periods=1).median(), color=color, linewidth=1.3, label=f"{model} train")
        valid = history[["optimizer_step", "validation_scaled_mae"]].dropna()
        if not valid.empty:
            axis.plot(valid["optimizer_step"], valid["validation_scaled_mae"], color=color, linewidth=1.3, linestyle="--", marker="o", markersize=2.5, label=f"{model} validation")
    _style(axis, "NeuralForecast training: standardized residual MAE", "Optimizer step", "MAE")
    axis.legend(fontsize=8, ncol=2, frameon=False)
    return _save(fig, Path(out_dir) / "training_neuralforecast.png")


def plot_efficiency(accuracy_efficiency: pd.DataFrame, out_dir: Path, accuracy_col: str = "mean_mase") -> List[Path]:
    frame = accuracy_efficiency[(accuracy_efficiency["model"] != "Naive")].dropna(subset=["num_parameters"]).copy()
    frame = frame[frame["num_parameters"] > 0]
    if frame.empty:
        return []
    paths = []
    specs = [("num_parameters", accuracy_col, "Parameters", metric_label(accuracy_col.replace("mean_", "")), True, "accuracy_vs_parameters"),
             ("latency_per_prediction_ms", accuracy_col, "Latency per forecast value (ms)", metric_label(accuracy_col.replace("mean_", "")), False, "accuracy_vs_latency"),
             ("num_parameters", "latency_per_prediction_ms", "Parameters", "Latency per forecast value (ms)", True, "latency_vs_parameters")]
    for x_col, y_col, x_label, y_label, log_x, stem in specs:
        if x_col not in frame.columns or y_col not in frame.columns:
            continue
        fig, axis = plt.subplots(figsize=(6.4, 4.6))
        for _, row in frame.iterrows():
            axis.scatter(row[x_col], row[y_col], s=90, color=model_color(row["model"]), marker=MODEL_MARKERS.get(row["model"], "o"),
                         edgecolors="white", linewidths=0.8, label=row["model"], zorder=3)
            axis.annotate(row["model"], (row[x_col], row[y_col]), xytext=(5, 4), textcoords="offset points", fontsize=8, color=INK)
        if log_x:
            axis.set_xscale("log")
        _style(axis, f"{y_label} against {x_label.lower()}", x_label, y_label)
        paths.append(_save(fig, Path(out_dir) / f"{stem}.png"))
    return paths


# ------------------------------------------------------- cross-run figures
def plot_mase_by_horizon(cell_table: pd.DataFrame, out_path: Path, metric: str = "mase", title: str = "") -> Optional[Path]:
    """Mean of `metric` against the horizon, averaged over look-backs, one line per model."""
    if cell_table.empty:
        return None
    table = cell_table.groupby(["model", "horizon"])[metric].mean().reset_index()
    fig, axis = plt.subplots(figsize=(6.4, 4.2))
    for model in ordered_models(table["model"].unique()):
        rows = table[table["model"] == model].sort_values("horizon")
        axis.plot(rows["horizon"], rows[metric], color=model_color(model), linestyle=MODEL_LINESTYLES.get(model, "-"),
                  marker=MODEL_MARKERS.get(model, "o"), markersize=5, linewidth=1.4, label=model)
    if (table[metric] > 0).all():
        axis.set_yscale("log")
    axis.set_xticks(sorted(table["horizon"].unique()))
    _style(axis, title or f"Mean {metric_label(metric)} against the horizon", "Horizon H (steps)", f"Mean {metric_label(metric)}")
    axis.legend(fontsize=8, ncol=2, frameon=False)
    return _save(fig, out_path)


def plot_rank_bumps(rank_table: pd.DataFrame, out_path: Path, metrics: Sequence[str], title: str = "") -> Optional[Path]:
    """Rank (1 = best) of each model under several measures."""
    if rank_table.empty:
        return None
    metrics = [m for m in metrics if m in rank_table.columns]
    fig, axis = plt.subplots(figsize=(6.6, 4.2))
    x = np.arange(len(metrics))
    for _, row in rank_table.iterrows():
        model = row["model"]
        axis.plot(x, [row[m] for m in metrics], color=model_color(model), marker=MODEL_MARKERS.get(model, "o"),
                  linestyle=MODEL_LINESTYLES.get(model, "-"), linewidth=1.3, markersize=6, label=model)
    axis.set_xticks(x, [metric_label(m) for m in metrics])
    axis.invert_yaxis()
    axis.set_yticks(range(1, len(rank_table) + 1))
    _style(axis, title or "Rank under four measures (1 = best)", None, "Rank")
    axis.legend(fontsize=8, ncol=2, frameon=False)
    return _save(fig, out_path)


def plot_box_by_model(per_config: pd.DataFrame, out_path: Path, metrics: Sequence[str], title: str = "") -> Optional[Path]:
    """Distribution over test configurations of each measure, one panel per measure."""
    metrics = [m for m in metrics if m in per_config.columns]
    if per_config.empty or not metrics:
        return None
    models = ordered_models(per_config["model"].unique())
    fig, axes = plt.subplots(1, len(metrics), figsize=(3.6 * len(metrics), 4.2), squeeze=False)
    for axis, metric in zip(axes[0], metrics):
        data = [per_config.loc[per_config["model"] == m, metric].dropna().to_numpy() for m in models]
        box = axis.boxplot(data, patch_artist=True, widths=0.6, showfliers=True,
                           flierprops=dict(marker="o", markersize=2.5, alpha=0.6), medianprops=dict(color=INK, linewidth=1.2))
        for patch, model in zip(box["boxes"], models):
            patch.set_facecolor(model_color(model)); patch.set_alpha(0.75); patch.set_edgecolor("white")
        axis.set_xticks(range(1, len(models) + 1), models, rotation=35, ha="right")
        positive = all((d > 0).all() for d in data if len(d))
        if positive:
            axis.set_yscale("log")
        _style(axis, metric_label(metric), None, None)
    fig.suptitle(title, fontsize=11, color=INK)
    return _save(fig, out_path)


def plot_radar(scores: pd.DataFrame, out_path: Path, metrics: Sequence[str], title: str = "") -> Optional[Path]:
    """Multi-measure performance profile: log min-max normalised score per axis, 1 = best (outer ring)."""
    metrics = [m for m in metrics if m in scores.columns]
    if scores.empty or len(metrics) < 3:
        return None
    scores = scores[scores["model"] != "Naive"] if (scores["model"] != "Naive").any() else scores
    angles = np.linspace(0, 2 * np.pi, len(metrics), endpoint=False).tolist()
    angles += angles[:1]
    fig, axis = plt.subplots(figsize=(5.6, 6.2), subplot_kw=dict(polar=True))
    axis.set_theta_offset(np.pi / 2)
    axis.set_theta_direction(-1)
    for _, row in scores.iterrows():
        model = row["model"]
        values = [row[m] for m in metrics] + [row[metrics[0]]]
        axis.plot(angles, values, color=model_color(model), linewidth=1.4, linestyle=MODEL_LINESTYLES.get(model, "-"),
                  marker=MODEL_MARKERS.get(model, "o"), markersize=4, label=model)
    axis.set_xticks(angles[:-1], [metric_label(m) for m in metrics], fontsize=9)
    axis.set_ylim(0, 1.02)
    axis.set_yticks([0.25, 0.5, 0.75, 1.0]); axis.set_yticklabels(["", "0.5", "", "1"], fontsize=7)
    fig.suptitle(title, fontsize=11, color=INK, y=0.98)
    axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=min(4, len(scores)), fontsize=8, frameon=False)
    fig.subplots_adjust(top=0.86, bottom=0.14)
    fig.savefig(out_path, dpi=170, bbox_inches="tight")
    plt.close(fig)
    return Path(out_path)
