"""Cross-run report: the tables and figures of the paper's results sections."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from devsforecast.data.io import CONFIG_ID
from devsforecast.metrics.ranking import (DEFAULT_PROFILE_METRICS, DEFAULT_RANK_METRICS, model_ranks, radar_scores,
                                 measure_agreement_with_primary, winner_agreement_counts)
from devsforecast.metrics.suite import METRIC_COLUMNS
from devsforecast.metrics.validity import metric_validity
from devsforecast.report import artifacts as A
from devsforecast.report import figures
from devsforecast.report.tables import (PAPER_MEASURES, accuracy_size_front, efficiency_medians, means_per_model,
                               metric_by_scenario, metric_by_setting, spearman_between, to_latex_booktabs)
from devsforecast.utils.logging import get_logger

log = get_logger(__name__)
RUN_KEYS = ["run_dir", "name", "target", "representation", "delta_t", "lookback", "horizon", "seed", "tag", "evaluation_steps"]


def _run_row(run_dir: Path) -> Dict:
    manifest = A.read_manifest(run_dir)
    protocol = manifest["protocol"]
    return {"run_dir": str(run_dir), "name": manifest.get("name"), "target": manifest["config"]["data"]["columns"]["target"],
            "representation": protocol["representation"], "delta_t": protocol.get("delta_t", protocol.get("delta")), "lookback": protocol["lookback"],
            "horizon": protocol["horizon"], "seed": protocol["seed"], "tag": manifest["config"]["output"]["tag"],
            "evaluation_steps": protocol["evaluation_steps"], "best_model": manifest["best_model"]["model"],
            "created": manifest.get("created"), "total_seconds": manifest.get("timing_seconds", {}).get("total")}


def collect_runs(root: Path, filters: Optional[Dict[str, str]] = None) -> Dict[str, pd.DataFrame]:
    run_dirs = A.find_runs(root)
    if not run_dirs:
        raise FileNotFoundError(f"No complete runs found under {root}")
    runs = pd.DataFrame([_run_row(d) for d in run_dirs])
    for key, value in (filters or {}).items():
        if key not in runs.columns:
            raise KeyError(f"Unknown filter key {key!r}; available: {list(runs.columns)}")
        runs = runs[runs[key].astype(str) == str(value)]
    if runs.empty:
        raise ValueError("No runs match the filters")
    # Newest run per (target, representation, Delta t, lookback, horizon, seed, tag).
    runs = runs.sort_values("created").drop_duplicates(["target", "representation", "delta_t", "lookback", "horizon", "seed", "tag"], keep="last")
    tables: Dict[str, List[pd.DataFrame]] = {"summaries": [], "per_config": [], "per_scenario": [], "efficiency": [], "tuning": []}
    for _, row in runs.iterrows():
        keys = {k: row[k] for k in RUN_KEYS}
        run_dir = Path(row["run_dir"])
        for name, file in (("summaries", A.MODEL_SUMMARY), ("per_config", A.METRICS_CONFIG), ("per_scenario", A.METRICS_SCENARIO),
                           ("efficiency", A.EFFICIENCY), ("tuning", A.TUNING)):
            frame = A.read_csv_if_exists(run_dir / file)
            if frame is not None:
                tables[name].append(frame.assign(**keys))
    out = {name: (pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()) for name, frames in tables.items()}
    out["runs"] = runs.reset_index(drop=True)
    return out


def _write(frame: pd.DataFrame, out_dir: Path, stem: str, caption: str = "", latex: Optional[Dict] = None, latex_dir: Optional[Path] = None):
    frame.to_csv(out_dir / f"{stem}.csv", index=False)
    if latex is not None and latex_dir is not None and not frame.empty:
        (latex_dir / f"{stem}.tex").write_text(to_latex_booktabs(frame, caption, f"tab:{stem}", **latex))


def build_report(root: Path, out_dir: Optional[Path] = None, filters: Optional[Dict[str, str]] = None,
                 primary: str = "mase", plots: bool = True) -> Path:
    root = Path(root)
    out_dir = Path(out_dir) if out_dir else root / "report"
    out_dir.mkdir(parents=True, exist_ok=True)
    latex_dir = out_dir / "latex"
    latex_dir.mkdir(exist_ok=True)
    data = collect_runs(root, filters)
    runs = data["runs"]
    runs.to_csv(out_dir / "runs.csv", index=False)
    log.info("Report over %d run(s) in %d arm(s)", len(runs), runs.groupby(["target", "representation"]).ngroups)
    n_runs = len(runs)
    index_lines = [f"# Cross-run report ({n_runs} run{'' if n_runs == 1 else 's'})", "",
                   f"Built by `devs-forecast report` from `{root}`. Primary measure: {primary.upper()} (lower is better).", "",
                   "## Arms (target x representation)", ""]
    arm_means: Dict[str, pd.DataFrame] = {}
    for (target, representation), arm_runs in runs.groupby(["target", "representation"]):
        arm = f"{target}_{representation}"
        arm_dir = out_dir / arm
        arm_dir.mkdir(exist_ok=True)
        in_arm = lambda frame: frame[frame["run_dir"].isin(arm_runs["run_dir"])] if not frame.empty else frame  # noqa: E731
        summaries, per_config = in_arm(data["summaries"]), in_arm(data["per_config"])
        per_scenario, efficiency = in_arm(data["per_scenario"]), in_arm(data["efficiency"])
        settings = arm_runs[["lookback", "horizon"]].drop_duplicates()
        # Means per model (paper Tables 5/8/...)
        means = means_per_model(summaries, PAPER_MEASURES)
        n_arm = len(arm_runs)
        line = (f"- **{arm}**: {n_arm} run{'' if n_arm == 1 else 's'}, "
                f"L in {[int(v) for v in sorted(settings.lookback.unique())]}, H in {[int(v) for v in sorted(settings.horizon.unique())]}")
        learned = means[means["model"] != "Naive"] if primary in means.columns else means.iloc[0:0]
        if not learned.empty:
            best = learned.loc[learned[primary].idxmin()]
            line += f"; best model by mean {primary.upper()}: {best['model']} ({best[primary]:.4f})"
            naive = means.loc[means["model"] == "Naive", primary]
            if not naive.empty:
                line += f", Naive {naive.iloc[0]:.4f}"
        index_lines.append(line)
        arm_means[arm] = means
        _write(means, arm_dir, "means_per_model", f"Mean of each measure per model on {representation} {target} trajectories.",
               {"bold": {m: ("max" if m in ("r2",) else "min") for m in PAPER_MEASURES if m in means.columns}}, latex_dir / arm if (latex_dir / arm).mkdir(exist_ok=True) or True else None)
        # Measure by setting
        by_setting = metric_by_setting(summaries, primary)
        _write(by_setting, arm_dir, f"{primary}_by_setting", f"Mean {primary.upper()} per setting on {representation} {target} trajectories.",
               {"bold": {"__row__": "min"}}, latex_dir / arm)
        # Scenario table
        by_scenario = metric_by_scenario(per_scenario, primary)
        if not by_scenario.empty:
            _write(by_scenario, arm_dir, f"{primary}_by_scenario", f"Mean {primary.upper()} per scenario on {representation} {target} trajectories.",
                   {"bold": {"__row__": "min"}}, latex_dir / arm)
        # Ranks, agreement, winners
        means_for_rank = summaries.groupby("model")[[f"mean_{m}" for m in METRIC_COLUMNS if f"mean_{m}" in summaries.columns]].mean().reset_index()
        means_for_rank = means_for_rank[means_for_rank["model"] != "Naive"]
        ranks = model_ranks(means_for_rank, DEFAULT_RANK_METRICS)
        ranks.to_csv(arm_dir / "model_ranks.csv", index=False)
        measure_agreement_with_primary(means_for_rank, METRIC_COLUMNS, primary).to_csv(arm_dir / "measure_agreement_with_primary.csv", index=False)
        cell = summaries[summaries["model"] != "Naive"].rename(columns={f"mean_{m}": m for m in METRIC_COLUMNS})
        winner_agreement_counts(cell, ["lookback", "horizon"], METRIC_COLUMNS, primary).to_csv(arm_dir / "winner_agreement_by_setting.csv", index=False)
        cell_all = summaries.rename(columns={f"mean_{m}": m for m in METRIC_COLUMNS})
        metric_validity(cell_all, ["lookback", "horizon"], primary).to_csv(arm_dir / "metric_validity.csv", index=False)
        # Radar scores per horizon (mean over look-backs)
        radar_rows = []
        for horizon, group in summaries[summaries["model"] != "Naive"].groupby("horizon"):
            per_h = group.groupby("model")[[f"mean_{m}" for m in DEFAULT_PROFILE_METRICS]].mean().reset_index()
            scores = radar_scores(per_h, DEFAULT_PROFILE_METRICS)
            scores.insert(0, "horizon", horizon)
            radar_rows.append(scores)
            if plots:
                figures.plot_radar(scores, arm_dir / f"radar_h{horizon}.png", DEFAULT_PROFILE_METRICS, f"{target} ({representation}), H={horizon}")
        if radar_rows:
            pd.concat(radar_rows, ignore_index=True).to_csv(arm_dir / "radar_scores.csv", index=False)
        # Efficiency
        medians = efficiency_medians(efficiency)
        if not medians.empty:
            _write(medians, arm_dir, "efficiency_medians", f"Median parameters, size and relative latency on {representation} {target} trajectories.",
                   {"bold": {"parameters_median": "min", "size_mb_median": "min", "relative_latency_median": "min"}, "digits": 2}, latex_dir / arm)
            accuracy_size_front(means.rename(columns={primary: primary}), medians, primary).to_csv(arm_dir / "accuracy_cost_pareto.csv", index=False)
        if plots:
            figures.plot_mase_by_horizon(cell, arm_dir / f"{primary}_by_horizon.png", primary, f"{target} ({representation}): mean {primary.upper()} against H")
            figures.plot_rank_bumps(ranks, arm_dir / "ranks.png", DEFAULT_PROFILE_METRICS, f"{target} ({representation}): rank under four measures")
            if not per_config.empty:
                averaged = per_config[per_config["model"] != "Naive"].groupby(["model", CONFIG_ID])[DEFAULT_PROFILE_METRICS].mean().reset_index()
                figures.plot_box_by_model(averaged, arm_dir / "box_by_configuration.png", DEFAULT_PROFILE_METRICS,
                                          f"{target} ({representation}): per-configuration distribution (mean over settings)")
            if not medians.empty:
                merged = means.merge(medians, on="model")
                merged = merged.rename(columns={primary: f"mean_{primary}", "parameters_median": "num_parameters",
                                                "latency_ms_median": "latency_per_prediction_ms"})
                figures.plot_efficiency(merged, arm_dir, f"mean_{primary}")
    # Cross-arm rank correlations
    rows = []
    arms = list(arm_means)
    for i, a in enumerate(arms):
        for b in arms[i + 1:]:
            rows.append({"arm_a": a, "arm_b": b, f"spearman_{primary}": spearman_between(arm_means[a], arm_means[b], primary)})
    if rows:
        pd.DataFrame(rows).to_csv(out_dir / "cross_arm_rank_correlation.csv", index=False)
    index_lines += [
        "", "## Files", "",
        "Top level: `runs.csv` (one row per run included), `cross_arm_rank_correlation.csv` (Spearman agreement of",
        "model rankings between arms, when there are two or more arms) and `latex/<arm>/` (booktabs tables).", "",
        "Each `<arm>/` folder holds:", "",
        "| File | Content |", "|---|---|",
        "| `means_per_model.csv` | mean of each paper measure per model, over all settings |",
        f"| `{primary}_by_setting.csv` | mean {primary.upper()} per model and (L, H) setting |",
        f"| `{primary}_by_scenario.csv` | mean {primary.upper()} per model and simulation scenario |",
        "| `model_ranks.csv` | rank of each learned model under several measures |",
        f"| `measure_agreement_with_primary.csv` | Spearman agreement of every measure with {primary.upper()} |",
        f"| `winner_agreement_by_setting.csv` | how often each measure picks the same winner as {primary.upper()} |",
        "| `metric_validity.csv` | metric validity audit: Naive win rate, model spread and a verdict per measure (usable, DEGENERATE, CONSTANT, ...) |",
        "| `radar_scores.csv`, `radar_h<H>.png` | normalised accuracy profile per horizon |",
        "| `efficiency_medians.csv`, `accuracy_cost_pareto.csv` | median size and latency; accuracy-cost Pareto front |",
        "| `*.png` | figures: measure by horizon, rank bumps, per-configuration boxes, accuracy vs. cost |",
        "", "Regenerate with `devs-forecast report --runs-root <root>` (add `--filter tag=primary` to restrict runs).", ""]
    (out_dir / "README.md").write_text("\n".join(index_lines))
    log.info("Report written to %s", out_dir)
    return out_dir
