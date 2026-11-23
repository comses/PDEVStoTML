"""Draw docs/images/forecast_example.png: pretrained forecasts on a held-out MiniFab sample run.

    python scripts/make_readme_figure.py
"""
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from devsforecast.utils.runtime import configure_environment  # noqa: E402

configure_environment("cpu")

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from devsforecast.pipeline.infer import InferenceRunner  # noqa: E402

RUN_DIR = ROOT / "pretrained" / "minifab" / "event_throughput_L20_H10"
INPUT = ROOT / "data" / "minifab" / "sample" / "testing" / "throughput.csv.gz"
OUT = ROOT / "docs" / "images" / "forecast_example.png"
SCENARIO = "Ramp"
FIRST_BLOCK, BLOCKS = 8, 6            # show blocks 8-13 of the run (steps 80-139)
INK, MUTED, GRID, SURFACE = "#1A1A1A", "#6E6E6E", "#DEDEDE", "#FCFCFB"
STYLE = {"observed": ("#0F6E9C", "-", "o"), "TCN": ("#D9611F", "--", "s"), "TFT": ("#7A4FA3", ":", "^")}


def main():
    with tempfile.TemporaryDirectory() as tmp:
        out = InferenceRunner(RUN_DIR).run([str(INPUT)], models=["TCN", "TFT"], output_dir=Path(tmp), plots=False)
        predictions = pd.read_csv(out / "predictions.csv")
    run = predictions[predictions["scenario"] == SCENARIO]
    H = int(run["lead"].max())
    lo, hi = FIRST_BLOCK * H, (FIRST_BLOCK + BLOCKS) * H
    window = run[(run["step"] >= lo - 1) & (run["step"] < hi)]
    observed = window.drop_duplicates("step").sort_values("step")

    fig, ax = plt.subplots(figsize=(9.5, 3.9), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    scale = 1e3
    color, ls, marker = STYLE["observed"]
    ax.step(observed["time"], observed["actual"] * scale, where="post", color=color, lw=2.0, label="Simulation (observed)")
    ax.plot(observed["time"], observed["actual"] * scale, ls="none", marker=marker, ms=3.5, color=color)
    for model in ("TCN", "TFT"):
        color, ls, marker = STYLE[model]
        rows = window[(window["model"] == model) & (window["step"] >= lo)].sort_values("step")
        for _, block in rows.groupby("last_observed_step"):
            ax.plot(block["time"], block["prediction"] * scale, color=color, ls=ls, lw=1.8, marker=marker, ms=3.8)
        ax.plot([], [], color=color, ls=ls, lw=1.8, marker=marker, ms=3.8, label=f"{model} forecast")
    for b in range(BLOCKS + 1):
        step = lo + b * H
        t = observed.loc[observed["step"] == min(step, observed["step"].max()), "time"]
        if len(t):
            ax.axvline(float(t.iloc[0]), color=MUTED, lw=0.8, ls=(0, (4, 4)), alpha=0.6, zorder=0)
    ax.set_xlabel("Simulation time t (min)", color=INK)
    ax.set_ylabel("Throughput (10$^{-3}$ wafers/min)", color=INK)
    ax.grid(axis="y", color=GRID, lw=0.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=INK, labelsize=9)
    ax.legend(frameon=False, fontsize=9, loc="upper left", ncol=3)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(OUT, dpi=200, facecolor=SURFACE)
    print(OUT)


if __name__ == "__main__":
    main()
