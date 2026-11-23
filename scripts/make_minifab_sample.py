"""Build the MiniFab sample files shipped in data/minifab/sample/ from the full logs.

The sample keeps every logged row of a few runs, byte for byte (values are copied
as text), so results on the sample are a faithful subset of the full benchmark:

* testing:  the held-out lot configuration P_a=72, P_b=45, T_w=27 under the four
            wafer-arrival profiles without repair (the runs shown in the paper's
            trajectory figures);
* training: two training lot configurations (P_a=78, P_b=30, T_w=12 and
            P_a=90, P_b=18, T_w=36) under the uniform and ramp profiles without repair.

Usage:
    python scripts/make_minifab_sample.py --full-root "/path/to/Discrete Event Data" --out data/minifab/sample
where the full root holds Training/ and Testing/ with all_folders_overall_{throughput,turnaround}_data.csv.
"""
import argparse
import gzip
import hashlib
import json
from pathlib import Path

import pandas as pd

TARGETS = {"throughput": "throughput", "turnaround": "turnaround_time"}
SELECTION = {
    "Training": {"lots": [(78, 30, 12), (90, 18, 36)], "scenarios": ["Uniform", "Ramp"]},
    "Testing": {"lots": [(72, 45, 27)], "scenarios": ["Uniform", "Sinusoidal", "Ramp", "Sinusoidal Ramp"]},
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--full-root", required=True, type=Path)
    parser.add_argument("--out", default=Path("data/minifab/sample"), type=Path)
    args = parser.parse_args()
    manifest = {"source": "subset of the full MiniFab discrete-event logs (all rows of the selected runs)", "files": {}}
    for split, rule in SELECTION.items():
        for source_name, target_name in TARGETS.items():
            source = args.full_root / split / f"all_folders_overall_{source_name}_data.csv"
            frame = pd.read_csv(source, dtype=str, keep_default_na=False)
            scenario = frame["sourceTopFolder"].str.split().str.join(" ")
            lot = list(zip(frame["pa"].astype(int), frame["pb"].astype(int), frame["tw"].astype(int)))
            keep = scenario.isin(rule["scenarios"]) & pd.Series([l in rule["lots"] for l in lot], index=frame.index) \
                & frame["repairType"].astype(int).eq(0)
            subset = frame[keep]
            out = args.out / split.lower() / f"{target_name}.csv.gz"
            out.parent.mkdir(parents=True, exist_ok=True)
            with gzip.GzipFile(out, "wb", mtime=0) as stream:      # mtime=0: reproducible bytes
                stream.write(subset.to_csv(index=False).encode("utf-8"))
            runs = subset.groupby("sourceRunFolder", sort=False).agg(
                scenario=("sourceTopFolder", "first"), pa=("pa", "first"), pb=("pb", "first"), tw=("tw", "first"),
                rows=("time", "size"))
            manifest["files"][str(out.relative_to(args.out)).replace("\\", "/")] = {
                "source_file": f"{split}/{source.name}", "source_sha256": sha256(source),
                "rows": int(len(subset)), "runs": int(len(runs)), "sha256": sha256(out),
                "run_list": [{"run": run, **{k: (int(v) if k in ("pa", "pb", "tw", "rows") else " ".join(str(v).split()))
                                             for k, v in row.items()}} for run, row in runs.iterrows()],
            }
            print(f"{out}: {len(subset):,} rows, {len(runs)} runs")
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
