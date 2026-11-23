"""Reading simulation output files into one canonical frame.

A simulation output file is a table with one row per logged value of the target
(CSV, compressed CSV such as .csv.gz, or Parquet).  The required columns are the
simulation time t, the target y_r(t) and the static covariates c_r; a run
identifier r and a scenario label are optional.  See docs/data_format.md.

Canonical column names used everywhere downstream:
    run, time, target, scenario (optional), configuration_id, <static covariates>
The original target name is kept in the preprocessors and manifests for labels.
"""
from __future__ import annotations

import glob
from pathlib import Path
from typing import Iterable, List, Sequence

import numpy as np
import pandas as pd

from devsforecast.config import ColumnsConfig
from devsforecast.utils.hashing import sha256_file
from devsforecast.utils.logging import get_logger

log = get_logger(__name__)

CANONICAL_RUN = "run"
CANONICAL_TIME = "time"
CANONICAL_TARGET = "target"
CANONICAL_SCENARIO = "scenario"
CONFIG_ID = "configuration_id"


PARQUET_SUFFIXES = (".parquet", ".pq")


def read_table(path: Path) -> pd.DataFrame:
    """Read one output file; compression (.gz, .bz2, .zip, .xz, .zst) is inferred from the suffix."""
    path = Path(path)
    if path.suffix.lower() in PARQUET_SUFFIXES:
        return pd.read_parquet(path)
    return pd.read_csv(path)


def expand_paths(paths: Iterable[str]) -> List[Path]:
    resolved: List[Path] = []
    for item in paths:
        item = str(Path(item).expanduser())
        matches = sorted(glob.glob(item))
        if not matches:
            if Path(item).exists():
                matches = [item]
            else:
                raise FileNotFoundError(f"No simulation output file matches '{item}'")
        resolved.extend(Path(m) for m in matches)
    return resolved


def format_static_value(value) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    if np.isfinite(number) and number == int(number):
        return str(int(number))
    return format(number, "g")


def configuration_ids(frame: pd.DataFrame, static_cols: Sequence[str]) -> pd.Series:
    parts = [frame[col].map(format_static_value) for col in static_cols]
    out = parts[0].astype(str)
    for part in parts[1:]:
        out = out + "|" + part.astype(str)
    return out


def load_simulation_files(paths: Iterable[str], columns: ColumnsConfig) -> tuple[pd.DataFrame, list]:
    """Load one or more raw simulation logs and return (frame, file_manifest)."""
    files = expand_paths(paths)
    frames = []
    manifest = []
    for path in files:
        raw = read_table(path)
        required = [columns.time, columns.target, *columns.static]
        missing = [c for c in required if c not in raw.columns]
        if missing:
            raise ValueError(f"{path}: missing required columns {missing}. Available: {list(raw.columns)}")
        rename = {columns.time: CANONICAL_TIME, columns.target: CANONICAL_TARGET}
        if columns.run and columns.run in raw.columns:
            rename[columns.run] = CANONICAL_RUN
        if columns.scenario and columns.scenario in raw.columns:
            rename[columns.scenario] = CANONICAL_SCENARIO
        work = raw.rename(columns=rename)
        keep = [CANONICAL_TIME, CANONICAL_TARGET, *columns.static]
        if CANONICAL_RUN in work.columns:
            keep.append(CANONICAL_RUN)
        if CANONICAL_SCENARIO in work.columns:
            keep.append(CANONICAL_SCENARIO)
        work = work[keep].copy()
        work[CANONICAL_TIME] = pd.to_numeric(work[CANONICAL_TIME], errors="coerce")
        work[CANONICAL_TARGET] = pd.to_numeric(work[CANONICAL_TARGET], errors="coerce")
        n_before = len(work)
        work = work.dropna(subset=[CANONICAL_TIME, CANONICAL_TARGET])
        dropped = n_before - len(work)
        if CANONICAL_RUN not in work.columns:
            work[CANONICAL_RUN] = configuration_ids(work, columns.static)
        work[CANONICAL_RUN] = work[CANONICAL_RUN].astype(str)
        if CANONICAL_SCENARIO in work.columns:
            # Collapse repeated whitespace so that "Sinusoidal  Ramp" and "Sinusoidal Ramp" are one scenario.
            work[CANONICAL_SCENARIO] = (
                work[CANONICAL_SCENARIO].astype(str).str.split().str.join(" ")
            )
        work["source_file"] = str(path)
        frames.append(work)
        manifest.append({
            "path": str(path.resolve()), "sha256": sha256_file(path), "rows": int(n_before),
            "dropped_non_numeric_rows": int(dropped), "runs": int(work[CANONICAL_RUN].nunique()),
        })
        log.info("loaded %s: %s rows, %s runs%s", path.name, f"{n_before:,}",
                 work[CANONICAL_RUN].nunique(), f", dropped {dropped} rows" if dropped else "")
    frame = pd.concat(frames, ignore_index=True)
    frame[CONFIG_ID] = configuration_ids(frame, columns.static)
    _validate_static_constancy(frame, columns.static)
    return frame, manifest


def _validate_static_constancy(frame: pd.DataFrame, static_cols: Sequence[str]) -> None:
    varying = frame.groupby(CANONICAL_RUN)[list(static_cols)].nunique(dropna=False)
    bad = varying[(varying > 1).any(axis=1)]
    if not bad.empty:
        raise ValueError(
            "Static covariates must be constant within a run; violated for runs "
            f"{list(bad.index[:5])}{' ...' if len(bad) > 5 else ''}"
        )
