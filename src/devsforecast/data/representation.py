"""Discrete-event and discrete-time representations of the logged trajectories.

Both builders take the canonical raw frame of `devsforecast.data.io` and return a
`Sequences` object whose frame has one row per step j of every run r, with the
columns

    run, configuration_id, [scenario], step, time, target,
    is_change_step, is_observed, <static covariates>

Discrete-event representation (rho = E, paper Sec. 2.3): rows that share one
timestamp are collapsed to the first (or last) logged row, and only the rows
whose value differs from the previous retained row are kept; the first row of
every run is kept.  Step j is the j-th change event, `time` is its event time
t_{r,j}, and the inter-event time is delta t_{r,j} = t_{r,j} - t_{r,j-1}.

Discrete-time representation (rho = T, paper Sec. 2.4): simulation time is cut
into time segments of duration Delta t (a natural number).  Segment
k = floor(t / Delta t) takes the first (or last) value logged in it, empty
segments repeat the previous value, and segments before the first logged value
hold the initial value.  Step j is the time-segment index k and `time` is
k * Delta t.  `is_change_step` marks the first segment and the segments whose
value differs from the previous segment; these are the evaluation steps J_r of
Problem description 2.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from devsforecast.data.io import (CANONICAL_RUN, CANONICAL_SCENARIO, CANONICAL_TARGET,
                                  CANONICAL_TIME, CONFIG_ID)
from devsforecast.utils.logging import get_logger

log = get_logger(__name__)

SEQUENCE_COLUMNS = [CANONICAL_RUN, CONFIG_ID, CANONICAL_SCENARIO, "step", CANONICAL_TIME,
                    CANONICAL_TARGET, "is_change_step", "is_observed"]
KINDS = ("event", "time")
KIND_SYMBOL = {"event": "E", "time": "T"}
KIND_LABEL = {"event": "discrete-event", "time": "discrete-time"}


@dataclass
class Sequences:
    kind: str                      # "event" (E) | "time" (T)
    frame: pd.DataFrame
    static_cols: List[str]
    delta_t: Optional[int] = None  # time-segment duration Delta t (T only)
    duplicate_policy: str = "first"
    initial_value: float = 0.0
    run_stats: pd.DataFrame = field(default_factory=pd.DataFrame)
    summary: Dict = field(default_factory=dict)

    @property
    def has_scenario(self) -> bool:
        return CANONICAL_SCENARIO in self.frame.columns

    def describe(self) -> str:
        f = self.frame
        lengths = f.groupby(CANONICAL_RUN).size()
        unit = "change events" if self.kind == "event" else "time segments"
        parts = [
            f"{KIND_LABEL[self.kind]} sequences: {len(f):,} {unit} | {f[CANONICAL_RUN].nunique()} runs | "
            f"{f[CONFIG_ID].nunique()} configurations",
            f"N_r min {lengths.min()} median {int(lengths.median())} max {lengths.max()}",
        ]
        if self.has_scenario:
            parts.append(f"{f[CANONICAL_SCENARIO].nunique()} scenarios")
        if self.kind == "time":
            held = 100 * (1 - f["is_change_step"].mean())
            parts.append(f"Delta t={self.delta_t:g} | repeated segments {held:.1f}% | "
                         f"segments with a logged value {100 * f['is_observed'].mean():.1f}%")
            if self.summary.get("lost_change_events") is not None:
                parts.append(f"change events lost {self.summary['lost_change_events']} "
                             f"({self.summary.get('lost_change_events_pct', 0):.2f}%)")
        return " | ".join(parts)


def _collapse_duplicate_timestamps(raw: pd.DataFrame, policy: str) -> pd.DataFrame:
    """One row per (run, time); file order within equal timestamps is preserved."""
    work = raw.sort_values([CANONICAL_RUN, CANONICAL_TIME], kind="mergesort")
    grouped = work.groupby([CANONICAL_RUN, CANONICAL_TIME], as_index=False, sort=False)
    collapsed = grouped.first() if policy == "first" else grouped.last()
    return collapsed.sort_values([CANONICAL_RUN, CANONICAL_TIME], kind="mergesort").reset_index(drop=True)


def _carry_columns(raw: pd.DataFrame, static_cols: Sequence[str]) -> List[str]:
    cols = [CONFIG_ID, *static_cols]
    if CANONICAL_SCENARIO in raw.columns:
        cols.append(CANONICAL_SCENARIO)
    return cols


def build_event_sequences(raw: pd.DataFrame, static_cols: Sequence[str], duplicate_policy: str = "first",
                          initial_value: float = 0.0) -> Sequences:
    """Discrete-event sequences y_r = (y_{r,0}, ..., y_{r,N_r-1}) with event times t_r."""
    carry = _carry_columns(raw, static_cols)
    collapsed = _collapse_duplicate_timestamps(
        raw[[CANONICAL_RUN, CANONICAL_TIME, CANONICAL_TARGET, *carry]], duplicate_policy)
    previous = collapsed.groupby(CANONICAL_RUN, sort=False)[CANONICAL_TARGET].shift()
    keep = previous.isna() | collapsed[CANONICAL_TARGET].ne(previous)
    seq = collapsed.loc[keep].copy()
    seq["step"] = seq.groupby(CANONICAL_RUN, sort=False).cumcount()
    seq["is_change_step"] = True
    seq["is_observed"] = True
    ordered = [c for c in SEQUENCE_COLUMNS if c in seq.columns] + list(static_cols)
    seq = seq[ordered].reset_index(drop=True)

    raw_rows = raw.groupby(CANONICAL_RUN).size().rename("raw_rows")
    unique_times = collapsed.groupby(CANONICAL_RUN).size().rename("unique_timestamps")
    steps = seq.groupby(CANONICAL_RUN).size().rename("steps")
    stats = pd.concat([raw_rows, unique_times, steps], axis=1).reset_index()
    gaps = seq.groupby(CANONICAL_RUN)[CANONICAL_TIME].diff().dropna()
    summary = {
        "steps": int(len(seq)), "runs": int(seq[CANONICAL_RUN].nunique()),
        "min_inter_event_time": float(gaps.min()) if len(gaps) else float("nan"),
        "median_inter_event_time": float(gaps.median()) if len(gaps) else float("nan"),
        "max_inter_event_time": float(gaps.max()) if len(gaps) else float("nan"),
    }
    result = Sequences("event", seq, list(static_cols), None, duplicate_policy, initial_value, stats, summary)
    _check_sequences(result)
    return result


def _raw_change_count(times: np.ndarray, values: np.ndarray, policy: str) -> int:
    work = pd.DataFrame({"t": times, "v": values}).groupby("t", as_index=False, sort=False)
    work = work.first() if policy == "first" else work.last()
    prev = work["v"].shift()
    return int((prev.isna() | work["v"].ne(prev)).sum())


def build_time_segments(raw: pd.DataFrame, static_cols: Sequence[str], delta_t: int, duplicate_policy: str = "first",
                        initial_value: float = 0.0) -> Sequences:
    """Discrete-time sequences on time segments of duration Delta t."""
    if not (delta_t > 0):
        raise ValueError("Delta t must be positive")
    carry = _carry_columns(raw, static_cols)
    work = raw[[CANONICAL_RUN, CANONICAL_TIME, CANONICAL_TARGET, *carry]].sort_values(
        [CANONICAL_RUN, CANONICAL_TIME], kind="mergesort")
    frames, stats = [], []
    mismatched_initial = 0
    for run, group in work.groupby(CANONICAL_RUN, sort=False):
        times = group[CANONICAL_TIME].to_numpy(float)
        values = group[CANONICAL_TARGET].to_numpy(float)
        n_raw_changes = _raw_change_count(times, values, duplicate_policy)
        segments = np.floor(times / delta_t).astype(np.int64)
        per_segment = group.assign(step=segments).groupby("step", as_index=False, sort=True)
        per_segment = per_segment.first() if duplicate_policy == "first" else per_segment.last()
        length = int(segments.max()) + 1
        seq = pd.DataFrame({"step": np.arange(length, dtype=np.int64)})
        seq = seq.merge(per_segment[["step", CANONICAL_TARGET, *carry]], on="step", how="left")
        seq["is_observed"] = seq[CANONICAL_TARGET].notna()
        first_observed = float(seq.loc[seq["is_observed"], CANONICAL_TARGET].iloc[0])
        leading = int((~seq["is_observed"].cummax()).sum())
        if leading and first_observed != initial_value:
            mismatched_initial += 1
        seq[CANONICAL_TARGET] = seq[CANONICAL_TARGET].ffill().fillna(initial_value)
        for col in carry:
            seq[col] = seq[col].ffill().bfill()
        seq[CANONICAL_RUN] = run
        seq[CANONICAL_TIME] = seq["step"] * float(delta_t)
        seq["is_change_step"] = seq[CANONICAL_TARGET].ne(seq[CANONICAL_TARGET].shift())
        seq.loc[0, "is_change_step"] = True
        n_segment_changes = int(seq["is_change_step"].sum())
        stats.append({
            "run": run, "raw_rows": int(len(group)), "steps": length,
            "observed": int(seq["is_observed"].sum()), "filled": int((~seq["is_observed"]).sum()),
            "leading_seeded": leading, "changes_raw": n_raw_changes, "changes_time_segments": n_segment_changes,
            "lost": max(0, n_raw_changes - n_segment_changes),
        })
        frames.append(seq)
    seq = pd.concat(frames, ignore_index=True)
    ordered = [c for c in SEQUENCE_COLUMNS if c in seq.columns] + list(static_cols)
    seq = seq[ordered]
    stats = pd.DataFrame(stats)
    total_raw = int(stats["changes_raw"].sum())
    lost = int(stats["lost"].sum())
    summary = {
        "steps": int(len(seq)), "runs": int(seq[CANONICAL_RUN].nunique()), "delta_t": int(delta_t),
        "repeated_segments_pct": float(100 * (1 - seq["is_change_step"].mean())),
        "observed_segments_pct": float(100 * seq["is_observed"].mean()),
        "leading_segments_seeded": int(stats["leading_seeded"].sum()),
        "changes_raw": total_raw, "lost_change_events": lost,
        "lost_change_events_pct": float(100 * lost / total_raw) if total_raw else 0.0,
        "runs_with_initial_value_mismatch": mismatched_initial,
    }
    if mismatched_initial:
        log.warning("%d run(s) start after segment 0 with a first logged value different from the "
                    "configured initial value %g; leading segments were seeded with %g",
                    mismatched_initial, initial_value, initial_value)
    result = Sequences("time", seq, list(static_cols), int(delta_t), duplicate_policy, initial_value, stats, summary)
    _check_sequences(result)
    return result


def _check_sequences(seq: Sequences) -> None:
    f = seq.frame
    if f.duplicated([CANONICAL_RUN, "step"]).any():
        raise AssertionError("duplicate (run, step) in sequences")
    steps = f.groupby(CANONICAL_RUN)["step"]
    if not steps.min().eq(0).all():
        raise AssertionError("step must start at 0 for every run")
    if not (steps.max() + 1).equals(f.groupby(CANONICAL_RUN).size()):
        raise AssertionError("steps must be contiguous within every run")
    if f[CANONICAL_TARGET].isna().any():
        raise AssertionError("missing target values in sequences")
    if seq.kind == "event":
        if f.groupby(CANONICAL_RUN)[CANONICAL_TARGET].diff().eq(0).any():
            raise AssertionError("discrete-event sequences must not contain repeated consecutive values")


def build_sequences(raw: pd.DataFrame, static_cols: Sequence[str], kind: str, delta_t=None,
                    duplicate_policy: str = "first", initial_value: float = 0.0) -> Sequences:
    if kind == "event":
        return build_event_sequences(raw, static_cols, duplicate_policy, initial_value)
    if kind == "time":
        if delta_t is None or (isinstance(delta_t, str) and delta_t == "auto"):
            delta_t = recommend_delta_t(raw, static_cols, duplicate_policy)["recommended_delta_t"]
            log.info("Delta t = auto resolved to %d", delta_t)
        return build_time_segments(raw, static_cols, int(delta_t), duplicate_policy, initial_value)
    raise ValueError(f"unknown representation kind {kind!r}; choose from {KINDS}")


# ---------------------------------------------------------------- diagnostics
def inter_event_times(raw: pd.DataFrame, static_cols: Sequence[str], duplicate_policy="first") -> pd.Series:
    """Inter-event times delta t_{r,j} of the discrete-event sequences."""
    seq = build_event_sequences(raw, static_cols, duplicate_policy).frame
    return seq.groupby(CANONICAL_RUN)[CANONICAL_TIME].diff().dropna()


def change_event_loss(raw: pd.DataFrame, static_cols: Sequence[str], deltas: Sequence[int],
                      duplicate_policy="first", initial_value=0.0) -> pd.DataFrame:
    """For every candidate Delta t: steps, repeated segments and change events lost to shared segments."""
    rows = []
    for delta_t in deltas:
        seq = build_time_segments(raw, static_cols, int(delta_t), duplicate_policy, initial_value)
        rows.append({"delta_t": int(delta_t), **{k: v for k, v in seq.summary.items() if k != "delta_t"},
                     "steps_median": float(seq.run_stats["steps"].median())})
    return pd.DataFrame(rows)


def recommend_delta_t(raw: pd.DataFrame, static_cols: Sequence[str], duplicate_policy="first") -> Dict:
    """Largest integer Delta t below the minimum inter-event time (paper Sec. 2.4).

    Then no two change events of a run share a time segment.  If the minimum is
    below 1 (throughput, for example, can change less than a minute apart), the
    5th percentile is used instead and the basis is reported so the choice can
    be overridden.
    """
    gaps = inter_event_times(raw, static_cols, duplicate_policy)
    minimum = float(gaps.min())
    p05 = float(gaps.quantile(0.05))
    basis = "minimum"
    reference = minimum
    if minimum < 1.0:
        basis = "5th percentile (minimum below 1)"
        reference = p05
    recommended = max(1, int(np.ceil(reference) - 1))
    if recommended >= reference:
        recommended = max(1, int(np.floor(reference)) - 1)
    return {
        "recommended_delta_t": int(recommended), "basis": basis,
        "min_inter_event_time": minimum, "p05_inter_event_time": p05,
        "median_inter_event_time": float(gaps.median()), "max_inter_event_time": float(gaps.max()),
    }
