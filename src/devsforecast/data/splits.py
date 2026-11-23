"""Configuration-disjoint splits (paper Sec. 4.2, Algorithm 1 line 2).

Runs are grouped by configuration id (the static covariates), so replications of
one configuration never straddle a split.  Two strategies are available:

* random: `GroupShuffleSplit` over the configurations (the discrete-event set-up of the paper);
* stratified by scenario (the discrete-time set-up of the paper): the same fraction is held
  out from every scenario, guaranteeing that every regime is represented in the
  validation set.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Set

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from devsforecast.data.io import CANONICAL_SCENARIO, CONFIG_ID


@dataclass
class Split:
    train_ids: Set[str]
    validation_ids: Set[str]
    test_ids: Set[str]
    stratified: bool
    table: pd.DataFrame        # configuration_id, split, [scenario]

    def counts(self) -> dict:
        return {"train": len(self.train_ids), "validation": len(self.validation_ids), "test": len(self.test_ids)}


def _unique_configs(frame: pd.DataFrame) -> pd.DataFrame:
    cols = [CONFIG_ID] + ([CANONICAL_SCENARIO] if CANONICAL_SCENARIO in frame.columns else [])
    return frame[cols].drop_duplicates(CONFIG_ID).reset_index(drop=True)


def hold_out_configurations(frame: pd.DataFrame, fraction: float, seed: int,
                            stratify: Optional[bool] = None) -> tuple[Set[str], Set[str]]:
    """Return (kept_ids, held_out_ids) for the configurations present in `frame`."""
    configs = _unique_configs(frame)
    has_scenario = CANONICAL_SCENARIO in configs.columns
    use_strata = has_scenario if stratify is None else (bool(stratify) and has_scenario)
    if use_strata:
        rng = np.random.default_rng(seed)
        kept, held = set(), set()
        ordered = configs.sort_values(CONFIG_ID)
        for _, group in ordered.groupby(CANONICAL_SCENARIO, sort=True):
            ids = np.sort(group[CONFIG_ID].to_numpy())
            n_hold = max(1, int(round(len(ids) * fraction)))
            if n_hold >= len(ids):
                raise ValueError(
                    f"Scenario {group[CANONICAL_SCENARIO].iloc[0]!r} has only {len(ids)} configuration(s); "
                    f"cannot hold out {fraction:.0%} and keep a training configuration")
            chosen = set(ids[rng.permutation(len(ids))[:n_hold]])
            held |= chosen
            kept |= set(ids) - chosen
        return kept, held
    splitter = GroupShuffleSplit(n_splits=1, test_size=fraction, random_state=seed)
    keep_idx, hold_idx = next(splitter.split(configs, groups=configs[CONFIG_ID]))
    return set(configs.iloc[keep_idx][CONFIG_ID]), set(configs.iloc[hold_idx][CONFIG_ID])


def make_split(train_frame: pd.DataFrame, test_frame: Optional[pd.DataFrame], validation_fraction: float,
               split_seed: int, stratify: Optional[bool] = None, test_fraction: float = 0.0) -> tuple[Split, pd.DataFrame, pd.DataFrame]:
    """Build the train/validation/test split and return (split, train_frame, test_frame).

    When `test_frame` is None, `test_fraction` of the configurations in
    `train_frame` are held out as the test set first (same stratification rule),
    and the validation set is then drawn from the remainder.
    """
    has_scenario = CANONICAL_SCENARIO in train_frame.columns
    stratified = has_scenario if stratify is None else (bool(stratify) and has_scenario)
    if test_frame is None:
        if not test_fraction or test_fraction <= 0:
            raise ValueError("No test files were given and data.test_fraction is not positive")
        kept, test_ids = hold_out_configurations(train_frame, test_fraction, split_seed + 1, stratify)
        test_frame = train_frame[train_frame[CONFIG_ID].isin(test_ids)].copy()
        train_frame = train_frame[train_frame[CONFIG_ID].isin(kept)].copy()
    test_ids = set(test_frame[CONFIG_ID].unique())
    all_train_ids = set(train_frame[CONFIG_ID].unique())
    overlap = all_train_ids & test_ids
    if overlap:
        raise AssertionError(
            f"Train/test configuration leakage: {len(overlap)} configuration(s) appear in both, e.g. {sorted(overlap)[:3]}")
    train_ids, validation_ids = hold_out_configurations(train_frame, validation_fraction, split_seed, stratify)
    assert train_ids.isdisjoint(validation_ids)
    assert validation_ids.isdisjoint(test_ids)
    assert train_ids | validation_ids == all_train_ids

    rows = [pd.DataFrame({CONFIG_ID: sorted(train_ids), "split": "train"}),
            pd.DataFrame({CONFIG_ID: sorted(validation_ids), "split": "validation"}),
            pd.DataFrame({CONFIG_ID: sorted(test_ids), "split": "test"})]
    table = pd.concat(rows, ignore_index=True)
    if has_scenario:
        lookup = pd.concat([train_frame[[CONFIG_ID, CANONICAL_SCENARIO]], test_frame[[CONFIG_ID, CANONICAL_SCENARIO]]])
        lookup = lookup.drop_duplicates(CONFIG_ID)
        table = table.merge(lookup, on=CONFIG_ID, how="left")
    assert not table.duplicated(CONFIG_ID).any()
    split = Split(train_ids, validation_ids, test_ids, stratified, table)
    return split, train_frame.reset_index(drop=True), test_frame.reset_index(drop=True)
