"""Validation-only hyperparameter selection (Algorithm 1 lines 6-15).

Every candidate of a model is trained on the training blocks, scored by the mean
per-configuration MASE of its rolling-block forecasts on the validation runs,
and the best candidate is retrained with the final-training rule.
"""
from __future__ import annotations

import gc
import sys
import time
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd

from devsforecast.data.blocks import SeriesData
from devsforecast.data.scaling import Preprocessors
from devsforecast.models.base import ForecastModel, ModelContext, TrainingData
from devsforecast.models.registry import create_model, family_of
from devsforecast.pipeline.rolling import mean_per_configuration_mase, rolling_block_forecast
from devsforecast.utils.logging import get_logger

log = get_logger(__name__)


def _release(model):
    """Free a candidate; only touches libraries that are already imported."""
    release = getattr(model, "release", None)
    if release is not None:
        release()
    gc.collect()
    tf = sys.modules.get("tensorflow")
    if tf is not None:
        try:
            tf.keras.backend.clear_session()
        except Exception:
            pass
    torch = sys.modules.get("torch")
    if torch is not None:
        try:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass


def tune_and_train(name: str, candidates: Sequence[Dict[str, Any]], ctx: ModelContext, data: TrainingData,
                   validation_series: Dict[str, SeriesData], pp: Preprocessors, evaluation_steps: str,
                   parameter_budget: int) -> Tuple[ForecastModel, pd.DataFrame, Dict[str, Any]]:
    family = family_of(name)
    denominator = pp.mase_denominator(evaluation_steps)
    rows: List[Dict[str, Any]] = []
    best_score, best_config, best_trial = np.inf, None, None
    for trial, config in enumerate(candidates, start=1):
        started = time.time()
        model = create_model(name, config, ctx)
        parameters = model.num_parameters()
        if family == "keras" and not model.within_budget():
            log.info("  %s trial %d skipped: %s parameters exceed the budget %s", name, trial, f"{parameters:,.0f}", f"{parameter_budget:,}")
            rows.append({"family": family, "model": name, "trial": trial, "validation_mase": np.nan,
                         "num_parameters": parameters, "parameter_budget": parameter_budget,
                         "within_parameter_budget": False, "epochs_or_steps": 0, "seconds": 0.0,
                         "config": repr(config), "selected": False})
            _release(model)
            continue
        history = model.fit(data, final=False)
        predictions = rolling_block_forecast(model, validation_series, pp)
        score = mean_per_configuration_mase(predictions, denominator, evaluation_steps)
        elapsed = time.time() - started
        rows.append({"family": family, "model": name, "trial": trial, "validation_mase": score,
                     "num_parameters": parameters, "parameter_budget": parameter_budget if family == "keras" else np.nan,
                     "within_parameter_budget": True,
                     "epochs_or_steps": history.get("epochs_run", history.get("steps")),
                     "seconds": round(elapsed, 1), "config": repr(config), "selected": False})
        log.info("  %s trial %d/%d: validation MASE %.6f (%s params, %.0fs) %s", name, trial, len(candidates),
                 score, f"{parameters:,.0f}" if np.isfinite(parameters) else "n/a", elapsed, config)
        if score < best_score:
            best_score, best_config, best_trial = score, dict(config), trial
        _release(model)
    if best_config is None:
        raise RuntimeError(f"No {name} candidate fits the parameter budget {parameter_budget:,}; increase it")
    for row in rows:
        row["selected"] = row["trial"] == best_trial
    log.info("Selected %s trial %d (validation MASE %.6f); final training", name, best_trial, best_score)
    started = time.time()
    final_model = create_model(name, best_config, ctx)
    if family == "keras":
        assert final_model.within_budget()
    history = final_model.fit(data, final=True)
    info = {"selected_trial": best_trial, "selected_config": best_config, "validation_mase": best_score,
            "num_parameters": final_model.num_parameters(), "final_training_seconds": round(time.time() - started, 1),
            "final_epochs_or_steps": history.get("epochs_run", history.get("steps"))}
    return final_model, pd.DataFrame(rows), info
