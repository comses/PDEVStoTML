"""Model registry and the hyperparameter search spaces of the paper.

Search spaces Phi_m are the paper's six candidates per model (Table
"Model hyperparameter search").  A config file can override any of them under
`models.search_spaces.<Model>` with a list of candidate dictionaries.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

from devsforecast.config import KERAS_MODELS, NF_MODELS
from devsforecast.models.base import ForecastModel, ModelContext

MODEL_FAMILY: Dict[str, str] = {"Naive": "naive", **{m: "keras" for m in KERAS_MODELS}, **{m: "neuralforecast" for m in NF_MODELS}}

KERAS_SEARCH_SPACES: Dict[str, List[Dict[str, Any]]] = {
    "TCNA": [
        dict(hidden_units=12, decoder_units=8, fusion_units=12, future_units=8, dropout=0.00, kernel_size=2,
             encoder_dilations=(1, 2, 4), decoder_dilations=(1, 2), num_heads=1, attention_key_dim=8, learning_rate=1e-3),
        dict(hidden_units=16, decoder_units=8, fusion_units=16, future_units=8, dropout=0.05, kernel_size=2,
             encoder_dilations=(1, 2, 4), decoder_dilations=(1, 2), num_heads=2, attention_key_dim=8, learning_rate=5e-4),
        dict(hidden_units=16, decoder_units=12, fusion_units=16, future_units=12, dropout=0.05, kernel_size=3,
             encoder_dilations=(1, 2, 4), decoder_dilations=(1, 2), num_heads=2, attention_key_dim=8, learning_rate=7.5e-4),
        dict(hidden_units=20, decoder_units=12, fusion_units=20, future_units=12, dropout=0.10, kernel_size=3,
             encoder_dilations=(1, 2, 4), decoder_dilations=(1, 2), num_heads=2, attention_key_dim=10, learning_rate=5e-4),
        dict(hidden_units=24, decoder_units=16, fusion_units=24, future_units=16, dropout=0.05, kernel_size=2,
             encoder_dilations=(1, 2, 4, 8), decoder_dilations=(1, 2, 4), num_heads=3, attention_key_dim=8, learning_rate=7.5e-4),
        dict(hidden_units=32, decoder_units=16, fusion_units=32, future_units=16, dropout=0.10, kernel_size=3,
             encoder_dilations=(1, 2, 4, 8), decoder_dilations=(1, 2, 4), num_heads=4, attention_key_dim=8, learning_rate=2e-4),
    ],
    "TCN": [
        dict(hidden_units=12, dropout=0.00, kernel_size=2, dilations=(1, 2, 4), future_units=8, learning_rate=1e-3),
        dict(hidden_units=16, dropout=0.05, kernel_size=2, dilations=(1, 2, 4), future_units=8, learning_rate=5e-4),
        dict(hidden_units=20, dropout=0.05, kernel_size=3, dilations=(1, 2, 4), future_units=12, learning_rate=7.5e-4),
        dict(hidden_units=24, dropout=0.10, kernel_size=2, dilations=(1, 2, 4, 8), future_units=12, learning_rate=5e-4),
        dict(hidden_units=32, dropout=0.05, kernel_size=3, dilations=(1, 2, 4, 8), future_units=16, learning_rate=7.5e-4),
        dict(hidden_units=40, dropout=0.10, kernel_size=3, dilations=(1, 2, 4, 8), future_units=16, learning_rate=2e-4),
    ],
    "LSTM": [
        dict(hidden_units=24, dropout=0.00, future_units=8, learning_rate=1e-3),
        dict(hidden_units=32, dropout=0.05, future_units=8, learning_rate=5e-4),
        dict(hidden_units=40, dropout=0.05, future_units=12, learning_rate=7.5e-4),
        dict(hidden_units=48, dropout=0.10, future_units=12, learning_rate=5e-4),
        dict(hidden_units=56, dropout=0.05, future_units=16, learning_rate=7.5e-4),
        dict(hidden_units=64, dropout=0.10, future_units=16, learning_rate=2e-4),
    ],
}

NF_SEARCH_SPACES: Dict[str, List[Dict[str, Any]]] = {
    "TFT": [
        dict(hidden_size=16, dropout=0.05, learning_rate=1e-3),
        dict(hidden_size=16, dropout=0.10, learning_rate=5e-4),
        dict(hidden_size=24, dropout=0.05, learning_rate=5e-4),
        dict(hidden_size=24, dropout=0.10, learning_rate=2e-4),
        dict(hidden_size=32, dropout=0.05, learning_rate=5e-4),
        dict(hidden_size=32, dropout=0.10, learning_rate=2e-4),
    ],
    "Autoformer": [
        dict(hidden_size=32, dropout=0.05, learning_rate=1e-3, moving_average=3),
        dict(hidden_size=32, dropout=0.10, learning_rate=5e-4, moving_average=5),
        dict(hidden_size=64, dropout=0.05, learning_rate=5e-4, moving_average=3),
        dict(hidden_size=64, dropout=0.10, learning_rate=2e-4, moving_average=5),
        dict(hidden_size=128, dropout=0.05, learning_rate=2e-4, moving_average=3),
        dict(hidden_size=128, dropout=0.10, learning_rate=1e-4, moving_average=5),
    ],
    "FEDformer": [
        dict(hidden_size=32, dropout=0.05, learning_rate=1e-3, moving_average=3),
        dict(hidden_size=32, dropout=0.10, learning_rate=5e-4, moving_average=5),
        dict(hidden_size=64, dropout=0.05, learning_rate=5e-4, moving_average=3),
        dict(hidden_size=64, dropout=0.10, learning_rate=2e-4, moving_average=5),
        dict(hidden_size=128, dropout=0.05, learning_rate=2e-4, moving_average=3),
        dict(hidden_size=128, dropout=0.10, learning_rate=1e-4, moving_average=5),
    ],
    "NBEATSx": [
        dict(hidden_size=128, n_blocks=1, learning_rate=1e-3),
        dict(hidden_size=128, n_blocks=2, learning_rate=5e-4),
        dict(hidden_size=256, n_blocks=1, learning_rate=5e-4),
        dict(hidden_size=256, n_blocks=2, learning_rate=2e-4),
        dict(hidden_size=512, n_blocks=2, learning_rate=2e-4),
        dict(hidden_size=512, n_blocks=3, learning_rate=1e-4),
    ],
}


def family_of(name: str) -> str:
    if name not in MODEL_FAMILY:
        raise KeyError(f"Unknown model {name!r}; known: {sorted(MODEL_FAMILY)}")
    return MODEL_FAMILY[name]


def search_space(name: str, overrides: Dict[str, List[Dict[str, Any]]], trials: int) -> List[Dict[str, Any]]:
    if name in overrides and overrides[name]:
        candidates = [dict(c) for c in overrides[name]]
    elif name in KERAS_SEARCH_SPACES:
        candidates = [dict(c) for c in KERAS_SEARCH_SPACES[name]]
    elif name in NF_SEARCH_SPACES:
        candidates = [dict(c) for c in NF_SEARCH_SPACES[name]]
    else:
        candidates = [{}]
    return candidates[:max(1, int(trials))]


def create_model(name: str, config: Dict[str, Any], ctx: ModelContext) -> ForecastModel:
    family = family_of(name)
    if family == "naive":
        from devsforecast.models.naive import NaiveModel
        return NaiveModel(name, config, ctx)
    if family == "keras":
        from devsforecast.models.keras_models import KerasForecastModel
        return KerasForecastModel(name, config, ctx)
    from devsforecast.models.nf_models import NeuralForecastModel
    return NeuralForecastModel(name, config, ctx)


def load_model(name: str, directory: Path, ctx: ModelContext) -> ForecastModel:
    family = family_of(name)
    if family == "naive":
        from devsforecast.models.naive import NaiveModel
        return NaiveModel.load(name, directory, ctx)
    if family == "keras":
        from devsforecast.models.keras_models import KerasForecastModel
        return KerasForecastModel.load(name, directory, ctx)
    from devsforecast.models.nf_models import NeuralForecastModel
    return NeuralForecastModel.load(name, directory, ctx)
