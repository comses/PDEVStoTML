"""TCNA, TCN and LSTM in Keras (paper Sec. 4.4, model set M).

All three share the inputs: the past window (L x c dynamic channels), the static
covariates, and, in the discrete-event representation, the known future event
times of the block.  They are trained with the MAE loss on standardized
residuals, Adam with gradient clipping, early stopping on the validation loss and,
for the selected candidate, learning-rate reduction on plateau.  TensorFlow is
imported lazily so the rest of the framework does not depend on it.
"""
from __future__ import annotations

import gc
from pathlib import Path
from typing import Any, Dict

import numpy as np

from devsforecast.models.base import BlockInputs, ForecastModel, ModelContext, TrainingData
from devsforecast.utils.logging import get_logger

log = get_logger(__name__)

_tf = None


def _tensorflow():
    global _tf
    if _tf is None:
        from devsforecast.utils.runtime import configure_tensorflow
        _tf = configure_tensorflow()
        if _tf is None:
            raise ImportError("TensorFlow is required for the Keras models (TCNA, TCN, LSTM)")
    return _tf


def _tcn_layer():
    from tcn import TCN  # keras-tcn
    return TCN


# ------------------------------------------------------------------ builders
def _shared_inputs(config: Dict[str, Any], ctx: ModelContext):
    tf = _tensorflow()
    layers = tf.keras.layers
    hidden_units = config["hidden_units"]
    past_input = layers.Input(shape=(ctx.lookback, ctx.n_dynamic), name="past_dynamic")
    static_input = layers.Input(shape=(ctx.n_static,), name="static_covariates")
    static_embedding = layers.Dense(hidden_units, activation="relu", name="static_embedding")(static_input)
    future_input = future_embedding = None
    if ctx.has_future_time:
        future_input = layers.Input(shape=(ctx.horizon, 1), name="known_future_time")
        future_embedding = layers.Dense(config.get("future_units", 16), activation="relu",
                                        name="future_time_embedding")(layers.Flatten()(future_input))
    return past_input, future_input, static_input, static_embedding, future_embedding


def _head(decoded, static_embedding, future_embedding, units, ctx: ModelContext, fusion_name="fusion"):
    tf = _tensorflow()
    layers = tf.keras.layers
    parts = [decoded, static_embedding] + ([future_embedding] if future_embedding is not None else [])
    x = layers.Concatenate()(parts)
    x = layers.Dense(units, activation="relu", name=fusion_name)(x)
    return layers.Dense(ctx.horizon, name="forecast_block")(x)


def _model_inputs(past, future, static):
    return [past, future, static] if future is not None else [past, static]


def build_tcna(config: Dict[str, Any], ctx: ModelContext):
    tf = _tensorflow()
    layers = tf.keras.layers
    TCN = _tcn_layer()
    hidden_units, dropout = config["hidden_units"], config["dropout"]
    past, future, static, static_embedding, future_embedding = _shared_inputs(config, ctx)
    repeated_static = layers.RepeatVector(ctx.lookback)(static_embedding)
    combined = layers.Concatenate(axis=-1)([past, repeated_static])
    encoded = TCN(nb_filters=hidden_units, kernel_size=config["kernel_size"],
                  dilations=tuple(config.get("encoder_dilations", (1, 2, 4))), padding="causal",
                  use_skip_connections=True, dropout_rate=dropout, return_sequences=True,
                  name="tcna_library_encoder")(combined)
    representation = encoded
    variant = ctx.tcna_variant
    if variant in {"tcn_attention", "full"}:
        normed = layers.LayerNormalization(name="tcna_attention_prenorm")(representation)
        attention = layers.MultiHeadAttention(
            num_heads=config["num_heads"],
            key_dim=config.get("attention_key_dim", max(1, hidden_units // config["num_heads"])),
            dropout=dropout, name="tcna_attention")(normed, normed)
        representation = representation + attention
    if variant in {"tcn_gate", "full"}:
        gate = layers.Dense(hidden_units, activation="sigmoid", name="tcna_gate")(representation)
        representation = layers.Multiply(name="tcna_gated_representation")([representation, gate])
    decoded = TCN(nb_filters=config.get("decoder_units", hidden_units), kernel_size=config.get("decoder_kernel_size", 2),
                  dilations=tuple(config.get("decoder_dilations", (1, 2))), padding="causal", dropout_rate=dropout,
                  return_sequences=False, name="tcna_library_decoder")(representation)
    output = _head(decoded, static_embedding, future_embedding, config.get("fusion_units", hidden_units), ctx)
    return tf.keras.Model(_model_inputs(past, future, static), output, name="TCNA")


def build_tcn(config: Dict[str, Any], ctx: ModelContext):
    tf = _tensorflow()
    TCN = _tcn_layer()
    hidden_units = config["hidden_units"]
    past, future, static, static_embedding, future_embedding = _shared_inputs(config, ctx)
    encoded = TCN(nb_filters=hidden_units, kernel_size=config["kernel_size"], dilations=tuple(config["dilations"]),
                  padding="causal", dropout_rate=config["dropout"], return_sequences=False, name="library_tcn")(past)
    output = _head(encoded, static_embedding, future_embedding, hidden_units, ctx)
    return tf.keras.Model(_model_inputs(past, future, static), output, name="TCN")


def build_lstm(config: Dict[str, Any], ctx: ModelContext):
    tf = _tensorflow()
    hidden_units = config["hidden_units"]
    past, future, static, static_embedding, future_embedding = _shared_inputs(config, ctx)
    encoded = tf.keras.layers.LSTM(hidden_units, dropout=config["dropout"], name="library_lstm")(past)
    output = _head(encoded, static_embedding, future_embedding, hidden_units, ctx)
    return tf.keras.Model(_model_inputs(past, future, static), output, name="LSTM")


BUILDERS = {"TCNA": build_tcna, "TCN": build_tcn, "LSTM": build_lstm}


# -------------------------------------------------------------------- model
class KerasForecastModel(ForecastModel):
    family = "keras"

    def __init__(self, name: str, config: Dict[str, Any], ctx: ModelContext, build: bool = True):
        super().__init__(name, config, ctx)
        self.model = None
        if build:
            tf = _tensorflow()
            tf.keras.backend.clear_session()
            tf.keras.utils.set_random_seed(ctx.seed)
            self.model = BUILDERS[name](self.config, ctx)

    # ---------------------------------------------------------------- utils
    def within_budget(self) -> bool:
        return self.num_parameters() <= self.ctx.keras.parameter_budget

    def num_parameters(self) -> float:
        return float(self.model.count_params()) if self.model is not None else float("nan")

    def _compile(self):
        tf = _tensorflow()
        self.model.compile(optimizer=tf.keras.optimizers.Adam(self.config["learning_rate"], clipnorm=self.ctx.keras.clipnorm),
                           loss="mae", metrics=["mae"], jit_compile=False)

    def _datasets(self, data: TrainingData):
        tf = _tensorflow()
        k = self.ctx.keras
        train_inputs = tuple(data.train_blocks.inputs())
        val_inputs = tuple(data.validation_blocks.inputs())
        training = (tf.data.Dataset.from_tensor_slices((train_inputs, data.train_blocks.y)).cache()
                    .shuffle(min(len(data.train_blocks), k.shuffle_buffer), seed=int(self.ctx.seed), reshuffle_each_iteration=True)
                    .batch(k.batch_size).prefetch(tf.data.AUTOTUNE))
        validation = (tf.data.Dataset.from_tensor_slices((val_inputs, data.validation_blocks.y)).cache()
                      .batch(k.batch_size).prefetch(tf.data.AUTOTUNE))
        return training, validation

    # ------------------------------------------------------------------ fit
    def fit(self, data: TrainingData, final: bool = False) -> Dict[str, Any]:
        tf = _tensorflow()
        k = self.ctx.keras
        tf.keras.utils.set_random_seed(self.ctx.seed)
        training, validation = self._datasets(data)
        self._compile()
        callbacks = [tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=(k.final_patience if final else k.tuning_patience), restore_best_weights=True)]
        if final:
            callbacks.append(tf.keras.callbacks.ReduceLROnPlateau(
                monitor="val_loss", factor=k.reduce_lr_factor, patience=k.reduce_lr_patience, min_lr=k.min_lr))
        epochs = k.final_epochs if final else k.tuning_epochs
        history = self.model.fit(training, validation_data=validation, epochs=epochs, callbacks=callbacks, verbose=0)
        self.history = {key: [float(v) for v in values] for key, values in history.history.items()}
        self.history["epochs_run"] = len(self.history.get("loss", []))
        self.history["best_val_loss"] = float(np.min(self.history["val_loss"])) if self.history.get("val_loss") else None
        return self.history

    # -------------------------------------------------------------- predict
    def predict_residuals(self, inputs: BlockInputs, chunk: int = 4096) -> np.ndarray:
        arrays = inputs.keras_inputs()
        n = len(inputs)
        outputs = []
        for start in range(0, n, chunk):
            batch = [np.asarray(a[start:start + chunk], np.float32) for a in arrays]
            outputs.append(np.asarray(self.model(batch, training=False)))
        return np.concatenate(outputs, axis=0).astype(np.float32)

    # -------------------------------------------------------------- storage
    def artifact_path(self, directory: Path) -> Path:
        return Path(directory) / f"{self.name.lower()}_best.keras"

    def save(self, directory: Path) -> Path:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        path = self.artifact_path(directory)
        self.model.save(path)
        self.write_config(directory)
        return path

    @classmethod
    def load(cls, name: str, directory: Path, ctx: ModelContext) -> "KerasForecastModel":
        tf = _tensorflow()
        payload = cls.read_config(directory)
        instance = cls(name, payload.get("config", {}), ctx, build=False)
        path = instance.artifact_path(directory)
        instance.model = tf.keras.models.load_model(path, custom_objects={"TCN": _tcn_layer()}, compile=False)
        return instance

    def release(self):
        self.model = None
        gc.collect()
