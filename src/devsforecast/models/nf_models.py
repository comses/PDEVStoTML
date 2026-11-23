"""TFT, Autoformer, FEDformer and N-BEATSx through NeuralForecast (paper Sec. 4.4, model set M).

The endogenous series is the standardized one-step residual; TFT and N-BEATSx
also receive the scaled target and the padding indicator as historical inputs
and the static covariates natively.  Autoformer and FEDformer accept neither, so
their static covariates (and, in the discrete-event representation, the event
times) are supplied as known future inputs -- the library-imposed asymmetry
disclosed in the paper.  Every candidate trains for a fixed number of optimizer
steps with the MAE loss; early stopping is disabled.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from devsforecast.data.scaling import HISTORY_AVAILABLE, TARGET_SCALED, TIME_SCALED
from devsforecast.models.base import BlockInputs, ForecastModel, ModelContext, TrainingData
from devsforecast.utils.logging import get_logger

log = get_logger(__name__)

NO_NATIVE_STATIC = {"Autoformer", "FEDformer"}


def _lightning():
    try:
        from pytorch_lightning.callbacks import Callback
        from pytorch_lightning.loggers import CSVLogger
    except ImportError:  # pragma: no cover
        from lightning.pytorch.callbacks import Callback
        from lightning.pytorch.loggers import CSVLogger
    return Callback, CSVLogger


_Callback, _CSVLogger = _lightning()


class NFTrainHistory(_Callback):
    """Record train and validation MAE per optimizer step (written to CSV on train end)."""

    def __init__(self, output_path=None):
        super().__init__()
        self.rows: Dict[int, Dict[str, float]] = {}
        self._validation_batch_losses: List[float] = []
        self.output_path = Path(output_path) if output_path is not None else None

    @staticmethod
    def _extract(value):
        if value is None:
            return None
        if isinstance(value, dict):
            for key in ("loss", "valid_loss", "val_loss", "ptl/val_loss", "train_loss", "ptl/train_loss"):
                if key in value:
                    out = NFTrainHistory._extract(value[key])
                    if out is not None:
                        return out
            return None
        if isinstance(value, (list, tuple)):
            values = [NFTrainHistory._extract(v) for v in value]
            values = [v for v in values if v is not None]
            return float(np.mean(values)) if values else None
        try:
            if hasattr(value, "detach"):
                value = value.detach().float().mean().cpu()
            if hasattr(value, "item"):
                value = value.item()
            value = float(value)
        except (TypeError, ValueError):
            return None
        return value if np.isfinite(value) else None

    def _record(self, step, column, value):
        value = self._extract(value)
        if value is None:
            return
        self.rows.setdefault(int(step), {})[column] = value

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        self._record(trainer.global_step, "train_scaled_mae", outputs)

    def on_validation_epoch_start(self, trainer, pl_module):
        self._validation_batch_losses = []

    def on_validation_batch_end(self, trainer, pl_module, outputs, batch, batch_idx, dataloader_idx=0):
        value = self._extract(outputs)
        if value is not None:
            self._validation_batch_losses.append(value)

    def on_validation_epoch_end(self, trainer, pl_module):
        metrics = getattr(trainer, "callback_metrics", {}) or {}
        value = None
        for key in ("valid_loss", "ptl/val_loss", "val_loss", "validation_loss", "valid_mae", "val_mae"):
            if key in metrics:
                value = self._extract(metrics[key])
                if value is not None:
                    break
        if value is None and self._validation_batch_losses:
            value = float(np.mean(self._validation_batch_losses))
        self._record(trainer.global_step, "validation_scaled_mae", value)

    def to_frame(self) -> pd.DataFrame:
        columns = ["optimizer_step", "train_scaled_mae", "validation_scaled_mae"]
        if not self.rows:
            return pd.DataFrame(columns=columns)
        frame = pd.DataFrame([{"optimizer_step": step, **values} for step, values in self.rows.items()])
        for column in columns:
            if column not in frame:
                frame[column] = np.nan
        return frame[columns].sort_values("optimizer_step").reset_index(drop=True)

    def on_train_end(self, trainer, pl_module):
        if self.output_path is not None:
            self.output_path.parent.mkdir(parents=True, exist_ok=True)
            self.to_frame().to_csv(self.output_path, index=False)


class NeuralForecastModel(ForecastModel):
    family = "neuralforecast"

    def __init__(self, name: str, config: Dict[str, Any], ctx: ModelContext, build: bool = True):
        super().__init__(name, config, ctx)
        self.nf = None
        self.tracker: Optional[NFTrainHistory] = None
        self.native_static = name not in NO_NATIVE_STATIC

    # ------------------------------------------------------------- wiring
    def exogenous_lists(self):
        time_cols = [TIME_SCALED] if self.ctx.has_future_time else []
        if self.native_static:
            return (time_cols or None), [TARGET_SCALED, HISTORY_AVAILABLE], list(self.ctx.static_scaled_cols)
        return (time_cols + list(self.ctx.static_scaled_cols)), None, None

    def needs_future_frame(self) -> bool:
        futr, _, _ = self.exogenous_lists()
        return bool(futr)

    def _build(self, run_label: str):
        from devsforecast.utils.runtime import configure_torch, lightning_accelerator
        configure_torch()
        from neuralforecast.losses.pytorch import MAE
        from neuralforecast.models import TFT, Autoformer, FEDformer, NBEATSx

        n = self.ctx.neuralforecast
        futr, hist, stat = self.exogenous_lists()
        max_steps = int(self.config.get("max_steps", n.max_steps))
        log_dir = self.ctx.log_dir
        history_path = (Path(log_dir) / f"{run_label}_callback_history.csv") if log_dir else None
        self.tracker = NFTrainHistory(history_path)
        logger = _CSVLogger(save_dir=str(log_dir), name=run_label) if log_dir else False
        common = dict(
            h=self.ctx.horizon, input_size=self.ctx.lookback,
            futr_exog_list=futr, hist_exog_list=hist, stat_exog_list=stat,
            step_size=self.ctx.stride, start_padding_enabled=True,
            loss=MAE(), valid_loss=MAE(), max_steps=max_steps,
            learning_rate=self.config["learning_rate"], num_lr_decays=n.num_lr_decays,
            val_check_steps=min(n.val_check_steps, max_steps), early_stop_patience_steps=n.early_stop_patience_steps,
            batch_size=n.batch_size, valid_batch_size=n.valid_batch_size,
            windows_batch_size=n.windows_batch_size, inference_windows_batch_size=n.inference_windows_batch_size,
            scaler_type="identity", enable_progress_bar=False, logger=logger, callbacks=[self.tracker],
            random_seed=self.ctx.seed, alias=self.name, accelerator=lightning_accelerator(),
        )
        name = self.name
        if name == "TFT":
            return TFT(hidden_size=self.config["hidden_size"], dropout=self.config["dropout"], **common)
        if name == "Autoformer":
            return Autoformer(hidden_size=self.config["hidden_size"], dropout=self.config["dropout"], n_head=4,
                              MovingAvg_window=self.config["moving_average"], **common)
        if name == "FEDformer":
            return FEDformer(hidden_size=self.config["hidden_size"], dropout=self.config["dropout"], n_head=8,
                             MovingAvg_window=self.config["moving_average"], **common)
        if name == "NBEATSx":
            return NBEATSx(stack_types=["identity"], n_blocks=[self.config["n_blocks"]],
                           mlp_units=[[self.config["hidden_size"], self.config["hidden_size"]]], **common)
        raise ValueError(name)

    # ---------------------------------------------------------------- fit
    def fit(self, data: TrainingData, final: bool = False) -> Dict[str, Any]:
        from neuralforecast import NeuralForecast
        if data.nf_train_long is None:
            raise ValueError("NeuralForecast models need the long training frame")
        label = f"{self.name.lower()}_{'final' if final else 'trial'}_seed{self.ctx.seed}"
        model = self._build(label)
        self.nf = NeuralForecast(models=[model], freq=1)
        self.nf.fit(df=data.nf_train_long, val_size=int(data.nf_val_size),
                    static_df=(data.nf_train_static if self.native_static else None), verbose=False)
        frame = self.tracker.to_frame() if self.tracker is not None else pd.DataFrame()
        self.history = {"steps": int(frame["optimizer_step"].max()) if not frame.empty else None,
                        "train_scaled_mae": frame["train_scaled_mae"].dropna().tolist() if not frame.empty else [],
                        "validation_scaled_mae": frame["validation_scaled_mae"].dropna().tolist() if not frame.empty else [],
                        "history_frame": frame}
        return self.history

    def num_parameters(self) -> float:
        try:
            return float(sum(p.numel() for p in self.nf.models[0].parameters()))
        except Exception:
            return float("nan")

    # ------------------------------------------------------------ predict
    def predict_residuals(self, inputs: BlockInputs) -> np.ndarray:
        if self.nf is None:
            raise RuntimeError("model is not fitted")
        n_blocks, L, H = len(inputs), self.ctx.lookback, self.ctx.horizon
        ids = np.array([f"b{i:07d}" for i in range(n_blocks)])
        static_cols = list(self.ctx.static_scaled_cols)
        history = {
            "unique_id": np.repeat(ids, L), "ds": np.tile(np.arange(L, dtype=np.int64), n_blocks),
            "y": inputs.residual_history.reshape(-1).astype(np.float32),
            TARGET_SCALED: inputs.past[:, :, 0].reshape(-1).astype(np.float32),
            HISTORY_AVAILABLE: inputs.past[:, :, -1].reshape(-1).astype(np.float32),
        }
        if self.ctx.has_future_time:
            history[TIME_SCALED] = inputs.past[:, :, 1].reshape(-1).astype(np.float32)
        history_df = pd.DataFrame(history)
        for j, col in enumerate(static_cols):
            history_df[col] = np.repeat(inputs.static[:, j].astype(np.float32), L)

        futr_df = None
        if self.needs_future_frame():
            future = {"unique_id": np.repeat(ids, H), "ds": np.tile(np.arange(L, L + H, dtype=np.int64), n_blocks)}
            if self.ctx.has_future_time:
                future[TIME_SCALED] = inputs.future_time[:, :, 0].reshape(-1).astype(np.float32)
            futr_df = pd.DataFrame(future)
            for j, col in enumerate(static_cols):
                futr_df[col] = np.repeat(inputs.static[:, j].astype(np.float32), H)
        static_df = None
        if self.native_static:
            static_df = pd.DataFrame({"unique_id": ids, **{col: inputs.static[:, j].astype(np.float32)
                                                           for j, col in enumerate(static_cols)}})
        predicted = self.nf.predict(df=history_df, futr_df=futr_df, static_df=static_df, verbose=False)
        if "unique_id" not in predicted.columns:
            predicted = predicted.reset_index()
        column = self.name if self.name in predicted.columns else [c for c in predicted.columns if c not in ("unique_id", "ds", "cutoff", "y")][0]
        table = predicted.pivot(index="unique_id", columns="ds", values=column).reindex(ids)
        values = table.to_numpy(np.float32)
        if values.shape != (n_blocks, H) or not np.isfinite(values).all():
            raise RuntimeError(f"{self.name}: unexpected prediction shape {values.shape} or non-finite values")
        return values

    # ------------------------------------------------------------ storage
    def artifact_path(self, directory: Path) -> Path:
        return Path(directory) / f"nf_{self.name.lower()}"

    def save(self, directory: Path) -> Path:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        path = self.artifact_path(directory)
        self.nf.save(path=str(path), overwrite=True, save_dataset=False)
        self.write_config(directory)
        return path

    @classmethod
    def load(cls, name: str, directory: Path, ctx: ModelContext) -> "NeuralForecastModel":
        """Restore a saved model on this machine.

        Checkpoints written on a GPU are mapped to the CPU when no GPU is visible
        (or the CPU was requested), and the training machine's logger, callbacks
        and devices are dropped from the trainer settings, so a model trained
        on a cluster predicts on a laptop.
        """
        from devsforecast.utils.runtime import configure_torch, lightning_accelerator, requested_device
        torch = configure_torch()
        from neuralforecast import NeuralForecast
        payload = cls.read_config(directory)
        instance = cls(name, payload.get("config", {}), ctx, build=False)
        kwargs = {}
        if torch is not None and (requested_device() == "cpu" or not torch.cuda.is_available()):
            kwargs["map_location"] = torch.device("cpu")
        instance.nf = NeuralForecast.load(str(instance.artifact_path(directory)), **kwargs)
        for model in instance.nf.models:
            trainer = getattr(model, "trainer_kwargs", None)
            if isinstance(trainer, dict):
                trainer["logger"] = False
                trainer["callbacks"] = []
                trainer["enable_progress_bar"] = False
                trainer["enable_model_summary"] = False
                trainer["accelerator"] = lightning_accelerator()
                trainer["devices"] = "auto"
                trainer.pop("strategy", None)
        return instance

    def release(self):
        self.nf = None
