"""Process-level runtime configuration: compute device, seeds and library versions.

Environment variables that steer TensorFlow and PyTorch must be set before
either library is imported, so `configure_environment` runs first in the CLI
and the deep-learning libraries are imported lazily inside the model families.
Nothing here assumes a cluster, a GPU or a particular interpreter.
"""
import os
import platform
import random
import sys
import warnings
from importlib import metadata

import numpy as np

DEVICES = ("auto", "cpu", "gpu")


def configure_environment(device: str = "auto", gpu_index=None) -> None:
    """Select the compute device and quieten the libraries.

    device="auto" leaves the visible devices untouched (a GPU is used when the
    libraries find one), "cpu" hides every GPU, and "gpu" keeps the GPUs visible,
    optionally restricted to `gpu_index`.  The environment variable
    DEVS_FORECAST_DEVICE provides the default.
    """
    device = (os.environ.get("DEVS_FORECAST_DEVICE") or device or "auto").lower()
    if device not in DEVICES:
        raise ValueError(f"device must be one of {DEVICES}, got {device!r}")
    os.environ["DEVS_FORECAST_DEVICE"] = device
    if device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    elif gpu_index is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_index)
    os.environ.setdefault("TF_XLA_FLAGS", "--tf_xla_auto_jit=0")
    os.environ.setdefault("TF_FORCE_GPU_ALLOW_GROWTH", "true")
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    os.environ.setdefault("PYTORCH_LIGHTNING_DISABLE_PROGRESS_BAR", "1")
    os.environ.setdefault("MPLBACKEND", "Agg")
    warnings.filterwarnings("ignore", category=DeprecationWarning)
    warnings.filterwarnings("ignore", category=FutureWarning)
    warnings.filterwarnings("ignore", category=UserWarning)


def seed_everything(seed: int) -> None:
    """Seed `random` and numpy now, and TensorFlow / PyTorch if they are already loaded.

    The model families seed TensorFlow and PyTorch themselves when they build a
    model, so nothing heavy is imported here: a Naive-only or data-only run does
    not pay the import time of the deep-learning libraries.
    """
    random.seed(seed)
    np.random.seed(seed)
    tf = sys.modules.get("tensorflow")
    if tf is not None:
        try:
            tf.keras.utils.set_random_seed(seed)
        except Exception:  # pragma: no cover
            pass
    torch = sys.modules.get("torch")
    if torch is not None:
        try:
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)
        except Exception:  # pragma: no cover
            pass


def configure_tensorflow():
    """Memory growth on every visible GPU and the float32 policy. Returns tf or None."""
    try:
        import tensorflow as tf
    except Exception:
        return None
    for gpu in tf.config.list_physical_devices("GPU"):
        try:
            tf.config.experimental.set_memory_growth(gpu, True)
        except RuntimeError:
            pass
    try:
        tf.keras.mixed_precision.set_global_policy("float32")
    except Exception:
        pass
    return tf


def configure_torch():
    try:
        import torch
    except Exception:
        return None
    try:
        torch.set_float32_matmul_precision("high")
    except Exception:
        pass
    return torch


def requested_device() -> str:
    return os.environ.get("DEVS_FORECAST_DEVICE", "auto")


def lightning_accelerator() -> str:
    """Accelerator for PyTorch Lightning: 'cpu' when the CPU was requested, else 'auto'."""
    return "cpu" if requested_device() == "cpu" else "auto"


def torch_accelerator() -> str:
    """'gpu' when PyTorch sees a CUDA or Apple-silicon device, else 'cpu'."""
    torch = configure_torch()
    if torch is None:
        return "cpu"
    try:
        if torch.cuda.is_available():
            return "gpu"
        mps = getattr(torch.backends, "mps", None)
        if mps is not None and mps.is_available():
            return "mps"
    except Exception:  # pragma: no cover
        pass
    return "cpu"


def _version(package):
    try:
        return metadata.version(package)
    except Exception:
        return None


def environment_versions():
    info = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "numpy": _version("numpy"),
        "pandas": _version("pandas"),
        "scikit-learn": _version("scikit-learn"),
        "tensorflow": _version("tensorflow") or _version("tensorflow-cpu") or _version("tensorflow-macos"),
        "keras": _version("keras"),
        "keras-tcn": _version("keras-tcn"),
        "torch": _version("torch"),
        "neuralforecast": _version("neuralforecast"),
        "pytorch-lightning": _version("pytorch-lightning") or _version("lightning"),
    }
    # Device visibility is reported only for the libraries this process loaded.
    tf = sys.modules.get("tensorflow")
    torch = sys.modules.get("torch")
    try:
        info["tensorflow_gpus"] = [d.name for d in tf.config.list_physical_devices("GPU")] if tf is not None else "not loaded"
    except Exception:
        info["tensorflow_gpus"] = None
    try:
        info["torch_cuda"] = bool(torch.cuda.is_available()) if torch is not None else "not loaded"
    except Exception:
        info["torch_cuda"] = None
    return info
