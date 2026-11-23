import logging
import sys
from pathlib import Path

_FORMAT = "%(asctime)s %(levelname)-7s %(message)s"


def get_logger(name="devsforecast"):
    return logging.getLogger(name)


def configure_logging(log_file=None, level=logging.INFO):
    root = logging.getLogger("devsforecast")
    root.setLevel(level)
    root.propagate = False
    for handler in list(root.handlers):
        root.removeHandler(handler)
        try:
            handler.close()
        except Exception:
            pass
    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(logging.Formatter(_FORMAT, datefmt="%H:%M:%S"))
    root.addHandler(console)
    if log_file is not None:
        Path(log_file).parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_file)
        file_handler.setFormatter(logging.Formatter(_FORMAT))
        root.addHandler(file_handler)
    # Quieten noisy libraries.
    for noisy in ("tensorflow", "lightning", "pytorch_lightning", "neuralforecast",
                  "matplotlib", "h5py", "absl"):
        logging.getLogger(noisy).setLevel(logging.ERROR)
    return root


def close_log_files():
    """Detach and close the file handlers opened by ``configure_logging``.

    A run calls this when it finishes so its log file is not left open. Windows does not
    allow an open file to be deleted or moved, so otherwise a finished run directory could
    not be removed while the process that wrote it is still alive.
    """
    root = logging.getLogger("devsforecast")
    for handler in list(root.handlers):
        if isinstance(handler, logging.FileHandler):
            root.removeHandler(handler)
            try:
                handler.close()
            except Exception:
                pass
