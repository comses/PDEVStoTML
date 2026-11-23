"""Configuration schema.

A training run is fully described by a `FrameworkConfig`, loaded from YAML and
optionally overridden on the command line (`--set path.to.field=value`).  The
defaults reproduce the protocol of the paper (Algorithm 1): a config file only
has to name the simulation output files, the columns, the representation and
the look-back/horizon setting (L, H).  Symbols follow the paper's notation
table; see docs/method.md.
"""
from __future__ import annotations

import copy
import dataclasses
import glob
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

ALL_MODELS = ("Naive", "TCNA", "TCN", "LSTM", "TFT", "Autoformer", "FEDformer", "NBEATSx")
KERAS_MODELS = ("TCNA", "TCN", "LSTM")
NF_MODELS = ("TFT", "Autoformer", "FEDformer", "NBEATSx")
TCNA_VARIANTS = ("tcn_only", "tcn_attention", "tcn_gate", "full")


@dataclass
class ColumnsConfig:
    """Column names of the simulation output files."""
    time: str = "time"                       # simulation time t
    target: str = ""                         # logged target y_r(t), e.g. throughput
    run: Optional[str] = None                # run identifier r; null -> runs are identified by their static covariates
    scenario: Optional[str] = None           # optional scenario label (stratification and per-scenario tables)
    static: List[str] = field(default_factory=list)   # static covariates c_r, constant within a run


@dataclass
class DataConfig:
    train: List[str] = field(default_factory=list)
    test: List[str] = field(default_factory=list)
    columns: ColumnsConfig = field(default_factory=ColumnsConfig)
    duplicate_policy: str = "first"          # first | last : rows sharing (run, time)
    initial_value: float = 0.0               # value of the empty system before the first logged change
    target_label: Optional[str] = None       # axis label for plots
    test_fraction: float = 0.0               # when no test files: hold out this share of configurations
    known_development_test_sha256: List[str] = field(default_factory=list)


@dataclass
class RepresentationConfig:
    kind: str = "event"                      # rho: event (discrete-event, E) | time (discrete-time, T)
    delta_t: Any = "auto"                    # T only: time-segment duration Delta t in N (positive integer) or "auto"
    evaluation_steps: str = "auto"           # J_r: auto | all | change (auto: all for E, change steps for T)


@dataclass
class ProtocolConfig:
    lookback: int = 10                       # L, in steps
    horizon: int = 5                         # H, in steps (block length)
    stride: Optional[int] = None             # defaults to H (non-overlapping blocks)
    seed: int = 42
    split_seed: int = 42
    validation_fraction: float = 0.2
    stratify_by_scenario: Any = "auto"       # auto | true | false
    evaluation_mode: str = "development"     # development | final


@dataclass
class KerasConfig:
    parameter_budget: int = 75000
    batch_size: int = 256
    tuning_epochs: int = 45
    tuning_patience: int = 8
    final_epochs: int = 75
    final_patience: int = 12
    reduce_lr_patience: int = 4
    reduce_lr_factor: float = 0.5
    min_lr: float = 1e-6
    clipnorm: float = 1.0
    trials: int = 6
    shuffle_buffer: int = 20000


@dataclass
class NeuralForecastConfig:
    max_steps: int = 700
    trials: int = 6
    batch_size: int = 32
    valid_batch_size: int = 32
    windows_batch_size: int = 1024
    inference_windows_batch_size: int = 1024
    val_check_steps: int = 50
    num_lr_decays: int = 3
    early_stop_patience_steps: int = -1


@dataclass
class ModelsConfig:
    include: List[str] = field(default_factory=lambda: list(ALL_MODELS))
    tcna_variant: str = "full"
    keras: KerasConfig = field(default_factory=KerasConfig)
    neuralforecast: NeuralForecastConfig = field(default_factory=NeuralForecastConfig)
    search_spaces: Dict[str, List[Dict[str, Any]]] = field(default_factory=dict)


@dataclass
class MetricsConfig:
    mape_floor_fraction: float = 0.01
    transition_threshold_ratio: float = 0.05
    primary: str = "mase"


@dataclass
class EfficiencyConfig:
    enabled: bool = True
    rolling_repeats_keras: int = 3
    rolling_repeats_nf: int = 1
    latency_batch_sizes: List[int] = field(default_factory=lambda: [1, 16, 32, 128])
    latency_warmup_runs: int = 20
    latency_timed_runs: int = 100


@dataclass
class OutputConfig:
    root: str = "outputs"
    tag: str = "primary"
    plots: bool = True
    cache_dir: Optional[str] = None          # defaults to <root>/cache
    search_design_version: Optional[str] = None


@dataclass
class FrameworkConfig:
    name: str = "experiment"
    data: DataConfig = field(default_factory=DataConfig)
    representation: RepresentationConfig = field(default_factory=RepresentationConfig)
    protocol: ProtocolConfig = field(default_factory=ProtocolConfig)
    models: ModelsConfig = field(default_factory=ModelsConfig)
    metrics: MetricsConfig = field(default_factory=MetricsConfig)
    efficiency: EfficiencyConfig = field(default_factory=EfficiencyConfig)
    output: OutputConfig = field(default_factory=OutputConfig)
    source_path: Optional[str] = None

    # ------------------------------------------------------------------ helpers
    @property
    def stride(self) -> int:
        return int(self.protocol.stride or self.protocol.horizon)

    @property
    def is_event(self) -> bool:
        return self.representation.kind == "event"

    @property
    def evaluation_steps(self) -> str:
        mode = self.representation.evaluation_steps
        if mode == "auto":
            return "all" if self.is_event else "change"
        return mode

    @property
    def stratify(self) -> Optional[bool]:
        value = self.protocol.stratify_by_scenario
        if isinstance(value, str) and value.lower() == "auto":
            return None
        return bool(value)

    @property
    def keras_models(self) -> List[str]:
        return [m for m in self.models.include if m in KERAS_MODELS]

    @property
    def nf_models(self) -> List[str]:
        return [m for m in self.models.include if m in NF_MODELS]

    @property
    def search_design_version(self) -> str:
        if self.output.search_design_version:
            return self.output.search_design_version
        k, n = self.models.keras, self.models.neuralforecast
        return (f"{self.representation.kind}-v1_trials{k.trials}-{n.trials}"
                f"_nf{n.max_steps}_keras{k.tuning_epochs}")

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)

    def copy(self) -> "FrameworkConfig":
        return copy.deepcopy(self)

    def validate(self) -> None:
        if self.representation.kind not in ("event", "time"):
            raise ValueError("representation.kind must be 'event' or 'time'")
        if self.representation.evaluation_steps not in ("auto", "all", "change"):
            raise ValueError("representation.evaluation_steps must be auto|all|change")
        if self.data.duplicate_policy not in ("first", "last"):
            raise ValueError("data.duplicate_policy must be 'first' or 'last'")
        if self.protocol.lookback < 1 or self.protocol.horizon < 1:
            raise ValueError("lookback and horizon must be positive")
        if self.stride != self.protocol.horizon:
            raise ValueError("The block protocol requires stride == horizon (non-overlapping blocks)")
        if self.protocol.evaluation_mode not in ("development", "final"):
            raise ValueError("protocol.evaluation_mode must be development|final")
        if not (0 < self.protocol.validation_fraction < 1):
            raise ValueError("protocol.validation_fraction must be in (0, 1)")
        unknown = [m for m in self.models.include if m not in ALL_MODELS]
        if unknown:
            raise ValueError(f"Unknown models {unknown}; choose from {ALL_MODELS}")
        if self.models.tcna_variant not in TCNA_VARIANTS:
            raise ValueError(f"models.tcna_variant must be one of {TCNA_VARIANTS}")
        if not self.data.train:
            raise ValueError("data.train must list at least one simulation output file")
        if not self.data.test and self.data.test_fraction <= 0:
            raise ValueError("Provide data.test files or a positive data.test_fraction")
        if not self.is_event:
            delta_t = self.representation.delta_t
            if not (isinstance(delta_t, str) and delta_t == "auto"):
                validate_delta_t(delta_t)
        if not self.data.columns.target:
            raise ValueError("data.columns.target must name the target column of the simulation output")
        if not self.data.columns.static:
            raise ValueError("data.columns.static must list at least one static covariate")


def validate_delta_t(value) -> int:
    """Delta t is a natural number (paper, Table 'Notation'): return it as int or raise."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"representation.delta_t must be a positive integer or 'auto', got {value!r}") from None
    if not (number >= 1 and number == int(number)):
        raise ValueError(f"representation.delta_t must be a positive integer (Delta t in N), got {value!r}")
    return int(number)


# ---------------------------------------------------------------------- loading
_RENAMED_KEYS = {("representation", "delta"): "delta_t"}   # keys of version 0.x configs


def _from_dict(cls, data):
    """Recursively build a dataclass from a (possibly partial) dictionary."""
    if data is None:
        return cls()
    if not isinstance(data, dict):
        raise TypeError(f"Expected a mapping for {cls.__name__}, got {type(data).__name__}")
    kwargs = {}
    fields = {f.name: f for f in dataclasses.fields(cls)}
    for key, value in data.items():
        if key not in fields:
            raise KeyError(f"Unknown config key '{key}' for {cls.__name__}. Known: {sorted(fields)}")
        f = fields[key]
        if dataclasses.is_dataclass(f.type) if isinstance(f.type, type) else False:
            kwargs[key] = _from_dict(f.type, value)
        elif f.type in (ColumnsConfig, DataConfig, RepresentationConfig, ProtocolConfig,
                        KerasConfig, NeuralForecastConfig, ModelsConfig, MetricsConfig,
                        EfficiencyConfig, OutputConfig):
            kwargs[key] = _from_dict(f.type, value)
        else:
            kwargs[key] = value
    return cls(**kwargs)


_NESTED = {
    "data": DataConfig, "representation": RepresentationConfig, "protocol": ProtocolConfig,
    "models": ModelsConfig, "metrics": MetricsConfig, "efficiency": EfficiencyConfig,
    "output": OutputConfig,
}
_NESTED_INNER = {
    ("data", "columns"): ColumnsConfig,
    ("models", "keras"): KerasConfig,
    ("models", "neuralforecast"): NeuralForecastConfig,
}


def config_from_dict(data: Dict[str, Any]) -> FrameworkConfig:
    data = copy.deepcopy(data or {})
    kwargs = {}
    for key, value in data.items():
        if key in _NESTED:
            sub = dict(value or {})
            for (outer, old), new in _RENAMED_KEYS.items():
                if outer == key and old in sub:
                    sub.setdefault(new, sub.pop(old))
            for (outer, inner), inner_cls in _NESTED_INNER.items():
                if outer == key and inner in sub:
                    sub[inner] = _from_dict(inner_cls, sub[inner])
            kwargs[key] = _from_dict(_NESTED[key], sub)
        elif key in ("name", "source_path"):
            kwargs[key] = value
        else:
            raise KeyError(f"Unknown top-level config key '{key}'")
    cfg = FrameworkConfig(**kwargs)
    return cfg


def load_config(path) -> FrameworkConfig:
    path = Path(path)
    with open(path) as stream:
        data = yaml.safe_load(stream) or {}
    cfg = config_from_dict(data)
    cfg.source_path = str(path.resolve())
    # Relative data paths are resolved against the config file's directory first,
    # then against the working directory, so configs work from any machine and folder.
    base = path.resolve().parent
    for attr in ("train", "test"):
        setattr(cfg.data, attr, [resolve_data_path(item, base) for item in getattr(cfg.data, attr)])
    return cfg


def resolve_data_path(item: str, base: Path) -> str:
    """Absolute paths stay; a relative path or glob is taken relative to `base` (the
    config's folder) when it matches there, otherwise relative to the working directory."""
    candidate = Path(str(item)).expanduser()
    if candidate.is_absolute():
        return str(candidate)
    if glob.glob(str(base / candidate)):
        return str((base / candidate).resolve()) if not glob.has_magic(str(candidate)) else str(base / candidate)
    return str(candidate)


def _coerce(value: str):
    lowered = value.strip()
    if lowered.lower() in ("true", "false"):
        return lowered.lower() == "true"
    if lowered.lower() in ("null", "none"):
        return None
    try:
        if "." in lowered or "e" in lowered.lower():
            return float(lowered)
        return int(lowered)
    except ValueError:
        pass
    if "," in lowered:
        return [_coerce(part) for part in lowered.split(",") if part.strip()]
    return lowered


def apply_overrides(cfg: FrameworkConfig, overrides: Dict[str, Any]) -> FrameworkConfig:
    """Apply dotted-path overrides such as {'protocol.lookback': 20}."""
    cfg = cfg.copy()
    for dotted, value in overrides.items():
        if value is None:
            continue
        parts = dotted.split(".")
        target = cfg
        for part in parts[:-1]:
            if not hasattr(target, part):
                raise KeyError(f"Unknown config path '{dotted}'")
            target = getattr(target, part)
        leaf = parts[-1]
        if not hasattr(target, leaf):
            raise KeyError(f"Unknown config path '{dotted}'")
        if isinstance(value, str):
            value = _coerce(value)
        current = getattr(target, leaf)
        if isinstance(current, list) and not isinstance(value, list):
            value = [value]
        setattr(target, leaf, value)
    return cfg


def dump_config(cfg: FrameworkConfig, path) -> None:
    with open(path, "w") as stream:
        yaml.safe_dump(cfg.to_dict(), stream, sort_keys=False, default_flow_style=False)
