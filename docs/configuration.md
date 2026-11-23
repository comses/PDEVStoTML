# Configuration reference

A run is described by one YAML file. Every key has a default, so a file only states what
differs. Any key can be overridden on the command line with
`--set section.key=value` (repeatable). The most common keys also have their own flags,
listed below.

**Paths.** Data paths and globs are resolved against the config file's folder first, then
against the working directory, so the same config works from any folder and any machine.
`output.root` is relative to the working directory.

## `data`

| Key | Default | Meaning |
|---|---|---|
| `train` | `[]` | training output files or globs (`.csv`, `.csv.gz`, `.parquet`, ...) |
| `test` | `[]` | test output files or globs; empty together with `test_fraction > 0` holds out configurations instead |
| `test_fraction` | `0.0` | share of configurations held out as the test set when `test` is empty |
| `columns.time` | `time` | simulation time $t$ |
| `columns.target` | (required) | target $y_r(t)$; flag `--target` |
| `columns.run` | `null` | run identifier $r$ |
| `columns.scenario` | `null` | scenario label |
| `columns.static` | (required) | static covariates $\mathbf c_r$ |
| `duplicate_policy` | `first` | `first` or `last` row at a shared timestamp |
| `initial_value` | `0.0` | value of the empty system $y_{r,0}$ |
| `target_label` | `null` | axis label in figures |
| `known_development_test_sha256` | `[]` | `final` mode refuses test files with these hashes |

## `representation`

| Key | Default | Meaning |
|---|---|---|
| `kind` | `event` | `event` ($\rho=E$, Problem description 1) or `time` ($\rho=T$, Problem description 2); flag `--representation` |
| `delta_t` | `auto` | time-segment duration $\Delta t$, a positive integer, or `auto`; flag `--delta-t` |
| `evaluation_steps` | `auto` | evaluation steps $\mathcal J_r$: `all`, `change`, or `auto` (`all` for `event`, `change` for `time`) |

## `protocol`

| Key | Default | Meaning |
|---|---|---|
| `lookback` | `10` | $L$; flag `-L/--lookback` |
| `horizon` | `5` | $H$; flag `-H/--horizon` |
| `stride` | `null` | must equal $H$ (non-overlapping blocks) |
| `seed` | `42` | model seed; flag `--seed` |
| `split_seed` | `42` | seed of the configuration split |
| `validation_fraction` | `0.2` | share of training configurations used for validation |
| `stratify_by_scenario` | `auto` | `true`, `false`, or `auto` (stratify when a scenario column exists) |
| `evaluation_mode` | `development` | `development`, or `final` (refuses previously inspected test files); flag `--evaluation-mode` |

## `models`

| Key | Default | Meaning |
|---|---|---|
| `include` | all seven | subset of `TCNA, TCN, LSTM, TFT, Autoformer, FEDformer, NBEATSx`; Naive is always added; flag `--models` |
| `tcna_variant` | `full` | `full`, `tcn_attention`, `tcn_gate` or `tcn_only` (ablations) |
| `keras.parameter_budget` | `75000` | candidates above this size are skipped |
| `keras.trials` | `6` | number of candidates $K_m$ per Keras model |
| `keras.tuning_epochs`, `keras.tuning_patience` | `45`, `8` | candidate training |
| `keras.final_epochs`, `keras.final_patience` | `75`, `12` | retraining of the selected candidate |
| `keras.batch_size`, `keras.clipnorm`, `keras.reduce_lr_*`, `keras.min_lr` | see `config.py` | optimiser settings |
| `neuralforecast.max_steps` | `700` | optimiser steps per candidate (the paper uses 2000 for `time`) |
| `neuralforecast.trials` | `6` | number of candidates $K_m$ per NeuralForecast model |
| `neuralforecast.*batch_size`, `val_check_steps`, `num_lr_decays` | see `config.py` | trainer settings |
| `search_spaces.<Model>` | paper's $\Phi_m$ | list of candidate dictionaries replacing a model's search space |

## `metrics`, `efficiency`, `output`

| Key | Default | Meaning |
|---|---|---|
| `metrics.primary` | `mase` | selection and ranking measure |
| `metrics.mape_floor_fraction` | `0.01` | MAPE denominator floor as a share of the training range |
| `metrics.transition_threshold_ratio` | `0.05` | threshold for the transition measures |
| `efficiency.enabled` | `true` | latency benchmark; flag `--no-efficiency` |
| `efficiency.latency_batch_sizes` | `[1, 16, 32, 128]` | batch sizes of the controlled latency benchmark |
| `output.root` | `outputs` | folder that receives `<name>/<run id>/`; flag `--output-root` |
| `output.tag` | `primary` | label in the run id; flag `--tag` |
| `output.plots` | `true` | figures; flag `--no-plots` |

## Global options

| Option | Meaning |
|---|---|
| `devs-forecast --device auto\|cpu\|gpu` | compute device; `auto` uses a GPU when one is visible. The `DEVS_FORECAST_DEVICE` environment variable sets the same thing |
| `CUDA_VISIBLE_DEVICES` | which GPUs TensorFlow and PyTorch may use |

## Configs of version 0.x

Files written for the earlier `mtf` package still load: the key `representation.delta` is
read as `representation.delta_t`.
