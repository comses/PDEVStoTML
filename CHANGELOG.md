# Changelog

## 1.0.0 (2026-11-23)

First public release, renamed from the internal `mtf` (minifab-temporal-framework) package.

### Added
* Package `devsforecast` with the `devs-forecast` command (`info`, `inspect`, `train`, `infer`, `sweep`, `report`).
* Four MiniFab sample output files (`data/minifab/sample/`) and configs for them.
* Four pretrained MiniFab model sets for L = 20, H = 10 (`pretrained/minifab/`), converted from the paper's
  notebook runs and verified against them.
* `last_observed_step` (N) and `lead` (i) columns in every prediction file.
* `--device auto|cpu|gpu`; compressed CSV and Parquet input; pytest suite and CI.

### Changed
* Runs on any machine: no cluster paths or pinned interpreter. Preprocessors are stored as JSON instead of
  pickles. Data paths are resolved against the config file. NeuralForecast checkpoints trained on a GPU
  load on a CPU.
* The configuration is generic: the target and static columns must be named, and MiniFab is one example.
* Paper notation throughout: time segments of duration `delta_t` (Delta t, a natural number) instead of a
  "grid" of width `delta`; `step` instead of `row_index`; run ids `..._dt32_L20_H10_...`;
  `sweep` instead of `grid`.

### Compatibility
* Configs with `representation.delta` still load (read as `delta_t`).
