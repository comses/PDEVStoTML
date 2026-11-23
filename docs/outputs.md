# Outputs

## Training run directory

`devs-forecast train` writes everything about one run to
`<output.root>/<name>/<run id>/`. The run id has the form
`<target>_<event|time>[_dt<Δt>]_L<L>_H<H>_seed<seed>_<tag>_<epoch>`. The run also appends
one line to `<output.root>/RUNS_INDEX.csv`.

| File | Content |
|---|---|
| `best_model_summary.txt` | the result in a few lines: start here |
| `run_manifest.json` | resolved config, data hashes, split sizes, preprocessor summary, models, library versions, timing |
| `protocol_lock.json` | the protocol and its hash |
| `config.yaml` | the resolved configuration |
| `preprocessors.json` | scalers, MASE scales, representation and $(L, H)$, as plain JSON; needed by `infer` |
| `models/<Model>/` | the trained model (`*.keras` or a NeuralForecast folder) and `model_config.json` |
| `configuration_split_manifest.csv` | the split of every configuration (train / validation / test) |
| `sequence_run_stats.csv` | per run: raw rows, steps, and for `time` the repeated and lost change events |
| `hyperparameter_tuning_results.csv` | every candidate $\phi_{m,k}$ with its validation MASE, size and selection flag |
| `predictions_test.csv` | every test step and model (columns below) |
| `metrics_per_configuration.csv` | the 20 measures per model and test configuration on $\mathcal J_r$ |
| `metrics_per_scenario.csv`, `scenario_reports/` | the measures per scenario |
| `metrics_per_lead.csv` | point measures by lead $i$ |
| `model_summary.csv` | mean $S_a(m)$ and median of every measure per model |
| `weighted_summary.csv` | point-weighted and magnitude-aware summaries |
| `metric_rankings.csv`, `metric_winners.csv`, `model_ranks.csv` | rankings under every measure |
| `measure_agreement_with_primary.csv` | Spearman $\rho_s$ of every measure's model ordering with MASE |
| `radar_scores.csv` | normalised profile over MASE, ITAE, DTW and slope MAE |
| `efficiency_metrics.csv`, `controlled_batch_latency.csv`, `accuracy_efficiency_summary.csv` | size, latency and the accuracy-cost Pareto front |
| `*_all_steps.csv`, `window_activity_disclosure.csv` | `time` only: scores on all time segments, and how many change events $L$ and $H$ span |
| `training_histories/`, `logs/`, `plots/`, `train.log` | learning curves, trainer logs, figures, the log |

### `predictions_test.csv`

| Column | Meaning |
|---|---|
| `run`, `configuration_id`, `scenario` | run $r$, its static covariates, its scenario |
| `step` | step index $j$ (change-event index for `event`, time-segment index $k$ for `time`) |
| `time` | event time $t_{r,j}$ (`event`) or $k\,\Delta t$ (`time`) |
| `actual` | observed value $y_{r,j}$ |
| `is_change_step` | whether step $j$ is a change step |
| `last_observed_step` | $N$, the last observed step of the block that forecast step $j$ |
| `lead` | $i = j - N$, between 1 and $H$ |
| `model` | model $m$ |
| `prediction` | forecast $\hat y_{r,j}$ |

## Inference output

`devs-forecast infer --run-dir RUN --input FILE...` writes to
`RUN/inference/<timestamp>[_<tag>]/`, or to `--output`. The folder holds:

* `predictions.csv`, with the same columns as above;
* the measures and summaries;
* `plots/`, `inference.log` and `inference_manifest.json`.

The manifest flags any input configurations that were also used to fit the run. Scores are
computed whenever the input files contain the target column.

## Report

`devs-forecast report --runs-root ROOT` collects every complete run under `ROOT`. It
writes `ROOT/report/` with one folder per target and representation:

* means per model;
* the primary measure by setting and by scenario;
* ranks, Spearman agreement, winner agreement, radar scores and the metric validity audit;
* efficiency medians and the Pareto front;
* booktabs LaTeX tables and figures.

`ROOT/report/README.md` explains every file.
