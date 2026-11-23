# Pretrained models

Each folder is a complete run directory. `devs-forecast infer` uses it like a run you
trained yourself:

```bash
devs-forecast infer --run-dir pretrained/minifab/event_throughput_L20_H10 \
  --input data/minifab/sample/testing/throughput.csv.gz
```

## MiniFab, L = 20, H = 10

These are the models of the SIMPAT 2026 paper for $L=20$, $H=10$, the setting of the
paper's trajectory figures. Each set has the seven selected models (TCNA, TCN, LSTM, TFT,
Autoformer, FEDformer, N-BEATSx) and the Naive baseline. They were trained on the 108
MiniFab training runs with the paper's protocol: six candidates per model, a
75,000-parameter Keras budget and model seed 42. The validation runs were chosen as
follows:

* discrete-event sets: a random 22 of the 108 training configurations;
* discrete-time sets: 24 of the 108 configurations, stratified by scenario.

| Set | Problem description | Target | Mean MASE on the 36 test configurations |
|---|---|---|---|
| `event_throughput_L20_H10` | 1 (discrete-event) | throughput | TCN 1.422, FEDformer 1.528, LSTM 1.533, TCNA 1.551, TFT 1.814, Autoformer 2.037, N-BEATSx 2.296, Naive 5.017 |
| `event_turnaround_time_L20_H10` | 1 (discrete-event) | turnaround time | LSTM 0.502, TCN 0.824, TCNA 4.129, N-BEATSx 5.915, TFT 6.188, Naive 8.727, Autoformer 8.929, FEDformer 9.144 |
| `time_throughput_dt32_L20_H10` | 2 (discrete-time, $\Delta t=32$) | throughput | N-BEATSx 1.466, FEDformer 1.568, Autoformer 1.607, TFT 1.677, LSTM 1.678, TCNA 1.678, TCN 1.678, Naive 1.678 |
| `time_turnaround_time_dt32_L20_H10` | 2 (discrete-time, $\Delta t=32$) | turnaround time | FEDformer 2.386, N-BEATSx 2.401, TFT 2.433, TCN 2.446, Naive 2.446, LSTM 2.446, TCNA 2.446, Autoformer 2.864 |

For the discrete-time sets, MASE is computed at the change steps with the change-step
scale, as in the paper. `model_summary_all_steps.csv` gives the scores on all time
segments.

### Contents of a set

* `preprocessors.json`: scalers and MASE scales, as plain JSON.
* `models/<Model>/`:
  * Keras models: a `.keras` file;
  * NeuralForecast models: an `nf_<model>/` folder with the checkpoint;
  * every model: a `model_config.json` holding the selected hyperparameters.
* `run_manifest.json`, `protocol_lock.json`, `config.yaml`: the protocol, the data hashes
  and the configuration.
* `configuration_split_manifest.csv`, `hyperparameter_tuning_results.csv`: the split and
  every tuning candidate.
* `model_summary.csv`, `metrics_per_configuration.csv`, `metrics_per_scenario.csv`,
  rankings: the test scores.
* `verification.json`: the checks below.

## How the sets were made and checked

The paper's experiments ran in Jupyter notebooks on a GPU.
[`scripts/import_notebook_run.py`](../scripts/import_notebook_run.py) converted each
notebook run. It first rebuilt the sequences from the full MiniFab logs with devs-forecast
and checked them against the notebook:

* the training and test files have the notebook's SHA-256 (discrete-event sets);
* the configuration split covers exactly the configurations of the sequences;
* re-fitting the scalers on the notebook's training configurations gives the notebook's
  scalers (largest relative difference 1.3e-16);
* every observed value of every test step equals the notebook's.

It then stored the models in a portable form:

* the notebook's scalers are used as they are;
* the NeuralForecast models are re-saved with devs-forecast's column names and without
  the training machine's logger and callbacks.

Finally, it forecast the full test set on a CPU with every model and compared the result
with the notebook's own test results:

| Check | Result |
|---|---|
| mean MASE, every model except Autoformer | within 0.03% of the notebook |
| mean MASE, Autoformer | within 0.7% |
| single forecasts, every model except Autoformer | within 0.2% of the training range |
| single forecasts, Autoformer | some differ by up to 11% of the range |

The differences come from float32 arithmetic on a CPU instead of a GPU. Autoformer is the
most sensitive: its auto-correlation picks the top-k delays, a discrete choice that a
rounding difference can flip.

`tests/test_pretrained.py` loads every set, forecasts the four sample test runs and
compares each configuration's MASE with the stored score. These runs belong to the full
test set, and the rolling forecast of a run does not depend on the other runs, so the
scores must agree.

## Your own pretrained sets

Any training run directory can be shared the same way. Copy the folder; it contains
everything `infer` needs and no absolute paths are required. `predictions_test.csv`,
`plots/` and `logs/` can be left out to save space.
