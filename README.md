# DEVS-Forecast

**Multi-model, multi-metric forecasting of discrete-event simulation trajectories.**

[![tests](https://github.com/comses/PDEVStoTML/actions/workflows/tests.yml/badge.svg)](https://github.com/comses/PDEVStoTML/actions/workflows/tests.yml)
![python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-blue)
[![license](https://img.shields.io/badge/license-GPL--3.0-blue)](LICENSE)

DEVS-Forecast learns from the output of a discrete-event simulation. 
It compares several ML models across multiple accuracy measures, model size, and latency, all on different configurations of a simulation run.
Given the logged trajectory of a target (e.g., throughput, turnaround time, a queue length, ...), it predicts the next values of a simulation trajectory.

![Discrete-event throughput forecasts of the pretrained models on a MiniFab run](docs/images/forecast_example.png)

*Pretrained TCN and TFT forecasts of the throughput of a MiniFab run
(P_a=72, P_b=45, T_w=27, ramp arrivals). Dashed lines mark the forecast blocks
($L=20$, $H=10$); each block starts from the last observed value.*

Any simulation that logs a numeric target over simulation time can be used: the columns are configurable in a YAML file. 
Intel's MiniFab semiconductor fab is used as the framework testbed. 
The repository consists of four sample data files and pretrained models for Intel's MiniFab PDEVS simulation model.

## What it does

**1. Prepare the data**

```mermaid
flowchart LR
    A["Simulation output<br/>(CSV / Parquet, one or more runs)"] --> B["YAML config<br/>target, run, time and parameter columns"]
    B --> C{"Representation"}
    C -- "discrete-event" --> D["One step per change of the target<br/>event times kept as inputs"]
    C -- "discrete-time" --> E["Fixed time segments<br/>of length Δt"]
    D --> F["Split runs by configuration<br/>train / validation / test"]
    E --> F
```

**2. Train, evaluate and forecast**

```mermaid
flowchart LR
    subgraph TRAIN["Training mode"]
        direction LR
        G["Look-back window of L steps<br/>→ forecast block of H steps"] --> H["Train and tune forecasting models<br/>deep learning models + Naive baseline"]
        H --> I["Evaluate on different configuration runs<br/>accuracy measures, model size, latency"]
        I --> J["Reports and model rankings"]
    end

    subgraph INFER["Inference mode"]
        direction LR
        K["New simulation output"] --> L["Saved model set"]
        L --> M["Forecasts of the target"]
    end

    H -. "saves" .-> L
```

* **Two representations** of every run $r$:
  * **Discrete-event ($E$)**: one step per change of the target, keeping the event times
    $t_{r,j}$ (*Problem description 1*).
  * **Discrete-time ($T$)**: time segments of duration $\Delta t\in\mathbb N$, evaluated
    at the change steps (*Problem description 2*).
* **Residual block forecasting.** From the $L$ observed values before a block, a model
  predicts the $H$ residuals $\hat d_{r,N+1},\ldots,\hat d_{r,N+H}$ after the last observed
  step $N$. The values are rebuilt as
  $\hat y_{r,N+i}=y_{r,N}+\sum_{\ell\le i}\hat d_{r,N+\ell}$, and every block starts again
  from observed values.
* **Models.**
  * Keras: TCNA (TCN with multi-head attention), TCN and LSTM.
  * NeuralForecast: TFT, Autoformer, FEDformer and N-BEATSx.
  * A persistence baseline, Naive.
  * Each model is tuned over its hyperparameter set $\Phi_m$ on validation runs.
* **Evaluation.** Test runs are disjoint by configuration. The 20 measures cover point
  accuracy, accumulated error, shape and alignment, peaks and transitions, and frequency.
  Parameter count and inference latency are measured too.
* **Two modes.**
  * **Training mode:** Algorithm 1 for one $(L,H)$ setting, or a sweep over $\Omega^\rho$.
  * **Inference mode:** trained models forecast new simulation output files.

[docs/method.md](docs/method.md) maps every symbol and step of the paper to the code.

## Installation

Requires Python 3.10, 3.11 or 3.12 on Linux, macOS or Windows. A GPU is optional.

```bash
git clone https://github.com/comses/PDEVStoTML.git
cd PDEVStoTML
python -m venv .venv
source .venv/bin/activate              # Windows: .venv\Scripts\activate
pip install -e ".[all,dev]"            # everything: Keras and NeuralForecast models, tests
devs-forecast info                     # versions, devices and available models
```

| Install | Gives |
|---|---|
| `pip install -e .` | data layer, representations, measures, Naive baseline, reports (no deep learning) |
| `pip install -e ".[keras]"` | + TCNA, TCN, LSTM (TensorFlow 2.16–2.18, keras-tcn) |
| `pip install -e ".[neuralforecast]"` | + TFT, Autoformer, FEDformer, N-BEATSx (PyTorch, NeuralForecast) |
| `pip install -e ".[all]"` | all models |

To reproduce the paper's environment exactly, use
`pip install -r requirements-paper.txt` (pinned versions) or
`conda env create -f environment.yml`. Notes:

* **GPU.** A GPU is used automatically when TensorFlow or PyTorch sees one. Force the CPU
  with `devs-forecast --device cpu ...`.
* **macOS on Apple silicon.** PyTorch can use the GPU there through MPS. If NeuralForecast
  has trouble with MPS, pass `--device cpu`.
* **keras-tcn.** The extras pin keras-tcn 3.5.6. Its TCN layer is identical to that of 3.5.7,
  which the paper used, but the 3.5.7 wheel declares a macOS-only dependency and cannot be
  installed with pip on Linux or Windows.

## Quick start with the MiniFab sample (about 5 minutes on a laptop CPU)

```bash
# 1. describe the sample output and the recommended time-segment duration
devs-forecast inspect --config configs/minifab/sample/time_turnaround_time.yaml \
  --input data/minifab/sample/training/turnaround_time.csv.gz

# 2. training mode: all models with tiny budgets on the 4 sample training runs
devs-forecast train --config configs/minifab/sample/event_throughput.yaml

# 3. inference mode: the paper's pretrained models on the 4 held-out sample runs
devs-forecast infer --run-dir pretrained/minifab/event_throughput_L20_H10 \
  --input data/minifab/sample/testing/throughput.csv.gz --output outputs/infer_event_throughput

# 4. cross-run report over everything trained so far
devs-forecast report --runs-root outputs
```

Step 2 checks the installation. Its scores come from a few training epochs and are not
paper results. Step 3 runs the paper's models: for every sample configuration, the MASE in
`outputs/infer_event_throughput/metrics_per_configuration.csv` matches the score stored
for the full test set, up to float rounding. Open `best_model_summary.txt` or
`model_summary.csv` in any output folder first.

## Using your own simulation

1. Export the simulation log as CSV, compressed CSV or Parquet, with one row per logged
   value. It needs a time column, the target, the static covariates of the run (the
   parameters you vary) and optionally a run id and a scenario label. See
   [docs/data_format.md](docs/data_format.md).
2. Copy [configs/templates/train_test_files.yaml](configs/templates/train_test_files.yaml)
   (or `single_file.yaml` if you have no separate test file). Set the paths and the column
   names.
3. Check the parsing and choose $\Delta t$:
   `devs-forecast inspect --config my.yaml --input my_output.csv`.
4. Train with a small budget first:
   `devs-forecast train --config my.yaml --set models.keras.trials=1 --set models.neuralforecast.max_steps=50`.
5. Train with the full budget, sweep over $(L,H)$, and build the report:
   ```bash
   devs-forecast sweep --config my.yaml --lookbacks 5,10,20 --horizons 1,5,10
   devs-forecast report --runs-root outputs
   ```
6. Forecast new output files with the trained models:
   `devs-forecast infer --run-dir outputs/<name>/<run id> --input new_output.csv`.

All keys and flags are listed in [docs/configuration.md](docs/configuration.md), and every
output file in [docs/outputs.md](docs/outputs.md).

### From Python

```python
from devsforecast.config import load_config
from devsforecast.pipeline.infer import InferenceRunner
from devsforecast.pipeline.train import TrainRunner

cfg = load_config("configs/minifab/sample/event_throughput.yaml")
cfg.models.include = ["TCN", "TFT"]
cfg.protocol.lookback, cfg.protocol.horizon = 10, 5          # L, H
run_dir = TrainRunner(cfg).run()                             # training mode
out_dir = InferenceRunner(run_dir).run(["data/minifab/sample/testing/throughput.csv.gz"])  # inference mode
```

## Pretrained MiniFab models

[pretrained/minifab/](pretrained/minifab/) holds the models of the paper for $L=20$,
$H=10$, the setting of the paper's trajectory figures. The table gives the mean MASE on
the 36 held-out test configurations (lower is better).

| Set | Representation | Best model | Naive |
|---|---|---|---|
| `event_throughput_L20_H10` | discrete-event, TH | TCN 1.422 | 5.017 |
| `event_turnaround_time_L20_H10` | discrete-event, TA | LSTM 0.502 | 8.727 |
| `time_throughput_dt32_L20_H10` | discrete-time, $\Delta t=32$, TH | N-BEATSx 1.466 | 1.678 |
| `time_turnaround_time_dt32_L20_H10` | discrete-time, $\Delta t=32$, TA | FEDformer 2.386 | 2.446 |

The paper's notebooks trained these models on a GPU, and the models were converted with
[scripts/import_notebook_run.py](scripts/import_notebook_run.py). Every set has a
`verification.json` with the results of re-forecasting the full test set on a CPU:

* the data, the configuration split and the scalers are identical;
* the mean MASE of every model agrees with the notebooks within 0.03%;
* the exception is Autoformer, within 0.7%: its auto-correlation picks the top-k delays,
  a discrete choice that float rounding can flip.

See [pretrained/README.md](pretrained/README.md).

## Reproducing the paper

The full MiniFab logs (144 runs, about 384 MB) are not in the repository. Put them where
[data/README.md](data/README.md) says, then run both sweeps for each target:

```bash
devs-forecast sweep --config configs/minifab/event_throughput.yaml configs/minifab/event_turnaround_time.yaml \
  --lookbacks 5,10,15,20 --horizons 1,5,10                     # Omega^E
devs-forecast sweep --config configs/minifab/time_throughput.yaml configs/minifab/time_turnaround_time.yaml \
  --lookbacks 5,10,15,20 --horizons 5,10,15,20                 # Omega^T
devs-forecast report --runs-root outputs --filter tag=paper
```

* **Runtime.** One setting takes about one GPU-hour. On a cluster, submit each `sweep` (or
  each `train`) as a batch job; nothing in the code depends on the scheduler.
* **Seeds.** The paper uses one model seed (42). Repeat a run with `--seed` to measure
  seed variance.

## Repository layout

```
src/devsforecast/     the package (see docs/architecture.md)
configs/minifab/      the paper's protocols; configs/minifab/sample/ for the sample data
configs/templates/    starting points for your own simulation
data/minifab/sample/  four small MiniFab output files (training/testing × throughput/turnaround time)
pretrained/minifab/   pretrained model sets, usable with `devs-forecast infer`
scripts/              building the sample, importing notebook runs
docs/                 method, data format, configuration, outputs, architecture
tests/                pytest suite (synthetic data, the sample, the pretrained models)
```

## Tests

```bash
pytest -m "not slow"     # about 30 s, needs only the core install
pytest                   # also trains small deep models and checks the pretrained sets (several minutes)
```

The fast tests check the following on synthetic data and on the MiniFab sample:

* the representations against an independent re-derivation;
* the split, scaling, blocks, measures and DTW;
* the CLI;
* that run directories and configs keep working when moved to another folder or machine.

## Citation

If you use devs-forecast, please cite the paper (see [CITATION.cff](CITATION.cff)):

```bibtex
@article{pendyala2026multimodel,
  title   = {A Multi-Model, Multi-Metric Deep Learning Framework for Parallel {DEVS}
             Semiconductor Manufacturing Simulation},
  author  = {Pendyala, Vamsi Krishna and Sarjoughian, Hessam S. and Yellig, Edward J.},
  journal = {Simulation Modelling Practice and Theory},
  year    = {2026},
  note    = {Submitted}
}
```

## License

GNU General Public License v3.0 or later (GPL-3.0-or-later); see [LICENSE](LICENSE).

## Acknowledgements

Developed at the Arizona Center for Integrative Modeling and Simulation (ACIMS), Arizona State University. The MiniFab data come from a Parallel DEVS MiniFab model (H.S. Sarjouhian, F. Fallah, A. Saeidi, E. J. Yellig, 2023, “Transforming Discrete Event Models to Machine Learning Models”, Winter Simulation Conference, accepted, San Antonio, Texas, USA, December 10-13).
