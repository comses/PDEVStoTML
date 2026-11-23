# Method: the paper's framework in code

devs-forecast implements the framework of the paper *A Multi-Model, Multi-Metric Deep Learning Framework for Parallel DEVS
Semiconductor Manufacturing Simulation* (SIMPAT 2026). This page maps each part of the paper to the code. It uses the
paper's notation throughout.

## Notation

| Symbol | Meaning | In the code |
|---|---|---|
| $\mathcal R$, $r$ | Simulation runs and one run | `data.columns.run`; the `run` column of every output |
| $\mathbf c_r$ | Static covariates of run $r$ | `data.columns.static`; `configuration_id` joins their values |
| $\mathcal R_{\mathrm{train}}, \mathcal R_{\mathrm{val}}, \mathcal R_{\mathrm{test}}$ | Training, validation and test runs, disjoint by configuration | `configuration_split_manifest.csv` |
| $y_r(t)$ | Logged target trajectory of run $r$ at simulation time $t$ | `data.columns.target`, `data.columns.time` |
| $\rho\in\{E,T\}$, $\mathcal D^\rho$ | Representation: discrete-event ($E$) or discrete-time ($T$), and its dataset | `representation.kind: event \| time` |
| $\Delta t \in \mathbb N$ | Duration of a time segment ($T$) | `representation.delta_t` (positive integer or `auto`) |
| $N_r$, $j$ | Number of steps of run $r$ and the step index | the `step` column, $j = 0,\ldots,N_r-1$ |
| $y_{r,j}$, $\mathbf y_r$ | Target value at step $j$ and the sequence of run $r$ | the `target` column of the sequences; `actual` in predictions |
| $t_{r,j}$ | Event time of step $j$ ($E$) | the `time` column ($k\,\Delta t$ for $T$) |
| $\delta t_{r,j} \in \mathbb R$ | Inter-event time $t_{r,j}-t_{r,j-1}$ ($E$) | `inter_event_times()`; reported by `devs-forecast inspect` |
| $L$, $H$ | Look-back length and horizon (block length), in steps | `protocol.lookback`, `protocol.horizon`; `-L`, `-H` |
| $\Omega^\rho$ | Evaluated $(L,H)$ settings | `devs-forecast sweep --lookbacks ... --horizons ...` |
| $N$ | Last observed step before a forecast block | the `last_observed_step` column of predictions |
| $i$ | Lead of $\hat y_{r,N+i}$, $i=1,\ldots,H$ | the `lead` column of predictions |
| $\mathcal W_s$ | Forecast blocks of the runs in $\mathcal R_s$ | `build_training_blocks()` (complete blocks only), `rolling_block_forecast()` |
| $\mathcal J_r$ | Evaluation steps of run $r$ | `representation.evaluation_steps: all \| change` |
| $d_{r,j}$, $\tilde d_{r,j}$, $\hat d_{r,j}$ | Residual, its standardized value, its prediction | `residual_scaled`, `residual_standardized`; model output |
| $\hat y_{r,j}$ | Forecast value | the `prediction` column |
| $\mathcal G^\rho_\theta$, $\theta^*$ | Forecasting model and its selected parameters | `ForecastModel` subclasses; `models/<Model>/` |
| $\mathcal M$, $m$ | Forecasting models | `models.include` (Naive is always added) |
| $\Phi_m$, $\phi_{m,k}$, $K_m$ | Hyperparameter combinations of model $m$ | `models/registry.py`; `models.search_spaces`; `trials` |
| $\mathcal A$, $a$, $S^\rho_a(m)$ | Accuracy measures and the mean test score of model $m$ | `metrics/suite.py`; `mean_<measure>` in `model_summary.csv` |
| $\rho_s$ | Spearman rank correlation between two model orderings | `measure_agreement_with_primary.csv`, report tables |

## Representations (paper Sections 2.3 and 2.4)

`devsforecast/data/representation.py`

* **Discrete-event, $E$.** When several rows share one timestamp, only the first is kept
  (the first-value rule, `data.duplicate_policy: first`; `last` keeps the last row). Then
  only the rows whose value differs from the previous kept row remain, plus the first row
  of each run. Step $j$ is the $j$-th change event. The event times $t_{r,j}$ are kept and
  passed to the models.
* **Discrete-time, $T$.** Simulation time is cut into time segments of duration $\Delta t$.
  Segment $k=\lfloor t/\Delta t\rfloor$ takes the first value logged in it. An empty
  segment repeats the previous value. Segments before the first logged value hold
  `data.initial_value`. The models receive no time inputs. The *change steps* are the first
  segment and the segments whose value differs from the previous segment.
* **Choosing $\Delta t$.** `delta_t: auto` uses the largest integer below the minimum
  inter-event time $\delta t$, as in the paper, so change events rarely share a segment. If
  that minimum is below 1, the 5th percentile is used instead.
  `devs-forecast inspect` prints, for each candidate $\Delta t$, how many change events
  would be lost. For MiniFab turnaround time the minimum is 32.39 min, so $\Delta t = 32$.

## Problem descriptions (paper Section 4.3)

| | Problem description 1 ($E$) | Problem description 2 ($T$) |
|---|---|---|
| One step | one change of the target | one time segment of duration $\Delta t$ |
| Inputs per look-back step | scaled value, scaled $\log(1+t)$, validity flag | scaled value, validity flag |
| Known future inputs | the event times of the block | none |
| Evaluation steps $\mathcal J_r$ | every step | the change steps |
| MASE scale | mean absolute one-step change over all training steps | mean absolute one-step change over the training change steps |
| MiniFab validation split | random over configurations | stratified by scenario |
| MiniFab settings $\Omega^\rho$ | $L\in\{5,10,15,20\}$, $H\in\{1,5,10\}$ | $L,H\in\{5,10,15,20\}$ |

Both problem descriptions share the static covariates $\mathbf c_r$, the residual target,
the forecast blocks and the configuration-disjoint test set.

## Forecast blocks and residual prediction (paper Sections 4.1 and 4.2)

`devsforecast/data/blocks.py`, `devsforecast/pipeline/rolling.py`

Each run is forecast in consecutive, non-overlapping blocks of $H$ steps. A block whose
last observed step is $N$ covers steps $N+1,\ldots,N+H$. Its look-back window is
$\mathbf y_{r,N-L+1,\ldots,N}$. In the first blocks of a run, look-back positions before
step 0 hold the initial value, and the validity channel `history_available` is 0 there. A
model outputs the $H$ standardized residuals of the block. The forecast values are then
rebuilt from the last observed value (Eq. 1):

$$\hat y_{r,N+i}=y_{r,N}+\sum_{\ell=1}^{i}\hat d_{r,N+\ell},\qquad i=1,\ldots,H.$$

Every block starts again from observed values, never from earlier forecasts. Training uses
complete blocks only. The evaluation also predicts the shorter last block of a run, so
every step is forecast exactly once. Inference has a second, open-loop mode
(`devs-forecast infer --mode recursive`): it seeds the look-back window with the first $L$
observed steps and then feeds the model its own forecasts.

## Scaling (Algorithm 1, line 3)

`devsforecast/data/scaling.py`

Everything is fitted on $\mathcal R_{\mathrm{train}}$ only:

* min-max scaling of the target;
* standard scaling of $\log(1+t)$ ($E$ only) and of the static covariates;
* the mean and standard deviation of the scaled one-step residual, which give
  $\tilde d_{r,j}$;
* the two MASE scales and the MAPE floor (1% of the training range).

All of these are stored in `preprocessors.json`, which is plain JSON with no pickles, so a
trained run can be used on any machine and with any scikit-learn version.

## Models (paper Section 4.4)

| Model | Library | Module |
|---|---|---|
| Naive (persistence: every lead repeats $y_{r,N}$) | - | `models/naive.py` |
| TCNA (TCN encoder, multi-head attention, gate, TCN decoder) | Keras, keras-tcn | `models/keras_models.py` |
| TCN, LSTM | Keras, keras-tcn | `models/keras_models.py` |
| TFT, Autoformer, FEDformer, N-BEATSx | NeuralForecast | `models/nf_models.py` |

All models are trained with the MAE loss $\mathcal L$ on the standardized residuals. The
Keras models get the past window, the static covariates and, for $E$, the known future
event times of the block. TFT and N-BEATSx get the scaled value and the validity flag as
historical inputs, and the static covariates natively. Autoformer and FEDformer accept
neither, so they get the static covariates (and, for $E$, the event times) as known future
inputs. The paper reports this asymmetry.

## Training, selection and evaluation (Algorithm 1)

`devsforecast/pipeline/train.py`, `devsforecast/pipeline/tuning.py`

For every model $m$, each candidate $\phi_{m,k}\in\Phi_m$ is trained on $\mathcal W_{\mathrm{train}}$
and forecast on $\mathcal R_{\mathrm{val}}$ with rolling blocks. Candidates are compared by
their mean per-configuration MASE.

* **Keras candidates** must stay within the parameter budget (75,000). They use early
  stopping on the validation loss.
* **Selected candidate.** It is retrained under the final rule. For Keras models this means
  more epochs, longer patience and learning-rate reduction on plateau. NeuralForecast
  models train for a fixed number of optimizer steps.

The selected models forecast $\mathcal R_{\mathrm{test}}$. They are scored on $\mathcal J_r$
per test configuration, and the scores are averaged with equal weight for each
configuration.

## Accuracy measures (paper Section 4.5 and Appendix C)

`devsforecast/metrics/suite.py`: 20 measures in five groups.

| Group | Measures |
|---|---|
| Point accuracy | MAE, MASE (primary), MSE, MAPE (floored), WAPE, $R^2$ |
| Accumulated error | IAE, ISE, ITAE (position-weighted) |
| Shape and alignment | DTW, slope MSE, slope MAE, lag, maximum cross-correlation |
| Peaks and transitions | peak value error, peak time error, transition count error, average transition time error |
| Frequency | FFT MSE, FFT MAE |

Each run also measures efficiency: parameter count, artifact size, latency per prediction,
and batch latency for the Keras models. The report adds the following, as in the paper's
results sections:

* model rankings and their Spearman agreement $\rho_s$ with MASE;
* winner agreement between measures;
* radar profiles over MASE, ITAE, DTW and slope MAE;
* a metric validity audit;
* accuracy-cost Pareto fronts.
