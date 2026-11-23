# Input data format

devs-forecast reads the output of any simulation that logs a numeric performance target
over simulation time. Each file is a table with one row per logged value. The supported
formats are `.csv`, compressed CSV (`.csv.gz`, `.csv.bz2`, `.csv.zip`, `.csv.xz`) and
Parquet (`.parquet`, which needs `pip install "devs-forecast[parquet]"`).

| Column (config key) | Required | Meaning |
|---|---|---|
| `data.columns.time` | yes | simulation time $t$ (any unit; $\Delta t$ is in the same unit) |
| `data.columns.target` | yes | the logged target $y_r(t)$, e.g. throughput |
| `data.columns.static` | yes | one or more static covariates $\mathbf c_r$, constant within a run (numeric) |
| `data.columns.run` | no | run identifier $r$; without it, runs are identified by their static covariates |
| `data.columns.scenario` | no | scenario label; enables the stratified validation split and per-scenario tables |

Other columns are ignored.

## How the rows are read

* **Row order.** Rows may come in any order. They are sorted by run and time, and rows that
  share one timestamp keep their file order. `data.duplicate_policy` decides which of those
  rows counts: `first` (the paper's rule) or `last`.
* **Repeated rows.** Repeated values are expected. A DEVS transducer typically logs the
  current value at every internal event, so the discrete-event representation keeps only
  the changes.
* **Non-numeric values.** Rows whose time or target is not numeric are dropped and counted
  in the run manifest. MiniFab, for example, leaves throughput empty before the first
  completion.
* **Static covariates.** These must be constant within a run. The framework checks this.
* **Initial value.** `data.initial_value` is the value of the empty system, $y_{r,0}$. It
  fills the time segments before the first logged value and the padded look-back positions.

Several files can be listed under `data.train` and `data.test`, and globs are allowed. If
there is no separate test file, set `data.test: []` and a positive `data.test_fraction`.
That share of the configurations is then held out as the test set
(`configs/templates/single_file.yaml`).

Configurations are compared by their static covariates. Train and test files must not
share a configuration: the framework refuses to run if they do, since that would leak test
information.

## Example (MiniFab)

```
time,throughput,pa,pb,tw,lotSize,repairType,sine,ramp,sourceTopFolder,sourceRunFolder
0.0,0.0,72,45,27,144,0,0,1,Ramp,vpendya2_8S_pa72_pb45_tw27_1775294492
...
```

```yaml
data:
  columns:
    time: time
    target: throughput
    run: sourceRunFolder
    scenario: sourceTopFolder
    static: [pa, pb, tw, lotSize, repairType, sine, ramp]
```

## Checking a new dataset

```bash
devs-forecast inspect --input my_output.csv --target throughput --run run_id --static param_a,param_b
```

This prints the following:

* the runs, configurations and scenarios;
* the change events under the first-value and last-value rules;
* the inter-event times $\delta t$;
* the recommended $\Delta t$;
* for each candidate $\Delta t$, how many steps it gives and how many change events it loses.
