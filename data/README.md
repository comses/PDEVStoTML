# Data

## MiniFab sample (in the repository)

`data/minifab/sample/` holds four small output files of the Parallel DEVS MiniFab model
used in the paper: training and testing logs for each of the two targets. Each file keeps
**every logged row of four runs**, copied byte for byte from the full logs.

| File | Runs | Rows |
|---|---|---|
| `training/throughput.csv.gz` | lot configurations $(P_a,P_b,T_w)$ = (78, 30, 12) and (90, 18, 36) × uniform and ramp arrivals, no repair | 46,138 |
| `training/turnaround_time.csv.gz` | the same runs | 46,138 |
| `testing/throughput.csv.gz` | the held-out lot configuration (72, 45, 27) × uniform, sinusoidal, ramp and sinusoidal-ramp arrivals, no repair | 49,238 |
| `testing/turnaround_time.csv.gz` | the same runs | 49,238 |

The test runs are the runs shown in the paper's trajectory figures. They are part of the
36-configuration test set the pretrained models were scored on, so the pretrained models
reproduce their stored per-configuration scores on them (`tests/test_pretrained.py`).

`manifest.json` records, for every file:

* the source file and its SHA-256;
* the selected runs and their row counts;
* the file's own SHA-256.

`scripts/make_minifab_sample.py` rebuilds the sample from the full logs.

### Columns

| Column | Meaning |
|---|---|
| `time` | simulation time (min) |
| `throughput` or `turnaroundTime` | the logged target: wafers/min or min; throughput is empty before the first completion |
| `pa`, `pb`, `tw` | wafers of product types A, B and test wafers in the lot |
| `lotSize` | $P_a+P_b+T_w$ |
| `repairType` | 0 no repair, 1 MTBF, 2 processing steps |
| `sine`, `ramp` | arrival-profile flags (uniform 0/0, sinusoidal 1/0, ramp 0/1, sinusoidal ramp 1/1) |
| `sourceTopFolder` | scenario: arrival profile and repair policy |
| `sourceRunFolder` | run id |

## Full MiniFab logs (not in the repository)

The paper uses 108 training runs (9 lot configurations × 12 scenarios) and 36 test runs
(3 lot configurations × 12 scenarios), about 384 MB of CSV in total.

<!-- PLACEHOLDER: add the archive link (e.g. Zenodo DOI) once the data are published. -->
The full logs will be published separately; the link will be added here. To use them,
place them as follows. The `.csv` files can also be gzipped (`.csv.gz`).

```
data/minifab/full/training/throughput.csv        # all_folders_overall_throughput_data.csv (Training)
data/minifab/full/training/turnaround_time.csv   # all_folders_overall_turnaround_data.csv (Training)
data/minifab/full/testing/throughput.csv         # all_folders_overall_throughput_data.csv (Testing)
data/minifab/full/testing/turnaround_time.csv    # all_folders_overall_turnaround_data.csv (Testing)
```

The paper's configs in `configs/minifab/` read these paths. The SHA-256 sums of the files
used in the paper are:

| File | SHA-256 |
|---|---|
| training/throughput.csv | `8d1c3cd5ad2bad7019503708903db3aa0f5919f1d255cd70e5e8fcea019ca367` |
| training/turnaround_time.csv | `6ef88ab8eca3264e8dee1a520a5a3f1e03ff407acba533634b8ae25ad6337d3e` |
| testing/throughput.csv | `7d1421fdf5fd612c3d5a13be3290b8ee9abf9df7074a63c0ef28471784c29e8f` |
| testing/turnaround_time.csv | `757fbee101b7d580409b350acb6c02d3f85b8224085181d6fb11bad4161f7a25` |

`data/minifab/full/` is listed in `.gitignore`.

## Your own data

See [docs/data_format.md](../docs/data_format.md).
