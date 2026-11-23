# Configs

| File | Use |
|---|---|
| `minifab/event_throughput.yaml`, `minifab/event_turnaround_time.yaml` | the paper's discrete-event protocol (Problem description 1), on the full MiniFab logs |
| `minifab/time_throughput.yaml`, `minifab/time_turnaround_time.yaml` | the paper's discrete-time protocol (Problem description 2, $\Delta t = 32$), on the full MiniFab logs |
| `minifab/sample/*.yaml` | the same protocols on the four sample files, with tiny training budgets (demo and installation check) |
| `templates/train_test_files.yaml` | your own simulation with separate training and test files |
| `templates/single_file.yaml` | your own simulation in one file; a share of the configurations is held out for testing |

All keys are described in [docs/configuration.md](../docs/configuration.md). Relative data paths are resolved
against the config file's folder, so the configs work from any working directory.
