# Contributing

Issues and pull requests are welcome.

* Set up a development install with `pip install -e ".[all,dev]"`.
* Run `pytest -m "not slow"` before opening a pull request, and `pytest` when you change model code.
* Keep the paper's notation (docs/method.md) in code, configs and outputs: time segments and `delta_t`
  rather than grids, `step` for the step index j, `last_observed_step` for N, `lead` for i.
* New models subclass `ForecastModel` (docs/architecture.md); new measures go into
  `devsforecast/metrics/suite.py` together with a test against known values.
* Large files (full data, many model sets) belong in a release or an archive, not in the repository.
