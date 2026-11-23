"""devs-forecast: multi-model, multi-metric forecasting of discrete-event simulation trajectories.

The package implements the framework of the paper *A Multi-Model, Multi-Metric
Deep Learning Framework for Parallel DEVS Semiconductor Manufacturing
Simulation* (SIMPAT 2026) for any simulation whose
output is a log of a performance target over simulation time:

* the logged trajectory y_r(t) of every run r is converted into a
  discrete-event sequence (one step per change of the target, rho = E) or a
  discrete-time sequence of time segments of duration Delta t (rho = T);
* forecasting models G_theta predict the H residuals d_{r,N+1}, ..., d_{r,N+H}
  that follow the last observed step N from the L observed steps, and the
  forecast values are rebuilt by cumulative sum (Eq. 1);
* the models are compared on configuration-disjoint test runs with twenty
  accuracy measures, model size and inference latency.

The MiniFab benchmark of the paper ships as the example dataset.
"""
__version__ = "1.0.0"
__all__ = ["__version__"]
