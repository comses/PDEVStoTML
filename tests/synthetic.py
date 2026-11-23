"""Synthetic piecewise-constant simulation logs for tests.

Mimics a DEVS transducer log such as MiniFab's: many repeated rows, several rows
sharing one timestamp at a transition (previous value, new value, new value), a
start-up period at zero, two scenarios and several configurations.
"""
import numpy as np
import pandas as pd

STATIC = ["pa", "pb", "tw", "lotSize", "repairType", "sine", "ramp"]
COLUMNS = {"time": "time", "target": "throughput", "run": "sourceRunFolder", "scenario": "sourceTopFolder",
           "static": list(STATIC)}


def make_log(n_configs=6, scenarios=("Uniform", "Ramp"), seed=0, events_per_run=40, start=400.0):
    rng = np.random.default_rng(seed)
    rows = []
    for s_index, scenario in enumerate(scenarios):
        for c in range(n_configs):
            pa, pb, tw = 10 * (c + 1), 5 * (c + 2), 3 * (c + 1)
            statics = dict(pa=pa, pb=pb, tw=tw, lotSize=pa + pb + tw, repairType=0, sine=0, ramp=s_index)
            run = f"run_{scenario}_{pa}_{pb}_{tw}"
            t, value = 0.0, 0.0
            rows.append(dict(time=0.0, throughput=0.0, sourceTopFolder=scenario, sourceRunFolder=run, **statics))
            rows.append(dict(time=0.0, throughput=0.0, sourceTopFolder=scenario, sourceRunFolder=run, **statics))
            t = start + rng.uniform(0, 50)
            for k in range(events_per_run):
                # repeated rows between events
                for _ in range(rng.integers(1, 4)):
                    t += rng.uniform(1.0, 20.0)
                    rows.append(dict(time=round(t, 3), throughput=value, sourceTopFolder=scenario,
                                     sourceRunFolder=run, **statics))
                t += rng.uniform(33.0, 90.0)
                new_value = value + rng.uniform(-0.2, 1.0) * (1 + 0.1 * c)
                # transition instant: previous value then the new value twice at the same timestamp
                rows.append(dict(time=round(t, 3), throughput=value, sourceTopFolder=scenario, sourceRunFolder=run, **statics))
                rows.append(dict(time=round(t, 3), throughput=new_value, sourceTopFolder=scenario, sourceRunFolder=run, **statics))
                rows.append(dict(time=round(t, 3), throughput=new_value, sourceTopFolder=scenario, sourceRunFolder=run, **statics))
                value = new_value
    return pd.DataFrame(rows)


def write_split_logs(directory, seed=0):
    directory.mkdir(parents=True, exist_ok=True)
    train = make_log(n_configs=6, seed=seed)
    test = make_log(n_configs=2, seed=seed + 1)
    # shift test configurations so they do not overlap with training ones
    for col in ("pa", "pb", "tw"):
        test[col] = test[col] + 1
    test["lotSize"] = test["pa"] + test["pb"] + test["tw"]
    test["sourceRunFolder"] = test["sourceRunFolder"] + "_test"
    train_path, test_path = directory / "train.csv", directory / "test.csv"
    train.to_csv(train_path, index=False)
    test.to_csv(test_path, index=False)
    return train_path, test_path
