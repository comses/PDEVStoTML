"""Command-line interface of devs-forecast.

    devs-forecast info                         environment check: versions, devices, model families
    devs-forecast inspect --input FILE...      describe simulation output and recommend Delta t
    devs-forecast train   --config CFG         training mode: Algorithm 1 for one (L, H) setting
    devs-forecast infer   --run-dir RUN ...    inference mode: apply trained models to new output files
    devs-forecast sweep   --config CFG ...     one training run per (L, H) in Omega^rho, then a report
    devs-forecast report  --runs-root ROOT     cross-run tables and figures

`python -m devsforecast` is equivalent to `devs-forecast`.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Optional

from devsforecast import __version__
from devsforecast.utils.runtime import DEVICES, configure_environment

log = None  # set in main() after the environment is configured


def _parse_overrides(items: Optional[List[str]]) -> Dict[str, str]:
    overrides: Dict[str, str] = {}
    for item in items or []:
        if "=" not in item:
            raise SystemExit(f"--set expects key=value, got {item!r}")
        key, value = item.split("=", 1)
        overrides[key.strip()] = value.strip()
    return overrides


def _int_list(text: Optional[str]) -> List[int]:
    return [int(x) for x in text.split(",") if x.strip()] if text else []


def _config_from_args(args):
    from devsforecast.config import apply_overrides, load_config
    cfg = load_config(args.config)
    overrides = {
        "protocol.lookback": args.lookback, "protocol.horizon": args.horizon, "protocol.seed": args.seed,
        "models.include": args.models, "output.tag": args.tag, "output.root": args.output_root,
        "representation.kind": args.representation, "representation.delta_t": args.delta_t,
        "data.columns.target": args.target, "protocol.evaluation_mode": args.evaluation_mode,
    }
    overrides = {k: v for k, v in overrides.items() if v is not None}
    overrides.update(_parse_overrides(args.set))
    cfg = apply_overrides(cfg, overrides)
    if getattr(args, "no_plots", False):
        cfg.output.plots = False
    if getattr(args, "no_efficiency", False):
        cfg.efficiency.enabled = False
    cfg.validate()
    return cfg


def add_train_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--config", required=True, help="YAML configuration file")
    parser.add_argument("-L", "--lookback", type=int, help="look-back length L in steps")
    parser.add_argument("-H", "--horizon", type=int, help="horizon H in steps (block length and stride)")
    parser.add_argument("--models", help="comma-separated subset, e.g. TCNA,TCN,LSTM,TFT (Naive is always evaluated)")
    parser.add_argument("--seed", type=int, help="model seed")
    parser.add_argument("--tag", help="experiment tag used in the run id")
    parser.add_argument("--output-root", help="directory that receives the run directories")
    parser.add_argument("--representation", choices=["event", "time"], help="discrete-event (E) or discrete-time (T)")
    parser.add_argument("--delta-t", help="time-segment duration Delta t of the discrete-time representation "
                        "(positive integer, in units of simulation time, or 'auto')")
    parser.add_argument("--target", help="target column name")
    parser.add_argument("--evaluation-mode", choices=["development", "final"])
    parser.add_argument("--no-plots", action="store_true", help="skip the figures")
    parser.add_argument("--no-efficiency", action="store_true", help="skip the latency benchmark")
    parser.add_argument("--run-dir", help="explicit run directory (default: <output root>/<name>/<run id>)")
    parser.add_argument("--set", action="append", metavar="KEY=VALUE",
                        help="override any config field, e.g. models.keras.trials=2 (repeatable)")


# ------------------------------------------------------------------ commands
def cmd_train(args) -> int:
    from devsforecast.pipeline.train import TrainRunner
    cfg = _config_from_args(args)
    run_dir = TrainRunner(cfg, Path(args.run_dir) if args.run_dir else None).run()
    print(f"RUN_DIR: {run_dir}")
    return 0


def cmd_infer(args) -> int:
    from devsforecast.pipeline.infer import InferenceRunner
    runner = InferenceRunner(Path(args.run_dir))
    models = [m.strip() for m in args.models.split(",")] if args.models else None
    out = runner.run(args.input, models=models, mode=args.mode, steps=args.steps,
                     output_dir=Path(args.output) if args.output else None, plots=not args.no_plots, tag=args.tag)
    print(f"OUTPUT_DIR: {out}")
    return 0


def cmd_sweep(args) -> int:
    from devsforecast.config import load_config
    from devsforecast.pipeline.sweep import run_sweep
    from devsforecast.utils.logging import configure_logging
    configure_logging()
    extra = list(args.extra or [])
    if extra and extra[0] == "--":
        extra = extra[1:]
    table = run_sweep(args.config, _int_list(args.lookbacks), _int_list(args.horizons), extra, dry_run=args.dry_run,
                      python=args.python, continue_on_error=not args.stop_on_error, device=args.device)
    print(table.to_string(index=False))
    if not args.dry_run and not args.no_report and table["ok"].any():
        from devsforecast.report.build import build_report
        root = load_config(args.config[0]).output.root
        build_report(Path(root).expanduser(), Path(args.report_out) if args.report_out else None)
    return 0 if args.dry_run or bool(table["ok"].all()) else 1


def cmd_report(args) -> int:
    from devsforecast.report.build import build_report
    from devsforecast.utils.logging import configure_logging
    configure_logging()
    out = build_report(Path(args.runs_root), Path(args.out) if args.out else None, _parse_overrides(args.filter),
                       primary=args.primary, plots=not args.no_plots)
    print(f"REPORT_DIR: {out}")
    return 0


def cmd_inspect(args) -> int:
    from devsforecast.config import ColumnsConfig, load_config
    from devsforecast.data.io import CANONICAL_RUN, CANONICAL_SCENARIO, CONFIG_ID, load_simulation_files
    from devsforecast.data.representation import build_event_sequences, change_event_loss, recommend_delta_t
    from devsforecast.utils.logging import configure_logging
    configure_logging()
    cols = load_config(args.config).data.columns if args.config else ColumnsConfig()
    for attr in ("target", "time", "run", "scenario"):
        if getattr(args, attr):
            setattr(cols, attr, getattr(args, attr))
    if args.static:
        cols.static = [s.strip() for s in args.static.split(",") if s.strip()]
    if not cols.target or not cols.static:
        raise SystemExit("inspect needs the target and static columns: pass --config, or --target and --static")
    raw, manifest = load_simulation_files(args.input, cols)
    print(f"\nFiles: {len(manifest)} | rows {len(raw):,} | runs {raw[CANONICAL_RUN].nunique()} | "
          f"configurations {raw[CONFIG_ID].nunique()}")
    if CANONICAL_SCENARIO in raw.columns:
        counts = raw.drop_duplicates([CANONICAL_RUN])[CANONICAL_SCENARIO].value_counts().sort_index()
        print(f"Scenarios ({len(counts)}): " + ", ".join(f"{k} ({v} runs)" for k, v in counts.items()))
    for policy in ("first", "last"):
        seq = build_event_sequences(raw, cols.static, policy)
        s = seq.summary
        lengths = seq.frame.groupby(CANONICAL_RUN).size()
        print(f"\nDiscrete-event sequences ({policy}-value rule): {s['steps']:,} change events | N_r "
              f"min {lengths.min()} median {int(lengths.median())} max {lengths.max()}")
        print(f"  inter-event time delta t: min {s['min_inter_event_time']:.4g} | median {s['median_inter_event_time']:.4g} "
              f"| max {s['max_inter_event_time']:.4g}")
    rec = recommend_delta_t(raw, cols.static, "first")
    print(f"\nRecommended time-segment duration: Delta t = {rec['recommended_delta_t']} (basis: {rec['basis']}; "
          f"min delta t {rec['min_inter_event_time']:.4g}, 5th percentile {rec['p05_inter_event_time']:.4g}, "
          f"median {rec['median_inter_event_time']:.4g})")
    deltas = [int(x) for x in args.delta_ts.split(",") if x.strip()]
    loss = change_event_loss(raw, cols.static, deltas, "first", args.initial_value)
    columns = ["delta_t", "steps", "steps_median", "repeated_segments_pct", "observed_segments_pct", "changes_raw",
               "lost_change_events", "lost_change_events_pct"]
    print("\nDiscrete-time sequences per candidate Delta t (first-value rule):")
    print(loss[columns].to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    return 0


def cmd_info(args) -> int:
    from devsforecast.config import KERAS_MODELS, NF_MODELS
    from devsforecast.utils.runtime import environment_versions, torch_accelerator
    families = {"Naive": True}
    try:
        import tensorflow  # noqa: F401
        import tcn  # noqa: F401
        keras_ok = True
    except Exception:
        keras_ok = False
    try:
        import neuralforecast  # noqa: F401
        nf_ok = True
    except Exception:
        nf_ok = False
    families.update({m: keras_ok for m in KERAS_MODELS})
    families.update({m: nf_ok for m in NF_MODELS})
    versions = environment_versions()
    print(f"devs-forecast {__version__}")
    for key in ("python", "platform", "numpy", "pandas", "scikit-learn", "tensorflow", "keras", "keras-tcn", "torch",
                "neuralforecast", "pytorch-lightning"):
        print(f"  {key:<18} {versions.get(key) or 'not installed'}")
    if keras_ok:
        print(f"  {'TensorFlow GPUs':<18} {environment_versions().get('tensorflow_gpus') or 'none'}")
    if nf_ok:
        print(f"  {'PyTorch device':<18} {torch_accelerator()}")
    print("Models available: " + ", ".join(f"{m}{'' if ok else ' (missing)'}" for m, ok in families.items()))
    if not keras_ok:
        print("  TCNA, TCN and LSTM need:  pip install 'devs-forecast[keras]'")
    if not nf_ok:
        print("  TFT, Autoformer, FEDformer and N-BEATSx need:  pip install 'devs-forecast[neuralforecast]'")
    return 0


# -------------------------------------------------------------------- parser
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="devs-forecast",
        description="Multi-model, multi-metric forecasting of discrete-event simulation trajectories.")
    parser.add_argument("--version", action="version", version=f"devs-forecast {__version__}")
    parser.add_argument("--device", choices=DEVICES, default="auto",
                        help="compute device: auto (default; GPU if available), cpu or gpu")
    sub = parser.add_subparsers(dest="command", required=True)

    p_info = sub.add_parser("info", help="show library versions, compute devices and available models")
    p_info.set_defaults(func=cmd_info)

    p_inspect = sub.add_parser("inspect", help="describe simulation output files and recommend Delta t")
    p_inspect.add_argument("--input", required=True, nargs="+", help="simulation output file(s) or globs")
    p_inspect.add_argument("--config", help="take the column mapping from this config")
    p_inspect.add_argument("--target")
    p_inspect.add_argument("--time")
    p_inspect.add_argument("--run")
    p_inspect.add_argument("--scenario")
    p_inspect.add_argument("--static", help="comma-separated static covariates")
    p_inspect.add_argument("--delta-ts", default="4,8,16,24,32,40,48,64",
                           help="candidate time-segment durations to compare")
    p_inspect.add_argument("--initial-value", type=float, default=0.0)
    p_inspect.set_defaults(func=cmd_inspect)

    p_train = sub.add_parser("train", help="training mode: tune, train and evaluate every model for one (L, H)")
    add_train_arguments(p_train)
    p_train.set_defaults(func=cmd_train)

    p_infer = sub.add_parser("infer", help="inference mode: apply a trained run to new simulation output files")
    p_infer.add_argument("--run-dir", required=True, help="trained run directory (or a pretrained model set)")
    p_infer.add_argument("--input", required=True, nargs="+", help="simulation output file(s) or globs")
    p_infer.add_argument("--models", help="comma-separated subset of the run's models")
    p_infer.add_argument("--mode", choices=["rolling", "recursive"], default="rolling",
                         help="rolling: every block starts from observed values (evaluation protocol); "
                              "recursive: open loop after the first L steps")
    p_infer.add_argument("--steps", type=int, help="recursive mode: number of steps to forecast per run")
    p_infer.add_argument("--output", help="output directory (default: <run-dir>/inference/<timestamp>)")
    p_infer.add_argument("--tag", help="label appended to the default output directory")
    p_infer.add_argument("--no-plots", action="store_true")
    p_infer.set_defaults(func=cmd_infer)

    p_sweep = sub.add_parser("sweep", help="train every (L, H) setting in a fresh process, then report")
    p_sweep.add_argument("--config", required=True, nargs="+", help="one or more YAML configuration files")
    p_sweep.add_argument("--lookbacks", required=True, help="comma-separated look-backs L, e.g. 5,10,15,20")
    p_sweep.add_argument("--horizons", required=True, help="comma-separated horizons H, e.g. 1,5,10")
    p_sweep.add_argument("--dry-run", action="store_true", help="print the jobs without running them")
    p_sweep.add_argument("--no-report", action="store_true")
    p_sweep.add_argument("--report-out")
    p_sweep.add_argument("--stop-on-error", action="store_true")
    p_sweep.add_argument("--python", help="interpreter for the child processes (default: this one)")
    p_sweep.add_argument("extra", nargs=argparse.REMAINDER, help="extra arguments passed to every train run, after --")
    p_sweep.set_defaults(func=cmd_sweep)

    p_report = sub.add_parser("report", help="aggregate runs into the paper's tables and figures")
    p_report.add_argument("--runs-root", required=True)
    p_report.add_argument("--out")
    p_report.add_argument("--filter", action="append", metavar="KEY=VALUE", help="keep runs with this value, e.g. tag=primary")
    p_report.add_argument("--primary", default="mase")
    p_report.add_argument("--no-plots", action="store_true")
    p_report.set_defaults(func=cmd_report)
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    configure_environment(args.device)       # before TensorFlow or PyTorch are imported
    return int(args.func(args) or 0)


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
