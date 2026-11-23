"""Sweep over the look-back/horizon settings Omega^rho: one training run per
(L, H), each in a fresh process so that one failure (or memory growth) cannot
take down the sweep (Algorithm 1, loop over Omega^rho)."""
from __future__ import annotations

import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import pandas as pd

from devsforecast.config import load_config
from devsforecast.utils.logging import get_logger

log = get_logger(__name__)

RUN_DIR_PATTERN = re.compile(r"^RUN_DIR:\s*(.+)$", re.MULTILINE)


def sweep_jobs(config_paths: Sequence[str], lookbacks: Sequence[int], horizons: Sequence[int]) -> List[Dict]:
    """Horizon-major order: all look-backs of one horizon complete before the next horizon starts."""
    jobs = []
    for horizon in horizons:
        for config in config_paths:
            for lookback in lookbacks:
                jobs.append({"config": str(config), "lookback": int(lookback), "horizon": int(horizon)})
    return jobs


def run_sweep(config_paths: Sequence[str], lookbacks: Sequence[int], horizons: Sequence[int], extra_args: Sequence[str] = (),
             dry_run: bool = False, python: Optional[str] = None, continue_on_error: bool = True,
             device: str = "auto") -> pd.DataFrame:
    jobs = sweep_jobs(config_paths, lookbacks, horizons)
    first = load_config(config_paths[0])
    root = Path(first.output.root).expanduser()
    logs = root / "logs"
    if not dry_run:
        logs.mkdir(parents=True, exist_ok=True)
    # Make the package importable in the child processes even from a source checkout
    # that was not installed (src/ layout).
    source_root = Path(__file__).resolve().parents[2]
    env = os.environ.copy()
    env["PYTHONPATH"] = f"{source_root}{os.pathsep}{env.get('PYTHONPATH', '')}"
    python = python or sys.executable
    results = []
    log.info("%d job(s)%s", len(jobs), " (dry run)" if dry_run else "")
    for index, job in enumerate(jobs, start=1):
        command = [python, "-m", "devsforecast", "--device", device, "train", "--config", str(Path(job["config"]).resolve()), "--lookback", str(job["lookback"]),
                   "--horizon", str(job["horizon"]), *extra_args]
        label = f"{Path(job['config']).stem}_L{job['lookback']}_H{job['horizon']}"
        log.info("[%d/%d] %s", index, len(jobs), " ".join(command))
        if dry_run:
            results.append({**job, "ok": None, "minutes": 0.0, "run_dir": None, "log": None})
            continue
        started = time.time()
        log_path = logs / f"{label}_{int(started)}.log"
        with open(log_path, "w") as handle:
            completed = subprocess.run(command, env=env, stdout=handle, stderr=subprocess.STDOUT, text=True)
        minutes = (time.time() - started) / 60
        text = log_path.read_text(errors="replace")
        match = RUN_DIR_PATTERN.search(text)
        run_dir = match.group(1).strip() if match else None
        ok = completed.returncode == 0
        log.info("  %s %s in %.1f min%s", "OK  " if ok else "FAIL", label, minutes, "" if ok else f" (see {log_path})")
        results.append({**job, "ok": ok, "minutes": round(minutes, 1), "run_dir": run_dir, "log": str(log_path)})
        if not ok and not continue_on_error:
            break
    table = pd.DataFrame(results)
    if not dry_run:
        path = logs / f"sweep_summary_{int(time.time())}.csv"
        table.to_csv(path, index=False)
        log.info("Sweep summary: %s (%d/%d succeeded)", path, int(table["ok"].sum()), len(table))
    return table
