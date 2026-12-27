#!/usr/bin/env python3
"""Run one experiment with a full provenance manifest.

Creates experiments/runs/<run_id>/ containing:
  manifest.json   command, config (copied + sha256), seed, git commit/dirty state,
                  Python/platform/CPU/GPU, pip freeze hash, timings, exit code, status
  config.<ext>    copy of the config used
  stdout.log, stderr.log  (written to files, NOT echoed to the terminal)
  metrics.json    written by the child program into $RUN_DIR; made read-only after the run
and appends one line to experiments/runs/index.jsonl (append-only).

The child receives env vars RUN_DIR, RUN_ID, RUN_SEED and PYTHONHASHSEED.
Child programs must print/log aggregate values only.

Usage:
  python tools/run_experiment.py --config experiments/configs/H2.yaml --seed 3 -- \
      python -m src.fl.train --config experiments/configs/H2.yaml --seed 3
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import platform
import shutil
import stat
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import ROOT, sha256_file, sha256_text  # noqa: E402


def _git(*args: str) -> str:
    try:
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace", check=True).stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return ""


def _cpu_model() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    if sys.platform == "darwin":
        try:
            return subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True, encoding="utf-8", errors="replace").stdout.strip()
        except FileNotFoundError:
            pass
    return platform.processor() or "unknown"


def _gpus() -> list[str]:
    if not shutil.which("nvidia-smi"):
        return []
    out = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
                         capture_output=True, text=True, encoding="utf-8", errors="replace")
    return [l.strip() for l in out.stdout.splitlines() if l.strip()]


def _pip_freeze(run_dir: Path) -> str:
    out = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True, encoding="utf-8", errors="replace")
    (run_dir / "pip_freeze.txt").write_text(out.stdout, encoding="utf-8")
    return sha256_text(out.stdout)


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--" not in argv:
        print("usage: run_experiment.py --config CFG --seed N [--runs-dir DIR] [--allow-dirty] -- COMMAND ...", file=sys.stderr)
        return 2
    split = argv.index("--")
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--runs-dir", type=Path, default=ROOT / "experiments" / "runs")
    ap.add_argument("--allow-dirty", action="store_true", help="allow uncommitted changes (recorded)")
    ap.add_argument("--note", default="")
    args = ap.parse_args(argv[:split])
    command = argv[split + 1:]
    if not command:
        print("error: no command after --", file=sys.stderr)
        return 2
    if not args.config.exists():
        print(f"error: config {args.config} not found", file=sys.stderr)
        return 2

    commit = _git("rev-parse", "HEAD")
    # runner-managed outputs (experiments/runs/**, incl. the append-only index) do not count as dirty
    dirty = bool(_git("status", "--porcelain", "--untracked-files=no", "--", ".", ":(exclude)experiments/runs"))
    if dirty and not args.allow_dirty:
        print("error: git working tree has uncommitted changes; commit first or pass --allow-dirty (recorded in manifest)", file=sys.stderr)
        return 2

    started = dt.datetime.now(dt.timezone.utc)
    cfg_hash = sha256_file(args.config)
    run_id = started.strftime("%Y-%m-%dT%H-%M-%S") + "_" + sha256_text(f"{cfg_hash}|{args.seed}|{command}|{started.timestamp()}")[:6]
    run_dir = args.runs_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    shutil.copy2(args.config, run_dir / ("config" + args.config.suffix))

    manifest = {
        "run_id": run_id,
        "status": "running",
        "command": command,
        "config_path": str(args.config),
        "config_sha256": cfg_hash,
        "seed": args.seed,
        "note": args.note,
        "git": {"commit": commit or None, "dirty": dirty, "branch": _git("rev-parse", "--abbrev-ref", "HEAD") or None},
        "env": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "cpu": _cpu_model(),
            "cpu_count": os.cpu_count(),
            "gpus": _gpus(),
            "pip_freeze_sha256": _pip_freeze(run_dir),
        },
        "started_utc": started.isoformat(),
    }
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    env = dict(os.environ, RUN_DIR=str(run_dir.resolve()), RUN_ID=run_id, RUN_SEED=str(args.seed),
               PYTHONHASHSEED=str(args.seed))
    launch_error = None
    with (run_dir / "stdout.log").open("w") as out, (run_dir / "stderr.log").open("w") as err:
        try:
            returncode = subprocess.run(command, cwd=ROOT, env=env, stdout=out, stderr=err).returncode
        except OSError as e:  # the child could not be started; record it instead of crashing
            launch_error = f"{type(e).__name__}: {e}"
            err.write(launch_error + "\n")
            returncode = None

    ended = dt.datetime.now(dt.timezone.utc)
    metrics_path = run_dir / "metrics.json"
    metrics = None
    if metrics_path.exists():
        try:
            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            metrics = None
    if launch_error:
        status = "failed_to_start"
    elif returncode != 0:
        status = "failed"
    elif metrics is None:
        status = "missing_metrics"
    else:
        status = "completed"
    manifest.update({
        "status": status,
        "exit_code": returncode,
        "launch_error": launch_error,
        "ended_utc": ended.isoformat(),
        "duration_s": round((ended - started).total_seconds(), 3),
        "metrics_sha256": sha256_file(metrics_path) if metrics_path.exists() else None,
    })
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    for f in (metrics_path, run_dir / "manifest.json"):
        if f.exists():
            f.chmod(stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)

    index_line = {k: manifest.get(k) for k in ("run_id", "status", "exit_code", "config_path", "config_sha256",
                                               "seed", "started_utc", "ended_utc", "metrics_sha256")}
    index_line["git_commit"] = commit or None
    index_line["dirty"] = dirty
    with (args.runs_dir / "index.jsonl").open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(index_line) + "\n")

    print(f"run_id: {run_id}\nstatus: {status} (exit {returncode}, {manifest['duration_s']} s)")
    if isinstance(metrics, dict):
        shown = {k: v for k, v in metrics.items() if isinstance(v, (int, float))}
        print("metrics:", json.dumps(shown)[:1000])
    if status != "completed":
        print(f"see {run_dir}/stderr.log (check it contains no restricted data before opening)")
    return 0 if status == "completed" else 1


if __name__ == "__main__":
    sys.exit(main())
