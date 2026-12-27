"""Shared helpers for experiment drivers: config loading and metrics output."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import yaml


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--seed", type=int, required=True)
    a = ap.parse_args()
    cfg = yaml.safe_load(a.config.read_text(encoding="utf-8"))
    return cfg, a.seed


def write_metrics(metrics: dict) -> None:
    """Write metrics.json into $RUN_DIR (set by tools/run_experiment.py); aggregates only."""
    run_dir = Path(os.environ.get("RUN_DIR", "."))
    clean = {k: (float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else v)
             for k, v in metrics.items()}
    (run_dir / "metrics.json").write_text(json.dumps(clean, indent=2, sort_keys=True), encoding="utf-8")
