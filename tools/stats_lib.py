"""Statistics helpers for analysis/make_results.py (numpy + scipy).

All functions are deterministic given their seed. Import from analysis scripts:
    import sys; sys.path.insert(0, "tools"); from stats_lib import *
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Callable, Iterable

import numpy as np
from scipy import stats


def describe(values: Iterable[float]) -> dict:
    x = np.asarray(list(values), dtype=float)
    if x.size == 0:
        return {"n": 0}
    q1, med, q3 = np.percentile(x, [25, 50, 75])
    return {
        "n": int(x.size),
        "mean": float(x.mean()),
        "sd": float(x.std(ddof=1)) if x.size > 1 else 0.0,
        "median": float(med),
        "iqr": float(q3 - q1),
        "min": float(x.min()),
        "max": float(x.max()),
    }


def bootstrap_ci(values: Iterable[float], statistic: Callable = np.mean, alpha: float = 0.05,
                 n_resamples: int = 10000, seed: int = 0, method: str = "BCa") -> tuple[float, float]:
    """Bootstrap confidence interval (BCa by default; percentile fallback)."""
    x = np.asarray(list(values), dtype=float)
    if x.size < 2:
        return (float("nan"), float("nan"))
    if np.allclose(x, x[0]):
        return (float(x[0]), float(x[0]))
    rng = np.random.default_rng(seed)
    try:
        res = stats.bootstrap((x,), statistic, confidence_level=1 - alpha, n_resamples=n_resamples,
                              method=method, random_state=rng, vectorized=False)
    except Exception:  # degenerate BCa
        res = stats.bootstrap((x,), statistic, confidence_level=1 - alpha, n_resamples=n_resamples,
                              method="percentile", random_state=np.random.default_rng(seed), vectorized=False)
    return (float(res.confidence_interval.low), float(res.confidence_interval.high))


def paired_comparison(a: Iterable[float], b: Iterable[float], seed: int = 0) -> dict:
    """Paired design (same seeds/folds): Wilcoxon signed-rank + effect sizes + CI of mean difference."""
    a, b = np.asarray(list(a), float), np.asarray(list(b), float)
    if a.shape != b.shape:
        raise ValueError("paired samples must have equal length")
    d = a - b
    out = {"n": int(d.size), "mean_diff": float(d.mean()), "median_diff": float(np.median(d))}
    out["ci_mean_diff"] = bootstrap_ci(d, seed=seed)
    sd = d.std(ddof=1) if d.size > 1 else 0.0
    out["cohens_dz"] = float(d.mean() / sd) if sd > 0 else float("nan")
    nz = d[d != 0]
    if nz.size >= 1:
        w = stats.wilcoxon(a, b, zero_method="wilcox", alternative="two-sided")
        out["wilcoxon_W"], out["p_value"] = float(w.statistic), float(w.pvalue)
        ranks = stats.rankdata(np.abs(nz))
        r_plus, r_minus = ranks[nz > 0].sum(), ranks[nz < 0].sum()
        out["rank_biserial"] = float((r_plus - r_minus) / ranks.sum())
    else:
        out["wilcoxon_W"], out["p_value"], out["rank_biserial"] = float("nan"), 1.0, 0.0
    if d.size < 6:
        out["note"] = "n<6: Wilcoxon exact p cannot reach 0.05 (two-sided); report effect size and CI"
    return out


def unpaired_comparison(a: Iterable[float], b: Iterable[float], seed: int = 0) -> dict:
    """Independent samples: Mann-Whitney U + Cliff's delta."""
    a, b = np.asarray(list(a), float), np.asarray(list(b), float)
    u = stats.mannwhitneyu(a, b, alternative="two-sided")
    gt = sum((x > y) for x in a for y in b)
    lt = sum((x < y) for x in a for y in b)
    return {
        "n_a": int(a.size), "n_b": int(b.size),
        "U": float(u.statistic), "p_value": float(u.pvalue),
        "cliffs_delta": float((gt - lt) / (a.size * b.size)),
        "ci_mean_a": bootstrap_ci(a, seed=seed), "ci_mean_b": bootstrap_ci(b, seed=seed + 1),
    }


def holm(pvalues: dict[str, float]) -> dict[str, float]:
    """Holm–Bonferroni adjusted p-values for a family of tests {name: p}."""
    items = sorted(pvalues.items(), key=lambda kv: kv[1])
    m = len(items)
    adjusted, running = {}, 0.0
    for i, (name, p) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        adjusted[name] = running
    return adjusted


def load_runs(runs_dir: Path | str = "experiments/runs", status: str = "completed") -> list[dict]:
    """Return [{'manifest': ..., 'metrics': ...}] for runs listed in index.jsonl."""
    runs_dir = Path(runs_dir)
    index = runs_dir / "index.jsonl"
    out = []
    if not index.exists():
        return out
    for line in index.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if status and row.get("status") != status:
            continue
        rd = runs_dir / row["run_id"]
        manifest = json.loads((rd / "manifest.json").read_text(encoding="utf-8"))
        metrics_p = rd / "metrics.json"
        metrics = json.loads(metrics_p.read_text(encoding="utf-8")) if metrics_p.exists() else {}
        out.append({"manifest": manifest, "metrics": metrics})
    return out
