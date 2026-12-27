#!/usr/bin/env python3
"""Build analysis/results.json deterministically from recorded runs (statistical-analyst, G7).

Implements the preregistered analysis (experiments/preregistration.md):
  * descriptive block: for every config and numeric metric -> n, mean, sd, median, 95% CI
    (keys <config>_<metric>_<stat>, e.g. E2_pq_n32_d14_round_ms_mean)
  * H1 paired TOST on delta AUROC (margin 0.01); H2 one-sided one-sample t-test vs 100 ms;
    H3 one-sided Wilcoxon signed-rank PQ > classical, paired by seed; Holm across H1-H3;
    H4 deterministic gas ratio range.
  * derived quantities quoted in the manuscript (ratios, percentages), so no number is typed by hand.
Properties relied on by gate.py G7/G9: reads only experiments/runs/, no manual inputs, fixed seeds,
accepts --out.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from stats_lib import bootstrap_ci, describe, holm, load_runs  # noqa: E402

SEED = 20260101  # fixed seed for bootstrap resampling
ALPHA = 0.05


def key(*parts: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]+", "_", "_".join(parts)).strip("_")


def leaf(v, fmt=".4g", unit=None):
    d = {"value": float(v), "fmt": fmt}
    if unit:
        d["unit"] = unit
    return d


def fmt_for(metric: str) -> str:
    """Display format (does not change the stored value)."""
    if "gas" in metric or "bytes" in metric or metric in ("n_train", "n_test", "n_parameters"):
        return ",.0f"
    if metric.endswith("_pct"):
        return ".1f"
    if metric.endswith("_ms"):
        return ".2f"
    if any(s in metric for s in ("auc", "acc", "brier")):
        return ".3f"
    if "weight_diff" in metric:
        return ".1e"
    if metric.endswith("_seconds") or "_over_" in metric:
        return ".2f"
    return ".4g"


def ptext(p: float) -> str:
    return "p < 0.001" if p < 0.001 else f"p = {p:.3f}"


def by_config(runs):
    g: dict[str, dict[int, dict]] = {}
    for r in runs:
        cfg = Path(r["manifest"]["config_path"]).stem
        g.setdefault(cfg, {}).setdefault(int(r["manifest"]["seed"]), r["metrics"] or {})   # first completed run wins
    return g


def descriptive(groups) -> dict:
    out: dict = {}
    for cfg in sorted(groups):
        metrics = sorted({m for seed in groups[cfg].values() for m, v in seed.items()
                          if isinstance(v, (int, float)) and not isinstance(v, bool)})
        for metric in metrics:
            vals = [s[metric] for _, s in sorted(groups[cfg].items()) if metric in s]
            d = describe(vals)
            lo, hi = bootstrap_ci(vals, seed=SEED) if len(vals) > 1 else (vals[0], vals[0])   # single-run configs: no CI
            out[key(cfg, metric, "n")] = d["n"]
            f = fmt_for(metric)
            for stat in ("mean", "sd", "median", "min", "max"):
                out[key(cfg, metric, stat)] = leaf(d[stat], f)
            out[key(cfg, metric, "ci_low")] = leaf(lo, f)
            out[key(cfg, metric, "ci_high")] = leaf(hi, f)
    return out


def tost_paired(d: np.ndarray, margin: float) -> tuple[float, float, float]:
    n, mean = d.size, float(d.mean())
    sd = float(d.std(ddof=1)) if n > 1 else 0.0
    if sd == 0.0:   # preregistered convention for identical differences
        return (0.0 if abs(mean) < margin else 1.0), mean, sd
    se = sd / math.sqrt(n)
    p_lower = 1 - stats.t.cdf((mean + margin) / se, n - 1)
    p_upper = stats.t.cdf((mean - margin) / se, n - 1)
    return float(max(p_lower, p_upper)), mean, sd


def ratio_ci(a: np.ndarray, b: np.ndarray, seed: int) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, a.size, size=(10000, a.size))
    r = a[idx].mean(1) / b[idx].mean(1)
    return float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))


def seeds_vec(groups, cfg, metric):
    s = groups.get(cfg, {})
    return np.array([s[k][metric] for k in sorted(s) if metric in s[k]], float), sorted(s)


def hypotheses(groups) -> dict:
    out: dict = {}
    p = {}
    # H1 — utility equivalence
    d, _ = seeds_vec(groups, "E1_utility", "delta_auc")
    if d.size:
        pv, mean, sd = tost_paired(d, 0.01)
        p["H1"] = pv
        out.update({"H1_n": int(d.size), "H1_mean_delta_auc": leaf(mean, ".3g"), "H1_sd_delta_auc": leaf(sd, ".3g"),
                    "H1_max_abs_delta_auc": leaf(np.max(np.abs(d)), ".3g"), "H1_margin": leaf(0.01, ".2f"),
                    "H1_p_tost": leaf(pv, ".2g")})
        w, _ = seeds_vec(groups, "E1_utility", "max_abs_weight_diff")
        out["H1_max_weight_diff"] = leaf(np.max(w), ".1e")
    # H2 — PQ per-round latency < 100 ms (n=32, d=14)
    x, _ = seeds_vec(groups, "E2_pq", "n32_d14_round_ms")
    if x.size:
        t = (x.mean() - 100.0) / (x.std(ddof=1) / math.sqrt(x.size))
        pv = float(stats.t.cdf(t, x.size - 1))
        p["H2"] = pv
        lo, hi = bootstrap_ci(x, seed=SEED)
        out.update({"H2_n": int(x.size), "H2_mean_ms": leaf(x.mean(), ".1f"), "H2_ci_low_ms": leaf(lo, ".1f"),
                    "H2_ci_high_ms": leaf(hi, ".1f"), "H2_threshold_ms": leaf(100, ".0f"),
                    "H2_t": leaf(t, ".1f"), "H2_df": int(x.size - 1), "H2_p": leaf(pv, ".2g")})
    # H3 — PQ > classical (n=16, d=14), paired by seed
    a, sa = seeds_vec(groups, "E2_pq", "n16_d14_round_ms")
    b, sb = seeds_vec(groups, "E2_classical", "n16_d14_round_ms")
    if a.size and sa == sb:
        w = stats.wilcoxon(a, b, alternative="greater")
        p["H3"] = float(w.pvalue)
        lo, hi = ratio_ci(a, b, SEED)
        out.update({"H3_n": int(a.size), "H3_pq_mean_ms": leaf(a.mean(), ".2f"),
                    "H3_classical_mean_ms": leaf(b.mean(), ".2f"), "H3_ratio": leaf(a.mean() / b.mean(), ".2f"),
                    "H3_ratio_ci_low": leaf(lo, ".2f"), "H3_ratio_ci_high": leaf(hi, ".2f"),
                    "H3_W": leaf(w.statistic, ".0f"), "H3_p": leaf(w.pvalue, ".2g")})
    for h, padj in holm(p).items():
        out[f"{h}_p_holm"] = leaf(padj, ".2g")
        out[f"{h}_p_holm_text"] = ptext(padj)
        out[f"{h}_supported"] = "supported" if padj < ALPHA else "not supported"   # preregistered family H1-H3
    # review item R5 / R1-W5: H1's p is 0 by convention, so also report Holm over H2 and H3 only
    for h, padj in holm({k: v for k, v in p.items() if k in ("H2", "H3")}).items():
        out[f"{h}_p_holm23_text"] = ptext(padj)
    # H4 — deterministic gas ratio (Prague, n=4, round 1)
    r, _ = seeds_vec(groups, "E3_gas", "prague_D3_over_D1_n4_round1")
    if r.size:
        out.update({"H4_ratio_min": leaf(r.min(), ".3f"), "H4_ratio_max": leaf(r.max(), ".3f"),
                    "H4_ratio_max_pct": leaf(100 * r.max(), ".1f"),
                    # review S13/F2: a range whose ends print the same is reported as one value
                    "H4_ratio_range_text": (f"{r.min():.3f} in every run" if f"{r.min():.3f}" == f"{r.max():.3f}"
                                            else f"{r.min():.3f}--{r.max():.3f}"),
                    "H4_supported": "supported" if r.max() <= 0.10 else "not supported"})
    return out


def derived(groups) -> dict:
    """Ratios/percentages quoted in the text, computed from per-seed means."""
    out: dict = {}

    def mean(cfg, metric):
        v, _ = seeds_vec(groups, cfg, metric)
        return float(v.mean()) if v.size else float("nan")

    if "E3_gas" in groups:
        for hf in ("prague", "cancun"):
            for n in (4, 8, 16, 32):
                d1 = mean("E3_gas", f"{hf}_D1_n{n}_round1_gas")
                d3 = mean("E3_gas", f"{hf}_D3_n{n}_round1_gas")
                out[f"gas_{hf}_D3_saving_pct_n{n}"] = leaf(100 * (1 - d3 / d1), ".1f")
                out[f"gas_{hf}_D1_over_D2_n{n}"] = leaf(d1 / mean("E3_gas", f"{hf}_D2_n{n}_round1_gas"), ".1f")
            out[f"gas_{hf}_D3_over_D1_n4_round2"] = leaf(
                mean("E3_gas", f"{hf}_D3_n4_round2_gas") / mean("E3_gas", f"{hf}_D1_n4_round2_gas"), ".3f")
            out[f"gas_{hf}_D3_round2_n32_over_n4"] = leaf(
                mean("E3_gas", f"{hf}_D3_n32_round2_gas") / mean("E3_gas", f"{hf}_D3_n4_round2_gas"), ".3f")
        for n in (4, 32):
            out[f"gas_floor_increase_D1_pct_n{n}"] = leaf(
                100 * (mean("E3_gas", f"prague_D1_n{n}_round1_gas") / mean("E3_gas", f"cancun_D1_n{n}_round1_gas") - 1), ".1f")
        # literature reference point (on-chain ML-DSA-44 verification, Yomtov 2026): 1.23e6 gas
        out["gas_lit_onchain_verify"] = leaf(1.23e6, ".3g")
        out["gas_onchain_verify_over_D1_tx"] = leaf(1.23e6 / mean("E3_gas", "prague_D1_n4_tx_gas"), ".1f")
    if "E2_pq" in groups and "E2_classical" in groups:
        for n in (4, 8, 16, 32):
            out[f"setup_pq_over_classical_bytes_n{n}"] = leaf(
                mean("E2_pq", f"n{n}_setup_client_bytes") / mean("E2_classical", f"n{n}_setup_client_bytes"), ".0f")
        out["upload_pq_over_classical_d14"] = leaf(
            mean("E2_pq", "n4_d14_upload_bytes") / mean("E2_classical", "n4_d14_upload_bytes"), ".1f")
        out["upload_sig_share_pq_d100000_pct"] = leaf(100 * 3309 / mean("E2_pq", "n4_d100000_upload_bytes"), ".2f")
        out["cert_pq_over_classical_bytes_v16"] = leaf(
            mean("E2_pq", "cert_v16_bytes") / mean("E2_classical", "cert_v16_bytes"), ".1f")
        out["round_pq_over_classical_n32_d100000"] = leaf(
            mean("E2_pq", "n32_d100000_round_ms") / mean("E2_classical", "n32_d100000_round_ms"), ".2f")
        sig_ms = mean("E2_pq", "sign_ms") + 32 * mean("E2_pq", "verify_ms")
        out["pq_sig_share_n32_d14_pct"] = leaf(100 * sig_ms / mean("E2_pq", "n32_d14_round_ms"), ".0f")
        out["round_hybrid_over_pq_n16_d14"] = leaf(
            mean("E2_hybrid", "n16_d14_round_ms") / mean("E2_pq", "n16_d14_round_ms"), ".2f")
    for g, v in (("E3v2_gas", "v2"), ("E3v3_gas", "v3")):   # v3 = registry the revised paper describes
        if g not in groups:
            continue
        for n in (4, 8, 16, 32):
            d1, d5, d3 = (mean(g, f"prague_{d}_n{n}_round1_gas") for d in ("D1", "D5", "D3"))
            d6 = mean(g, f"prague_D6_n{n}_round1_gas")
            out[f"{v}_batching_saving_pct_n{n}"] = leaf(100 * (1 - d5 / d1), ".1f")
            out[f"{v}_placement_saving_pct_n{n}"] = leaf(100 * (1 - d3 / d5), ".1f")
            # share of the D1 -> D3 saving that comes from placement rather than batching (review F5)
            out[f"{v}_placement_share_of_saving_pct_n{n}"] = leaf(100 * (d5 - d3) / (d1 - d3), ".1f")
            out[f"{v}_sig_calldata_share_pct_n{n}"] = leaf(100 * (d1 - d6) / d1, ".1f")
            out[f"{v}_D3_over_D1_n{n}_round1"] = leaf(d3 / d1, ".3f")
            out[f"{v}_D3_saving_pct_n{n}"] = leaf(100 * (1 - d3 / d1), ".1f")
        for r in (1, 2):
            out[f"{v}_D3c_over_D1_n4_round{r}"] = leaf(
                mean(g, f"prague_D3c_n4_round{r}_gas") / mean(g, f"prague_D1_n4_round{r}_gas"), ".3f")
        for hf in ("prague", "cancun"):
            out[f"{v}_{hf}_register_pq_over_classical"] = leaf(
                mean(g, f"{hf}_register_pq_key_gas") / mean(g, f"{hf}_register_classical_key_gas"), ".2f")
    if "E3v2_gas" in groups and "E3v3_gas" in groups:
        for kind in ("pq", "classical"):   # cost of the no-back-dating guard (review M1/M2)
            out[f"v3_register_{kind}_increase_over_v2_gas"] = leaf(
                mean("E3v3_gas", f"prague_register_{kind}_key_gas") - mean("E3v2_gas", f"prague_register_{kind}_key_gas"), ",.0f")
    if "E0b_encoding" in groups:   # review F12: values the fixed-point encoding must represent
        g = "E0b_encoding"
        mx, _ = seeds_vec(groups, g, "max_abs_partial_sum")
        tr, _ = seeds_vec(groups, g, "training_max_abs_partial_sum")
        am, _ = seeds_vec(groups, g, "argmax_round")
        out.update({"enc_n_splits": int(mx.size),
                    "enc_max_abs_partial_sum": leaf(mx.max(), ",.0f"),
                    "enc_training_max_abs_partial_sum": leaf(tr.max(), ",.0f"),
                    "enc_limit": leaf(2.0 ** 31, ",.0f"),
                    "enc_limit_over_max": leaf(2.0 ** 31 / mx.max(), ".0f"),
                    "enc_headroom_log2_min": leaf(float(np.log2(2.0 ** 31 / mx.max())), ".1f"),
                    "enc_max_in_round0": "in round 0" if np.all(am == 0) else "not always in round 0"})
    if "E2_pq" in groups:
        out["pq_sig_ms_n32_d14"] = leaf(mean("E2_pq", "sign_ms") + 32 * mean("E2_pq", "verify_ms"), ".2f")
    if "E2v2_pq" in groups and "E2_pq" in groups:
        out["v2_setup_auth_over_v1_pq_n32"] = leaf(
            mean("E2v2_pq", "n32_setup_client_ms") / mean("E2_pq", "n32_setup_client_ms"), ".2f")
        out["v2_ctypes_floor_us"] = leaf(1000 * mean("E2v2_pq", "ctypes_call_floor_ms"), ".2f")
        out["v2_py_floor_us"] = leaf(1000 * mean("E2v2_pq", "py_call_floor_ms"), ".2f")
        out["v2_round_pq_over_classical_n16_d14"] = leaf(
            mean("E2v2_pq", "n16_d14_round_ms") / mean("E2v2_classical", "n16_d14_round_ms"), ".2f")
    if "E1_utility" in groups:
        out["E1_secure_over_plain_time"] = leaf(mean("E1_utility", "secure_seconds") / mean("E1_utility", "plain_seconds"), ".1f")
    return out


def analyse(runs: list[dict]) -> dict:
    groups = by_config(runs)
    res = descriptive(groups)
    res.update(hypotheses(groups))
    res.update(derived(groups))
    res["n_runs_completed"] = len(runs)
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-dir", type=Path, default=ROOT / "experiments" / "runs")
    ap.add_argument("--out", type=Path, default=ROOT / "analysis" / "results.json")
    args = ap.parse_args(argv)
    runs = load_runs(args.runs_dir, status="completed")
    results = analyse(runs)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"{len(runs)} completed run(s) -> {len(results)} result keys -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
