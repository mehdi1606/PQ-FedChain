#!/usr/bin/env python3
"""Figures for the manuscript, generated only from analysis/results.json (vector PDF)."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "manuscript" / "figures"
R = json.loads((ROOT / "analysis" / "results.json").read_text(encoding="utf-8"))

plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.linewidth": 0.6, "pdf.fonttype": 42,
                     "axes.spines.top": False, "axes.spines.right": False})
COL = {"classical": "#4C72B0", "pq": "#C44E52", "hybrid": "#8172B2"}
LAB = {"classical": "Classical (Ed25519 + X25519)", "pq": "PQ (ML-DSA-65 + ML-KEM-768)", "hybrid": "Hybrid (both)"}
NS = [4, 8, 16, 32]


def v(k):
    return R[k]["value"] if isinstance(R[k], dict) else R[k]


def fig_latency():
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.4))
    for ax, d, title in ((axes[0], 14, "Clinical model (d = 14)"), (axes[1], 100000, "Larger model (d = 100 000)")):
        for st in ("classical", "pq", "hybrid"):
            m = [v(f"E2_{st}_n{n}_d{d}_round_ms_mean") for n in NS]
            lo = [v(f"E2_{st}_n{n}_d{d}_round_ms_ci_low") for n in NS]
            hi = [v(f"E2_{st}_n{n}_d{d}_round_ms_ci_high") for n in NS]
            ax.plot(NS, m, marker="o", ms=3, lw=1.2, color=COL[st], label=LAB[st])
            ax.fill_between(NS, lo, hi, color=COL[st], alpha=0.2, lw=0)
        ax.set_xscale("log", base=2)
        ax.set_xticks(NS, [str(n) for n in NS])
        ax.set_xlabel("Hospitals n")
        ax.set_title(title, fontsize=8)
        ax.grid(alpha=0.3, lw=0.4)
    axes[0].set_ylabel("Crypto critical path per round (ms)")
    axes[0].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "latency.pdf", bbox_inches="tight")


def fig_gas():
    fig, ax = plt.subplots(figsize=(3.5, 3.1))
    designs = [("D1k", "D1k: PQ sig. + key per update", "#937860", "-"), ("D4", "D4: hybrid sig. per update", "#8172B2", ":"),
               ("D1", "D1: PQ sig. per update", "#C44E52", "-"), ("D2", "D2: Ed25519 sig. per update", "#4C72B0", "-"),
               ("D3", "D3: one Merkle anchor (ours)", "#55A868", "-")]
    for d, lab, c, ls in designs:
        ax.plot(NS, [v(f"E3_gas_prague_{d}_n{n}_round1_gas_mean") for n in NS], marker="o", ms=3, lw=1.2, ls=ls,
                color=c, label=lab)
    ax.axhline(v("gas_lit_onchain_verify"), color="k", ls="--", lw=0.8,
               label="1 on-chain ML-DSA-44 verify (vendor-reported)")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks(NS, [str(n) for n in NS])
    ax.set_xlabel("Hospitals n")
    ax.set_ylabel("Gas per round (Prague rules)")
    ax.grid(alpha=0.3, lw=0.4, which="both")
    ax.legend(frameon=False, fontsize=6, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
    fig.tight_layout()
    fig.savefig(OUT / "gas.pdf", bbox_inches="tight")


def fig_sites():
    sites = [("cleveland", "Cleveland"), ("hungarian", "Hungary"), ("switzerland", "Switzerland"), ("va", "VA")]
    fig, ax = plt.subplots(figsize=(3.5, 2.5))
    xs = range(len(sites))
    w = 0.2
    for k, (pref, lab, c) in enumerate((("local", "Local only", "#BBBBBB"), ("plain", "FedAvg (plaintext)", "#4C72B0"),
                                        ("secure", "PQ secure aggregation", "#C44E52"), ("central", "Pooled (centralised)", "#55A868"))):
        m = [v(f"E1_utility_{pref}_{s}_auc_mean") for s, _ in sites]
        sd = [v(f"E1_utility_{pref}_{s}_auc_sd") for s, _ in sites]
        ax.bar([x + (k - 1.5) * w for x in xs], m, w, yerr=sd, color=c, label=lab, error_kw={"lw": 0.6})
    ax.set_xticks(list(xs), [l for _, l in sites])
    ax.set_ylim(0.4, 1.0)
    ax.set_ylabel("Test AUROC (mean ± sd, 10 seeds)")
    ax.legend(frameon=False, fontsize=6, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout()
    fig.savefig(OUT / "sites.pdf", bbox_inches="tight")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    fig_latency()
    fig_gas()
    fig_sites()
    print("figures written to", OUT)
