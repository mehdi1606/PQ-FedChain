"""E3 v2 (post-review, exploratory; preregistration Addendum A): gas of ledger designs with the
revised registry (append-only, registrar-admitted keys), plus designs that separate the two
effects mixed in v1 (review item R4):
  D1  per-update ML-DSA-65 signature in calldata      D2  per-update Ed25519 signature
  D1k per-update signature + public key               D4  per-update hybrid signature
  D6  per-update hash only (no signature on-chain)    -> isolates calldata cost of signatures
  D5  one batched transaction with all n signed updates in calldata (on-chain availability)
                                                       -> isolates batching (one intrinsic charge)
  D3  one anchor, full record (3 slots)               D3c one anchor, single-slot commitment
Executed in ethereumjs 10.1.3 under Prague and Cancun rules with real keys and signatures."""
from __future__ import annotations

import os

from experiments import evm
from experiments.common import parse_args, write_metrics
from src.pqfc import crypto, secagg


def hx(b: bytes) -> str:
    return "0x" + b.hex()


def registrations(pq, approval):
    return [{"from": "reg", "fn": "registerKey", "args": [f"@{i}", hx(k.pk), hx(approval), 1]} for i, k in enumerate(pq)]


def main():
    cfg, _seed = parse_args()
    m: dict = {}
    for n in cfg["n_hospitals"]:
        pq = [crypto.sig_keygen("pq") for _ in range(n)]
        cl = [crypto.sig_keygen("classical") for _ in range(n)]
        approval = os.urandom(32)   # stands in for H(ML-DSA-quorum-signed registration statement)
        rounds = {}
        for r in (1, 2):
            digests = [os.urandom(32) for _ in range(n)]
            sig_pq = [crypto.sign(k, d) for k, d in zip(pq, digests)]
            sig_cl = [crypto.sign(k, d) for k, d in zip(cl, digests)]
            leaves = [d + s for d, s in zip(digests, sig_pq)]
            rounds[r] = dict(d=digests, pq=sig_pq, cl=sig_cl, root=secagg.merkle_root(leaves),
                             model=os.urandom(32), batch=b"".join(leaves))
        per_update = {
            "D1": lambda r, i, R: {"from": i, "fn": "submitUpdate", "args": [r, hx(R["d"][i]), hx(R["pq"][i])]},
            "D1k": lambda r, i, R: {"from": i, "fn": "submitUpdateWithKey",
                                    "args": [r, hx(R["d"][i]), hx(R["pq"][i]), hx(pq[i].pk)]},
            "D2": lambda r, i, R: {"from": i, "fn": "submitUpdate", "args": [r, hx(R["d"][i]), hx(R["cl"][i])]},
            "D4": lambda r, i, R: {"from": i, "fn": "submitUpdate",
                                   "args": [r, hx(R["d"][i]), hx(R["cl"][i] + R["pq"][i])]},
            "D6": lambda r, i, R: {"from": i, "fn": "submitUpdate", "args": [r, hx(R["d"][i]), "0x"]},
        }
        per_round = {
            "D3": lambda r, R: {"from": "agg", "fn": "anchorRound", "args": [r, hx(R["root"]), hx(R["model"]), n]},
            "D3c": lambda r, R: {"from": "agg", "fn": "anchorRoundCompact", "args": [r, hx(R["root"]), hx(R["model"]), n]},
            "D5": lambda r, R: {"from": "agg", "fn": "submitBatch", "args": [r, hx(R["root"]), hx(R["batch"])]},
        }
        for hf in cfg["hardforks"]:
            reg = registrations(pq, approval)
            for name, mk in per_update.items():
                txs = reg + [mk(r, i, rounds[r]) for r in (1, 2) for i in range(n)]
                out = evm.run(txs, n, hf)
                assert all(s == "ok" for s in out["status"]), (name, out["status"])
                g = out["gas"][len(reg):]
                m[f"{hf}_{name}_n{n}_round1_gas"] = sum(g[:n])
                m[f"{hf}_{name}_n{n}_round2_gas"] = sum(g[n:])
                if name == "D1":
                    m[f"{hf}_register_pq_key_gas"] = out["gas"][0]
            for name, mk in per_round.items():
                out = evm.run([mk(r, rounds[r]) for r in (1, 2)], n, hf)
                assert out["status"] == ["ok", "ok"], (name, out["status"])
                m[f"{hf}_{name}_n{n}_round1_gas"], m[f"{hf}_{name}_n{n}_round2_gas"] = out["gas"]
            out = evm.run([{"from": "reg", "fn": "registerKey", "args": ["@0", hx(cl[0].pk), hx(approval), 1]}], n, hf)
            m[f"{hf}_register_classical_key_gas"] = out["gas"][0]
            m[f"{hf}_deploy_gas"] = out["deploy_gas"]
    write_metrics(m)


if __name__ == "__main__":
    main()
