"""E3 (RQ3, H4): gas of ledger designs D1, D1k, D2, D4, D3 executed in a local EVM
(ethereumjs 10.1.3) under Prague (EIP-7623 active) and Cancun rules, with real signatures."""
from __future__ import annotations

import os

from experiments import evm
from experiments.common import parse_args, write_metrics
from src.pqfc import crypto, secagg


def hx(b: bytes) -> str:
    return "0x" + b.hex()


def main():
    cfg, seed = parse_args()
    m: dict = {}
    for n in cfg["n_hospitals"]:
        pq = [crypto.sig_keygen("pq") for _ in range(n)]
        cl = [crypto.sig_keygen("classical") for _ in range(n)]
        rounds = {}
        for r in (1, 2):
            digests = [os.urandom(32) for _ in range(n)]      # stand-ins for H(y_i); content irrelevant to gas
            sig_pq = [crypto.sign(k, d) for k, d in zip(pq, digests)]
            sig_cl = [crypto.sign(k, d) for k, d in zip(cl, digests)]
            leaves = [d + s for d, s in zip(digests, sig_pq)]
            rounds[r] = dict(d=digests, pq=sig_pq, cl=sig_cl, root=secagg.merkle_root(leaves), model=os.urandom(32))
        designs = {
            "D1": lambda r, i, R: {"from": i, "fn": "submitUpdate", "args": [r, hx(R["d"][i]), hx(R["pq"][i])]},
            "D1k": lambda r, i, R: {"from": i, "fn": "submitUpdateWithKey",
                                    "args": [r, hx(R["d"][i]), hx(R["pq"][i]), hx(pq[i].pk)]},
            "D2": lambda r, i, R: {"from": i, "fn": "submitUpdate", "args": [r, hx(R["d"][i]), hx(R["cl"][i])]},
            "D4": lambda r, i, R: {"from": i, "fn": "submitUpdate",
                                   "args": [r, hx(R["d"][i]), hx(R["cl"][i] + R["pq"][i])]},
        }
        for hf in cfg["hardforks"]:
            for name, mk in designs.items():
                txs = [mk(r, i, rounds[r]) for r in (1, 2) for i in range(n)]
                out = evm.run(txs, n, hf)
                assert all(s == "ok" for s in out["status"]), (name, out["status"])
                m[f"{hf}_{name}_n{n}_round1_gas"] = sum(out["gas"][:n])
                m[f"{hf}_{name}_n{n}_round2_gas"] = sum(out["gas"][n:])
                m[f"{hf}_{name}_n{n}_tx_gas"] = out["gas"][0]
            txs = [{"from": "agg", "fn": "anchorRound",
                    "args": [r, hx(rounds[r]["root"]), hx(rounds[r]["model"]), n]} for r in (1, 2)]
            out = evm.run(txs, n, hf)
            assert out["status"] == ["ok", "ok"]
            m[f"{hf}_D3_n{n}_round1_gas"], m[f"{hf}_D3_n{n}_round2_gas"] = out["gas"]
            reg = [{"from": i, "fn": "registerKey", "args": [hx(k.pk)]} for i, k in enumerate(pq[:1] + cl[:1])]
            out = evm.run(reg, n, hf)
            m[f"{hf}_register_pq_key_gas"], m[f"{hf}_register_classical_key_gas"] = out["gas"]
            m[f"{hf}_deploy_gas"] = out["deploy_gas"]
            m[f"{hf}_D3_over_D1_n{n}_round1"] = m[f"{hf}_D3_n{n}_round1_gas"] / m[f"{hf}_D1_n{n}_round1_gas"]
    write_metrics(m)


if __name__ == "__main__":
    main()
