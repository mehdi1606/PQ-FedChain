"""E1 (RQ1, H1): plaintext FedAvg vs PQ secure aggregation on the four UCI Heart Disease sites."""
from __future__ import annotations

import time

import numpy as np
from sklearn.metrics import roc_auc_score

from experiments.common import parse_args, write_metrics
from src.pqfc import fl


def pooled(fed, key):
    return np.vstack([h[key + "_z"] for h in fed]), np.concatenate([h["y" + key[1:]] for h in fed])


def scores(w, fed, prefix, m):
    X, y = pooled(fed, "Xte")
    p = fl.predict(w, X)
    m[f"{prefix}_auc"] = roc_auc_score(y, p)
    m[f"{prefix}_acc"] = float(np.mean((p >= 0.5) == y))
    m[f"{prefix}_brier"] = float(np.mean((p - y) ** 2))
    for h in fed:
        m[f"{prefix}_{h['site']}_auc"] = roc_auc_score(h["yte"], fl.predict(w, h["Xte_z"]))


def main():
    cfg, seed = parse_args()
    hp = cfg["fl"]
    m: dict = {}
    t0 = time.perf_counter()
    w_plain, fed = fl.run_federation(seed, fl.PlainAggregation(), **hp)
    m["plain_seconds"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    sec = fl.SecureAggregation(len(fed), stack=cfg["stack"])
    w_sec, fed_s = fl.run_federation(seed, sec, **hp)
    m["secure_seconds"] = time.perf_counter() - t0
    scores(w_plain, fed, "plain", m)
    scores(w_sec, fed_s, "secure", m)
    m["delta_auc"] = m["secure_auc"] - m["plain_auc"]
    m["max_abs_weight_diff"] = float(np.max(np.abs(w_sec - w_plain)))
    # exploratory context: centralised pooled training and local-only training
    w_c, fed_c = fl.centralized(seed, **hp)
    scores(w_c, fed_c, "central", m)
    for k, h in enumerate(fed):
        w_l = fl.local_train(np.zeros(w_plain.shape), h["Xtr_z"], h["ytr"], np.random.default_rng([seed, 50 + k]),
                             hp["rounds"] * hp["epochs"], hp["batch"], hp["lr"], hp["l2"])
        m[f"local_{h['site']}_auc"] = roc_auc_score(h["yte"], fl.predict(w_l, h["Xte_z"]))
    m["n_train"] = sum(len(h["ytr"]) for h in fed)
    m["n_test"] = sum(len(h["yte"]) for h in fed)
    m["n_parameters"] = len(w_plain)
    write_metrics(m)


if __name__ == "__main__":
    main()
