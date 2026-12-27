"""Federated logistic regression: plaintext FedAvg vs PQ secure aggregation."""
from __future__ import annotations

import numpy as np

from . import data, secagg


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -40, 40)))


def add_bias(X):
    return np.hstack([X, np.ones((len(X), 1))])


def local_train(w, X, y, rng, epochs=5, batch=32, lr=0.05, l2=1e-3):
    w = w.copy()
    Xb = add_bias(X)
    n = len(y)
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch):
            b = order[s:s + batch]
            p = sigmoid(Xb[b] @ w)
            g = Xb[b].T @ (p - y[b]) / len(b)
            g[:-1] += l2 * w[:-1]
            w -= lr * g
    return w


def predict(w, X):
    return sigmoid(add_bias(X) @ w)


class PlainAggregation:
    """Plaintext weighted FedAvg (float64)."""
    name = "plain"

    def sum(self, round_id: int, vectors: list[np.ndarray]) -> np.ndarray:
        return np.sum(vectors, axis=0)


class SecureAggregation:
    """PQ secure aggregation: fixed point + ML-KEM-derived pairwise masks + ML-DSA-65 signatures."""
    name = "secure"

    def __init__(self, n: int, stack: str = "pq"):
        self.hospitals = [secagg.Hospital(i, stack) for i in range(n)]
        self.setup_bytes = secagg.pairwise_setup(self.hospitals)
        self.agg = secagg.Aggregator(stack, {h.index: h.sig.pk for h in self.hospitals},
                                     session=self.hospitals[0].session)
        self.leaves: dict[int, list[bytes]] = {}

    def sum(self, round_id: int, vectors: list[np.ndarray]) -> np.ndarray:
        subs = {h.index: h.contribution(v, round_id) for h, v in zip(self.hospitals, vectors)}
        self.leaves[round_id] = [secagg.signed_message(round_id, i, y, self.agg.session) + sig for i, (y, sig) in sorted(subs.items())]
        return self.agg.aggregate(round_id, subs)


def run_federation(seed: int, aggregation, rounds=50, epochs=5, batch=32, lr=0.05, l2=1e-3):
    fed = data.load_federation(seed)
    d = len(data.FEATURES)
    # round 0: global statistics for imputation/standardisation through the same aggregation
    total = aggregation.sum(0, [data.local_stats(h["Xtr"]) for h in fed])
    mean, sd = data.finalize_stats(total, d)
    data.preprocess(fed, mean, sd)
    w = np.zeros(d + 1)
    rngs = [np.random.default_rng([seed, k]) for k in range(len(fed))]
    for r in range(1, rounds + 1):
        contribs = []
        for h, rng in zip(fed, rngs):
            wi = local_train(w, h["Xtr_z"], h["ytr"], rng, epochs, batch, lr, l2)
            ni = float(len(h["ytr"]))
            contribs.append(np.concatenate([ni * wi, [ni]]))
        s = aggregation.sum(r, contribs)
        w = s[:-1] / s[-1]
    return w, fed


def centralized(seed: int, rounds=50, epochs=5, batch=32, lr=0.05, l2=1e-3):
    """Exploratory context: pooled training with the same total number of epochs."""
    w0, fed = run_federation(seed, PlainAggregation(), rounds=0)
    X = np.vstack([h["Xtr_z"] for h in fed])
    y = np.concatenate([h["ytr"] for h in fed])
    w = local_train(np.zeros(X.shape[1] + 1), X, y, np.random.default_rng([seed, 99]), rounds * epochs, batch, lr, l2)
    return w, fed
