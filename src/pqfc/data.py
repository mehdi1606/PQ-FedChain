"""UCI Heart Disease (four sites) as four federated hospitals.

Preprocessing per experiments/preregistration.md: 13 features (cp and restecg one-hot),
missing values imputed with the *federated global* training mean, features standardised with
the federated global training mean/sd. Global statistics are computed by an aggregation
callback so that the secure condition obtains them through secure aggregation too.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "open" / "heart_disease"
SITES = ("cleveland", "hungarian", "switzerland", "va")
COLS = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg", "thalach", "exang",
        "oldpeak", "slope", "ca", "thal", "num"]
FEATURES = ["age", "sex", "trestbps", "chol", "fbs", "thalach", "exang", "oldpeak",
            "cp_2", "cp_3", "cp_4", "restecg_1", "restecg_2"]


def load_site(site: str) -> tuple[np.ndarray, np.ndarray]:
    rows = []
    for line in (DATA_DIR / f"processed.{site}.data").read_text().splitlines():
        if line.strip():
            rows.append([np.nan if v.strip() == "?" else float(v) for v in line.split(",")])
    a = np.array(rows, dtype=float)
    col = {c: a[:, k] for k, c in enumerate(COLS)}
    for c in ("chol", "trestbps"):           # physiologically impossible zeros encode missing
        col[c] = np.where(col[c] == 0, np.nan, col[c])
    cp, re = col["cp"], col["restecg"]
    feats = [col["age"], col["sex"], col["trestbps"], col["chol"], col["fbs"], col["thalach"],
             col["exang"], col["oldpeak"],
             _onehot(cp, 2), _onehot(cp, 3), _onehot(cp, 4), _onehot(re, 1), _onehot(re, 2)]
    X = np.column_stack(feats)
    y = (col["num"] > 0).astype(float)
    return X, y


def _onehot(v: np.ndarray, level: float) -> np.ndarray:
    return np.where(np.isnan(v), np.nan, (v == level).astype(float))


def stratified_split(y: np.ndarray, rng: np.random.Generator, test_frac: float = 0.3):
    test = []
    for cls in (0.0, 1.0):
        idx = np.flatnonzero(y == cls)
        rng.shuffle(idx)
        test.extend(idx[: int(round(test_frac * len(idx)))])
    mask = np.zeros(len(y), bool)
    mask[test] = True
    return np.flatnonzero(~mask), np.flatnonzero(mask)


def load_federation(seed: int):
    """Return list of dicts per hospital with raw train/test arrays (before imputation)."""
    rng = np.random.default_rng(seed)
    out = []
    for site in SITES:
        X, y = load_site(site)
        tr, te = stratified_split(y, rng)
        out.append({"site": site, "Xtr": X[tr], "ytr": y[tr], "Xte": X[te], "yte": y[te]})
    return out


def local_stats(X: np.ndarray) -> np.ndarray:
    """[count_j, sum_j, sumsq_j] per feature over non-missing values (flattened)."""
    m = ~np.isnan(X)
    Z = np.where(m, X, 0.0)
    return np.concatenate([m.sum(0), Z.sum(0), (Z ** 2).sum(0)]).astype(float)


def finalize_stats(total: np.ndarray, d: int) -> tuple[np.ndarray, np.ndarray]:
    cnt, s, ss = total[:d], total[d:2 * d], total[2 * d:]
    mean = s / cnt
    var = ss / cnt - mean ** 2
    sd = np.sqrt(np.maximum(var, 1e-12))
    return mean, sd


def preprocess(fed: list[dict], mean: np.ndarray, sd: np.ndarray) -> None:
    for h in fed:
        for k in ("Xtr", "Xte"):
            X = np.where(np.isnan(h[k]), mean, h[k])
            h[k + "_z"] = (X - mean) / sd
