"""E0 (descriptive, Addendum A / review item S9): per-site record counts, prevalence,
missingness and split sizes of the UCI Heart Disease data as used by the experiments.
Aggregate counts only."""
from __future__ import annotations

import numpy as np

from experiments.common import parse_args, write_metrics
from src.pqfc import data


def main():
    _cfg, seed = parse_args()
    m: dict = {}
    fed = data.load_federation(seed)
    for h in fed:
        s = h["site"]
        X = np.vstack([h["Xtr"], h["Xte"]])
        y = np.concatenate([h["ytr"], h["yte"]])
        m[f"{s}_records"] = len(y)
        m[f"{s}_prevalence_pct"] = 100 * float(y.mean())
        m[f"{s}_negatives"] = int((y == 0).sum())
        m[f"{s}_train"] = len(h["ytr"])
        m[f"{s}_test"] = len(h["yte"])
        m[f"{s}_test_negatives"] = int((h["yte"] == 0).sum())
        m[f"{s}_chol_missing_pct"] = 100 * float(np.isnan(X[:, data.FEATURES.index("chol")]).mean())
        m[f"{s}_any_missing_pct"] = 100 * float(np.isnan(X).any(axis=1).mean())
    m["total_records"] = sum(m[f"{h['site']}_records"] for h in fed)
    write_metrics(m)


if __name__ == "__main__":
    main()
