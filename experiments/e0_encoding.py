"""E0b (exploratory, Addendum B / round-2 review item F12): magnitude of every value that the
fixed-point encoding must represent. Runs the federation of one split with plaintext
aggregation (the secure aggregate is identical, H1) and records the largest absolute value of
any single contribution and of any partial sum over hospitals, over all coordinates and rounds
(round 0 = global feature statistics). The encoding is exact while these stay below 2^31.
Aggregate values only."""
from __future__ import annotations

import numpy as np

from experiments.common import parse_args, write_metrics
from src.pqfc import fl

LIMIT = 2.0 ** 31   # signed 64-bit integers with 32 fractional bits


class RecordingAggregation(fl.PlainAggregation):
    name = "plain-recording"

    def __init__(self):
        self.max_contribution = {}
        self.max_partial = {}

    def sum(self, round_id, vectors):
        partial = np.cumsum(np.vstack(vectors), axis=0)        # sums over hospitals 1..k, k = 1..n
        self.max_contribution[round_id] = float(np.max(np.abs(vectors)))
        self.max_partial[round_id] = float(np.max(np.abs(partial)))
        return super().sum(round_id, vectors)


def main():
    cfg, seed = parse_args()
    f = cfg["fl"]
    agg = RecordingAggregation()
    fl.run_federation(seed, agg, rounds=f["rounds"], epochs=f["epochs"], batch=f["batch"], lr=f["lr"], l2=f["l2"])
    later = [r for r in agg.max_partial if r > 0]
    m = {
        "round0_max_abs_partial_sum": agg.max_partial[0],
        "round0_max_abs_contribution": agg.max_contribution[0],
        "training_max_abs_partial_sum": max(agg.max_partial[r] for r in later),
        "max_abs_partial_sum": max(agg.max_partial.values()),
        "argmax_round": int(max(agg.max_partial, key=agg.max_partial.get)),
        "headroom_log2": float(np.log2(LIMIT / max(agg.max_partial.values()))),
        "rounds_recorded": len(agg.max_partial),
    }
    write_metrics(m)


if __name__ == "__main__":
    main()
