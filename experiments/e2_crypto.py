"""E2/E4 (RQ2, RQ4, H2, H3): per-round cryptographic latency, setup cost, bytes, and
BFT quorum-certificate cost for one crypto stack (classical | pq | hybrid)."""
from __future__ import annotations

import time

import numpy as np

from experiments.common import parse_args, write_metrics
from src.pqfc import crypto, oqs_backend, secagg


def median_ms(fn, reps):
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        ts.append((time.perf_counter() - t0) * 1e3)
    return float(np.median(ts))


def round_metrics(stack, n, d, reps, rng, m):
    hs = [secagg.Hospital(i, stack) for i in range(n)]
    secagg.pairwise_setup(hs)
    keys = {h.index: h.sig.pk for h in hs}
    xs = [rng.normal(size=d) for _ in hs]
    subs = {h.index: h.contribution(x, 1) for h, x in zip(hs, xs)}
    tag = f"n{n}_d{d}"
    m[f"{tag}_client_ms"] = median_ms(lambda: hs[0].contribution(xs[0], 1), reps)

    def agg_once():
        secagg.Aggregator(stack, keys, hs[0].session).aggregate(1, subs)
    m[f"{tag}_agg_ms"] = median_ms(agg_once, reps)
    m[f"{tag}_round_ms"] = m[f"{tag}_client_ms"] + m[f"{tag}_agg_ms"]
    m[f"{tag}_upload_bytes"] = 8 * d + crypto.SIG_BYTES[stack] + 12


def setup_metrics(stack, n, reps, m):
    """Worst-case hospital (index 0 encapsulates to all n-1 peers) in authenticated pairwise key
    agreement: verify each peer's signed encapsulation key, encapsulate, sign the ciphertext."""
    peers = [secagg.Hospital(j + 1, stack) for j in range(n - 1)]
    sess = secagg.DEFAULT_PRE_SESSION

    def setup_once():
        sk = crypto.sig_keygen(stack)
        kk = crypto.kem_keygen(stack)
        crypto.sign(sk, secagg.ek_statement(sess, 0, kk.pk))
        for p in peers:
            crypto.verify(stack, p.sig.pk, secagg.ek_statement(sess, p.index, p.kem.pk), p.ek_sig)
            ct, _ = crypto.encaps(stack, p.kem.pk)
            crypto.sign(sk, secagg.ct_statement(sess, 0, p.index, ct))
    m[f"n{n}_setup_client_ms"] = median_ms(setup_once, max(5, reps // 3))
    m[f"n{n}_setup_client_bytes"] = (crypto.KEM_PK_BYTES[stack] + crypto.SIG_BYTES[stack]
                                     + (n - 1) * (crypto.KEM_CT_BYTES[stack] + crypto.SIG_BYTES[stack]))


def certificate_metrics(stack, v, reps, m):
    f = (v - 1) // 3
    q = 2 * f + 1
    keys = [crypto.sig_keygen(stack) for _ in range(v)]
    block = b"block-header-hash-" + bytes(14)
    sigs = [(k.pk, crypto.sign(k, block)) for k in keys[:q]]

    def verify_cert():
        for pk, s in sigs:
            crypto.verify(stack, pk, block, s)
    m[f"cert_v{v}_quorum"] = q
    m[f"cert_v{v}_verify_ms"] = median_ms(verify_cert, reps)
    m[f"cert_v{v}_bytes"] = q * crypto.SIG_BYTES[stack]


def primitive_metrics(stack, reps, m):
    k = crypto.sig_keygen(stack)
    msg = bytes(44)
    s = crypto.sign(k, msg)
    kk = crypto.kem_keygen(stack)
    ct, _ = crypto.encaps(stack, kk.pk)
    m["sig_keygen_ms"] = median_ms(lambda: crypto.sig_keygen(stack), reps)
    m["sign_ms"] = median_ms(lambda: crypto.sign(k, msg), reps)
    m["verify_ms"] = median_ms(lambda: crypto.verify(stack, k.pk, msg, s), reps)
    m["kem_keygen_ms"] = median_ms(lambda: crypto.kem_keygen(stack), reps)
    m["encaps_ms"] = median_ms(lambda: crypto.encaps(stack, kk.pk), reps)
    m["decaps_ms"] = median_ms(lambda: crypto.decaps(kk, ct), reps)
    m["py_call_floor_ms"] = median_ms(lambda: None, reps)
    m["ctypes_call_floor_ms"] = median_ms(oqs_backend._lib.OQS_version, reps)
    m["sig_bytes"] = crypto.SIG_BYTES[stack]
    m["sig_pk_bytes"] = crypto.SIG_PK_BYTES[stack]
    m["kem_pk_bytes"] = crypto.KEM_PK_BYTES[stack]
    m["kem_ct_bytes"] = crypto.KEM_CT_BYTES[stack]


def main():
    cfg, seed = parse_args()
    stack, reps = cfg["stack"], cfg["reps"]
    rng = np.random.default_rng(seed)
    m: dict = {}
    for _ in range(cfg.get("warmup", 50)):           # warm caches / lazy initialisation
        crypto.sign(crypto.sig_keygen(stack), b"warmup")
    primitive_metrics(stack, reps, m)
    for n in cfg["n_hospitals"]:
        setup_metrics(stack, n, reps, m)
        for d in cfg["model_dims"]:
            round_metrics(stack, n, d, reps, rng, m)
    for v in cfg["committee_sizes"]:
        certificate_metrics(stack, v, reps, m)
    write_metrics(m)


if __name__ == "__main__":
    main()
