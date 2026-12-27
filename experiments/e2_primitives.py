"""E2 exploratory: primitive micro-benchmarks for all ML-DSA / ML-KEM parameter sets and
the classical Ed25519 / X25519 baselines (medians of `reps` calls)."""
from __future__ import annotations

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey

from experiments.common import parse_args, write_metrics
from experiments.e2_crypto import median_ms
from src.pqfc.oqs_backend import ml_dsa_44, ml_dsa_65, ml_dsa_87, ml_kem_512, ml_kem_768, ml_kem_1024


def main():
    cfg, _seed = parse_args()
    reps = cfg["reps"]
    m: dict = {}
    msg = bytes(44)
    for name, mod in (("mldsa44", ml_dsa_44), ("mldsa65", ml_dsa_65), ("mldsa87", ml_dsa_87)):
        pk, sk = mod.keygen()
        sig = mod.sign(sk, msg)
        m[f"{name}_keygen_ms"] = median_ms(mod.keygen, reps)
        m[f"{name}_sign_ms"] = median_ms(lambda: mod.sign(sk, msg), reps)
        m[f"{name}_verify_ms"] = median_ms(lambda: mod.verify(pk, msg, sig), reps)
        m[f"{name}_pk_bytes"], m[f"{name}_sig_bytes"] = mod.PUBLIC_KEY_SIZE, mod.SIGNATURE_SIZE
    for name, mod in (("mlkem512", ml_kem_512), ("mlkem768", ml_kem_768), ("mlkem1024", ml_kem_1024)):
        ek, dk = mod.keygen()
        ct, _ = mod.encaps(ek)
        m[f"{name}_keygen_ms"] = median_ms(mod.keygen, reps)
        m[f"{name}_encaps_ms"] = median_ms(lambda: mod.encaps(ek), reps)
        m[f"{name}_decaps_ms"] = median_ms(lambda: mod.decaps(dk, ct), reps)
        m[f"{name}_pk_bytes"], m[f"{name}_ct_bytes"] = mod.PUBLIC_KEY_SIZE, mod.CIPHERTEXT_SIZE
    ek = Ed25519PrivateKey.generate()
    s = ek.sign(msg)
    pub = ek.public_key()
    m["ed25519_keygen_ms"] = median_ms(Ed25519PrivateKey.generate, reps)
    m["ed25519_sign_ms"] = median_ms(lambda: ek.sign(msg), reps)
    m["ed25519_verify_ms"] = median_ms(lambda: pub.verify(s, msg), reps)
    a, b = X25519PrivateKey.generate(), X25519PrivateKey.generate()
    bp = b.public_key()
    m["x25519_keygen_ms"] = median_ms(X25519PrivateKey.generate, reps)
    m["x25519_exchange_ms"] = median_ms(lambda: a.exchange(bp), reps)
    write_metrics(m)


if __name__ == "__main__":
    main()
