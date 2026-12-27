"""Known-answer / cross-implementation tests for the PQ primitives (gate G5).

No official NIST ACVP vector files are vendored, so each primitive is checked against an
independent implementation: liboqs 0.14.0 (used in the experiments, via src/pqfc/oqs_backend.py)
versus the pure-Python reference implementations dilithium-py (ML-DSA, FIPS 204) and kyber-py
(ML-KEM, FIPS 203), and versus pqcrypto 1.0.0 (a third, independently compiled implementation).
Outputs of one implementation serve as known answers for the other, in both directions,
plus deterministic known-answer checks of derandomised internal functions and of the
FIPS 204/203 parameter sizes.
"""
import pytest
from dilithium_py.ml_dsa import ML_DSA_44, ML_DSA_65, ML_DSA_87
from kyber_py.ml_kem import ML_KEM_512, ML_KEM_768, ML_KEM_1024
import pqcrypto.kem.ml_kem_768 as pqc_kem768
import pqcrypto.sign.ml_dsa_65 as pqc_dsa65

from src.pqfc.oqs_backend import ml_dsa_44, ml_dsa_65, ml_dsa_87, ml_kem_512, ml_kem_768, ml_kem_1024

DSA = [(ml_dsa_44, ML_DSA_44, (1312, 2560, 2420)), (ml_dsa_65, ML_DSA_65, (1952, 4032, 3309)),
       (ml_dsa_87, ML_DSA_87, (2592, 4896, 4627))]
KEM = [(ml_kem_512, ML_KEM_512, (800, 1632, 768)), (ml_kem_768, ML_KEM_768, (1184, 2400, 1088)),
       (ml_kem_1024, ML_KEM_1024, (1568, 3168, 1568))]


@pytest.mark.parametrize("fast,ref,sizes", DSA)
def test_ml_dsa_known_answer_sizes_and_interop(fast, ref, sizes):
    assert (fast.PUBLIC_KEY_SIZE, fast.SECRET_KEY_SIZE, fast.SIGNATURE_SIZE) == sizes  # FIPS 204 Table 2
    msg, ctx = b"known-answer message", b"PQFC-v1"
    pk, sk = fast.keygen()
    sig = fast.sign(sk, msg, context=ctx)
    assert ref.verify(pk, msg, sig, ctx=ctx)                 # compiled -> reference
    assert not ref.verify(pk, msg + b"!", sig, ctx=ctx)
    pk2, sk2 = ref.keygen()
    sig2 = ref.sign(sk2, msg, ctx=ctx)
    fast.verify(pk2, msg, sig2, context=ctx)                 # reference -> compiled (raises if invalid)
    with pytest.raises(Exception):
        fast.verify(pk2, msg, sig2, context=b"other-context")


def test_ml_dsa_deterministic_known_answer():
    """Seeded key generation is deterministic (FIPS 204 ML-DSA.KeyGen_internal)."""
    seed = bytes(range(32))
    a = ML_DSA_65._keygen_internal(seed)
    b = ML_DSA_65._keygen_internal(seed)
    assert a == b and len(a[0]) == 1952


@pytest.mark.parametrize("fast,ref,sizes", KEM)
def test_ml_kem_known_answer_sizes_and_interop(fast, ref, sizes):
    assert (fast.PUBLIC_KEY_SIZE, fast.SECRET_KEY_SIZE, fast.CIPHERTEXT_SIZE) == sizes  # FIPS 203 Table 3
    ek, dk = fast.keygen()
    ss_ref, ct = ref.encaps(ek)                               # reference encapsulates to compiled key
    assert fast.decaps(dk, ct) == ss_ref
    ek2, dk2 = ref.keygen()
    ct2, ss2 = fast.encaps(ek2)                               # compiled encapsulates to reference key
    assert ref.decaps(dk2, ct2) == ss2


def test_ml_kem_deterministic_known_answer():
    """Derandomised ML-KEM (FIPS 203 internal functions) gives repeatable answers,
    and the compiled implementation decapsulates the reference ciphertext to the same key."""
    d, z, m = bytes(32), bytes([1] * 32), bytes([2] * 32)
    ek, dk = ML_KEM_768._keygen_internal(d, z)
    k1, c1 = ML_KEM_768._encaps_internal(ek, m)
    k2, c2 = ML_KEM_768._encaps_internal(ek, m)
    assert (k1, c1) == (k2, c2)
    assert ML_KEM_768._decaps_internal(dk, c1) == k1
    assert ml_kem_768.decaps(dk, c1) == k1
    assert pqc_kem768.decaps(dk, c1) == k1


def test_three_way_ml_dsa_65_interop():
    pk, sk = ml_dsa_65.keygen()
    sig = ml_dsa_65.sign(sk, b"m", context=b"PQFC-v1")
    pqc_dsa65.verify(pk, b"m", sig, context=b"PQFC-v1")
    pk2, sk2 = pqc_dsa65.keygen()
    ml_dsa_65.verify(pk2, b"m", pqc_dsa65.sign(sk2, b"m", context=b"PQFC-v1"), context=b"PQFC-v1")
