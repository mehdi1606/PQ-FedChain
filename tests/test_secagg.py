import numpy as np
import pytest

from src.pqfc import crypto, secagg


@pytest.mark.parametrize("stack", crypto.STACKS)
def test_masks_cancel_and_sum_is_exact(stack):
    rng = np.random.default_rng(1)
    hs = [secagg.Hospital(i, stack) for i in range(5)]
    secagg.pairwise_setup(hs)
    agg = secagg.Aggregator(stack, {h.index: h.sig.pk for h in hs}, hs[0].session)
    xs = [rng.normal(size=20) * 100 for _ in hs]
    subs = {h.index: h.contribution(x, 3) for h, x in zip(hs, xs)}
    total = agg.aggregate(3, subs)
    assert np.max(np.abs(total - np.sum(xs, axis=0))) < 5 * 2.0 ** -32


def test_masked_update_hides_input():
    hs = [secagg.Hospital(i, "pq") for i in range(3)]
    secagg.pairwise_setup(hs)
    y, _ = hs[0].contribution(np.zeros(1000), 1)
    # a masked all-zero vector looks uniform: about half of the top bits are set
    assert 400 < int(np.sum(y >> np.uint64(63))) < 600


def test_tampering_replay_and_unknown_sender_rejected():
    hs = [secagg.Hospital(i, "pq") for i in range(3)]
    secagg.pairwise_setup(hs)
    keys = {h.index: h.sig.pk for h in hs}
    sid = hs[0].session
    subs = {h.index: h.contribution(np.ones(4), 1) for h in hs}
    bad = dict(subs)
    y, s = bad[1]
    y2 = y.copy()
    y2[0] += np.uint64(1)
    bad[1] = (y2, s)
    with pytest.raises(crypto.SignatureError):
        secagg.Aggregator("pq", keys, sid).aggregate(1, bad)
    agg = secagg.Aggregator("pq", keys, sid)
    agg.aggregate(1, subs)
    with pytest.raises(ValueError):                          # replay within the same round
        agg.aggregate(1, subs)
    with pytest.raises(crypto.SignatureError):               # round-1 updates replayed as round 2
        secagg.Aggregator("pq", keys, sid).aggregate(2, subs)
    with pytest.raises(ValueError):                          # missing hospital
        secagg.Aggregator("pq", keys, sid).aggregate(1, {0: subs[0], 1: subs[1]})


def test_hybrid_needs_both_signatures():
    k = crypto.sig_keygen("hybrid")
    sig = crypto.sign(k, b"m")
    crypto.verify("hybrid", k.pk, b"m", sig)
    with pytest.raises(crypto.SignatureError):
        crypto.verify("hybrid", k.pk, b"m", sig[:64] + bytes(len(sig) - 64))
    with pytest.raises(crypto.SignatureError):
        crypto.verify("hybrid", k.pk, b"m", bytes(64) + sig[64:])


def test_encoding_roundtrip_negative_values():
    x = np.array([-3.5, 0.0, 1e6, -1e-9])
    assert np.allclose(secagg.decode(secagg.encode(x)), x, atol=2.0 ** -32)


def test_merkle_root_changes_with_any_leaf():
    leaves = [bytes([i]) * 10 for i in range(5)]
    r = secagg.merkle_root(leaves)
    leaves[3] = b"x"
    assert secagg.merkle_root(leaves) != r


@pytest.mark.parametrize("stack", crypto.STACKS)
def test_tampered_kem_ciphertext_rejected_before_decapsulation(stack):
    hs = [secagg.Hospital(i, stack) for i in range(3)]

    def flip(i, j, ct):
        return bytes([ct[0] ^ 1]) + ct[1:]
    with pytest.raises(secagg.SetupError):
        secagg.pairwise_setup(hs, tamper=flip)


def test_forged_encapsulation_key_rejected():
    hs = [secagg.Hospital(i, "pq") for i in range(3)]
    attacker = crypto.kem_keygen("pq")
    hs[2].kem = attacker                       # substituted key, signature no longer matches
    with pytest.raises(secagg.SetupError):
        secagg.pairwise_setup(hs)


REG_A = bytes.fromhex("11" * 20)
REG_B = bytes.fromhex("22" * 20)


def test_updates_do_not_replay_across_sessions():
    sid0 = secagg.pre_session_id(1, REG_A, b"job-A")
    a = [secagg.Hospital(i, "pq", pre_session=sid0) for i in range(3)]
    secagg.pairwise_setup(a)
    subs = {h.index: h.contribution(np.ones(4), 1) for h in a}
    keys = {h.index: h.sig.pk for h in a}
    secagg.Aggregator("pq", keys, a[0].session).aggregate(1, subs)
    other = [secagg.Hospital(i, "pq", pre_session=secagg.pre_session_id(1, REG_A, b"job-B")) for i in range(3)]
    secagg.pairwise_setup(other)
    with pytest.raises(crypto.SignatureError):
        secagg.Aggregator("pq", keys, other[0].session).aggregate(1, subs)


def test_pre_session_id_binds_chain_registry_and_job():
    base = secagg.pre_session_id(1, REG_A, b"job-A")
    assert len({base,
                secagg.pre_session_id(11155111, REG_A, b"job-A"),   # other chain
                secagg.pre_session_id(1, REG_B, b"job-A"),          # other registry contract
                secagg.pre_session_id(1, REG_A, b"job-B")}) == 4    # other job
    with pytest.raises(ValueError):
        secagg.pre_session_id(1, b"short", b"job-A")


def test_session_id_binds_setup_transcript():
    sid0 = secagg.pre_session_id(1, REG_A, b"job-A")
    a = [secagg.Hospital(i, "pq", pre_session=sid0) for i in range(3)]
    b = [secagg.Hospital(i, "pq", pre_session=sid0) for i in range(3)]
    secagg.pairwise_setup(a)
    secagg.pairwise_setup(b)
    assert len({h.session for h in a}) == 1 and len({h.session for h in b}) == 1
    assert a[0].session != b[0].session != sid0     # same chain/registry/job, different transcript


def test_setup_rejects_mixed_pre_sessions():
    hs = [secagg.Hospital(0, "pq", pre_session=secagg.pre_session_id(1, REG_A, b"job-A")),
          secagg.Hospital(1, "pq", pre_session=secagg.pre_session_id(1, REG_B, b"job-A"))]
    with pytest.raises(secagg.SetupError):
        secagg.pairwise_setup(hs)


@pytest.mark.parametrize("stack", ["pq", "hybrid"])
def test_decapsulation_key_zeroised_after_setup(stack):
    hs = [secagg.Hospital(i, stack) for i in range(3)]
    bufs = [h.kem.sk if stack == "pq" else h.kem.sk[1] for h in hs]   # ML-KEM decapsulation keys
    assert all(isinstance(b, bytearray) and any(b) for b in bufs)
    secagg.pairwise_setup(hs)
    assert all(h.kem.sk is None for h in hs)
    assert all(not any(b) for b in bufs)


def test_end_session_zeroises_pair_secrets_and_blocks_use():
    hs = [secagg.Hospital(i, "pq") for i in range(3)]
    secagg.pairwise_setup(hs)
    secrets = list(hs[0].pair_secrets.values())
    assert secrets and all(any(s) for s in secrets)
    hs[0].end_session()
    assert not hs[0].pair_secrets and hs[0].session is None
    assert all(not any(s) for s in secrets)
    with pytest.raises(secagg.SessionError):
        hs[0].contribution(np.ones(4), 2)


def test_contribution_requires_setup():
    with pytest.raises(secagg.SessionError):
        secagg.Hospital(0, "pq").contribution(np.ones(4), 1)


def test_merkle_root_rfc6962_shape_has_no_duplication_ambiguity():
    leaves = [bytes([i]) for i in range(3)]
    # with last-node duplication, [a,b,c] and [a,b,c,c] would collide; RFC 6962 shape does not
    assert secagg.merkle_root(leaves) != secagg.merkle_root(leaves + [leaves[-1]])
