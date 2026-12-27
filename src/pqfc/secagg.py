"""Pairwise-masked secure aggregation with fixed-point encoding over Z_(2^64).

v2 (post-review): KEM encapsulation keys and ciphertexts are signed by their sender and verified
before use (review item R6); every signature and mask key is bound to a session identifier
(S4); the Merkle tree follows RFC 6962 (S7).

v3 (round-2 review, F7/F8): the session identifier is derived, not a constant. Setup messages
are bound to a pre-session id sid0 = SHA3-256(chainId || registry address || job id); after
setup, rounds use sid = SHA3-256(sid0 || setup-transcript hash), so every update signature and
mask key is bound to the chain, the registry contract, the job and the exact key-agreement
transcript. Decapsulation keys are zeroised as soon as setup ends and pairwise secrets at
session end (best effort in CPython: buffers this module owns are overwritten; copies made
inside third-party libraries are outside its control).
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

import numpy as np

from . import crypto

FRAC_BITS = 32
SCALE = float(1 << FRAC_BITS)


def pre_session_id(chain_id: int, registry: bytes, job_id: bytes) -> bytes:
    """sid0 = SHA3-256("PQFC-sid0" || chainId (32 B) || registry address (20 B) || job id)."""
    if len(registry) != 20:
        raise ValueError("registry must be a 20-byte EVM address")
    return hashlib.sha3_256(b"PQFC-sid0|" + chain_id.to_bytes(32, "big") + registry + b"|" + job_id).digest()


# development default: chain id 1, zero registry address, fixed job id (tests and benchmarks only)
DEFAULT_PRE_SESSION = pre_session_id(1, bytes(20), b"PQFC-dev-job")
DEFAULT_SESSION = DEFAULT_PRE_SESSION   # statement default for callers that sign outside a session


class SetupError(Exception):
    pass


class SessionError(Exception):
    pass


def encode(x: np.ndarray) -> np.ndarray:
    """Real vector -> two's-complement fixed point in Z_(2^64)."""
    q = np.round(np.asarray(x, dtype=np.float64) * SCALE).astype(np.int64)
    return q.view(np.uint64)


def decode(v: np.ndarray) -> np.ndarray:
    return v.view(np.int64).astype(np.float64) / SCALE


def update_digest(round_id: int, hospital: int, y: np.ndarray, session: bytes = DEFAULT_SESSION) -> bytes:
    return hashlib.sha3_256(b"PQFC-update|" + session + b"|" + round_id.to_bytes(8, "big")
                            + hospital.to_bytes(4, "big") + y.astype("<u8").tobytes()).digest()


def signed_message(round_id: int, hospital: int, y: np.ndarray, session: bytes = DEFAULT_SESSION) -> bytes:
    """Message signed for an update: session, round and hospital are bound (replay across rounds and sessions fails)."""
    return (hashlib.sha3_256(session).digest() + round_id.to_bytes(8, "big") + hospital.to_bytes(4, "big")
            + update_digest(round_id, hospital, y, session))


def ek_statement(session: bytes, i: int, ek: bytes) -> bytes:
    return b"PQFC-ek|" + session + b"|" + i.to_bytes(4, "big") + ek


def ct_statement(session: bytes, i: int, j: int, ct: bytes) -> bytes:
    return b"PQFC-ct|" + session + b"|" + i.to_bytes(4, "big") + j.to_bytes(4, "big") + ct


def _zero(buf) -> None:
    if isinstance(buf, bytearray):
        buf[:] = bytes(len(buf))


@dataclass
class Hospital:
    index: int
    stack: str
    pre_session: bytes = DEFAULT_PRE_SESSION
    sig: crypto.SigKey = field(init=False)
    kem: crypto.KemKey = field(init=False)
    ek_sig: bytes = field(init=False)
    session: bytes | None = field(init=False, default=None)   # set by pairwise_setup
    pair_secrets: dict = field(default_factory=dict)

    def __post_init__(self):
        self.sig = crypto.sig_keygen(self.stack)
        self.kem = crypto.kem_keygen(self.stack)   # fresh per session (forward secrecy across sessions)
        self.ek_sig = crypto.sign(self.sig, ek_statement(self.pre_session, self.index, self.kem.pk))

    def erase_kem_key(self) -> None:
        """Zeroise the decapsulation key; it is not needed after setup."""
        sk = self.kem.sk
        for part in (sk if isinstance(sk, tuple) else (sk,)):
            _zero(part)
        self.kem = crypto.KemKey(self.stack, self.kem.pk, None)

    def end_session(self) -> None:
        """Zeroise every pairwise secret and close the session (forward secrecy, review item S6)."""
        for s in self.pair_secrets.values():
            _zero(s)
        self.pair_secrets.clear()
        if self.kem.sk is not None:
            self.erase_kem_key()
        self.session = None

    def masked(self, x: np.ndarray, round_id: int) -> np.ndarray:
        if self.session is None:
            raise SessionError("no open session (setup not run, or session ended)")
        y = x.copy()
        for j, s in self.pair_secrets.items():
            m = crypto.mask_vector(bytes(s), round_id, len(x), self.session)
            if j > self.index:
                y += m          # uint64 arithmetic wraps mod 2^64
            else:
                y -= m
        return y

    def contribution(self, x_real: np.ndarray, round_id: int) -> tuple[np.ndarray, bytes]:
        y = self.masked(encode(x_real), round_id)
        return y, crypto.sign(self.sig, signed_message(round_id, self.index, y, self.session))


def pairwise_setup(hospitals: list[Hospital], tamper=None) -> dict:
    """Authenticated pairwise key agreement. For each pair (i<j): i verifies j's signed
    encapsulation key, encapsulates, signs the ciphertext; j verifies the signature with i's
    registered signature key before decapsulating. `tamper(i, j, ct) -> ct` is a test hook
    that simulates an active adversary relaying the ciphertext. Afterwards every hospital holds
    sid = SHA3-256(sid0 || transcript hash) and has zeroised its decapsulation key.
    Returns bytes sent per hospital."""
    pres = {h.pre_session for h in hospitals}
    if len(pres) != 1:
        raise SetupError("hospitals disagree on the pre-session id (chain, registry or job)")
    sid0 = pres.pop()
    registry = {h.index: h.sig.pk for h in hospitals}   # registered signature keys
    sent = {h.index: 0 for h in hospitals}
    transcript = hashlib.sha3_256(b"PQFC-transcript|" + sid0)
    for h in sorted(hospitals, key=lambda h: h.index):
        transcript.update(h.index.to_bytes(4, "big") + h.kem.pk + h.ek_sig)
    for a in hospitals:
        for b in hospitals:
            if a.index < b.index:
                try:
                    crypto.verify(a.stack, registry[b.index], ek_statement(sid0, b.index, b.kem.pk), b.ek_sig)
                except crypto.SignatureError as e:
                    raise SetupError(f"encapsulation key of hospital {b.index} not authentic") from e
                ct, ss = crypto.encaps(a.stack, b.kem.pk)
                ct_sig = crypto.sign(a.sig, ct_statement(sid0, a.index, b.index, ct))
                sent[a.index] += len(ct) + len(ct_sig)
                if tamper is not None:
                    ct = tamper(a.index, b.index, ct)
                try:
                    crypto.verify(b.stack, registry[a.index], ct_statement(sid0, a.index, b.index, ct), ct_sig)
                except crypto.SignatureError as e:
                    raise SetupError(f"ciphertext from hospital {a.index} rejected before decapsulation") from e
                ss_b = crypto.decaps(b.kem, ct)
                assert ss_b == ss
                transcript.update(a.index.to_bytes(4, "big") + b.index.to_bytes(4, "big") + ct + ct_sig)
                a.pair_secrets[b.index] = bytearray(ss)
                b.pair_secrets[a.index] = bytearray(ss_b)
    sid = hashlib.sha3_256(b"PQFC-sid|" + sid0 + transcript.digest()).digest()
    for h in hospitals:
        h.session = sid
        h.erase_kem_key()
    return sent


class Aggregator:
    def __init__(self, stack: str, registered_keys: dict[int, bytes], session: bytes):
        self.stack = stack
        self.keys = dict(registered_keys)
        self.session = session
        self.seen: set[tuple[int, int]] = set()

    def aggregate(self, round_id: int, submissions: dict[int, tuple[np.ndarray, bytes]]) -> np.ndarray:
        """Verify every signature, reject replays/unknown senders, return the decoded sum."""
        if set(submissions) != set(self.keys):
            raise ValueError("missing or unknown hospitals (no dropout recovery)")
        total = None
        for i, (y, sig) in sorted(submissions.items()):
            if (round_id, i) in self.seen:
                raise ValueError(f"duplicate submission from hospital {i} in round {round_id}")
            crypto.verify(self.stack, self.keys[i], signed_message(round_id, i, y, self.session), sig)
            self.seen.add((round_id, i))
            total = y.copy() if total is None else total + y
        return decode(total)


def merkle_root(leaves: list[bytes]) -> bytes:
    """RFC 6962-style Merkle tree hash with SHA3-256: 0x00/0x01 domain separation, split at the
    largest power of two below n (no duplicated nodes, so the shape is fixed by the leaf count)."""
    if not leaves:
        return hashlib.sha3_256(b"").digest()
    if len(leaves) == 1:
        return hashlib.sha3_256(b"\x00" + leaves[0]).digest()
    k = 1
    while k * 2 < len(leaves):
        k *= 2
    return hashlib.sha3_256(b"\x01" + merkle_root(leaves[:k]) + merkle_root(leaves[k:])).digest()
