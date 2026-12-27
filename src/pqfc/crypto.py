"""Cryptographic building blocks for PQ-FedChain: signature and KEM stacks, KDF, mask PRG.

Stacks:
  classical  Ed25519 signatures, X25519 key agreement          (cryptography / OpenSSL)
  pq         ML-DSA-65 signatures, ML-KEM-768 key encapsulation (liboqs 0.14.0, FIPS 204/203)
  hybrid     both signatures (both must verify); KEM + X25519 secrets combined with HKDF
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey
from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey, X25519PublicKey
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes
from cryptography.hazmat.primitives.kdf.hkdf import HKDF
from .oqs_backend import ml_dsa_65, ml_kem_768

CONTEXT = b"PQFC-v1"  # FIPS 204 domain-separation context string
_RAW = serialization.Encoding.Raw
_RAWPUB = serialization.PublicFormat.Raw
_RAWPRIV = serialization.PrivateFormat.Raw
_NOENC = serialization.NoEncryption()

STACKS = ("classical", "pq", "hybrid")


class SignatureError(Exception):
    pass


# ----------------------------------------------------------------------------- signatures

@dataclass
class SigKey:
    stack: str
    pk: bytes
    sk: object


def sig_keygen(stack: str) -> SigKey:
    if stack == "classical":
        sk = Ed25519PrivateKey.generate()
        return SigKey(stack, sk.public_key().public_bytes(_RAW, _RAWPUB), sk)
    if stack == "pq":
        pk, sk = ml_dsa_65.keygen()
        return SigKey(stack, pk, sk)
    if stack == "hybrid":
        e = sig_keygen("classical")
        p = sig_keygen("pq")
        return SigKey(stack, e.pk + p.pk, (e.sk, p.sk))
    raise ValueError(stack)


def sign(key: SigKey, msg: bytes) -> bytes:
    if key.stack == "classical":
        return key.sk.sign(CONTEXT + msg)  # Ed25519 has no context input; prefix instead
    if key.stack == "pq":
        return ml_dsa_65.sign(key.sk, msg, context=CONTEXT)
    if key.stack == "hybrid":
        e_sk, p_sk = key.sk
        return e_sk.sign(CONTEXT + msg) + ml_dsa_65.sign(p_sk, msg, context=CONTEXT)
    raise ValueError(key.stack)


def verify(stack: str, pk: bytes, msg: bytes, sig: bytes) -> None:
    """Raise SignatureError unless the signature is valid."""
    try:
        if stack == "classical":
            Ed25519PublicKey.from_public_bytes(pk).verify(sig, CONTEXT + msg)
        elif stack == "pq":
            ml_dsa_65.verify(pk, msg, sig, context=CONTEXT)
        elif stack == "hybrid":
            verify("classical", pk[:32], msg, sig[:64])
            verify("pq", pk[32:], msg, sig[64:])
        else:
            raise ValueError(stack)
    except SignatureError:
        raise
    except Exception as e:  # library-specific invalid-signature exceptions
        raise SignatureError(str(e)) from e


SIG_BYTES = {"classical": 64, "pq": ml_dsa_65.SIGNATURE_SIZE, "hybrid": 64 + ml_dsa_65.SIGNATURE_SIZE}
SIG_PK_BYTES = {"classical": 32, "pq": ml_dsa_65.PUBLIC_KEY_SIZE, "hybrid": 32 + ml_dsa_65.PUBLIC_KEY_SIZE}


# ----------------------------------------------------------------------------- key agreement

@dataclass
class KemKey:
    stack: str
    pk: bytes
    sk: object


def kem_keygen(stack: str) -> KemKey:
    if stack == "classical":
        sk = X25519PrivateKey.generate()
        return KemKey(stack, sk.public_key().public_bytes(_RAW, _RAWPUB), sk)
    if stack == "pq":
        pk, sk = ml_kem_768.keygen()
        return KemKey(stack, pk, sk)
    if stack == "hybrid":
        c, p = kem_keygen("classical"), kem_keygen("pq")
        return KemKey(stack, c.pk + p.pk, (c.sk, p.sk))
    raise ValueError(stack)


def encaps(stack: str, peer_pk: bytes) -> tuple[bytes, bytes]:
    """Initiator side: returns (message to send, 32-byte shared secret)."""
    if stack == "classical":
        eph = X25519PrivateKey.generate()
        ss = eph.exchange(X25519PublicKey.from_public_bytes(peer_pk))
        return eph.public_key().public_bytes(_RAW, _RAWPUB), _kdf(ss, b"x25519")
    if stack == "pq":
        ct, ss = ml_kem_768.encaps(peer_pk)
        return ct, _kdf(ss, b"mlkem768")
    if stack == "hybrid":
        ct_c, ss_c = encaps("classical", peer_pk[:32])
        ct_p, ss_p = encaps("pq", peer_pk[32:])
        # combiner binds both ciphertexts and the recipient's public key (review item S5)
        return ct_c + ct_p, _kdf(ss_p + ss_c + ct_c + ct_p + peer_pk, b"hybrid")
    raise ValueError(stack)


def decaps(key: KemKey, ct: bytes) -> bytes:
    if key.stack == "classical":
        ss = key.sk.exchange(X25519PublicKey.from_public_bytes(ct))
        return _kdf(ss, b"x25519")
    if key.stack == "pq":
        return _kdf(ml_kem_768.decaps(key.sk, ct), b"mlkem768")
    if key.stack == "hybrid":
        c_sk, p_sk = key.sk
        ss_c = decaps(KemKey("classical", b"", c_sk), ct[:32])
        ss_p = decaps(KemKey("pq", b"", p_sk), ct[32:])
        return _kdf(ss_p + ss_c + ct + key.pk, b"hybrid")
    raise ValueError(key.stack)


KEM_PK_BYTES = {"classical": 32, "pq": ml_kem_768.PUBLIC_KEY_SIZE, "hybrid": 32 + ml_kem_768.PUBLIC_KEY_SIZE}
KEM_CT_BYTES = {"classical": 32, "pq": ml_kem_768.CIPHERTEXT_SIZE, "hybrid": 32 + ml_kem_768.CIPHERTEXT_SIZE}


# ----------------------------------------------------------------------------- KDF and PRG

def _kdf(ikm: bytes, info: bytes, length: int = 32) -> bytes:
    return HKDF(algorithm=hashes.SHA256(), length=length, salt=None, info=b"PQFC-v1|" + info).derive(ikm)


def round_key(pair_secret: bytes, round_id: int, session: bytes = b"") -> bytes:
    """Per-round mask key bound to the session identifier (review item S4)."""
    return _kdf(pair_secret, b"mask|" + session + b"|" + round_id.to_bytes(8, "big"))


def mask_vector(pair_secret: bytes, round_id: int, length: int, session: bytes = b"") -> np.ndarray:
    """Pseudorandom vector in Z_(2^64)^length: AES-256-CTR keystream keyed by HKDF(secret, round)."""
    enc = Cipher(algorithms.AES(round_key(pair_secret, round_id, session)), modes.CTR(b"\x00" * 16)).encryptor()
    stream = enc.update(b"\x00" * (8 * length)) + enc.finalize()
    return np.frombuffer(stream, dtype="<u8").copy()
