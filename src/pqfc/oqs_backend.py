"""Minimal ctypes binding to liboqs (Open Quantum Safe) for ML-DSA and ML-KEM.

liboqs 0.14.0 is built from source by `env/build_liboqs.sh` into `.deps/oqs`. The module
objects returned by `sig(name)` / `kem(name)` mirror the small API used by this project:
keygen(), sign(sk, msg, context), verify(pk, msg, sig, context), encaps(pk), decaps(sk, ct)
and the size constants.
"""
from __future__ import annotations

import ctypes as C
import os
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LIB_DIR = Path(os.environ.get("OQS_INSTALL_PATH", ROOT / ".deps" / "oqs")) / "bin"


def _load():
    if hasattr(os, "add_dll_directory"):
        os.add_dll_directory(str(LIB_DIR))
        gcc = shutil.which("gcc")
        if gcc:  # MinGW runtime libraries live next to gcc
            os.add_dll_directory(str(Path(gcc).parent))
    for name in ("liboqs.dll", "liboqs.so", "liboqs.dylib"):
        p = LIB_DIR / name
        if p.exists():
            return C.CDLL(str(p))
    return C.CDLL("liboqs")


_lib = _load()
_u8p = C.POINTER(C.c_uint8)
_lib.OQS_version.restype = C.c_char_p
_lib.OQS_SIG_new.restype = C.c_void_p
_lib.OQS_SIG_new.argtypes = [C.c_char_p]
_lib.OQS_KEM_new.restype = C.c_void_p
_lib.OQS_KEM_new.argtypes = [C.c_char_p]
_lib.OQS_SIG_keypair.argtypes = [C.c_void_p, C.c_char_p, C.c_char_p]
_lib.OQS_SIG_sign_with_ctx_str.argtypes = [C.c_void_p, C.c_char_p, C.POINTER(C.c_size_t), C.c_char_p, C.c_size_t,
                                           C.c_char_p, C.c_size_t, C.c_char_p]
_lib.OQS_SIG_verify_with_ctx_str.argtypes = [C.c_void_p, C.c_char_p, C.c_size_t, C.c_char_p, C.c_size_t,
                                             C.c_char_p, C.c_size_t, C.c_char_p]
_lib.OQS_KEM_keypair.argtypes = [C.c_void_p, C.c_char_p, C.c_char_p]
_lib.OQS_KEM_encaps.argtypes = [C.c_void_p, C.c_char_p, C.c_char_p, C.c_char_p]
_lib.OQS_KEM_decaps.argtypes = [C.c_void_p, C.c_char_p, C.c_char_p, C.c_char_p]


class _SigStruct(C.Structure):
    _fields_ = [("method_name", C.c_char_p), ("alg_version", C.c_char_p), ("claimed_nist_level", C.c_uint8),
                ("euf_cma", C.c_bool), ("suf_cma", C.c_bool), ("sig_with_ctx_support", C.c_bool),
                ("length_public_key", C.c_size_t), ("length_secret_key", C.c_size_t),
                ("length_signature", C.c_size_t)]


class _KemStruct(C.Structure):
    _fields_ = [("method_name", C.c_char_p), ("alg_version", C.c_char_p), ("claimed_nist_level", C.c_uint8),
                ("ind_cca", C.c_bool), ("length_public_key", C.c_size_t), ("length_secret_key", C.c_size_t),
                ("length_ciphertext", C.c_size_t), ("length_shared_secret", C.c_size_t)]


VERSION = _lib.OQS_version().decode()


class InvalidSignature(Exception):
    pass


class Sig:
    def __init__(self, name: str):
        self._p = _lib.OQS_SIG_new(name.encode())
        if not self._p:
            raise ValueError(f"liboqs does not provide {name}")
        s = C.cast(self._p, C.POINTER(_SigStruct)).contents
        self.name = name
        self.PUBLIC_KEY_SIZE, self.SECRET_KEY_SIZE, self.SIGNATURE_SIZE = (
            s.length_public_key, s.length_secret_key, s.length_signature)

    def keygen(self) -> tuple[bytes, bytes]:
        pk, sk = C.create_string_buffer(self.PUBLIC_KEY_SIZE), C.create_string_buffer(self.SECRET_KEY_SIZE)
        if _lib.OQS_SIG_keypair(self._p, pk, sk) != 0:
            raise RuntimeError("keypair failed")
        return pk.raw, sk.raw

    def sign(self, sk: bytes, msg: bytes, context: bytes = b"") -> bytes:
        sig = C.create_string_buffer(self.SIGNATURE_SIZE)
        n = C.c_size_t(0)
        if _lib.OQS_SIG_sign_with_ctx_str(self._p, sig, C.byref(n), msg, len(msg), context, len(context), sk) != 0:
            raise RuntimeError("sign failed")
        return sig.raw[: n.value]

    def verify(self, pk: bytes, msg: bytes, sig: bytes, context: bytes = b"") -> None:
        if _lib.OQS_SIG_verify_with_ctx_str(self._p, msg, len(msg), sig, len(sig), context, len(context), pk) != 0:
            raise InvalidSignature(self.name)


class Kem:
    def __init__(self, name: str):
        self._p = _lib.OQS_KEM_new(name.encode())
        if not self._p:
            raise ValueError(f"liboqs does not provide {name}")
        s = C.cast(self._p, C.POINTER(_KemStruct)).contents
        self.name = name
        self.PUBLIC_KEY_SIZE, self.SECRET_KEY_SIZE, self.CIPHERTEXT_SIZE, self.SHARED_SECRET_SIZE = (
            s.length_public_key, s.length_secret_key, s.length_ciphertext, s.length_shared_secret)

    def keygen(self) -> tuple[bytes, bytes]:
        pk, sk = C.create_string_buffer(self.PUBLIC_KEY_SIZE), C.create_string_buffer(self.SECRET_KEY_SIZE)
        if _lib.OQS_KEM_keypair(self._p, pk, sk) != 0:
            raise RuntimeError("keypair failed")
        # decapsulation key returned as a mutable buffer so it can be zeroised at session end (F8)
        out = bytearray(sk.raw)
        C.memset(sk, 0, self.SECRET_KEY_SIZE)
        return pk.raw, out

    def encaps(self, pk: bytes) -> tuple[bytes, bytes]:
        ct, ss = C.create_string_buffer(self.CIPHERTEXT_SIZE), C.create_string_buffer(self.SHARED_SECRET_SIZE)
        if _lib.OQS_KEM_encaps(self._p, ct, ss, pk) != 0:
            raise RuntimeError("encaps failed")
        return ct.raw, ss.raw

    def decaps(self, sk, ct: bytes) -> bytes:
        ss = C.create_string_buffer(self.SHARED_SECRET_SIZE)
        if isinstance(sk, bytearray):
            sk = (C.c_char * len(sk)).from_buffer(sk)   # no copy, so zeroising the bytearray erases it
        if _lib.OQS_KEM_decaps(self._p, ss, ct, sk) != 0:
            raise RuntimeError("decaps failed")
        return ss.raw


ml_dsa_44, ml_dsa_65, ml_dsa_87 = Sig("ML-DSA-44"), Sig("ML-DSA-65"), Sig("ML-DSA-87")
ml_kem_512, ml_kem_768, ml_kem_1024 = Kem("ML-KEM-512"), Kem("ML-KEM-768"), Kem("ML-KEM-1024")
