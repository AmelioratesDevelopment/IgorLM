"""minisign signatures verified in-process, and the built-in keyring (feature_release_updates
FR-3, FR-19, Task 1.4; decision D-A1).

The formats are minisign's (https://jedisct1.github.io/minisign/):

    public key  untrusted comment: <text>
                base64( "Ed" || key_id[8] || ed25519_public_key[32] )

    signature   untrusted comment: <text>
                base64( "ED" || key_id[8] || ed25519(BLAKE2b-512(message))[64] )
                trusted comment: <text>
                base64( ed25519(signature[64] || trusted_comment_bytes)[64] )

Only the prehashed `ED` algorithm is accepted (the legacy `Ed` signs the raw message). Both the
signature and the global signature, which binds the trusted comment, must verify. The key is
chosen by the key id in the signature from a keyring of one or more trusted keys, so a release can
ship the next key before it is used (rotation, FR-19). Every refusal is a VerifyError with a typed
`reason`: "format", "algorithm", "unknown-key", "signature" or "global-signature".

The Task 0.3 golden vectors (tests/fixtures/release/minisign/, made by the real minisign CLI) pin
this module to minisign itself.
"""
from __future__ import annotations

import base64
import binascii
import hashlib
import os
from collections.abc import Iterable
from dataclasses import dataclass

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

KEYS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "keys")
KEY_ALGORITHM = b"Ed"
SIG_ALGORITHM = b"ED"                     # BLAKE2b-512 prehashed; the only one accepted
KEY_ID_LEN, PUBLIC_LEN, SIG_LEN = 8, 32, 64
UNTRUSTED_PREFIX = b"untrusted comment:"
TRUSTED_PREFIX = b"trusted comment: "


class VerifyError(Exception):
    """A signature or key that must not be trusted. `reason` is the typed cause; `key_id_hex`
    names the key for "unknown-key" (and a duplicate id in a keyring)."""

    def __init__(self, reason: str, detail: str, key_id_hex: str | None = None) -> None:
        self.reason, self.key_id_hex = reason, key_id_hex
        super().__init__(f"{reason}: {detail}")


def key_id_hex(key_id: bytes) -> str:
    """A key id as minisign prints it: the 8 bytes as a little-endian integer, upper-case hex."""
    return key_id[::-1].hex().upper()


@dataclass(frozen=True)
class PublicKey:
    """A trusted minisign public key."""

    key_id: bytes
    key: bytes

    @property
    def key_id_hex(self) -> str:
        return key_id_hex(self.key_id)


@dataclass(frozen=True)
class Signature:
    """A parsed .minisig. `trusted_comment` is the decoded text (undecodable bytes replaced);
    the verification always uses the raw bytes."""

    algorithm: bytes
    key_id: bytes
    signature: bytes
    trusted_comment_bytes: bytes
    global_signature: bytes

    @property
    def trusted_comment(self) -> str:
        return self.trusted_comment_bytes.decode("utf-8", errors="replace")

    @property
    def key_id_hex(self) -> str:
        return key_id_hex(self.key_id)


def _lines(data: bytes) -> list[bytes]:
    """The non-empty lines of `data`, each without its line ending (LF or CRLF)."""
    return [line.rstrip(b"\r") for line in data.split(b"\n") if line.rstrip(b"\r")]


def _b64(line: bytes, length: int, what: str) -> bytes:
    try:
        raw = base64.b64decode(line, validate=True)
    except (binascii.Error, ValueError) as e:
        raise VerifyError("format", f"{what} is not base64") from e
    if len(raw) != length:
        raise VerifyError("format", f"{what} is {len(raw)} bytes, expected {length}")
    return raw


def parse_public_key(text: str) -> PublicKey:
    """A minisign public key file's key; VerifyError("format") when it is not one."""
    lines = _lines(text.encode("utf-8"))
    if len(lines) != 2 or not lines[0].startswith(UNTRUSTED_PREFIX):
        raise VerifyError("format", "a public key file is an untrusted comment line and a key line")
    raw = _b64(lines[1], 2 + KEY_ID_LEN + PUBLIC_LEN, "the public key")
    if raw[:2] != KEY_ALGORITHM:
        raise VerifyError("format", f"public key algorithm {raw[:2]!r}, expected {KEY_ALGORITHM!r}")
    return PublicKey(key_id=raw[2:2 + KEY_ID_LEN], key=raw[2 + KEY_ID_LEN:])


def parse_signature(data: bytes) -> Signature:
    """A .minisig file's four parts; VerifyError("format") when it is not one."""
    lines = _lines(data)
    if len(lines) != 4 or not lines[0].startswith(UNTRUSTED_PREFIX):
        raise VerifyError("format", "a signature file is four lines: untrusted comment, signature, "
                                    "trusted comment, global signature")
    if not lines[2].startswith(TRUSTED_PREFIX):
        raise VerifyError("format", "the third line is not a trusted comment")
    raw = _b64(lines[1], 2 + KEY_ID_LEN + SIG_LEN, "the signature")
    return Signature(algorithm=raw[:2], key_id=raw[2:2 + KEY_ID_LEN],
                     signature=raw[2 + KEY_ID_LEN:],
                     trusted_comment_bytes=lines[2][len(TRUSTED_PREFIX):],
                     global_signature=_b64(lines[3], SIG_LEN, "the global signature"))


def keyring(texts: Iterable[str]) -> dict[bytes, PublicKey]:
    """Trusted keys by key id from public key file texts. The same key twice is one entry; two
    different keys under one id are a broken keyring (VerifyError "format")."""
    ring: dict[bytes, PublicKey] = {}
    for text in texts:
        key = parse_public_key(text)
        known = ring.get(key.key_id)
        if known is not None and known.key != key.key:
            raise VerifyError("format", f"two different keys share key id {key.key_id_hex}",
                              key.key_id_hex)
        ring[key.key_id] = key
    return ring


def load_keyring(directory: str) -> dict[bytes, PublicKey]:
    """The keyring of every `*.pub` file in `directory` (other files are ignored)."""
    texts = []
    for name in sorted(os.listdir(directory)):
        if name.endswith(".pub"):
            with open(os.path.join(directory, name), encoding="utf-8") as f:
                texts.append(f.read())
    return keyring(texts)


def builtin_keyring() -> dict[bytes, PublicKey]:
    """The keys this tree trusts: igorlm/release/keys/*.pub."""
    return load_keyring(KEYS_DIR)


def _ed25519_ok(key: bytes, signature: bytes, message: bytes) -> bool:
    try:
        Ed25519PublicKey.from_public_bytes(key).verify(signature, message)
    except InvalidSignature:
        return False
    return True


def verify(message: bytes, signature_file: bytes, ring: dict[bytes, PublicKey]) -> Signature:
    """The parsed signature when `signature_file` is a valid minisign `ED` signature of `message`
    by a key in `ring`, its trusted comment included; VerifyError otherwise."""
    sig = parse_signature(signature_file)
    if sig.algorithm != SIG_ALGORITHM:
        raise VerifyError("algorithm", f"signature algorithm {sig.algorithm!r}; only the prehashed "
                                       f"{SIG_ALGORITHM!r} is accepted")
    key = ring.get(sig.key_id)
    if key is None:
        raise VerifyError("unknown-key", f"signed by key {sig.key_id_hex}, which this build does "
                                         "not trust", sig.key_id_hex)
    digest = hashlib.blake2b(message, digest_size=64).digest()
    if not _ed25519_ok(key.key, sig.signature, digest):
        raise VerifyError("signature", f"the signature by key {sig.key_id_hex} does not match "
                                       "the message")
    if not _ed25519_ok(key.key, sig.global_signature, sig.signature + sig.trusted_comment_bytes):
        raise VerifyError("global-signature", "the trusted comment was altered or the global "
                                              "signature is invalid")
    return sig
