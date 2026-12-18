"""Release signing in pure Python (feature_release_updates D-A12, Task 1.5): make the release key
and sign manifests, with no `minisign` binary. Maintainer-only: tools/ is never shipped, and the
client verifies with igorlm/release/verify.py, which this module only imports.

The public key and the signature are minisign's own formats, so verify.py, the Task 0.3 golden
vectors and a by-hand `minisign -Vm <manifest> -P <public key>` all keep working:

    public key  untrusted comment: minisign public key <KEYID>
                base64( "Ed" || key_id[8] || ed25519_public_key[32] )
    signature   untrusted comment: signature from igorlm release key <KEYID>
                base64( "ED" || key_id[8] || ed25519(BLAKE2b-512(message))[64] )
                trusted comment: <text>
                base64( ed25519(signature[64] || trusted_comment_bytes)[64] )

The key id is 8 random bytes, as minisign makes it; <KEYID> is how minisign prints it (verify.
key_id_hex). The secret key is IgorLM's own file, UTF-8 JSON, written once with mode 0600:

    {"format": "igorlm-release-secret-key", "version": 1,
     "key_id": "<KEYID>", "public_key": "<base64 of the 32-byte public key>",
     "kdf": {"name": "scrypt", "n": 1048576, "r": 8, "p": 1, "salt": "<base64, 32 bytes>"},
     "pkcs8_pem": "-----BEGIN ENCRYPTED PRIVATE KEY-----\\n..."}

`pkcs8_pem` is the Ed25519 private key as an encrypted PKCS#8 PEM (`cryptography`
BestAvailableEncryption). Its password is base64(scrypt(passphrase, salt || key_id, n, r, p)), not
the passphrase itself (the key id in the scrypt salt binds it to the key, so an edited key_id no
longer decrypts): BestAvailableEncryption alone uses PBKDF2 with 2,048 iterations, far cheaper to
guess than minisign's scrypt, so the passphrase is stretched first at minisign's "sensitive" cost
(n = 2^20, r = 8: 1 GiB and about 2 s per try). The public key in the file must match the
decrypted private key, so a damaged file or a wrong passphrase never signs.

The passphrase never goes to argv, the environment, a log or an error message. It is prompted
with getpass (twice at keygen, which refuses an empty or mismatched one), or read as one line from
an inherited file descriptor (`--passphrase-fd N`, gpg's convention), for tests and scripts.
"""
from __future__ import annotations

import base64
import binascii
import contextlib
import getpass
import hashlib
import json
import os
import tempfile
import warnings
from dataclasses import dataclass, field

from cryptography.exceptions import UnsupportedAlgorithm
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.kdf.scrypt import Scrypt
from cryptography.hazmat.primitives.serialization import (BestAvailableEncryption, Encoding,
                                                          PrivateFormat, PublicFormat,
                                                          load_pem_private_key)

from igorlm.release import verify as mv
from tools.release.errors import Refused

SECRET_FORMAT, SECRET_VERSION = "igorlm-release-secret-key", 1
KDF_NAME, KDF_R, KDF_P, SALT_LEN, DERIVED_LEN = "scrypt", 8, 1, 32, 32
KDF_N = 2 ** 20                              # minisign's "sensitive" scrypt cost: 1 GiB, ~2 s
KDF_N_MIN, KDF_N_MAX = 2 ** 14, 2 ** 21      # what a secret key file may name
PASSPHRASE_MAX = 4096                        # passphrase bytes read from --passphrase-fd
COMMENT_MAX = 4096                           # minisign accepts up to 8,192 bytes per comment line
SIGNATURE_SUFFIX = ".minisig"
SECRET_MODE, PUBLIC_MODE = 0o600, 0o644


class SigningError(Refused):
    """A key or signature that cannot be made or used as asked. `reason` is the typed cause:
    "exists", "path", "passphrase", "format", "comment" or "io". The message never holds the
    passphrase."""

    def __init__(self, reason: str, detail: str) -> None:
        self.reason = reason
        super().__init__(f"{reason}: {detail}")


class NoPassphrase(Exception):
    """No passphrase could be read (no terminal, EOF, an unreadable --passphrase-fd): a usage or
    environment problem, not a refusal."""


@dataclass(frozen=True)
class ReleaseKey:
    """An Ed25519 release key and its minisign key id."""

    private: Ed25519PrivateKey = field(repr=False)
    key_id: bytes

    @property
    def key_id_hex(self) -> str:
        """The key id as minisign prints it."""
        return mv.key_id_hex(self.key_id)

    @property
    def public_bytes(self) -> bytes:
        """The raw 32-byte Ed25519 public key."""
        return self.private.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)

    def public_text(self) -> str:
        """The public key file, byte for byte as `minisign -G` writes it."""
        blob = base64.b64encode(mv.KEY_ALGORITHM + self.key_id + self.public_bytes).decode()
        return f"untrusted comment: minisign public key {self.key_id_hex}\n{blob}\n"


@dataclass(frozen=True)
class SecretFile:
    """A parsed secret key file (still encrypted)."""

    key_id: bytes
    public: bytes
    kdf_n: int
    salt: bytes
    pem: bytes


# ---- keys -------------------------------------------------------------------------------------
def generate() -> ReleaseKey:
    """A new Ed25519 key with a random 8-byte key id."""
    return ReleaseKey(private=Ed25519PrivateKey.generate(), key_id=os.urandom(mv.KEY_ID_LEN))


def default_public_path(keys_dir: str, key: ReleaseKey) -> str:
    """<keys_dir>/<KEYID>.pub: the name verify.load_keyring() picks up."""
    return os.path.join(keys_dir, f"{key.key_id_hex}.pub")


def _stretch(passphrase: bytes, salt: bytes, key_id: bytes, n: int) -> bytes:
    """The PKCS#8 password: base64(scrypt(passphrase, salt || key_id)); see the module doc."""
    derived = Scrypt(salt=salt + key_id, length=DERIVED_LEN, n=n, r=KDF_R,
                     p=KDF_P).derive(passphrase)
    return base64.b64encode(derived)


def encrypt_secret(key: ReleaseKey, passphrase: bytes, kdf_n: int = KDF_N) -> bytes:
    """The secret key file's bytes for `key`, encrypted under `passphrase`."""
    salt = os.urandom(SALT_LEN)
    password = _stretch(passphrase, salt, key.key_id, kdf_n)
    pem = key.private.private_bytes(Encoding.PEM, PrivateFormat.PKCS8,
                                    BestAvailableEncryption(password))
    doc = {"format": SECRET_FORMAT, "version": SECRET_VERSION, "key_id": key.key_id_hex,
           "public_key": base64.b64encode(key.public_bytes).decode(),
           "kdf": {"name": KDF_NAME, "n": kdf_n, "r": KDF_R, "p": KDF_P,
                   "salt": base64.b64encode(salt).decode()},
           "pkcs8_pem": pem.decode("ascii")}
    return (json.dumps(doc, indent=2) + "\n").encode("utf-8")


def _b64_field(value: object, length: int, what: str) -> bytes:
    """A base64 field of exactly `length` bytes; SigningError("format") otherwise."""
    try:
        raw = base64.b64decode(str(value), validate=True)
    except (binascii.Error, ValueError) as e:
        raise SigningError("format", f"the secret key's {what} is not base64") from e
    if len(raw) != length:
        raise SigningError("format", f"the secret key's {what} is {len(raw)} bytes, not {length}")
    return raw


def _kdf_n(kdf: object) -> int:
    """The scrypt cost of a v1 file's `kdf`, which must be scrypt with r=8, p=1."""
    if not isinstance(kdf, dict) or kdf.get("name") != KDF_NAME or kdf.get("r") != KDF_R \
            or kdf.get("p") != KDF_P:
        raise SigningError("format", f"the secret key's kdf is not {KDF_NAME} r={KDF_R} p={KDF_P}")
    n = kdf.get("n")
    if not isinstance(n, int) or isinstance(n, bool) or n & (n - 1) or \
            not KDF_N_MIN <= n <= KDF_N_MAX:
        raise SigningError("format", f"the secret key's scrypt n={n!r} is not a power of two in "
                                     f"[{KDF_N_MIN}, {KDF_N_MAX}]")
    return n


def parse_secret(data: bytes) -> SecretFile:
    """A secret key file's fields, checked; SigningError("format") when it is not one."""
    try:
        doc = json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as e:
        raise SigningError("format", "not an IgorLM release secret key (not UTF-8 JSON)") from e
    if not isinstance(doc, dict) or doc.get("format") != SECRET_FORMAT:
        raise SigningError("format", "not an IgorLM release secret key")
    if doc.get("version") != SECRET_VERSION:
        raise SigningError("format", f"secret key version {doc.get('version')!r}; this tool "
                                     f"reads version {SECRET_VERSION}")
    key_id_text, pem = doc.get("key_id"), doc.get("pkcs8_pem")
    if not isinstance(key_id_text, str) or not isinstance(pem, str):
        raise SigningError("format", "the secret key has no key_id or pkcs8_pem")
    try:
        key_id = bytes.fromhex(key_id_text)[::-1]
    except ValueError as e:
        raise SigningError("format", "the secret key's key_id is not hex") from e
    if len(key_id) != mv.KEY_ID_LEN:
        raise SigningError("format", f"the secret key's key_id is not {mv.KEY_ID_LEN} bytes")
    kdf = doc.get("kdf")
    n = _kdf_n(kdf)                          # checks that kdf is a dict first
    if not pem.isascii():
        raise SigningError("format", "the secret key's pkcs8_pem is not ASCII")
    return SecretFile(key_id=key_id,
                      public=_b64_field(doc.get("public_key"), mv.PUBLIC_LEN, "public_key"),
                      kdf_n=n, salt=_b64_field(kdf.get("salt"), SALT_LEN, "salt"),
                      pem=pem.encode("ascii"))


def decrypt_secret(data: bytes, passphrase: bytes) -> ReleaseKey:
    """The key in a secret key file; SigningError("passphrase") for a wrong passphrase (or a
    damaged file whose key no longer matches its public key), "format" for a broken file."""
    sf = parse_secret(data)
    try:
        private = load_pem_private_key(sf.pem, password=_stretch(passphrase, sf.salt, sf.key_id,
                                                                 sf.kdf_n))
    except UnsupportedAlgorithm as e:
        raise SigningError("format", "the secret key's PEM uses an unsupported cipher") from e
    except (TypeError, ValueError) as e:
        raise SigningError("passphrase", "wrong passphrase, or the secret key file is "
                                         "damaged") from e
    if not isinstance(private, Ed25519PrivateKey):
        raise SigningError("format", "the secret key is not an Ed25519 key")
    key = ReleaseKey(private=private, key_id=sf.key_id)
    if key.public_bytes != sf.public:
        raise SigningError("passphrase", "the decrypted key does not match the file's public key: "
                                         "wrong passphrase, or the file is damaged")
    return key


def _read(path: str, what: str) -> bytes:
    """The bytes at `path`; SigningError("io") when it cannot be read."""
    try:
        with open(path, "rb") as f:
            return f.read()
    except OSError as e:
        raise SigningError("io", f"cannot read the {what} {path}: {e.strerror}") from e


def load_secret(path: str, passphrase: bytes) -> ReleaseKey:
    """decrypt_secret() of the file at `path`."""
    return decrypt_secret(_read(path, "secret key"), passphrase)


# ---- files ------------------------------------------------------------------------------------
def _inside(path: str, directory: str) -> bool:
    """Whether `path` (resolved) lies in `directory` (resolved)."""
    p, d = os.path.realpath(path), os.path.realpath(directory)
    try:
        return os.path.commonpath([p, d]) == d
    except ValueError:                       # different Windows drives
        return False


def check_new_paths(secret_path: str, public_path: str, repo: str) -> None:
    """Refuse a keygen that would overwrite a key file, write into a missing directory, give the
    secret key a .pub name, give the public key a name the keyring ignores, or put the secret key
    inside the repository (where it could be committed)."""
    for path, what in ((secret_path, "secret key"), (public_path, "public key")):
        if os.path.lexists(path):
            raise SigningError("exists", f"the {what} {path} already exists; keygen never "
                                         "overwrites a key")
        parent = os.path.dirname(os.path.abspath(path))
        if not os.path.isdir(parent):
            raise SigningError("path", f"the {what}'s directory {parent} does not exist")
    if secret_path.endswith(".pub"):
        raise SigningError("path", f"the secret key {secret_path} must not be named *.pub")
    if not public_path.endswith(".pub"):
        raise SigningError("path", f"the public key {public_path} must be named *.pub, or the "
                                   "keyring ignores it")
    if _inside(secret_path, repo):
        raise SigningError("path", f"the secret key {secret_path} is inside the repository "
                                   f"{repo}; keep it off the release tree (a USB stick)")


def _write_new(path: str, data: bytes, mode: int, what: str) -> None:
    """Create `path` with `data`; never replaces a file (O_EXCL). A failed write leaves nothing."""
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0)
    try:
        fd = os.open(path, flags, mode)
    except FileExistsError as e:
        raise SigningError("exists", f"the {what} {path} already exists") from e
    except OSError as e:
        raise SigningError("io", f"cannot create the {what} {path}: {e.strerror}") from e
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
    except BaseException as e:               # never leave a partial key file behind
        with contextlib.suppress(OSError):
            os.unlink(path)
        if isinstance(e, OSError):
            raise SigningError("io", f"cannot write the {what} {path}: {e.strerror}") from e
        raise


def write_keypair(key: ReleaseKey, secret_path: str, public_path: str, passphrase: bytes,
                  *, kdf_n: int = KDF_N) -> None:
    """Write the encrypted secret key (mode 0600) and the minisign public key, refusing to
    overwrite either. The secret file is decrypted again before it is written, so a key that
    cannot be read back is never left behind."""
    if not passphrase:
        raise SigningError("passphrase", "the passphrase is empty")
    if os.path.lexists(public_path):
        raise SigningError("exists", f"the public key {public_path} already exists")
    data = encrypt_secret(key, passphrase, kdf_n)
    if decrypt_secret(data, passphrase).public_bytes != key.public_bytes:
        raise SigningError("format", "the secret key did not read back")   # defensive
    _write_new(secret_path, data, SECRET_MODE, "secret key")
    try:
        _write_new(public_path, key.public_text().encode("ascii"), PUBLIC_MODE, "public key")
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(secret_path)            # ours: O_EXCL created it a moment ago
        raise


# ---- signatures -------------------------------------------------------------------------------
def _comment(text: str, what: str) -> bytes:
    """A comment line's bytes; refused when it has a line break or a NUL (minisign is C) or is
    over COMMENT_MAX bytes."""
    raw = text.encode("utf-8")
    if b"\n" in raw or b"\r" in raw or b"\0" in raw:
        raise SigningError("comment", f"the {what} has a line break or a NUL byte")
    if len(raw) > COMMENT_MAX:
        raise SigningError("comment", f"the {what} is {len(raw)} bytes, over {COMMENT_MAX}")
    return raw


def signature_file(key: ReleaseKey, message: bytes, trusted_comment: str) -> bytes:
    """A .minisig file's bytes: minisign's prehashed `ED` signature of `message`."""
    tc = _comment(trusted_comment, "trusted comment")
    untrusted = _comment(f"signature from igorlm release key {key.key_id_hex}", "comment")
    sig = key.private.sign(hashlib.blake2b(message, digest_size=64).digest())
    global_sig = key.private.sign(sig + tc)
    return (mv.UNTRUSTED_PREFIX + b" " + untrusted + b"\n"
            + base64.b64encode(mv.SIG_ALGORITHM + key.key_id + sig) + b"\n"
            + mv.TRUSTED_PREFIX + tc + b"\n"
            + base64.b64encode(global_sig) + b"\n")


def signature_path(message_path: str) -> str:
    """Where the signature of `message_path` goes: next to it, with .minisig appended."""
    return message_path + SIGNATURE_SUFFIX


def check_signature_target(path: str, overwrite: bool) -> None:
    """Refuse to replace an existing signature unless `overwrite`."""
    if not overwrite and os.path.lexists(path):
        raise SigningError("exists", f"the signature {path} already exists; sign again with "
                                     "--overwrite to replace it")


def write_signature(path: str, sig_file: bytes, overwrite: bool) -> None:
    """Write `sig_file` to `path`: a new file, or (with `overwrite`) an atomic replace."""
    if not overwrite:
        _write_new(path, sig_file, PUBLIC_MODE, "signature")
        return
    directory = os.path.dirname(os.path.abspath(path))
    try:
        fd, tmp = tempfile.mkstemp(prefix=".minisig-", dir=directory)
    except OSError as e:
        raise SigningError("io", f"cannot write the signature {path}: {e.strerror}") from e
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(sig_file)
        os.chmod(tmp, PUBLIC_MODE)
        os.replace(tmp, path)
    except BaseException as e:
        with contextlib.suppress(OSError):
            os.unlink(tmp)
        if isinstance(e, OSError):
            raise SigningError("io", f"cannot write the signature {path}: {e.strerror}") from e
        raise


def sign_bytes(key: ReleaseKey, message: bytes, trusted_comment: str, out_path: str,
               overwrite: bool = False) -> None:
    """Sign `message` into `out_path`, after checking the signature verifies with the key's own
    public key through the client verifier."""
    check_signature_target(out_path, overwrite)
    sig_file = signature_file(key, message, trusted_comment)
    try:
        mv.verify(message, sig_file, mv.keyring([key.public_text()]))
    except mv.VerifyError as e:                                       # defensive: a signer bug
        raise SigningError("format", f"the new signature does not verify: {e}") from e
    write_signature(out_path, sig_file, overwrite)


def sign_file(secret_path: str, message_path: str, trusted_comment: str, passphrase: bytes,
              overwrite: bool = False) -> str:
    """Sign the file at `message_path` into <message_path>.minisig with the secret key at
    `secret_path`; the signature's path. Nothing is written when anything is refused."""
    out = signature_path(message_path)
    check_signature_target(out, overwrite)
    key = load_secret(secret_path, passphrase)
    sign_bytes(key, _read(message_path, "file to sign"), trusted_comment, out, overwrite)
    return out


# ---- passphrases ------------------------------------------------------------------------------
def read_passphrase_fd(fd: int) -> bytes:
    """One line from file descriptor `fd` (its line ending dropped). The descriptor is the
    caller's and is left open; only that line is consumed."""
    buf, ended = bytearray(), False
    try:
        while len(buf) <= PASSPHRASE_MAX:
            ch = os.read(fd, 1)
            if ch in (b"", b"\n"):
                ended = ch == b"\n"
                break
            buf += ch
    except OSError as e:
        raise NoPassphrase(f"cannot read a passphrase from --passphrase-fd {fd}: "
                           f"{e.strerror}") from e
    if len(buf) > PASSPHRASE_MAX:
        raise NoPassphrase(f"the line on --passphrase-fd {fd} is over {PASSPHRASE_MAX} bytes")
    if not buf and not ended:
        raise NoPassphrase(f"--passphrase-fd {fd} gave no passphrase (end of file)")
    return bytes(buf.rstrip(b"\r"))


def _prompt(text: str) -> bytes:
    """One passphrase from the terminal. No terminal (getpass would echo) is NoPassphrase."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", getpass.GetPassWarning)
            return getpass.getpass(text).encode("utf-8")
    except getpass.GetPassWarning as e:
        raise NoPassphrase("no terminal to ask for the passphrase without echo; use "
                           "--passphrase-fd") from e
    except EOFError as e:
        raise NoPassphrase("no passphrase was entered (end of input)") from e


def obtain_passphrase(fd: int | None, confirm: bool) -> bytes:
    """The passphrase from `fd` (one line), else from the terminal; with `confirm` (keygen) it is
    asked twice and must match. --passphrase-fd is read once, even with `confirm`."""
    if fd is not None:
        return read_passphrase_fd(fd)
    if not confirm:
        return _prompt("Release key passphrase: ")
    first = _prompt("Passphrase for the new release key: ")
    if not first:
        raise SigningError("passphrase", "the passphrase is empty")
    if _prompt("The same passphrase again: ") != first:
        raise SigningError("passphrase", "the two passphrases differ")
    return first
