#!/usr/bin/env python3
"""Tests for tools/release/signing.py and `release.py keygen|sign`: release signing in pure Python
(feature_release_updates D-A12, Task 1.5: T-37, T-38, T-39, T-40).

  * T-37  keygen writes an encrypted secret key (not loadable without the passphrase; a wrong
          passphrase is a typed "passphrase" refusal), a minisign-format public key named
          <KEYID>.pub, the secret file mode 0600 (POSIX), and refuses to overwrite either file;
          running it twice gives a second, different key (the escrowed key, Q-11);
  * T-38  a signature made in Python verifies with igorlm/release/verify.py; one changed byte in
          the message or in the trusted comment fails it;
  * T-39  the real `minisign` CLI, when it is on PATH, accepts the Python-made signature
          (`minisign -V -H -m <file> -P <pubkey>`) and rejects a changed message. SKIPPED,
          loudly, when minisign is absent;
  * T-40  `python -m tools.release.release keygen`, then `sign`, then `verify` with the new key in
          the tag's keyring, through the CLI entry, the passphrase fed on --passphrase-fd 0. The
          passphrase never appears in the output; a wrong passphrase writes no signature; an
          existing signature is kept unless --overwrite is given; --minisign is gone.

Every key is a real, throwaway Ed25519 key made in a temporary directory: no test double, no
production key. The library tests use a cheap scrypt cost (KDF_N_MIN); T-40 runs the CLI at the
production cost.

Run: <venv>/bin/python tests/test_release_signing.py
"""
import base64
import os
import shutil
import stat
import subprocess
import sys
import tempfile
from collections.abc import Callable

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench_fixture as fx  # noqa: E402
from release_fixture import ROOT, MinisignKey, make_repo  # noqa: E402

sys.path.insert(0, ROOT)
from cryptography.hazmat.primitives.serialization import (Encoding, NoEncryption,  # noqa: E402
                                                          PrivateFormat, load_pem_private_key)

from igorlm.release import verify  # noqa: E402
from tools.release import release, signing  # noqa: E402

PASS = "correct horse battery staple ✓".encode()
CHEAP = signing.KDF_N_MIN
MESSAGE = b'{"schema": 1, "version": "0.9.4"}\n'
COMMENT = "igorlm 0.9.4 channel=pilot archive_sha256=" + "ab" * 32
CLI_TIMEOUT_S = 120
MINISIGN_TIMEOUT_S = 30


def read(path: str) -> bytes:
    with open(path, "rb") as f:
        return f.read()


def write(path: str, data: bytes) -> None:
    with open(path, "wb") as f:
        f.write(data)


def refused(reason: str, fn: Callable[[], object]) -> signing.SigningError:
    try:
        fn()
    except signing.SigningError as e:
        assert e.reason == reason, (e.reason, reason, str(e))
        assert PASS.decode() not in str(e), "a refusal quoted the passphrase"
        return e
    raise AssertionError(f"not refused; expected {reason}")


def new_keypair(tmp: str, name: str = "release") -> tuple[signing.ReleaseKey, str, str]:
    """A fresh key written to tmp/usb/<name>.key and tmp/keys/<KEYID>.pub at the cheap cost."""
    usb, keys = os.path.join(tmp, "usb"), os.path.join(tmp, "keys")
    os.makedirs(usb, exist_ok=True)
    os.makedirs(keys, exist_ok=True)
    key = signing.generate()
    secret = os.path.join(usb, f"{name}.key")
    public = signing.default_public_path(keys, key)
    signing.write_keypair(key, secret, public, PASS, kdf_n=CHEAP)
    return key, secret, public


# ---- T-37 keygen ------------------------------------------------------------------------------
def t37_keygen_writes_an_encrypted_secret_and_a_minisign_public_key():
    with tempfile.TemporaryDirectory() as tmp:
        key, secret, public = new_keypair(tmp)
        assert os.path.basename(public) == f"{key.key_id_hex}.pub", public
        pub = verify.parse_public_key(read(public).decode())
        assert pub.key_id == key.key_id and pub.key == key.public_bytes, "public key mismatch"
        assert read(public).startswith(b"untrusted comment: minisign public key "
                                       + key.key_id_hex.encode()), read(public)
        data = read(secret)
        raw = key.private.private_bytes(Encoding.Raw, PrivateFormat.Raw, NoEncryption())
        assert raw not in data and base64.b64encode(raw) not in data and raw.hex() not in \
            data.decode(), "the secret key file holds the private key in the clear"
        assert b"BEGIN ENCRYPTED PRIVATE KEY" in data, data[:200]
        pem = signing.parse_secret(data).pem
        for password in (None, PASS):            # the PEM's password is the scrypt output, not PASS
            try:
                load_pem_private_key(pem, password=password)
            except (TypeError, ValueError):
                continue
            raise AssertionError(f"the PEM loaded with password {password!r}")
        if os.name == "posix":
            assert stat.S_IMODE(os.stat(secret).st_mode) == 0o600, oct(os.stat(secret).st_mode)
        loaded = signing.load_secret(secret, PASS)
        assert loaded.key_id == key.key_id and loaded.public_bytes == key.public_bytes


def t37_a_wrong_passphrase_is_a_typed_refusal():
    with tempfile.TemporaryDirectory() as tmp:
        _key, secret, _public = new_keypair(tmp)
        refused("passphrase", lambda: signing.load_secret(secret, PASS + b"x"))
        refused("passphrase", lambda: signing.load_secret(secret, b""))


def t37_keygen_refuses_to_overwrite_and_refuses_bad_paths():
    with tempfile.TemporaryDirectory() as tmp:
        key, secret, public = new_keypair(tmp)
        before = read(secret), read(public)
        other = signing.generate()
        refused("exists", lambda: signing.write_keypair(other, secret, public + ".2.pub", PASS,
                                                        kdf_n=CHEAP))
        assert not os.path.exists(public + ".2.pub"), "a refused keygen wrote a public key"
        secret2 = os.path.join(tmp, "usb", "second.key")
        refused("exists", lambda: signing.write_keypair(other, secret2, public, PASS, kdf_n=CHEAP))
        assert not os.path.exists(secret2), "a refused keygen left a secret key behind"
        assert (read(secret), read(public)) == before, "an existing key file was changed"
        repo = os.path.join(tmp, "repo")
        os.makedirs(repo)
        for sec, pub, reason in (
                (secret, public + ".3.pub", "exists"),
                (os.path.join(tmp, "nowhere", "k.key"), public + ".4.pub", "path"),
                (os.path.join(tmp, "usb", "k.key"), os.path.join(tmp, "nowhere", "k.pub"), "path"),
                (os.path.join(tmp, "usb", "k.pub"), public + ".5.pub", "path"),
                (os.path.join(tmp, "usb", "k.key"), os.path.join(tmp, "keys", "k.txt"), "path"),
                (os.path.join(repo, "k.key"), public + ".6.pub", "path")):
            refused(reason, lambda s=sec, p=pub: signing.check_new_paths(s, p, repo))
        signing.check_new_paths(os.path.join(tmp, "usb", "k.key"), public + ".7.pub", repo)


def t37_an_edited_key_id_does_not_decrypt():
    """The key id is bound into the scrypt salt: a secret key file whose key_id was changed never
    signs under the wrong id."""
    with tempfile.TemporaryDirectory() as tmp:
        key, secret, _public = new_keypair(tmp)
        other_id = verify.key_id_hex(bytes(b ^ 0xFF for b in key.key_id))
        edited = read(secret).replace(key.key_id_hex.encode(), other_id.encode())
        assert edited != read(secret)
        refused("passphrase", lambda: signing.decrypt_secret(edited, PASS))


def t37_a_failed_public_key_write_removes_the_new_secret_key():
    if os.name != "posix" or os.geteuid() == 0:
        raise fx.Skip("needs a POSIX non-root user for a read-only directory: the rollback of a "
                      "half-written keypair did NOT run")
    with tempfile.TemporaryDirectory() as tmp:
        usb, keys = os.path.join(tmp, "usb"), os.path.join(tmp, "keys")
        os.makedirs(usb)
        os.makedirs(keys)
        key = signing.generate()
        secret = os.path.join(usb, "release.key")
        os.chmod(keys, 0o500)
        try:
            refused("io", lambda: signing.write_keypair(
                key, secret, signing.default_public_path(keys, key), PASS, kdf_n=CHEAP))
        finally:
            os.chmod(keys, 0o700)
        assert not os.path.exists(secret), "a failed keygen left an orphan secret key"
        assert os.listdir(keys) == [], os.listdir(keys)


def t37_keygen_refuses_an_empty_passphrase():
    with tempfile.TemporaryDirectory() as tmp:
        os.makedirs(os.path.join(tmp, "keys"))
        key = signing.generate()
        secret = os.path.join(tmp, "k.key")
        refused("passphrase", lambda: signing.write_keypair(
            key, secret, signing.default_public_path(os.path.join(tmp, "keys"), key), b"",
            kdf_n=CHEAP))
        assert not os.path.exists(secret)


def t37_keygen_twice_gives_the_escrowed_second_key():
    with tempfile.TemporaryDirectory() as tmp:
        first, _s1, _p1 = new_keypair(tmp, "release")
        second, _s2, _p2 = new_keypair(tmp, "escrow")
        assert first.key_id != second.key_id and first.public_bytes != second.public_bytes
        ring = verify.load_keyring(os.path.join(tmp, "keys"))
        assert set(ring) == {first.key_id, second.key_id}, ring


# ---- T-38 signatures --------------------------------------------------------------------------
def t38_a_python_signature_verifies_with_the_client_verifier():
    key = signing.generate()
    sig_file = signing.signature_file(key, MESSAGE, COMMENT)
    lines = sig_file.split(b"\n")
    assert len(lines) == 5 and lines[4] == b"", lines
    assert lines[0].startswith(b"untrusted comment: ") and lines[2] == b"trusted comment: " \
        + COMMENT.encode(), lines
    ring = verify.keyring([key.public_text()])
    sig = verify.verify(MESSAGE, sig_file, ring)
    assert sig.algorithm == b"ED" and sig.key_id == key.key_id and sig.trusted_comment == COMMENT


def t38_one_changed_byte_in_the_message_or_the_trusted_comment_fails():
    key = signing.generate()
    sig_file = signing.signature_file(key, MESSAGE, COMMENT)
    ring = verify.keyring([key.public_text()])
    for at in (0, len(MESSAGE) // 2, len(MESSAGE) - 1):
        changed = bytearray(MESSAGE)
        changed[at] ^= 0x01
        try:
            verify.verify(bytes(changed), sig_file, ring)
        except verify.VerifyError as e:
            assert e.reason == "signature", e.reason
        else:
            raise AssertionError(f"a message changed at byte {at} verified")
    tampered = sig_file.replace(b"channel=pilot", b"channel=piloT")
    assert tampered != sig_file
    try:
        verify.verify(MESSAGE, tampered, ring)
    except verify.VerifyError as e:
        assert e.reason == "global-signature", e.reason
    else:
        raise AssertionError("a changed trusted comment verified")


def t38_a_comment_with_a_line_break_is_refused():
    key = signing.generate()
    refused("comment", lambda: signing.signature_file(key, MESSAGE, "two\nlines"))
    refused("comment", lambda: signing.signature_file(key, MESSAGE, "cr\rhere"))
    refused("comment", lambda: signing.signature_file(key, MESSAGE, "nul\0here"))


def t38_sign_file_writes_the_minisig_and_keeps_an_existing_one():
    with tempfile.TemporaryDirectory() as tmp:
        key, secret, public = new_keypair(tmp)
        msg = os.path.join(tmp, "manifest.json")
        write(msg, MESSAGE)
        out = signing.sign_file(secret, msg, COMMENT, PASS)
        assert out == msg + ".minisig", out
        ring = verify.load_keyring(os.path.dirname(public))
        assert verify.verify(MESSAGE, read(out), ring).trusted_comment == COMMENT
        first = read(out)
        refused("exists", lambda: signing.sign_file(secret, msg, COMMENT, PASS))
        assert read(out) == first, "a refused sign changed the signature"
        refused("passphrase", lambda: signing.sign_file(secret, msg, COMMENT, b"wrong",
                                                        overwrite=True))
        assert read(out) == first, "a wrong passphrase changed the signature"
        signing.sign_file(secret, msg, COMMENT + " again", PASS, overwrite=True)
        assert verify.verify(MESSAGE, read(out), ring).trusted_comment == COMMENT + " again"


# ---- T-39 the real minisign CLI ---------------------------------------------------------------
def t39_the_minisign_cli_accepts_a_python_signature():
    tool = shutil.which("minisign")
    if tool is None:
        raise fx.Skip("minisign is not on PATH: the cross-check against the real CLI did NOT run "
                      "(Ubuntu: sudo apt install minisign)")
    with tempfile.TemporaryDirectory() as tmp:
        key = signing.generate()
        msg, sig = os.path.join(tmp, "manifest.json"), os.path.join(tmp, "manifest.json.minisig")
        write(msg, MESSAGE)
        write(sig, signing.signature_file(key, MESSAGE, COMMENT))
        pubkey = key.public_text().split("\n")[1]
        pubfile = os.path.join(tmp, f"{key.key_id_hex}.pub")
        write(pubfile, key.public_text().encode())
        # the by-hand check (-P), prehashed only (-H), and the .pub file as keygen writes it (-p)
        for extra in (["-P", pubkey], ["-H", "-P", pubkey], ["-p", pubfile]):
            r = subprocess.run([tool, "-V", *extra, "-m", msg, "-x", sig],
                               capture_output=True, text=True, timeout=MINISIGN_TIMEOUT_S,
                               stdin=subprocess.DEVNULL, check=False)
            assert r.returncode == 0, (extra, r.returncode, r.stdout, r.stderr)
            assert f"Trusted comment: {COMMENT}" in r.stdout, r.stdout
        write(msg, MESSAGE.replace(b"0.9.4", b"0.9.5"))
        r = subprocess.run([tool, "-V", "-m", msg, "-x", sig, "-P", pubkey], capture_output=True,
                           text=True, timeout=MINISIGN_TIMEOUT_S, stdin=subprocess.DEVNULL,
                           check=False)
        assert r.returncode != 0, ("minisign accepted a changed message", r.stdout)


# ---- T-40 the CLI round trip -------------------------------------------------------------------
def cli(args: list[str], passphrase: bytes | None = None) -> tuple[int, str]:
    """`python -m tools.release.release <args>` from the checkout; the passphrase (if any) is
    written to its stdin, which --passphrase-fd 0 reads. (exit code, stdout + stderr)."""
    r = subprocess.run([sys.executable, "-m", "tools.release.release", *args], cwd=ROOT,
                       input=passphrase + b"\n" if passphrase is not None else b"",
                       capture_output=True, timeout=CLI_TIMEOUT_S, check=False)
    out = (r.stdout + r.stderr).decode("utf-8", errors="replace")
    assert PASS.decode() not in out, "the passphrase appeared in the output"
    return r.returncode, out


def t40_keygen_sign_verify_round_trip_through_the_cli():
    with tempfile.TemporaryDirectory() as tmp:
        usb, keys = os.path.join(tmp, "usb"), os.path.join(tmp, "keys")
        os.makedirs(usb)
        os.makedirs(keys)
        secret = os.path.join(usb, "igorlm-release.key")
        rc, out = cli(["keygen", "--secret-key", secret, "--public-dir", keys,
                       "--passphrase-fd", "0"], PASS)
        assert rc == 0, (rc, out)
        pubs = [n for n in os.listdir(keys) if n.endswith(".pub")]
        assert len(pubs) == 1 and pubs[0][:-4] in out, (pubs, out)
        rc, out = cli(["keygen", "--secret-key", secret, "--public-dir", keys,
                       "--passphrase-fd", "0"], PASS)
        assert rc == 1 and "exists" in out, (rc, out)
        repo = make_repo(tmp, MinisignKey(), overrides={
            "igorlm/release/keys/maint.pub": None,
            f"igorlm/release/keys/{pubs[0]}": read(os.path.join(keys, pubs[0]))})
        res = release.build(repo, "v0.9.4", os.path.join(tmp, "dist"),
                            published="2026-11-23T16:00:00Z")
        sign = ["sign", "--manifest", res.manifest_path, "--secret-key", secret,
                "--passphrase-fd", "0"]
        rc, out = cli(sign, b"not the passphrase")
        assert rc == 1 and "passphrase" in out, (rc, out)
        assert not os.path.exists(res.manifest_path + ".minisig"), "a wrong passphrase signed"
        rc, out = cli(sign, PASS)
        assert rc == 0, (rc, out)
        sig = read(res.manifest_path + ".minisig")
        assert b"trusted comment: igorlm 0.9.4 channel=pilot archive_sha256=" \
            + res.sha256.encode() in sig, sig
        assert release.main(["verify", "--repo", repo, "--tag", "v0.9.4",
                             "--manifest", res.manifest_path, "--archive", res.zip_path]) == 0
        rc, out = cli(sign, PASS)
        assert rc == 1 and "--overwrite" in out, (rc, out)
        assert read(res.manifest_path + ".minisig") == sig, "a refused sign changed the file"
        rc, out = cli(sign + ["--overwrite"], PASS)
        assert rc == 0, (rc, out)
        assert verify.verify(read(res.manifest_path), read(res.manifest_path + ".minisig"),
                             verify.load_keyring(keys)).key_id_hex == pubs[0][:-4]


def t40_the_minisign_option_and_shell_out_are_gone():
    rc, out = cli(["sign", "--manifest", "m.json", "--secret-key", "k", "--minisign", "minisign"])
    assert rc == 2 and "--minisign" in out, (rc, out)
    assert not hasattr(release, "sign_argv"), "the minisign shell-out is still there"


def t40_no_passphrase_is_a_usage_error():
    with tempfile.TemporaryDirectory() as tmp:
        _key, secret, _public = new_keypair(tmp)
        msg = release.build(make_repo(tmp, MinisignKey()), "v0.9.4", os.path.join(tmp, "dist"),
                            published="2026-11-23T16:00:00Z").manifest_path
        r_fd, w_fd = os.pipe()
        os.close(w_fd)                              # EOF before any passphrase
        try:
            rc = release.main(["sign", "--manifest", msg, "--secret-key", secret,
                               "--passphrase-fd", str(r_fd)])
        finally:
            os.close(r_fd)
        assert rc == 2, rc
        assert not os.path.exists(msg + ".minisig")


if __name__ == "__main__":
    fx.run([t37_keygen_writes_an_encrypted_secret_and_a_minisign_public_key,
            t37_a_wrong_passphrase_is_a_typed_refusal,
            t37_keygen_refuses_to_overwrite_and_refuses_bad_paths,
            t37_an_edited_key_id_does_not_decrypt,
            t37_a_failed_public_key_write_removes_the_new_secret_key,
            t37_keygen_refuses_an_empty_passphrase, t37_keygen_twice_gives_the_escrowed_second_key,
            t38_a_python_signature_verifies_with_the_client_verifier,
            t38_one_changed_byte_in_the_message_or_the_trusted_comment_fails,
            t38_a_comment_with_a_line_break_is_refused,
            t38_sign_file_writes_the_minisig_and_keeps_an_existing_one,
            t39_the_minisign_cli_accepts_a_python_signature,
            t40_keygen_sign_verify_round_trip_through_the_cli,
            t40_the_minisign_option_and_shell_out_are_gone, t40_no_passphrase_is_a_usage_error])
