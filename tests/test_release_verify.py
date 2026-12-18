#!/usr/bin/env python3
"""Tests for igorlm/release/verify.py: minisign `ED` signatures verified in-process with
`cryptography` (feature_release_updates FR-3, FR-19, Task 1.4: T-8, EC-13).

  * T-8 (golden)  the Task 0.3 vectors, signed by the real minisign CLI with a test-only key,
                  verify, including the non-ASCII trusted comment. SKIPPED, loudly, until those
                  files exist (tests/release_make_golden.sh makes them);
  * T-8 (flips)   one flipped byte in the message, the signature, the trusted comment or the
                  global signature each fails with its own reason;
  * EC-13         a key id that is not in the keyring is refused naming the id; a keyring with
                  two keys (rotation) verifies a manifest signed by either;
  * only the prehashed `ED` algorithm is accepted; malformed files are "format" refusals.

The keys in the non-golden tests are real Ed25519 keys made on the spot (release_fixture), not
test doubles.

Run: <venv>/bin/python tests/test_release_verify.py
"""
import base64
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench_fixture as fx  # noqa: E402
from release_fixture import GOLDEN_DIR, ROOT, MinisignKey, write_files  # noqa: E402

sys.path.insert(0, ROOT)
from igorlm.release import verify  # noqa: E402

MESSAGE = b'{"schema": 1, "version": "0.9.4"}\n'
GOLDEN = {"golden-ascii.txt": "golden vector 1: ascii trusted comment",
          "golden-utf8.json": "golden vector 2: Grüße, naïve café, 日本語, ✓"}
GOLDEN_PUB = os.path.join(GOLDEN_DIR, "TEST_ONLY_minisign.pub")


def refused(reason: str, message: bytes, sig: bytes, ring: dict) -> verify.VerifyError:
    try:
        verify.verify(message, sig, ring)
    except verify.VerifyError as e:
        assert e.reason == reason, (e.reason, reason, str(e))
        return e
    raise AssertionError(f"verify accepted; expected {reason}")


def ring_of(*keys: MinisignKey) -> dict:
    return verify.keyring(k.public_text() for k in keys)


def flip_line(sig: bytes, index: int, at: int) -> bytes:
    """Flip one bit of the decoded base64 payload on line `index` (1 = sig, 3 = global sig)."""
    lines = sig.split(b"\n")
    raw = bytearray(base64.b64decode(lines[index]))
    raw[at] ^= 0x01
    lines[index] = base64.b64encode(bytes(raw))
    return b"\n".join(lines)


def t8_a_good_signature_verifies_and_returns_the_trusted_comment():
    key = MinisignKey()
    sig = verify.verify(MESSAGE, key.sign(MESSAGE, "Grüße ✓\tfile:manifest.json"), ring_of(key))
    assert sig.trusted_comment == "Grüße ✓\tfile:manifest.json", sig
    assert sig.key_id == key.key_id and sig.key_id_hex == key.key_id_hex, sig


def t8_each_flip_fails_with_its_own_reason():
    key = MinisignKey()
    ring = ring_of(key)
    good = key.sign(MESSAGE, "tc-value")
    refused("signature", MESSAGE[:-2] + b"X\n", good, ring)
    refused("signature", MESSAGE, flip_line(good, 1, 10 + 5), ring)    # inside the signature
    refused("global-signature", MESSAGE, good.replace(b"tc-value", b"tc-valuE"), ring)
    refused("global-signature", MESSAGE, flip_line(good, 3, 7), ring)


def t8_crlf_line_endings_verify_like_lf():
    key = MinisignKey()
    sig = key.sign(MESSAGE, "crlf")
    assert verify.verify(MESSAGE, sig.replace(b"\n", b"\r\n"), ring_of(key)).trusted_comment == "crlf"


def t8_only_the_prehashed_ed_algorithm_is_accepted():
    key = MinisignKey()
    refused("algorithm", MESSAGE, key.sign(MESSAGE, algorithm=b"Ed"), ring_of(key))
    refused("algorithm", MESSAGE, key.sign(MESSAGE, algorithm=b"XX"), ring_of(key))


def ec13_an_unknown_key_id_is_refused_naming_it():
    signer, trusted = MinisignKey(), MinisignKey()
    e = refused("unknown-key", MESSAGE, signer.sign(MESSAGE), ring_of(trusted))
    assert signer.key_id_hex in str(e) and e.key_id_hex == signer.key_id_hex, str(e)


def ec13_a_keyring_with_two_keys_verifies_either():
    old, new = MinisignKey(), MinisignKey()
    ring = ring_of(old, new)
    assert len(ring) == 2
    for key in (old, new):
        assert verify.verify(MESSAGE, key.sign(MESSAGE), ring).key_id == key.key_id


def ec13_two_different_keys_with_one_id_are_a_broken_keyring():
    a, b = MinisignKey(), MinisignKey()
    b.key_id = a.key_id
    try:
        ring_of(a, b)
    except verify.VerifyError as e:
        assert e.reason == "format" and a.key_id_hex in str(e), str(e)
    else:
        raise AssertionError("a keyring with two keys under one id was accepted")
    assert len(ring_of(a, a)) == 1, "the same key twice is one key"


def t8_malformed_signatures_are_format_refusals():
    key = MinisignKey()
    ring = ring_of(key)
    good = key.sign(MESSAGE, "c")
    lines = good.split(b"\n")
    cases = {
        "empty": b"",
        "three lines": b"\n".join(lines[:3]) + b"\n",
        "no untrusted prefix": b"\n".join([b"comment: x"] + lines[1:]),
        "no trusted prefix": b"\n".join(lines[:2] + [b"trusted: c"] + lines[3:]),
        "bad base64": b"\n".join([lines[0], b"!!!!"] + lines[2:]),
        "short signature": b"\n".join([lines[0], base64.b64encode(b"ED" + key.key_id + b"x" * 10)]
                                      + lines[2:]),
        "short global signature": b"\n".join(lines[:3] + [base64.b64encode(b"x" * 63)]) + b"\n",
    }
    for name, sig in cases.items():
        try:
            verify.verify(MESSAGE, sig, ring)
        except verify.VerifyError as e:
            assert e.reason == "format", (name, e.reason, str(e))
            continue
        raise AssertionError(f"{name}: accepted")


def t8_malformed_public_keys_are_format_refusals():
    key = MinisignKey()
    good = key.public_text().splitlines()
    for text in ("", good[1], "untrusted comment: x\n" + base64.b64encode(b"Ed" + b"x" * 30).decode(),
                 "untrusted comment: x\n" + base64.b64encode(b"ED" + key.key_id + key.public).decode()):
        try:
            verify.parse_public_key(text)
        except verify.VerifyError as e:
            assert e.reason == "format", (text, e.reason)
            continue
        raise AssertionError(f"accepted public key {text!r}")


def t8_load_keyring_reads_every_pub_file_in_a_directory():
    a, b = MinisignKey(), MinisignKey()
    with tempfile.TemporaryDirectory() as d:
        write_files(d, {"a.pub": a.public_text(), "b.pub": b.public_text(), "README.md": "not a key"})
        ring = verify.load_keyring(d)
    assert set(ring) == {a.key_id, b.key_id}, ring


def t8_the_builtin_keyring_loads_and_never_holds_the_test_key():
    ring = verify.builtin_keyring()
    assert os.path.isdir(verify.KEYS_DIR), verify.KEYS_DIR
    if os.path.exists(GOLDEN_PUB):
        with open(GOLDEN_PUB, encoding="utf-8") as f:
            test_id = verify.parse_public_key(f.read()).key_id
        assert test_id not in ring, "the TEST-ONLY golden key is in the built-in keyring"


def t8_the_golden_vectors_from_the_real_minisign_cli_verify():
    missing = [p for p in [GOLDEN_PUB] + [os.path.join(GOLDEN_DIR, n + ".minisig") for n in GOLDEN]
               if not os.path.exists(p)]
    if missing:
        raise fx.Skip("Task 0.3 golden vectors not made yet (run tests/release_make_golden.sh "
                      f"where minisign is installed); missing {[os.path.basename(m) for m in missing]}")
    with open(GOLDEN_PUB, encoding="utf-8") as f:
        ring = verify.keyring([f.read()])
    for name, comment in GOLDEN.items():
        with open(os.path.join(GOLDEN_DIR, name), "rb") as f:
            message = f.read()
        with open(os.path.join(GOLDEN_DIR, name + ".minisig"), "rb") as f:
            sig = f.read()
        assert verify.verify(message, sig, ring).trusted_comment == comment, name
        refused("signature", message + b" ", sig, ring)
        refused("global-signature", message, sig.replace(b"golden vector", b"golden vectoR"), ring)


if __name__ == "__main__":
    fx.run([t8_a_good_signature_verifies_and_returns_the_trusted_comment,
            t8_each_flip_fails_with_its_own_reason, t8_crlf_line_endings_verify_like_lf,
            t8_only_the_prehashed_ed_algorithm_is_accepted,
            ec13_an_unknown_key_id_is_refused_naming_it,
            ec13_a_keyring_with_two_keys_verifies_either,
            ec13_two_different_keys_with_one_id_are_a_broken_keyring,
            t8_malformed_signatures_are_format_refusals,
            t8_malformed_public_keys_are_format_refusals,
            t8_load_keyring_reads_every_pub_file_in_a_directory,
            t8_the_builtin_keyring_loads_and_never_holds_the_test_key,
            t8_the_golden_vectors_from_the_real_minisign_cli_verify])
