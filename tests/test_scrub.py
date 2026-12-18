#!/usr/bin/env python3
"""tools/release/scrub.py: the forbidden-identifier rules of the public export
(feature_open_source_release FR-7, T-18..T-23, EC-13, EC-14, EC-26, EC-27).

Every sample that a rule must catch is assembled from pieces at run time, and every denylist
entry is a made-up word, so this file passes its own scan (EC-25) and publishes no private value.
"""
import contextlib
import io
import os
import struct
import subprocess
import sys
import tempfile
import zlib

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from tools.release import scrub  # noqa: E402

# Run-time samples (never literal in this source).
LAN = "192." + "168.7.7"
HOME = "/ho" + "me/" + "alice/x"
WIN_HOME = "C:" + "\\Users\\" + "alice\\x"
GH_TOKEN = "gh" + "p_" + "A1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6Q7r8"
PEM_KEY = ("-----BEGIN " + "PRIVATE KEY-----\n"
           + "MC4CAQAwBQYDK2VwBCIEIJ5n4pZzUu3hYqNfW0v1x7hX2dYbV8kT9mQwErTyUiOp" + "\n"
           + "-----END " + "PRIVATE KEY-----\n")
MINISIGN_KEY = ("untrusted comment: minisign encrypted " + "secret key\n"
                + "RWRTY0Iy" + "Qk1hbm9tZXRoaW5nbm90cmVhbGx5YWtleWF0YWxsaGVyZWZvcnRlc3Rz" + "\n")
AWS_KEY = "AK" + "IA" + "ABCDEFGHIJKLMNOP"
PRIVATE_WORD = "zq" + "plover"            # a made-up denylisted word
PRIVATE_WORD_UPPER = PRIVATE_WORD.upper()


def ids(findings):
    return [f.rule for f in findings]


def generic_catches(sample: str, rule: str) -> None:
    found = scrub.Rules().scan_text("sample", f"before\nx {sample} y\nafter\n")
    assert ids(found) == [rule], (rule, [str(f) for f in found])
    assert found[0].line == 2 and str(found[0]) == f"sample:2: {rule}", str(found[0])


def t18_the_generic_rules_catch_each_shape():
    """T-18, EC-27: one finding each, with the right rule id."""
    for sample, rule in ((LAN, "lan-address"), (HOME, "home-path"),
                         (WIN_HOME, "windows-home-path"),
                         ("C:" + "\\\\Users\\\\" + "alice\\\\x", "windows-home-path"),
                         (GH_TOKEN, "github-token"), (AWS_KEY, "aws-key-id"),
                         ("gl" + "pat-" + "abcdefghij0123456789", "gitlab-token"),
                         ("/Us" + "ers/" + "alice/x", "home-path"),
                         ("/mnt/c/Us" + "ers/" + "alice", "home-path"),
                         ("/var/ho" + "me/" + "alice", "home-path"),
                         ("\\/ho" + "me\\/" + "alice", "home-path")):
        generic_catches(sample, rule)
    for sample, rule in ((PEM_KEY, "pem-private-key"), (MINISIGN_KEY, "minisign-secret-key")):
        found = scrub.Rules().scan_text("key", sample)
        assert ids(found) == [rule], (rule, [str(f) for f in found])


def t19_the_generic_rules_pass_generic_values():
    """T-19, EC-27: placeholders, other private ranges, TEST-NET, hashes and the credit pass."""
    text = "\n".join([
        "10.0.0.1", "172.17.0.1", "203.0.113.5", "198.51.100.7", "/home/user/x", "/home/you/x",
        "/home/USER/x", "/home/u/x", "/Users/user/x", "/var/home/you", "/home/<user>/x",
        "/home/$USER/x", "/home/${USER}/x",
        "C:" + "\\Users\\<user>\\x", "C:" + "\\Users\\u\\x", "hashlib.blake2b(data)",
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
        "Copyright (c) 2026 Blake Azuela", "/tmp/staged/home/.local/x", "lms/home/api",
        "-----BEGIN ENCRYPTED " + "PRIVATE KEY-----\\n...  (the format, documented)",
        "untrusted comment: minisign encrypted " + "secret key  (the header alone)",
        "1192.1680", "ghp_short",
    ])
    found = scrub.Rules().scan_text("generic", text)
    assert found == [], [str(f) for f in found]


def t20_the_denylist_file_parses_and_names_bad_lines():
    """T-20: literal:/regex: entries, comments and blank lines; a bad line is named by number."""
    text = (f"# private values\n\nliteral: {PRIVATE_WORD}\n"
            "regex: (?<![a-z0-9])zq9(?![a-z0-9])\n")
    deny = scrub.parse_denylist(text.encode())
    assert [r.rule_id for r in deny] == ["denylist:3", "denylist:4"], deny
    rules = scrub.Rules(deny)
    assert ids(rules.scan_text("m", f"a {PRIVATE_WORD} b")) == ["denylist:3"]
    assert ids(rules.scan_text("m", "x_zq9-y")) == ["denylist:4"]
    assert rules.scan_text("m", "azq9b") == []
    zero = scrub.Rules(scrub.parse_denylist(b"regex: (?=x)\nregex: \\b\n"))
    assert zero.scan_text("m", "x y\nx\n") == [], "a zero-width match names nothing"
    for bad, line in (("regex: (unclosed\n", 1), ("# c\nglob: x*\n", 2), ("literal:\n", 1),
                      ("no prefix at all\n", 1), ("literal: a\nregex: a*\n", 2)):
        try:
            scrub.parse_denylist(bad.encode())
        except scrub.DenylistError as e:
            assert f"line {line}" in str(e), str(e)
        else:
            raise AssertionError(f"accepted {bad!r}")
    try:
        scrub.parse_denylist(b"literal: \xff\xfe\n")
    except scrub.DenylistError as e:
        assert "UTF-8" in str(e), str(e)
    else:
        raise AssertionError("accepted a denylist that is not UTF-8")


def t20_a_finding_never_shows_the_denylist_entry():
    """FR-7: a finding names the rule id and the location, never the private value."""
    rules = scrub.Rules(scrub.parse_denylist(f"literal: {PRIVATE_WORD}\n".encode()))
    found = rules.scan_bytes("docs/a.md", f"one\n{PRIVATE_WORD} two\n".encode())
    assert [str(f) for f in found] == ["docs/a.md:2: denylist:1"], found
    assert PRIVATE_WORD not in repr(found)


def _png_with_text(keyword: bytes, value: bytes) -> bytes:
    """A minimal valid PNG (1x1, grey) carrying one tEXt chunk."""
    def chunk(kind: bytes, data: bytes) -> bytes:
        return (struct.pack(">I", len(data)) + kind + data
                + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF))
    ihdr = struct.pack(">IIBBBBB", 1, 1, 8, 0, 0, 0, 0)
    idat = zlib.compress(b"\x00\x00")
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"tEXt", keyword + b"\0" + value)
            + chunk(b"IDAT", idat) + chunk(b"IEND", b""))


def t21_a_word_inside_binary_metadata_is_caught():
    """T-21, EC-13: binary files are scanned too; the finding says `binary`, with no line."""
    rules = scrub.Rules(scrub.parse_denylist(f"literal: {PRIVATE_WORD}\n".encode()))
    png = _png_with_text(b"Author", PRIVATE_WORD.encode())
    found = rules.scan_bytes("assets/icon.png", png)
    assert [str(f) for f in found] == ["assets/icon.png: binary: denylist:1"], found
    assert rules.scan_bytes("assets/clean.png", _png_with_text(b"Author", b"someone")) == []


def t22_a_word_in_a_path_name_is_caught():
    """T-22, EC-14: the path itself is scanned; scan_file covers both path and content."""
    rules = scrub.Rules(scrub.parse_denylist(f"literal: {PRIVATE_WORD}\n".encode()))
    path = f"docs/{PRIVATE_WORD}-notes.md"
    assert [str(f) for f in rules.scan_path(path)] == [f"{path}: path: denylist:1"]
    both = rules.scan_file(path, f"{PRIVATE_WORD}\n".encode())
    assert sorted(str(f) for f in both) == sorted([f"{path}: path: denylist:1",
                                                   f"{path}:1: denylist:1"]), both
    assert rules.scan_path("docs/notes.md") == []


def t23_literals_ignore_case():
    """T-23, EC-26: an upper-case entry catches the lower-case word and the reverse."""
    lower = scrub.Rules(scrub.parse_denylist(f"literal: {PRIVATE_WORD}\n".encode()))
    upper = scrub.Rules(scrub.parse_denylist(f"literal: {PRIVATE_WORD_UPPER}\n".encode()))
    assert ids(lower.scan_text("m", f"x {PRIVATE_WORD_UPPER} y")) == ["denylist:1"]
    assert ids(upper.scan_text("m", f"x {PRIVATE_WORD} y")) == ["denylist:1"]
    assert ids(upper.scan_text("m", f"x {PRIVATE_WORD.title()} y")) == ["denylist:1"]


def one_finding_per_rule_and_line():
    """Several hits of one rule on one line are one finding; free text is scanned line by line."""
    found = scrub.Rules().scan_text("commit message", f"{LAN} and {LAN}\nok\n{HOME}\n")
    assert [str(f) for f in found] == ["commit message:1: lan-address",
                                       "commit message:3: home-path"], found


def the_denylist_loads_from_a_file():
    """load_denylist reads a path; a missing file is a DenylistError naming it."""
    with tempfile.TemporaryDirectory() as tmp:
        p = os.path.join(tmp, "deny.txt")
        with open(p, "w", encoding="utf-8") as f:
            f.write(f"literal: {PRIVATE_WORD}\n")
        assert [r.rule_id for r in scrub.load_denylist(p)] == ["denylist:1"]
        try:
            scrub.load_denylist(os.path.join(tmp, "absent.txt"))
        except scrub.DenylistError as e:
            assert "absent.txt" in str(e), str(e)
        else:
            raise AssertionError("a missing denylist loaded")


def the_denylist_path_is_one_constant():
    """Task 2.2: the denylist's path is defined once, in scrub.py."""
    assert scrub.DENYLIST_PATH == "tools/release/public-denylist.txt"


def t18_the_release_tools_own_secret_key_file_is_caught():
    """tools/release/signing.py's secret key file: JSON holding an encrypted PKCS#8 PEM with
    escaped newlines (built at run time; the body is not a real key)."""
    pem = ("-----BEGIN ENCRYPTED " + "PRIVATE KEY-----\\n"
           + "MIGbMFcGCSqGSIb3DQEFDTBKMCkGCSqGSIb3DQEFDDAcBAiJ" + "\\n-----END ENCRYPTED "
           + "PRIVATE KEY-----\\n")
    doc = '{"key_id": "0123456789ABCDEF", "pkcs8_pem": "' + pem + '"}\n'
    found = scrub.Rules().scan_bytes("release.key", doc.encode())
    assert ids(found) == ["pem-private-key"], [str(f) for f in found]


def t21_utf16_text_inside_a_binary_is_caught():
    """EC-13: Windows EXIF tags and UTF-16 scripts hold UTF-16LE text, at either alignment."""
    rules = scrub.Rules(scrub.parse_denylist(f"literal: {PRIVATE_WORD}\n".encode()))
    word = PRIVATE_WORD.encode("utf-16-le")
    for blob in (b"\x00\x01" + word + b"\x00\x00", b"\x00\x01\x02" + word + b"\x00\x00"):
        found = rules.scan_bytes("assets/photo.jpg", blob)
        assert [str(f) for f in found] == ["assets/photo.jpg: binary: denylist:1"], found


def _git(repo, *args):
    env = dict(os.environ, GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_NOSYSTEM="1")
    subprocess.run(["git", "-C", repo, *args], check=True, capture_output=True, env=env,
                   timeout=60)


def _scratch_checkout(tmp, files, public_txt):
    repo = os.path.join(tmp, "repo")
    os.makedirs(os.path.join(repo, "tools", "release"))
    with open(os.path.join(repo, "tools", "release", "public.txt"), "w") as f:
        f.write(public_txt)
    for rel, text in files.items():
        os.makedirs(os.path.dirname(os.path.join(repo, rel)) or repo, exist_ok=True)
        with open(os.path.join(repo, rel), "w") as f:
            f.write(text)
    _git(repo, "init", "-q")
    return repo


def a_checkout_scan_covers_unclassified_paths_and_symlinks():
    """scan_checkout and the command line: an unclassified path is reported and makes the
    command fail (exit 2), never a silent pass; a symlink is a finding; a clean selection
    exits 0."""
    with tempfile.TemporaryDirectory() as tmp:
        repo = _scratch_checkout(tmp, {"README.md": "ok\n", "NEW.md": HOME + "\n"},
                                 "tools/\nREADME.md\n")
        res = scrub.scan_checkout(repo)
        assert res.unclassified == ["NEW.md"] and res.findings == [], res
        with contextlib.redirect_stdout(io.StringIO()), \
                contextlib.redirect_stderr(io.StringIO()) as err:
            assert scrub.main(["--root", repo]) == 2
        assert "NEW.md" in err.getvalue(), err.getvalue()
        os.remove(os.path.join(repo, "NEW.md"))
        os.symlink("README.md", os.path.join(repo, "tools", "link.md"))
        res = scrub.scan_checkout(repo)
        assert [str(f) for f in res.findings] == ["tools/link.md: path: symlink"], res
        os.remove(os.path.join(repo, "tools", "link.md"))
        with contextlib.redirect_stdout(io.StringIO()) as out:
            assert scrub.main(["--root", repo]) == 0
        assert "0 findings" in out.getvalue(), out.getvalue()


TESTS = [t18_the_generic_rules_catch_each_shape, t19_the_generic_rules_pass_generic_values,
         t20_the_denylist_file_parses_and_names_bad_lines,
         t20_a_finding_never_shows_the_denylist_entry, t21_a_word_inside_binary_metadata_is_caught,
         t22_a_word_in_a_path_name_is_caught, t23_literals_ignore_case,
         one_finding_per_rule_and_line, the_denylist_loads_from_a_file,
         the_denylist_path_is_one_constant, t18_the_release_tools_own_secret_key_file_is_caught,
         t21_utf16_text_inside_a_binary_is_caught,
         a_checkout_scan_covers_unclassified_paths_and_symlinks]

if __name__ == "__main__":
    failed = 0
    for t in TESTS:
        try:
            t()
            print(f"PASS {t.__name__}")
        except Exception as e:
            failed += 1
            print(f"FAIL {t.__name__}: {type(e).__name__}: {e}")
    print(f"{len(TESTS) - failed}/{len(TESTS)} passed")
    sys.exit(1 if failed else 0)
