#!/usr/bin/env python3
"""Tests for the maintainer release tool, tools/release/ (feature_release_updates FR-2, FR-3,
Tasks 1.2 and 1.5: T-4, T-5, T-6, EC-1, and `verify` against the keyring of the tag).

  * T-4   an archive built from a tag holds only allowlisted paths (no .git, .claude/, tests/,
          tools/, __pycache__), under one igorlm-<ver>/ folder, with RELEASE.json, and modes
          normalised to 0755 (executable in git) or 0644;
  * T-5   the same tag builds to byte-identical zips, even after main moves on;
  * T-6   the real repo's HEAD archive holds the catalog, the bench corpus, the doctrine and an
          executable install.sh, and every top-level path of the repo is classified;
  * EC-1  build refuses a dirty tree, a missing tag, VERSION != tag, a stale lock, an
          unclassified top-level path, a symlink, and an unset channel URL;
  * sign  (keygen and sign, pure Python since D-A12) is tests/test_release_signing.py;
  * verify uses the keyring FROM THE TAG: a manifest signed by a key the tag does not trust is
          refused before anything is published.

  * FR-5  (pre-beta decision 1) `build --embed-token-file F [--embed-token-key K]` ships the
          read-only channel token at igorlm-<ver>/igorlm/release/channel-token, mode 0600,
          from a file holding only the token or from the K=value line of an env-style file; the
          token is in no output, no manifest and no RELEASE.json; a missing key, a duplicate key
          or a malformed file is refused without quoting it; without the option the zip has no
          token and the output says so; build refuses when that path is present in the source
          tree or tracked at the tag; the real .gitignore ignores it;
  * T-33  (Task 1.7, Linux half) the tracked requirements.lock covers every requirements.txt pin,
          pins cryptography (NFR-6), carries a --hash on every entry and was made with universal
          markers (Windows-only packages present behind a marker); `release.py build` accepts
          the real tree; `release.py lock` names its one uv command.

  * feature_open_source_release T-15: channel_source github is accepted with the client's own
          source list and URL rule (release.py keeps no copy); T-16 / EC-22: a github build
          refuses --embed-token-file before writing anything; T-17: --config names the release
          config read at the tag (default tools/release/release.json).
  * feature_open_source_release T-37 / EC-23: `check-public` refuses a zip with the channel
          token, a non-github RELEASE.json or a scrub finding, and verifies the signature; T-38:
          `publish-github` prints the draft and publish `gh` commands after its checks and runs
          no program; `publish --config` reads the releases repo from that config.

Not here: T-9 publish --dry-run is test_release_publish.py. The lock's Windows half (pip
--require-hashes on Windows) is spike 0.2's.

Run: <venv>/bin/python tests/test_release_build.py
"""
import contextlib
import hashlib
import io
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import zipfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench_fixture as fx  # noqa: E402
from release_fixture import (CONFIG, LOCK, REQS, ROOT, MinisignKey, git,  # noqa: E402
                             git_symlink, make_repo, write_files)

sys.path.insert(0, ROOT)
from igorlm.release import manifest  # noqa: E402
from tools.release import archive  # noqa: E402
from tools.release import release  # noqa: E402

EXPECTED = {"igorlm/VERSION", "igorlm/__init__.py", "igorlm/app.py",
            "igorlm/release/keys/maint.pub", "bin/igorlmctl", "install.sh",
            "requirements.txt", "requirements.lock", "README.md", "RELEASE.json"}


def build(repo: str, out: str, **kw) -> release.BuildResult:
    return release.build(repo, "v0.9.4", out, published="2026-11-23T16:00:00Z", **kw)


def entries(zip_path: str) -> dict[str, zipfile.ZipInfo]:
    with zipfile.ZipFile(zip_path) as z:
        return {i.filename: i for i in z.infolist()}


def refused(fn, *words: str) -> str:
    try:
        fn()
    except release.Refused as e:
        for w in words:
            assert w in str(e), (w, str(e))
        return str(e)
    raise AssertionError(f"not refused; expected {words}")


def t4_the_archive_holds_only_allowlisted_paths_with_release_json():
    with tempfile.TemporaryDirectory() as tmp:
        key = MinisignKey()
        repo = make_repo(tmp, key)
        res = build(repo, os.path.join(tmp, "dist"))
        names = entries(res.zip_path)
        assert all(n.startswith("igorlm-0.9.4/") for n in names), sorted(names)
        rel = {n[len("igorlm-0.9.4/"):] for n in names}
        assert rel == EXPECTED, sorted(rel ^ EXPECTED)
        mode = {n[len("igorlm-0.9.4/"):]: (i.external_attr >> 16) & 0o7777 for n, i in names.items()}
        assert mode["install.sh"] == 0o755 and mode["bin/igorlmctl"] == 0o755, mode
        assert mode["README.md"] == 0o644 and mode["RELEASE.json"] == 0o644, mode
        with zipfile.ZipFile(res.zip_path) as z:
            doc = json.loads(z.read("igorlm-0.9.4/RELEASE.json"))
        head = git(repo, "rev-parse", "v0.9.4^{commit}")
        assert doc["version"] == "0.9.4" and doc["commit"] == head, doc
        assert (doc["channel"], doc["channel_url"], doc["state_schema"], doc["requires_python"]) == \
            ("pilot", CONFIG["channel_url"], 2, "3.11"), doc
        assert doc["channel_source"] == "forgejo", doc
        assert doc["lock_sha256"] == hashlib.sha256(LOCK.encode()).hexdigest(), doc
        assert doc["built_at"].endswith("Z") and doc["product"] == "igorlm", doc


def t4_the_manifest_describes_the_archive():
    with tempfile.TemporaryDirectory() as tmp:
        repo = make_repo(tmp, MinisignKey())
        res = build(repo, os.path.join(tmp, "dist"), notes="first pilot release")
        with open(res.manifest_path, "rb") as f:
            m = manifest.parse(f.read())
        with open(res.zip_path, "rb") as f:
            data = f.read()
        assert (m.version, m.channel, m.min_version, m.state_schema, m.requires_python) == \
            ("0.9.4", "pilot", "0.9.0", 2, "3.11"), m
        assert (m.published, m.notes) == ("2026-11-23T16:00:00Z", "first pilot release"), m
        assert m.archive.name == "igorlm-0.9.4.zip" == m.archive.url, m.archive
        assert m.archive.sha256 == hashlib.sha256(data).hexdigest() == res.sha256, m.archive
        assert m.archive.size == len(data) == res.size, m.archive
        assert os.path.basename(res.zip_path) == "igorlm-0.9.4.zip"


def t5_the_same_tag_builds_byte_identical_zips():
    with tempfile.TemporaryDirectory() as tmp:
        repo = make_repo(tmp, MinisignKey())
        first = build(repo, os.path.join(tmp, "d1"))
        write_files(repo, {"igorlm/app.py": "print('changed after the tag')\n"})
        git(repo, "commit", "-qam", "main moves on")
        second = build(repo, os.path.join(tmp, "d2"))
        assert first.sha256 == second.sha256, "same tag, different zip"
        with zipfile.ZipFile(second.zip_path) as z:
            assert z.read("igorlm-0.9.4/igorlm/app.py") == b"print('hi')\n", "read the work tree"


def t5_the_zip_does_not_depend_on_the_maintainers_line_end_setting():
    """The same tag builds the same bytes whatever the maintainer's own git says about line
    ends: core.autocrlf=true (Git for Windows' usual setting, and legal on Linux) makes
    `git archive` hand out "\\r\\n", which would ship a `#!` script that does not start. The
    setting is given the way a user has it, in a global config file, for the builder's own
    git calls."""
    with tempfile.TemporaryDirectory() as tmp:
        repo = make_repo(tmp, MinisignKey())
        config = os.path.join(tmp, "gitconfig")
        shas = {}
        saved = os.environ.get("GIT_CONFIG_GLOBAL")
        try:
            for setting in ("false", "true", "input"):
                with open(config, "w", encoding="utf-8", newline="\n") as f:
                    f.write(f"[core]\n\tautocrlf = {setting}\n")
                os.environ["GIT_CONFIG_GLOBAL"] = config
                res = build(repo, os.path.join(tmp, "dist-" + setting))
                shas[setting] = res.sha256
                with zipfile.ZipFile(res.zip_path) as z:
                    assert z.read("igorlm-0.9.4/install.sh") == b"#!/bin/sh\necho install\n", \
                        (setting, z.read("igorlm-0.9.4/install.sh"))
        finally:
            if saved is None:
                del os.environ["GIT_CONFIG_GLOBAL"]
            else:
                os.environ["GIT_CONFIG_GLOBAL"] = saved
        assert len(set(shas.values())) == 1, shas


def t6_the_real_head_archive_holds_the_runtime_data():
    with open(os.path.join(ROOT, "tools", "release", "include.txt"), encoding="utf-8") as f:
        allow = archive.parse_allowlist(f.read())
    sel = archive.select(archive.read_tree(ROOT, "HEAD"), allow)
    assert sel.unclassified == [], f"classify these top-level paths in include.txt: {sel.unclassified}"
    assert sel.missing == [], sel.missing
    names = set(sel.files)
    for need in ("igorlm/approved_models.json", "docs/claude-instructions.md", "install.sh",
                 "bin/igorlmctl", "igorlm/server.py", "LICENSE"):
        assert need in names, need
    assert any(n.startswith("igorlm/bench_corpus/") for n in names), "no bench corpus"
    assert sel.files["install.sh"].mode == 0o755 and sel.files["README.md"].mode == 0o644
    for banned in (".claude/", "tests/", "tools/", ".claude-plugin/", ".git/"):
        assert not any(n.startswith(banned) for n in names), banned
    assert not any("__pycache__" in n or n.endswith(".pyc") for n in names)
    with zipfile.ZipFile(io.BytesIO(archive.zip_bytes(sel.files, "igorlm-0.0.0"))) as z:
        assert z.testzip() is None


def ec1_build_refuses_a_dirty_tree():
    with tempfile.TemporaryDirectory() as tmp:
        repo = make_repo(tmp, MinisignKey())
        write_files(repo, {"README.md": "edited\n"})
        refused(lambda: build(repo, os.path.join(tmp, "dist")), "uncommitted")


def ec1_build_refuses_a_missing_tag_and_a_version_mismatch():
    with tempfile.TemporaryDirectory() as tmp:
        repo = make_repo(tmp, MinisignKey(), tag=None)
        refused(lambda: build(repo, os.path.join(tmp, "dist")), "v0.9.4", "tag")
    with tempfile.TemporaryDirectory() as tmp:
        repo = make_repo(tmp, MinisignKey(), version="0.9.3")
        refused(lambda: build(repo, os.path.join(tmp, "dist")), "0.9.3", "v0.9.4")
    with tempfile.TemporaryDirectory() as tmp:
        repo = make_repo(tmp, MinisignKey(), tag="release-1")
        refused(lambda: release.build(repo, "release-1", os.path.join(tmp, "dist")), "v<MAJOR")


def ec1_build_refuses_a_stale_lock():
    with tempfile.TemporaryDirectory() as tmp:
        repo = make_repo(tmp, MinisignKey(), overrides={"requirements.txt": REQS + "httpx==0.28.1\n"})
        refused(lambda: build(repo, os.path.join(tmp, "dist")), "httpx==0.28.1")
    with tempfile.TemporaryDirectory() as tmp:
        repo = make_repo(tmp, MinisignKey(), overrides={"requirements.lock": None})
        refused(lambda: build(repo, os.path.join(tmp, "dist")), "requirements.lock")


def ec1_build_refuses_unclassified_paths_symlinks_and_no_channel_url():
    with tempfile.TemporaryDirectory() as tmp:
        repo = make_repo(tmp, MinisignKey(), overrides={"newdir/thing.py": "x = 1\n"})
        refused(lambda: build(repo, os.path.join(tmp, "dist")), "newdir", "include.txt")
    with tempfile.TemporaryDirectory() as tmp:
        repo = make_repo(tmp, MinisignKey(), tag=None)
        git_symlink(repo, "igorlm/alias.py", "app.py")
        git(repo, "add", "-A")
        git(repo, "commit", "-qm", "symlink")
        git(repo, "tag", "v0.9.4")
        refused(lambda: build(repo, os.path.join(tmp, "dist")), "symlink", "igorlm/alias.py")
    with tempfile.TemporaryDirectory() as tmp:
        cfg = json.dumps({**CONFIG, "channel_url": None})
        repo = make_repo(tmp, MinisignKey(), overrides={"tools/release/release.json": cfg})
        refused(lambda: build(repo, os.path.join(tmp, "dist")), "channel_url")
        assert build(repo, os.path.join(tmp, "dist"), channel_url="https://git.example/o/r").sha256
        msg = refused(lambda: build(repo, os.path.join(tmp, "dist2"),
                                    channel_url="https://u:SECRET123@git.example/o/r"), "credentials")
        assert "SECRET123" not in msg and not os.path.exists(os.path.join(tmp, "dist2")), msg


def ec1_build_refuses_inputs_that_make_an_invalid_manifest():
    """A bad --published/--channel or a mistyped release.json is a `refused:` line, never a
    traceback, and nothing is written."""
    with tempfile.TemporaryDirectory() as tmp:
        repo = make_repo(tmp, MinisignKey())
        out = os.path.join(tmp, "dist")
        refused(lambda: release.build(repo, "v0.9.4", out, published="2026-11-23"), "published")
        refused(lambda: release.build(repo, "v0.9.4", out, channel="Pilot"), "channel")
        assert not os.path.exists(out), "a refused build wrote files"
        with open(os.path.join(tmp, "notes.txt"), "wb") as f:
            f.write(b"\xff\xfe not utf-8")
        assert release.main(["build", "--repo", repo, "--tag", "v0.9.4", "--out", out,
                             "--notes-file", os.path.join(tmp, "notes.txt")]) == 1
    for bad, word in (({"min_version": "0.9"}, "min_version"), ({"state_schema": "1"}, "state_schema"),
                      ({"channel": None}, "channel"), ({"channel_url": 5}, "channel_url"),
                      ({"channel_source": "s3"}, "channel_source"),
                      ({"channel_url": "http://git.example/o/r"}, "channel_url"),
                      ({"channel_url": "https://git.example/only-owner"}, "channel_url"),
                      ({"channel_url": "https://u:SECRET123@git.example/o/r"}, "channel_url")):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = json.dumps({**CONFIG, **bad})
            repo = make_repo(tmp, MinisignKey(), overrides={"tools/release/release.json": cfg})
            msg = refused(lambda: build(repo, os.path.join(tmp, "dist")), word)
            assert "SECRET123" not in msg, msg


def ec1_lock_problems_names_each_gap():
    assert release.lock_problems(REQS, LOCK) == []
    probs = release.lock_problems(REQS + "Foo_Bar==1.0\n", LOCK)
    assert probs == ["requirements.txt pins foo-bar==1.0; requirements.lock does not"], probs
    probs = release.lock_problems("mcp==2.0.1\n", LOCK)
    assert probs == ["requirements.txt pins mcp==2.0.1; requirements.lock has mcp==2.0.0"], probs
    probs = release.lock_problems(REQS, LOCK + "idna==3.20\n")
    assert probs == ["requirements.lock: idna==3.20 has no --hash"], probs
    probs = release.lock_problems("mcp>=2\n", LOCK)
    assert probs == ["requirements.txt: 'mcp>=2' is not an exact name==version pin"], probs


def sign_and_verify(tmp: str, signer: MinisignKey, trusted: MinisignKey, **build_kw):
    repo = make_repo(tmp, trusted)
    res = build(repo, os.path.join(tmp, "dist"), **build_kw)
    with open(res.manifest_path, "rb") as f:
        sig = signer.sign(f.read(), "igorlm 0.9.4 pilot")
    with open(res.manifest_path + ".minisig", "wb") as f:
        f.write(sig)
    return repo, res


def verify_uses_the_keyring_from_the_tag():
    with tempfile.TemporaryDirectory() as tmp:
        key = MinisignKey()
        repo, res = sign_and_verify(tmp, key, key)
        out = release.verify_release(repo, "v0.9.4", res.manifest_path, archive_path=res.zip_path)
        assert "0.9.4" in out and key.key_id_hex in out, out
        assert release.main(["verify", "--repo", repo, "--tag", "v0.9.4",
                             "--manifest", res.manifest_path, "--archive", res.zip_path]) == 0
    with tempfile.TemporaryDirectory() as tmp:
        stranger = MinisignKey()
        repo, res = sign_and_verify(tmp, stranger, MinisignKey())
        refused(lambda: release.verify_release(repo, "v0.9.4", res.manifest_path),
                "unknown-key", stranger.key_id_hex)
        assert release.main(["verify", "--repo", repo, "--tag", "v0.9.4",
                             "--manifest", res.manifest_path]) == 1


def verify_checks_the_archive_and_the_version():
    with tempfile.TemporaryDirectory() as tmp:
        key = MinisignKey()
        repo, res = sign_and_verify(tmp, key, key)
        with open(res.zip_path, "ab") as f:
            f.write(b"tampered")
        refused(lambda: release.verify_release(repo, "v0.9.4", res.manifest_path,
                                               archive_path=res.zip_path), "sha256")
        git(repo, "tag", "v0.9.5")
        refused(lambda: release.verify_release(repo, "v0.9.5", res.manifest_path), "0.9.4", "v0.9.5")


def the_cli_builds_into_a_directory():
    with tempfile.TemporaryDirectory() as tmp:
        repo = make_repo(tmp, MinisignKey())
        out = os.path.join(tmp, "dist")
        assert release.main(["build", "--repo", repo, "--tag", "v0.9.4", "--out", out,
                             "--published", "2026-11-23T16:00:00Z"]) == 0
        assert sorted(os.listdir(out)) == ["igorlm-0.9.4.zip", "manifest.json"]
        shutil.rmtree(out)
        write_files(repo, {"README.md": "dirty\n"})
        assert release.main(["build", "--repo", repo, "--tag", "v0.9.4", "--out", out]) == 1
        assert not os.path.exists(out), "a refused build wrote files"


EMBEDDED = "igorlm-0.9.4/igorlm/release/channel-token"
THROWAWAY = "throwaway-bot-token-0123456789"


def _token_file(tmp: str, text: str) -> str:
    path = os.path.join(tmp, "tokens.env")
    with open(path, "w") as f:
        f.write(text)
    os.chmod(path, 0o600)
    return path


def _bytes(path: str) -> bytes:
    with open(path, "rb") as f:
        return f.read()


def _cli_build(repo: str, out: str, *extra: str) -> tuple[int, str]:
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
        code = release.main(["build", "--repo", repo, "--tag", "v0.9.4", "--out", out,
                             "--published", "2026-11-23T16:00:00Z", *extra])
    return code, buf.getvalue()


def fr5_build_embeds_the_token_owner_only_and_never_shows_it():
    with tempfile.TemporaryDirectory() as tmp:
        repo = make_repo(tmp, MinisignKey())
        plain = _token_file(tmp, THROWAWAY + "\n")
        code, out = _cli_build(repo, os.path.join(tmp, "d1"), "--embed-token-file", plain)
        assert code == 0 and THROWAWAY not in out, out
        assert "channel-token" in out and "embedded" in out, out
        zpath = os.path.join(tmp, "d1", "igorlm-0.9.4.zip")
        names = entries(zpath)
        mode = (names[EMBEDDED].external_attr >> 16) & 0o777
        assert mode == 0o600, oct(mode)
        with zipfile.ZipFile(zpath) as z:
            assert z.read(EMBEDDED) == (THROWAWAY + "\n").encode()
            assert THROWAWAY.encode() not in z.read("igorlm-0.9.4/RELEASE.json")
        with open(os.path.join(tmp, "d1", "manifest.json"), "rb") as f:
            body = f.read()
        assert THROWAWAY.encode() not in body
        assert manifest.parse(body).archive.sha256 == hashlib.sha256(_bytes(zpath)).hexdigest()
        env_style = _token_file(tmp, "# release tokens\nexport OTHER='x'\n"
                                     f"GITEA_BOT_TOKEN=\"{THROWAWAY}\"\nPUBLISH=nope\n")
        code, out = _cli_build(repo, os.path.join(tmp, "d2"), "--embed-token-file", env_style,
                               "--embed-token-key", "GITEA_BOT_TOKEN")
        assert code == 0 and THROWAWAY not in out, out
        with zipfile.ZipFile(os.path.join(tmp, "d2", "igorlm-0.9.4.zip")) as z:
            assert z.read(EMBEDDED) == (THROWAWAY + "\n").encode()
        assert _bytes(zpath) == _bytes(os.path.join(tmp, "d2", "igorlm-0.9.4.zip")), \
            "the same tag and token built different zips"


def fr5_build_without_a_token_says_so():
    with tempfile.TemporaryDirectory() as tmp:
        repo = make_repo(tmp, MinisignKey())
        code, out = _cli_build(repo, os.path.join(tmp, "dist"))
        assert code == 0 and "no channel token embedded" in out, out
        assert not any(n.endswith("/channel-token") for n in entries(
            os.path.join(tmp, "dist", "igorlm-0.9.4.zip"))), "a token was shipped"


def fr5_a_bad_token_file_is_refused_without_showing_it():
    with tempfile.TemporaryDirectory() as tmp:
        repo = make_repo(tmp, MinisignKey())
        out = os.path.join(tmp, "dist")
        env_style = _token_file(tmp, f"GITEA_BOT_TOKEN={THROWAWAY}\n")
        msg = refused(lambda: build(repo, out, embed_token_file=env_style,
                                    embed_token_key="MISSING_KEY"), "MISSING_KEY")
        assert THROWAWAY not in msg, msg
        msg = refused(lambda: build(repo, out, embed_token_file=env_style), "one line")
        assert THROWAWAY not in msg, msg
        twice = _token_file(tmp, f"K={THROWAWAY}\nK={THROWAWAY}x\n")
        msg = refused(lambda: build(repo, out, embed_token_file=twice, embed_token_key="K"),
                      "more than once")
        assert THROWAWAY not in msg, msg
        for bad in (f'K="{THROWAWAY}', f"K={THROWAWAY}'", f"K={THROWAWAY} # note",
                    f"K={THROWAWAY}#note"):
            broken = _token_file(tmp, bad + "\n")
            msg = refused(lambda: build(repo, out, embed_token_file=broken, embed_token_key="K"),
                          "K", "quote")
            assert THROWAWAY not in msg, msg
        refused(lambda: build(repo, out, embed_token_file=os.path.join(tmp, "absent")), "absent")
        refused(lambda: build(repo, out, embed_token_key="K"), "--embed-token-file")
        assert not os.path.exists(out), "a refused build wrote files"


def fr5_build_refuses_a_token_in_the_source_tree_or_in_git():
    with tempfile.TemporaryDirectory() as tmp:
        repo = make_repo(tmp, MinisignKey(),
                         overrides={".gitignore": "igorlm/release/channel-token\n"})
        loose = os.path.join(repo, "igorlm", "release", "channel-token")
        with open(loose, "w") as f:
            f.write(THROWAWAY + "\n")
        msg = refused(lambda: build(repo, os.path.join(tmp, "dist")), "channel-token")
        assert THROWAWAY not in msg, msg
    with tempfile.TemporaryDirectory() as tmp:
        repo = make_repo(tmp, MinisignKey(), tag=None)
        write_files(repo, {"igorlm/release/channel-token": THROWAWAY + "\n"})
        git(repo, "add", "-A")
        git(repo, "commit", "-qm", "a token committed by mistake")
        git(repo, "tag", "v0.9.4")
        git(repo, "rm", "-q", "--cached", "igorlm/release/channel-token")
        git(repo, "commit", "-qm", "untracked again")
        os.unlink(os.path.join(repo, "igorlm", "release", "channel-token"))
        msg = refused(lambda: build(repo, os.path.join(tmp, "dist")), "channel-token", "v0.9.4")
        assert THROWAWAY not in msg, msg
        assert not os.path.exists(os.path.join(tmp, "dist"))


def fr5_the_real_gitignore_keeps_the_token_out_of_git():
    r = subprocess.run(["git", "-C", ROOT, "check-ignore", "-q", "igorlm/release/channel-token"],
                       capture_output=True, check=False)
    assert r.returncode == 0, "igorlm/release/channel-token is not in .gitignore"


def _real_text(name: str) -> str:
    with open(os.path.join(ROOT, name), encoding="utf-8") as f:
        return f.read()


def t33_the_tracked_lock_covers_requirements_and_pins_cryptography():
    reqs, lock = _real_text("requirements.txt"), _real_text("requirements.lock")
    assert release.lock_problems(reqs, lock) == [], release.lock_problems(reqs, lock)
    assert any(line.startswith("cryptography==") for line in reqs.splitlines()), reqs
    pins = [ln for ln in release._logical_lines(lock) if not ln.startswith("-")]
    assert len(pins) > 10, pins                       # every transitive dependency, not just 3
    assert all("--hash=sha256:" in ln for ln in pins), [ln for ln in pins if "--hash" not in ln]
    # Universal: the Windows-only packages are there behind their markers (spike 0.2 installs
    # this same file on Windows), and nothing is pinned for one interpreter only.
    assert any(ln.startswith("pywin32==") and "sys_platform == 'win32'" in ln for ln in pins), pins
    assert "--python-version 3.11" in lock and "--universal" in lock, lock[:400]


def t33_build_accepts_the_real_tree():
    """The real tree as it stands (tracked and new files, not ignored ones), committed and
    tagged v<VERSION> in a scratch repo: build passes the lock check and ships the lock."""
    files = git(ROOT, "ls-files", "-z", "--cached", "--others", "--exclude-standard").split("\0")
    version = _real_text("igorlm/VERSION").strip()
    with tempfile.TemporaryDirectory() as tmp:
        repo = os.path.join(tmp, "repo")
        for name in filter(None, files):
            src = os.path.join(ROOT, name)
            if not os.path.isfile(src) or os.path.islink(src):
                continue                                 # deleted in the work tree, or a link
            dest = os.path.join(repo, name)
            os.makedirs(os.path.dirname(dest), exist_ok=True)
            shutil.copy2(src, dest)
        git(repo, "init", "-q")
        git(repo, "add", "-A")
        git(repo, "commit", "-qm", "the real tree")
        git(repo, "tag", f"v{version}")
        res = release.build(repo, f"v{version}", os.path.join(tmp, "dist"),
                            published="2026-11-23T16:00:00Z")
        with zipfile.ZipFile(res.zip_path) as z:
            shipped = z.read(f"igorlm-{version}/requirements.lock").decode()
            doc = json.loads(z.read(f"igorlm-{version}/RELEASE.json"))
        assert shipped == _real_text("requirements.lock")
        assert doc["lock_sha256"] == hashlib.sha256(shipped.encode()).hexdigest(), doc


def t33_lock_command_is_the_one_uv_compile():
    argv = release.lock_argv()
    assert argv[:3] == ["uv", "pip", "compile"], argv
    for flag in ("--universal", "--generate-hashes", "--no-header"):
        assert flag in argv, (flag, argv)
    assert argv[argv.index("--python-version") + 1] == "3.11", argv
    assert argv[-3:] == ["requirements.txt", "-o", "requirements.lock"], argv


# ---- the github source (feature_open_source_release FR-5, FR-6, Task 1.4) -------------------
GITHUB_CONFIG = {**CONFIG, "channel": "stable", "channel_source": "github",
                 "channel_url": "https://github.com/owner/igorlm"}
PILOT_PATH = "tools/release/release.pilot.json"


def _release_doc(zip_path: str) -> dict:
    with zipfile.ZipFile(zip_path) as z:
        return json.loads(z.read("igorlm-0.9.4/RELEASE.json"))


def t15_the_release_tool_uses_the_clients_source_list_and_url_rule():
    from igorlm.release import channel
    assert not hasattr(release, "CHANNEL_SOURCES"), "release.py keeps its own source list"
    with tempfile.TemporaryDirectory() as tmp:
        repo = make_repo(tmp, MinisignKey(),
                         overrides={"tools/release/release.json": json.dumps(GITHUB_CONFIG)})
        res = build(repo, os.path.join(tmp, "dist"))
        doc = _release_doc(res.zip_path)
        assert (doc["channel"], doc["channel_source"], doc["channel_url"]) == \
            ("stable", "github", "https://github.com/owner/igorlm"), doc
        assert not any(n.endswith("/channel-token") for n in entries(res.zip_path))
    with tempfile.TemporaryDirectory() as tmp:
        repo = make_repo(tmp, MinisignKey(), overrides={
            "tools/release/release.json": json.dumps({**CONFIG, "channel_source": "gitlab"})})
        msg = refused(lambda: build(repo, os.path.join(tmp, "dist")), "channel_source")
        assert all(src in msg for src in channel.SOURCES), msg
    for url in ("https://github.com/owner/igorlm.git", "https://github.com/owner",
                "https://u:SECRET123@github.com/owner/igorlm"):
        with tempfile.TemporaryDirectory() as tmp:
            repo = make_repo(tmp, MinisignKey(), overrides={
                "tools/release/release.json": json.dumps({**GITHUB_CONFIG, "channel_url": url})})
            msg = refused(lambda: build(repo, os.path.join(tmp, "dist")), "channel_url",
                          "channel_source github")
            assert "SECRET123" not in msg and "igorlm.git" not in msg, msg
    with tempfile.TemporaryDirectory() as tmp:
        repo = make_repo(tmp, MinisignKey(), overrides={"tools/release/release.json": json.dumps(
            {**CONFIG, "channel_source": "static", "channel_url": "/srv/igorlm"})})
        refused(lambda: build(repo, os.path.join(tmp, "dist")), "channel_url",
                "channel_source static")                     # a shipped URL is never a local path


def t16_ec22_a_github_build_refuses_to_embed_a_token_before_writing_anything():
    with tempfile.TemporaryDirectory() as tmp:
        repo = make_repo(tmp, MinisignKey(),
                         overrides={"tools/release/release.json": json.dumps(GITHUB_CONFIG)})
        out = os.path.join(tmp, "dist")
        os.makedirs(out)
        token = _token_file(tmp, THROWAWAY + "\n")
        msg = refused(lambda: build(repo, out, embed_token_file=token), "github",
                      "--embed-token-file")
        assert THROWAWAY not in msg, msg
        assert os.listdir(out) == [], os.listdir(out)
        code, text = _cli_build(repo, os.path.join(tmp, "d2"), "--embed-token-file", token)
        assert code == 1 and THROWAWAY not in text and not os.path.exists(
            os.path.join(tmp, "d2")), text


def t17_build_reads_the_config_named_by_config_at_the_tag():
    with tempfile.TemporaryDirectory() as tmp:
        repo = make_repo(tmp, MinisignKey(), overrides={
            "tools/release/release.json": json.dumps(GITHUB_CONFIG),
            PILOT_PATH: json.dumps(CONFIG)})
        public = build(repo, os.path.join(tmp, "public"))
        assert _release_doc(public.zip_path)["channel_source"] == "github"
        pilot = build(repo, os.path.join(tmp, "pilot"), config=PILOT_PATH)
        doc = _release_doc(pilot.zip_path)
        assert (doc["channel"], doc["channel_source"]) == ("pilot", "forgejo"), doc
        code, text = _cli_build(repo, os.path.join(tmp, "cli"), "--config", PILOT_PATH)
        assert code == 0, text
        assert _release_doc(os.path.join(tmp, "cli", "igorlm-0.9.4.zip"))["channel"] == "pilot"
        refused(lambda: build(repo, os.path.join(tmp, "absent"),
                              config="tools/release/nope.json"), "tools/release/nope.json")
        with open(os.path.join(repo, PILOT_PATH), "w") as f:      # only the tag's copy counts
            f.write("{}")
        git(repo, "commit", "-qam", "a later, broken pilot config")
        assert build(repo, os.path.join(tmp, "again"), config=PILOT_PATH).sha256 == pilot.sha256


# ---- check-public and publish-github (feature_open_source_release FR-12, FR-13, Task 4.2) ----
REPO_URL = "https://github.com/owner/igorlm"
PREFIX = "igorlm-0.9.4/"


def _signed_public(tmp: str, signer: MinisignKey | None = None, config: dict | None = None):
    """A repo trusting `key`, built with the github config (or `config`) and signed by `signer`
    (default: the trusted key). Returns (repo, BuildResult)."""
    key = MinisignKey()
    repo = make_repo(tmp, key, overrides={
        "tools/release/release.json": json.dumps(config or GITHUB_CONFIG)})
    res = build(repo, os.path.join(tmp, "dist"))
    with open(res.manifest_path, "rb") as f:
        sig = (signer or key).sign(f.read(), "igorlm 0.9.4 stable")
    with open(res.manifest_path + ".minisig", "wb") as f:
        f.write(sig)
    return repo, res


def _rezip(src: str, dst: str, extra: dict[str, bytes] | None = None,
           replace: dict[str, bytes] | None = None) -> str:
    """A copy of the zip at `src` with members added or replaced (names under PREFIX)."""
    with zipfile.ZipFile(src) as zin, zipfile.ZipFile(dst, "w") as zout:
        for info in zin.infolist():
            name = info.filename[len(PREFIX):]
            zout.writestr(info, (replace or {}).get(name, zin.read(info)))
        for name, data in (extra or {}).items():
            zout.writestr(PREFIX + name, data)
    return dst


def _cli(*argv: str) -> tuple[int, str]:
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
        code = release.main(list(argv))
    return code, buf.getvalue()


def t37_check_public_passes_a_public_zip_and_verifies_its_signature():
    """T-37 (FR-12): a token-free github zip passes; with --manifest the signature is verified
    with the tag's keyring (the existing verify); without it the output says it was not."""
    with tempfile.TemporaryDirectory() as tmp:
        repo, res = _signed_public(tmp)
        code, out = _cli("check-public", res.zip_path, "--repo", repo,
                         "--manifest", res.manifest_path)
        assert code == 0, out
        assert "no channel token" in out and "github" in out and "verified:" in out, out
        code, out = _cli("check-public", res.zip_path, "--repo", repo)
        assert code == 0 and "signature not checked" in out, out


def t37_ec23_check_public_refuses_a_token_a_private_source_and_a_scrub_hit():
    """T-37 / EC-23 (FR-12): a zip carrying the channel token, a RELEASE.json whose source is
    not github, a file with a forbidden identifier, and a manifest signed by an untrusted key
    are each refused (exit 1), every problem named, the token never shown."""
    with tempfile.TemporaryDirectory() as tmp:
        repo, res = _signed_public(tmp)
        token = _rezip(res.zip_path, os.path.join(tmp, "token.zip"),
                       {"igorlm/release/channel-token": THROWAWAY.encode()})
        code, out = _cli("check-public", token, "--repo", repo)
        assert code == 1 and "channel-token" in out and THROWAWAY not in out, out
        lan = "192." + "168.4.2"                       # built at run time: scrub.py's own rule
        hit = _rezip(res.zip_path, os.path.join(tmp, "hit.zip"), {"docs/x.md": f"{lan}\n".encode()})
        code, out = _cli("check-public", hit, "--repo", repo)
        assert code == 1 and "docs/x.md:1" in out and lan not in out, out
        doc = json.loads(zipfile.ZipFile(res.zip_path).read(PREFIX + "RELEASE.json"))
        forgejo = _rezip(res.zip_path, os.path.join(tmp, "forgejo.zip"), replace={
            "RELEASE.json": json.dumps({**doc, "channel_source": "forgejo"}).encode()})
        code, out = _cli("check-public", forgejo, "--repo", repo)
        assert code == 1 and "channel_source" in out and "forgejo" in out, out
        code, out = _cli("check-public", os.path.join(tmp, "nope.zip"), "--repo", repo)
        assert code == 1 and "nope.zip" in out, out
    with tempfile.TemporaryDirectory() as tmp:
        stranger = MinisignKey()
        repo, res = _signed_public(tmp, signer=stranger)
        code, out = _cli("check-public", res.zip_path, "--repo", repo,
                         "--manifest", res.manifest_path)
        assert code == 1 and stranger.key_id_hex in out, out


def _raw_zip(dst: str, members: list[tuple[str, bytes]]) -> str:
    with zipfile.ZipFile(dst, "w") as z:
        for name, data in members:
            z.writestr(name, data)
    return dst


LOCAL_HEADER = b"PK\x03\x04"       # the signature every member's local header starts with
LOCAL_HEADER_FIXED = 30             # bytes of a local header before the name and the extra field
DAMAGE = b"\xff" * 16               # a first stream byte of 0xff is an invalid deflate block type
DAMAGED_MEMBER = PREFIX + "RELEASE.json"     # chosen by name: deflated, and not the first member


def _local_header(data: bytes, info: zipfile.ZipInfo) -> int:
    """Where `info`'s local header starts in the archive bytes, taken from the central
    directory; the fixture must really have a header there."""
    at = info.header_offset
    assert data[at:at + 4] == LOCAL_HEADER, f"{info.filename}: no local header at {at}"
    return at


def _with_a_corrupt_stream(data: bytes, info: zipfile.ZipInfo) -> bytes:
    """The archive with the first bytes of `info`'s compressed data overwritten. The data's
    start comes from that member's own local header (its name and extra lengths), so a change
    of the fixture cannot move the damage somewhere else unnoticed."""
    assert info.compress_type == zipfile.ZIP_DEFLATED, f"{info.filename} is not deflated"
    assert info.compress_size >= len(DAMAGE), \
        f"{info.filename} has {info.compress_size} compressed bytes, fewer than {len(DAMAGE)}"
    at = _local_header(data, info)
    name_len, extra_len = struct.unpack("<HH", data[at + 26:at + LOCAL_HEADER_FIXED])
    start = at + LOCAL_HEADER_FIXED + name_len + extra_len
    return data[:start] + DAMAGE + data[start + len(DAMAGE):]


def _with_a_bad_header_signature(data: bytes, info: zipfile.ZipInfo) -> bytes:
    """The archive in which `info`, a member after the first, no longer starts with the
    local-header signature."""
    at = _local_header(data, info)
    assert at > 0, f"{info.filename} is the first member"
    return data[:at] + b"\xff" * len(LOCAL_HEADER) + data[at + len(LOCAL_HEADER):]


def t37_check_public_refuses_odd_member_names_and_broken_zips():
    """FR-12 (gate M1, M2): a zip the client would refuse to unpack is refused here too, and
    a broken zip is a refusal, not a traceback: a duplicate member (its later copy would hide
    the first from the scan), a token under a non-canonical or differently cased name, a top
    folder that is not igorlm-<version>, a forbidden word in a directory name, a file named
    like the top folder (an install skips it, the zip would still publish it), a corrupt
    deflate stream (T-17) and a later member whose local header has lost its signature
    (T-18). The two broken zips are made from the archive's own records, not from a fixed
    offset."""
    with tempfile.TemporaryDirectory() as tmp:
        repo, res = _signed_public(tmp)
        with zipfile.ZipFile(res.zip_path) as good:      # closed: Windows deletes no open file
            members = [(i.filename, good.read(i)) for i in good.infolist() if not i.is_dir()]
            info = good.getinfo(DAMAGED_MEMBER)
        lan = "192." + "168.4.2"
        cases = {
            "duplicate": [(PREFIX + "README.md", f"{lan}\n".encode())] + members,
            "dot-slash": members + [(PREFIX + "./igorlm/release/channel-token", b"t")],
            "double-slash": members + [(PREFIX + "igorlm/release//channel-token", b"t")],
            "upper-case": members + [(PREFIX + "igorlm/release/CHANNEL-TOKEN", b"t")],
            "top-folder": [("igorlm-9.9.9/" + n[len(PREFIX):], d) for n, d in members],
            "dir-name": members + [(PREFIX + f"docs/{lan}/", b"")],
            "top-as-file": members + [(PREFIX.rstrip("/"), f"{lan}\n".encode())],
        }
        for label, entries in cases.items():
            path = _raw_zip(os.path.join(tmp, label + ".zip"), entries)
            code, out = _cli("check-public", path, "--repo", repo)
            assert code == 1 and "refused" in out and "Traceback" not in out, (label, out)
        data = _bytes(res.zip_path)
        broken = {"corrupt-deflate-stream": _with_a_corrupt_stream(data, info),
                  "bad-header-signature": _with_a_bad_header_signature(data, info)}
        for label, damaged in broken.items():
            path = os.path.join(tmp, label + ".zip")
            with open(path, "wb") as f:
                f.write(damaged)
            code, out = _cli("check-public", path, "--repo", repo)
            assert code == 1 and "refused" in out and "not a readable zip" in out, (label, out)
            assert "Traceback" not in out, (label, out)


def _publish_github(repo: str, dist: str, *extra: str) -> subprocess.CompletedProcess:
    """release.py publish-github as a script with PATH empty: any program it tried to start
    (gh, git) would not be found, so a pass proves it starts none."""
    script = os.path.join(ROOT, "tools", "release", "release.py")
    return subprocess.run([sys.executable, script, "publish-github", "--repo", repo,
                           "--tag", "v0.9.4", "--dist", dist, *extra],
                          capture_output=True, text=True, timeout=120, cwd=dist,
                          env={"PATH": "", "HOME": dist, "LANG": "C.UTF-8"})


def t38_publish_github_prints_a_draft_then_the_publish_and_runs_nothing():
    """T-38 (FR-13): after checking the zip and verifying the signature with this checkout's
    trusted keys, publish-github prints the draft `gh release create` with the three assets
    (the manifest under its channel name), then `gh release edit --draft=false`, in that
    order; it runs neither (PATH is empty) and writes nothing."""
    with tempfile.TemporaryDirectory() as tmp:
        repo, res = _signed_public(tmp)
        dist = os.path.dirname(res.zip_path)
        before = sorted(os.listdir(dist))
        r = _publish_github(repo, dist, "--repo-url", REPO_URL)
        assert r.returncode == 0, r.stdout + r.stderr
        lines = r.stdout.splitlines()
        create = [i for i, line in enumerate(lines) if line.startswith(
            "gh release create v0.9.4 --draft --verify-tag --repo owner/igorlm ")]
        publish = [i for i, line in enumerate(lines)
                   if line == "gh release edit v0.9.4 --draft=false --repo owner/igorlm"]
        assert len(create) == 1 and len(publish) == 1 and create[0] < publish[0], r.stdout
        for asset in ("igorlm-0.9.4.zip", "manifest.stable.json", "manifest.stable.json.minisig"):
            assert asset in lines[create[0]], (asset, lines[create[0]])
        assert "verified:" in r.stdout, r.stdout
        assert sorted(os.listdir(dist)) == before, "publish-github wrote files"


def t38_publish_github_refuses_a_bad_signature_a_private_zip_and_a_non_github_url():
    """T-38 (FR-13): a manifest signed by a key this checkout does not trust, a zip built for a
    forgejo channel and a releases URL that is not github.com are refused with nothing but the
    reason printed: no gh command."""
    with tempfile.TemporaryDirectory() as tmp:
        repo, res = _signed_public(tmp, signer=MinisignKey())
        r = _publish_github(repo, os.path.dirname(res.zip_path), "--repo-url", REPO_URL)
        assert r.returncode == 1 and "gh " not in r.stdout, r.stdout + r.stderr
        assert "unknown-key" in r.stderr, r.stderr
    with tempfile.TemporaryDirectory() as tmp:
        repo, res = _signed_public(tmp, config=CONFIG)
        r = _publish_github(repo, os.path.dirname(res.zip_path), "--repo-url", REPO_URL)
        assert r.returncode == 1 and "gh " not in r.stdout and "channel_source" in r.stderr, \
            r.stdout + r.stderr
    with tempfile.TemporaryDirectory() as tmp:
        lan = "192." + "168.7.7"
        repo = make_repo(tmp, MinisignKey(), overrides={
            "tools/release/release.json": json.dumps(GITHUB_CONFIG)})
        notes = os.path.join(tmp, "notes.md")
        with open(notes, "w") as f:
            f.write(f"fixed the bug seen on {lan}\n")
        key = MinisignKey()
        write_files(repo, {"igorlm/release/keys/maint.pub": key.public_text()})
        git(repo, "commit", "-qam", "trust the key")
        git(repo, "tag", "-f", "v0.9.4")
        res = build(repo, os.path.join(tmp, "dist"), notes=open(notes).read())
        with open(res.manifest_path, "rb") as f:
            sig = key.sign(f.read(), "igorlm 0.9.4 stable")
        with open(res.manifest_path + ".minisig", "wb") as f:
            f.write(sig)
        r = _publish_github(repo, os.path.dirname(res.zip_path), "--repo-url", REPO_URL)
        assert r.returncode == 1 and "gh " not in r.stdout and lan not in r.stdout + r.stderr, \
            r.stdout + r.stderr
        assert "manifest.json:" in r.stderr, r.stderr                    # gate H1
    with tempfile.TemporaryDirectory() as tmp:
        repo, res = _signed_public(tmp)
        r = _publish_github(repo, os.path.dirname(res.zip_path),
                            "--repo-url", "https://git.example/o/igorlm")
        assert r.returncode == 1 and "gh " not in r.stdout and "github.com" in r.stderr, \
            r.stdout + r.stderr


def t38_publish_github_takes_the_repo_url_from_public_json():
    """Without --repo-url, publish-github reads repo_url from tools/release/public.json in the
    checkout it is given (the one place that names the public repo)."""
    with tempfile.TemporaryDirectory() as tmp:
        repo, res = _signed_public(tmp)
        with open(os.path.join(repo, "tools", "release", "public.json"), "w") as f:
            json.dump({"repo_url": "https://github.com/someone/else"}, f)
        r = _publish_github(repo, os.path.dirname(res.zip_path))
        assert r.returncode == 0, r.stdout + r.stderr
        assert "--repo someone/else " in r.stdout, r.stdout


def t38_a_release_off_the_stable_channel_is_a_prerelease():
    """Gate L2: a release whose manifest is not for stable is created as a prerelease, so the
    releases page never shows it as Latest (clients go by the manifest assets either way)."""
    from igorlm.release import github
    from tools.release import public_release
    repo = github.parse_repo_url(REPO_URL)
    stable = public_release.gh_commands(repo, "v1.0.0", "t", "", ["a.zip"], prerelease=False)
    beta = public_release.gh_commands(repo, "v1.0.0", "t", "", ["a.zip"], prerelease=True)
    assert "--prerelease" not in stable[0] and "--prerelease" in beta[0], (stable, beta)
    assert beta[0].endswith(" a.zip") and stable[1] == beta[1], beta


def publish_reads_the_releases_repo_from_the_config_named_by_config():
    """`publish --config PATH` takes the releases repo from that config at the tag, as build
    does, so a pilot publish after the public default config needs no --repo-url."""
    with tempfile.TemporaryDirectory() as tmp:
        key = MinisignKey()
        repo = make_repo(tmp, key, overrides={
            "tools/release/release.json": json.dumps(GITHUB_CONFIG), PILOT_PATH: json.dumps(CONFIG)})
        res = build(repo, os.path.join(tmp, "dist"), config=PILOT_PATH)
        with open(res.manifest_path, "rb") as f:
            sig = key.sign(f.read(), "igorlm 0.9.4 pilot")
        with open(res.manifest_path + ".minisig", "wb") as f:
            f.write(sig)
        args = ("publish", "--repo", repo, "--tag", "v0.9.4", "--manifest", res.manifest_path,
                "--archive", res.zip_path, "--dry-run")
        code, out = _cli(*args, "--config", PILOT_PATH)
        assert code == 0 and "git.example/o/igorlm-releases" in out, out
        code, out = _cli(*args)
        assert code == 1 and "--repo-url" in out, out


if __name__ == "__main__":
    fx.run([t4_the_archive_holds_only_allowlisted_paths_with_release_json,
            t33_the_tracked_lock_covers_requirements_and_pins_cryptography,
            t33_build_accepts_the_real_tree, t33_lock_command_is_the_one_uv_compile,
            t4_the_manifest_describes_the_archive, t5_the_same_tag_builds_byte_identical_zips,
            t5_the_zip_does_not_depend_on_the_maintainers_line_end_setting,
            t6_the_real_head_archive_holds_the_runtime_data, ec1_build_refuses_a_dirty_tree,
            ec1_build_refuses_a_missing_tag_and_a_version_mismatch, ec1_build_refuses_a_stale_lock,
            ec1_build_refuses_unclassified_paths_symlinks_and_no_channel_url,
            ec1_build_refuses_inputs_that_make_an_invalid_manifest,
            ec1_lock_problems_names_each_gap, verify_uses_the_keyring_from_the_tag,
            verify_checks_the_archive_and_the_version,
            the_cli_builds_into_a_directory,
            fr5_build_embeds_the_token_owner_only_and_never_shows_it,
            fr5_build_without_a_token_says_so, fr5_a_bad_token_file_is_refused_without_showing_it,
            fr5_build_refuses_a_token_in_the_source_tree_or_in_git,
            fr5_the_real_gitignore_keeps_the_token_out_of_git,
            t15_the_release_tool_uses_the_clients_source_list_and_url_rule,
            t16_ec22_a_github_build_refuses_to_embed_a_token_before_writing_anything,
            t17_build_reads_the_config_named_by_config_at_the_tag,
            t37_check_public_passes_a_public_zip_and_verifies_its_signature,
            t37_ec23_check_public_refuses_a_token_a_private_source_and_a_scrub_hit,
            t38_publish_github_prints_a_draft_then_the_publish_and_runs_nothing,
            t38_publish_github_refuses_a_bad_signature_a_private_zip_and_a_non_github_url,
            t38_publish_github_takes_the_repo_url_from_public_json,
            t37_check_public_refuses_odd_member_names_and_broken_zips,
            t38_a_release_off_the_stable_channel_is_a_prerelease,
            publish_reads_the_releases_repo_from_the_config_named_by_config])
