#!/usr/bin/env python3
"""Tests for igorlm/release/venv.py: the base interpreter, the per-version venv and the import
smoke (feature_release_updates FR-7; Task 2.6).

  * T-17  build with an empty lock makes a real venv; the smoke imports the new tree's
          igorlm.release from outside the tree and passes; a smoke naming a missing module
          fails with that module named;
  * a lock with one hash-pinned wheel installs offline (`--require-hashes`, a local find-links
    directory holding a wheel built in the test); the same lock with a wrong hash is refused by
    pip and the build fails, naming the hash problem;
  * the base interpreter comes from the running venv's pyvenv.cfg; one older than the release's
    requires_python is refused with "install Python 3.X or newer".

What this suite can and cannot prove: it runs the real `python -m venv` and the real
`pip install --require-hashes`, but only offline against a wheel made here. It does not prove that
the real requirements.lock (Task 1.7, pending spike 0.2) installs from PyPI on Linux or Windows;
that is IT-2 (Linux) and IT-8 (Windows).

Run: python3 tests/test_release_venv.py
"""
import base64
import hashlib
import os
import sys
import tempfile
import zipfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench_fixture as fx  # noqa: E402
from release_fixture import ROOT  # noqa: E402

sys.path.insert(0, ROOT)
from igorlm.release import venv  # noqa: E402

BASE = [os.path.realpath(sys.executable)]


def tree(tmp: str, lock: str = "") -> str:
    """A version directory with an importable igorlm.release and a lock."""
    root = os.path.join(tmp, "versions", "0.9.4")
    os.makedirs(os.path.join(root, "igorlm", "release"))
    for rel, text in (("igorlm/__init__.py", ""), ("igorlm/release/__init__.py", "OK = 1\n"),
                      ("requirements.lock", lock)):
        with open(os.path.join(root, rel), "w") as f:
            f.write(text)
    return root


def refused(fn, reason: str, *words: str) -> venv.VenvError:
    try:
        fn()
    except venv.VenvError as e:
        assert e.reason == reason, (e.reason, str(e))
        for w in words:
            assert w in str(e), (w, str(e))
        return e
    raise AssertionError(f"not refused; expected {reason}")


def _record_line(name: str, data: bytes) -> str:
    digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()
    return f"{name},sha256={digest},{len(data)}"


def tiny_wheel(directory: str) -> tuple[str, str]:
    """A real, minimal pure-Python wheel `mstiny 1.0` in `directory`; (path, sha256 hex)."""
    os.makedirs(directory, exist_ok=True)
    files = {
        "mstiny/__init__.py": b"TINY = 'yes'\n",
        "mstiny-1.0.dist-info/METADATA": b"Metadata-Version: 2.1\nName: mstiny\nVersion: 1.0\n",
        "mstiny-1.0.dist-info/WHEEL": (b"Wheel-Version: 1.0\nGenerator: test\n"
                                       b"Root-Is-Purelib: true\nTag: py3-none-any\n"),
    }
    record = [_record_line(n, d) for n, d in files.items()] + ["mstiny-1.0.dist-info/RECORD,,"]
    files["mstiny-1.0.dist-info/RECORD"] = ("\n".join(record) + "\n").encode()
    path = os.path.join(directory, "mstiny-1.0-py3-none-any.whl")
    with zipfile.ZipFile(path, "w") as z:
        for n, d in files.items():
            z.writestr(n, d)
    with open(path, "rb") as f:
        return path, hashlib.sha256(f.read()).hexdigest()


def t17_an_empty_lock_builds_a_real_venv_and_the_smoke_passes():
    with tempfile.TemporaryDirectory() as tmp:
        root = tree(tmp)
        py = venv.build(root, BASE, timeout=300)
        assert py == venv.venv_python(root) and os.path.isfile(py), py
        venv.smoke(root, ("igorlm.release",), timeout=60)
        e = refused(lambda: venv.smoke(root, ("igorlm.release", "no_such_module_xyz"),
                                       timeout=60), "smoke", "no_such_module_xyz")
        assert root not in str(e) or "No module" in str(e)


def t_the_smoke_imports_the_new_tree_not_the_running_one():
    with tempfile.TemporaryDirectory() as tmp:
        root = tree(tmp)
        venv.build(root, BASE, timeout=300)
        # igorlm.release.layout exists in the running tree, not in the new one
        refused(lambda: venv.smoke(root, ("igorlm.release.layout",), timeout=60), "smoke",
                "igorlm.release.layout")


def t_a_hash_pinned_lock_installs_offline_and_a_wrong_hash_is_refused():
    with tempfile.TemporaryDirectory() as tmp:
        wheels = os.path.join(tmp, "wheels")
        _path, sha = tiny_wheel(wheels)
        root = tree(tmp, f"mstiny==1.0 \\\n    --hash=sha256:{sha}\n")
        venv.build(root, BASE, find_links=wheels, timeout=600)
        venv.smoke(root, ("mstiny", "igorlm.release"), timeout=60)
    with tempfile.TemporaryDirectory() as tmp:
        wheels = os.path.join(tmp, "wheels")
        tiny_wheel(wheels)
        root = tree(tmp, "mstiny==1.0 \\\n    --hash=sha256:" + "0" * 64 + "\n")
        refused(lambda: venv.build(root, BASE, find_links=wheels, timeout=600), "pip",
                "HASH")


def t_a_rebuild_replaces_a_partial_venv():
    with tempfile.TemporaryDirectory() as tmp:
        root = tree(tmp)
        os.makedirs(os.path.join(root, ".venv", "junk"))
        venv.build(root, BASE, timeout=300)
        assert not os.path.exists(os.path.join(root, ".venv", "junk"))


def t_the_base_interpreter_comes_from_pyvenv_cfg_and_must_meet_requires_python():
    with tempfile.TemporaryDirectory() as tmp:
        cur = os.path.join(tmp, "cur")
        os.makedirs(os.path.join(cur, ".venv"))
        with open(os.path.join(cur, ".venv", "pyvenv.cfg"), "w") as f:
            f.write(f"home = {os.path.dirname(BASE[0])}\nexecutable = {BASE[0]}\n"
                    f"version = 3.x\n")
        assert venv.base_interpreter(cur, "3.11", path_candidates=()) == BASE
        minor = sys.version_info[1]
        refused(lambda: venv.base_interpreter(cur, f"3.{minor + 1}", path_candidates=()),
                "python", f"install Python 3.{minor + 1} or newer")
        # no pyvenv.cfg: the PATH candidates are asked
        bare = os.path.join(tmp, "bare")
        os.makedirs(bare)
        assert venv.base_interpreter(bare, "3.11", path_candidates=(BASE,)) == BASE
        refused(lambda: venv.base_interpreter(bare, "3.11", path_candidates=()), "python")


def t_requirements_are_read_from_the_lock_skipping_comments():
    assert venv.lock_has_requirements("# only a comment\n\n") is False
    assert venv.lock_has_requirements("a==1 \\\n  --hash=sha256:00\n") is True


if __name__ == "__main__":
    fx.run([t17_an_empty_lock_builds_a_real_venv_and_the_smoke_passes,
            t_the_smoke_imports_the_new_tree_not_the_running_one,
            t_a_hash_pinned_lock_installs_offline_and_a_wrong_hash_is_refused,
            t_a_rebuild_replaces_a_partial_venv,
            t_the_base_interpreter_comes_from_pyvenv_cfg_and_must_meet_requires_python,
            t_requirements_are_read_from_the_lock_skipping_comments])
