#!/usr/bin/env python3
"""Tests for search()'s engine contract — the silent false-negative class.

Reported from the field 2026-09-08: `search` returned "no hits found" for a pattern that
plainly matched, indistinguishable from a genuine absence. Investigation found THREE
independent causes, all producing that same symptom:

  1. An ERE engine meeting PCRE syntax only WARNS, matches nothing and exits 1 — and
     exit 1 means "no matches", not "failure". Measured:
         /usr/bin/grep -rnE -e '(?i)pywidget'
         -> "grep: warning: ? at start of expression", rc=1, no output
     stderr was merged into stdout, so that warning WAS the model's whole result set.
  2. The search was case-sensitive with no way to ask otherwise, so an alternation over
     lower-case spellings missed every pyWidget/GizmoWidget spelling.
  3. A single explicit file target yields bare "12:code" lines with no filename, so the
     distiller cannot answer a file:line question and reports "no relevant hits found"
     over a raw file that demonstrably contains matches.

These pin the ENGINE behaviour the fix depends on. If a future grep/ripgrep changes any
of it, this fails loudly here instead of silently in production. The grep under test is the
one search() itself would run (igorlm.hostos.tools.find: `grep` on PATH, and on Windows the
grep Git for Windows installs), so the same contract is pinned on both systems.

Run: python3 tests/test_search_engine.py
"""
import os
import re
import shutil
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import bench_fixture as fx  # noqa: E402
from igorlm.hostos import tools as hosttools  # noqa: E402

GREP = hosttools.find("grep") or "/usr/bin/grep"
RG = shutil.which("rg")          # may be absent; ripgrep is optional

FIXTURE = "pyWidget.run()\npywidget.stop()\nGizmoWidget init\ngizmowidget x\n"


def _fixture_dir():
    d = tempfile.mkdtemp(prefix="search-engine-test-")
    with open(os.path.join(d, "tasks.py"), "w") as f:
        f.write(FIXTURE)
    os.mkdir(os.path.join(d, ".hidden"))
    with open(os.path.join(d, ".hidden", "secret.py"), "w") as f:
        f.write("pyWidget in hidden dir\n")
    with open(os.path.join(d, ".gitignore"), "w") as f:
        f.write("ignored.py\n")
    with open(os.path.join(d, "ignored.py"), "w") as f:
        f.write("pyWidget in ignored file\n")
    return d


def _run(cmd):
    """Run an engine as search() does: with the locale hosttools.unix_env gives it (on
    Windows Git's grep has none of its own, and `grep -P` then refuses to run)."""
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace",
                       timeout=60, env=hosttools.unix_env())
    return r.returncode, r.stdout, (r.stderr or "").strip()


def _grep_version():
    """GNU grep's version as a tuple, (0,) when it cannot be read."""
    _, out, _ = _run([GREP, "--version"])
    m = re.search(r"(\d+)\.(\d+)", out)
    return tuple(int(p) for p in m.groups()) if m else (0,)


def ere_warns_but_does_not_fail_on_inline_flags():
    """THE trap: rc=1 + no output is indistinguishable from 'no matches'. grep 3.8 and later
    add a warning on stderr; an older one (3.0 is what Git for Windows ships) says nothing at
    all, which is why search() retries a pattern holding `(?` in PCRE mode even without a
    warning."""
    d = _fixture_dir()
    rc, out, err = _run([GREP, "-rnE", "-e", "(?i)pywidget", "--", os.path.join(d, "tasks.py")])
    assert rc == 1, f"expected rc=1 (reads as 'no matches'), got {rc}"
    assert out == "", f"expected NO stdout, got {out!r}"
    assert err or _grep_version() < (3, 8), \
        "expected a warning on stderr — if this is empty the trap changed shape"
    # The whole point: stderr must never be merged into stdout, or it becomes 'results'.


def pcre_mode_understands_inline_flags():
    d = _fixture_dir()
    rc, out, err = _run([GREP, "-rnHP", "-e", "(?i)pywidget", "--", os.path.join(d, "tasks.py")])
    assert rc == 0 and not err, f"rc={rc} err={err!r}"
    assert len(out.strip().splitlines()) == 2, out


def pcre_mode_understands_lookaround():
    d = _fixture_dir()
    rc, out, err = _run([GREP, "-rnHP", "-e", "py(?=Widget)", "--", os.path.join(d, "tasks.py")])
    assert rc == 0 and not err, f"rc={rc} err={err!r}"
    assert "tasks.py:1:" in out, out


def filename_is_forced_for_a_single_file_target():
    """Without -H a lone file gives bare '1:code' and the distiller cannot cite file:line."""
    d = _fixture_dir()
    target = os.path.join(d, "tasks.py")
    _, bare, _ = _run([GREP, "-rn", "-e", "pyWidget", "--", target])
    _, withname, _ = _run([GREP, "-rnH", "-e", "pyWidget", "--", target])
    assert not bare.startswith(target), "grep unexpectedly printed a filename without -H"
    assert withname.startswith(target), f"-H did not force the filename: {withname!r}"


def ignore_case_finds_strictly_more():
    d = _fixture_dir()
    pat = "pywidget|gizmowidget"
    _, sensitive, _ = _run([GREP, "-rnHE", "-e", pat, "--", d])
    _, insensitive, _ = _run([GREP, "-rnHEi", "-e", pat, "--", d])
    ns, ni = len(sensitive.strip().splitlines()), len(insensitive.strip().splitlines())
    assert ni > ns, f"case-insensitive ({ni}) must beat case-sensitive ({ns})"


def ripgrep_defaults_hide_files_that_grep_finds():
    """ripgrep skips .gitignore'd + hidden files by default; search() must not. A SKIP
    line, never a pass, on a machine without ripgrep."""
    if not RG:
        raise fx.Skip("no ripgrep (rg) on this machine, and this test runs it")
    d = _fixture_dir()
    _, rg_default, _ = _run([RG, "-n", "-H", "--no-heading", "--color", "never",
                             "-e", "pyWidget", "--", d])
    _, rg_parity, _ = _run([RG, "-n", "-H", "--no-heading", "--color", "never",
                            "--no-ignore", "--hidden", "--glob", "!.git/",
                            "-e", "pyWidget", "--", d])
    _, grep_all, _ = _run([GREP, "-rnH", "--exclude-dir=.git", "-e", "pyWidget", "--", d])
    n_def = len(rg_default.strip().splitlines())
    n_par = len(rg_parity.strip().splitlines())
    n_grep = len(grep_all.strip().splitlines())
    assert n_def < n_grep, f"rg defaults ({n_def}) should miss what grep finds ({n_grep})"
    assert n_par == n_grep, f"parity flags gave {n_par}, grep gave {n_grep}"


TESTS = [ere_warns_but_does_not_fail_on_inline_flags,
         pcre_mode_understands_inline_flags,
         pcre_mode_understands_lookaround,
         filename_is_forced_for_a_single_file_target,
         ignore_case_finds_strictly_more,
         ripgrep_defaults_hide_files_that_grep_finds]

if __name__ == "__main__":
    fx.run(TESTS)
