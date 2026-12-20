#!/usr/bin/env python3
"""./run-tests.sh (run-tests.cmd on Windows) never reports success for a suite it did not run
(bug_run_tests_venv_skip).

Before the fix the runner looked only at $ROOT/.venv/bin/python, skipped every venv suite
when that was absent, and still printed ALL SUITES PASSED with exit 0. Pinned here:

  RT-01  no venv anywhere: exit != 0, no ALL SUITES PASSED, a not-run count of 1.
  RT-02  IGORLM_ALLOW_SKIP=1 with two venv suites: exit 0, final line "PASSED, 2 SKIPPED".
  RT-03  IGORLM_VENV=<venv>: the venv suite runs under it and the header names its python.
  RT-04  IGORLM_VENV=<absent dir>: exit 2 naming IGORLM_VENV, no venv suite ran.
  RT-04b IGORLM_VENV=<venv without mcp/uvicorn>: exit 2, the probe is not skipped.
  RT-05  in a linked worktree the main checkout's .venv is found; a requirements.txt that
         differs from the main checkout's is refused with exit 2.
  RT-06  venv_python() gives the POSIX and Windows layouts (pure function, values only).
  RT-07  the real .gitignore ignores a .venv link (a symlink; a junction on Windows), not
         only a .venv directory.
  RT-08  a failing suite still fails the run (characterisation guard).
  RT-09  every suite sees IGORLM_MODELS_FILE at a throwaway path that does not exist, even
         when the caller's env names another one (characterisation guard for T-39, FR-2).

No mocking. The real runner files (run-tests.sh, run-tests.cmd, tests/run_all.py) are copied
unchanged into a temp tree and run as a real subprocess, started the way this system starts
them (`bash run-tests.sh`; on Windows run-tests.cmd, which is what a user runs there), over
fixture suite files written into <tmp>/tests/.
The fixture suites are inputs to the runner and stand in for no production object; the real
tests/ directory is never collected, so the run cannot recurse into itself. The fixture venvs
are real `python -m venv --without-pip` venvs holding empty `mcp` and `uvicorn` packages so
the runner's import probe accepts them. Nothing touches :1234, :1235 or :1236, and git runs
with the global and system config disabled.

Run: python3 tests/test_run_tests_runner.py
"""
import importlib.util
import os
import platform
import shutil
import subprocess
import sys
import sysconfig
import tempfile
from pathlib import Path, PurePosixPath, PureWindowsPath

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from igorlm.hostos import launchers  # noqa: E402
from igorlm.hostos import links as hostlinks  # noqa: E402

RUNNER_FILES = ("run-tests.sh", "run-tests.cmd", os.path.join("tests", "run_all.py"))
RUN_TIMEOUT = 120
SYSTEM = platform.system().lower()               # as tests/run_all.py names this system


def load_run_all():
    """The real tests/run_all.py as a module (for its pure functions)."""
    spec = importlib.util.spec_from_file_location(
        "run_all", os.path.join(ROOT, "tests", "run_all.py"))
    if spec is None:
        raise ImportError("tests/run_all.py does not exist")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def venv_python(venv):
    """The interpreter inside the venv directory `venv` on this system (run_all's own rule)."""
    return str(load_run_all().venv_python(Path(venv), SYSTEM))

PASSING_SUITE = 'print("stdlib fixture ok")\n'
FAILING_SUITE = 'raise SystemExit("stdlib fixture FAILED")\n'
# Prints the interpreter that ran it, so a test can tell which venv the runner chose.
VENV_SUITE = 'import sys\nprint("VENV-SUITE-RAN prefix=" + sys.prefix)\n'
VENV_MARK = "VENV-SUITE-RAN"
# Prints the models file the runner handed it, and whether it exists while the suite runs.
MODELS_SUITE = ('import os\np = os.environ.get("IGORLM_MODELS_FILE", "")\n'
                'print("MODELS-FILE=" + p)\nprint("MODELS-FILE-EXISTS=" + str(os.path.exists(p)))\n')


def scrubbed_env(**extra):
    """The test's own env without any venv hint: PATH is sys.executable's dir, git's own
    directory and /usr/bin:/bin (git is in the last two on Linux), git sees no global or
    system config, and git never walks above the temp tree."""
    env = {k: v for k, v in os.environ.items()
           if k not in ("IGORLM_VENV", "VIRTUAL_ENV", "IGORLM_ALLOW_SKIP")
           and not k.startswith("GIT_")}
    git_dir = os.path.dirname(shutil.which("git") or "")
    env["PATH"] = os.pathsep.join(dict.fromkeys(
        p for p in (os.path.dirname(sys.executable), git_dir, "/usr/bin", "/bin") if p))
    env["GIT_CONFIG_GLOBAL"] = os.devnull
    env["GIT_CONFIG_NOSYSTEM"] = "1"
    env["GIT_CEILING_DIRECTORIES"] = tempfile.gettempdir()
    env.update(extra)
    return env


def make_tree(base, suites, requirements="mcp==2.0.0\n"):
    """A checkout-shaped temp tree: the real runner files plus fixture suites {name: body}."""
    os.makedirs(os.path.join(base, "tests"), exist_ok=True)
    for rel in RUNNER_FILES:
        src = os.path.join(ROOT, rel)
        if os.path.exists(src):          # tests/run_all.py does not exist before the fix
            shutil.copy2(src, os.path.join(base, rel))
    for name, body in suites.items():
        with open(os.path.join(base, "tests", name + ".py"), "w", encoding="utf-8") as f:
            f.write(body)
    with open(os.path.join(base, "requirements.txt"), "w", encoding="utf-8") as f:
        f.write(requirements)
    return base


def make_venv(path, with_packages=True):
    """A real venv (no pip, no network) whose site-packages hold empty mcp and uvicorn."""
    subprocess.run([sys.executable, "-m", "venv", "--without-pip", path],
                   check=True, capture_output=True, timeout=RUN_TIMEOUT)
    if with_packages:
        # where a venv at `path` keeps its packages on this system (lib/pythonX.Y/site-packages,
        # Lib\site-packages on Windows)
        site = sysconfig.get_path("purelib", "venv", vars={"base": path, "platbase": path})
        for pkg in ("mcp", "uvicorn"):
            d = os.path.join(site, pkg)
            os.makedirs(d)
            open(os.path.join(d, "__init__.py"), "w").close()
    return path


def run_runner(tree, env=None, args=()):
    """Run the copied runner in `tree` as this system starts it: `bash run-tests.sh`, or the
    run-tests.cmd beside it where a script starts by its extension (igorlm.hostos.launchers).
    (exit code, combined output)."""
    script = os.path.join(tree, "run-tests.sh")
    started = launchers.script(script)
    argv = ["bash", script] if started == script else [started]
    p = subprocess.run([*argv, *args], cwd=tree, env=env or scrubbed_env(),
                       capture_output=True, text=True, encoding="utf-8", errors="replace",
                       timeout=RUN_TIMEOUT, stdin=subprocess.DEVNULL)
    return p.returncode, p.stdout + p.stderr


def git(cwd, *args):
    """git with a fixed identity and no signing; raises on failure."""
    return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid",
                           "-c", "commit.gpgsign=false", "-c", "init.defaultBranch=main",
                           *args], cwd=cwd, env=scrubbed_env(), check=True,
                          capture_output=True, text=True, timeout=RUN_TIMEOUT)


def same_path(a, b):
    """True when a and b name the same file after resolving symlinks."""
    return os.path.realpath(a) == os.path.realpath(b)


def ran_prefix(out):
    """The sys.prefix a VENV_SUITE printed, or None when no venv suite ran."""
    for line in out.splitlines():
        if line.startswith(VENV_MARK + " prefix="):
            return line.split("prefix=", 1)[1]
    return None


def rt_01_no_venv_is_not_a_pass():
    """RT-01: a venv suite that cannot run makes the run fail, with a count of what did not."""
    with tempfile.TemporaryDirectory() as d:
        tree = make_tree(d, {"test_stdlib_only": PASSING_SUITE, "test_tool_schemas": VENV_SUITE})
        code, out = run_runner(tree)
    assert code != 0, out
    assert "ALL SUITES PASSED" not in out, out
    assert "NOT RUN: 1" in out and "INCOMPLETE" in out, out
    assert VENV_MARK not in out, out


def rt_02_allow_skip_counts_the_skips():
    """RT-02: the opt-in gives exit 0, but the final line still counts the skipped suites."""
    with tempfile.TemporaryDirectory() as d:
        tree = make_tree(d, {"test_stdlib_only": PASSING_SUITE, "test_tool_schemas": VENV_SUITE,
                             "test_settings_api": VENV_SUITE})
        code, out = run_runner(tree, scrubbed_env(IGORLM_ALLOW_SKIP="1"))
        code_flag, out_flag = run_runner(tree, args=["--allow-skip"])
    for c, o in ((code, out), (code_flag, out_flag)):
        last = o.strip().splitlines()[-1]
        assert c == 0, o
        assert "PASSED, 2 SKIPPED" in last, last
        assert "ALL SUITES PASSED" not in o, o


def rt_03_explicit_venv_is_used():
    """RT-03: IGORLM_VENV picks the interpreter, and the header names its full path."""
    with tempfile.TemporaryDirectory() as d:
        venv = make_venv(os.path.join(d, "venv"))
        tree = make_tree(os.path.join(d, "tree"),
                         {"test_stdlib_only": PASSING_SUITE, "test_tool_schemas": VENV_SUITE})
        code, out = run_runner(tree, scrubbed_env(IGORLM_VENV=venv))
    prefix = ran_prefix(out)
    assert code == 0, out
    assert prefix and same_path(prefix, venv), out
    assert venv_python(venv) in out, out
    assert "ALL SUITES PASSED" in out, out


def rt_04_absent_explicit_venv_is_an_error():
    """RT-04: an explicit IGORLM_VENV that does not exist is never silently ignored."""
    with tempfile.TemporaryDirectory() as d:
        tree = make_tree(d, {"test_stdlib_only": PASSING_SUITE, "test_tool_schemas": VENV_SUITE})
        code, out = run_runner(tree, scrubbed_env(IGORLM_VENV=os.path.join(d, "does-not-exist")))
    assert code == 2, (code, out)
    assert "IGORLM_VENV" in out, out
    assert VENV_MARK not in out, out


def rt_04b_explicit_venv_failing_the_probe_is_an_error():
    """RT-04b: an explicit venv whose python cannot import mcp, uvicorn is refused."""
    with tempfile.TemporaryDirectory() as d:
        bare = make_venv(os.path.join(d, "bare-venv"), with_packages=False)
        tree = make_tree(os.path.join(d, "tree"), {"test_tool_schemas": VENV_SUITE})
        code, out = run_runner(tree, scrubbed_env(IGORLM_VENV=bare))
    assert code == 2, (code, out)
    assert "IGORLM_VENV" in out and "mcp" in out, out
    assert VENV_MARK not in out, out


def rt_05_worktree_finds_the_main_checkouts_venv():
    """RT-05: a linked worktree uses the main checkout's .venv; requirements skew is refused."""
    with tempfile.TemporaryDirectory() as d:
        main = make_tree(os.path.join(d, "main"),
                         {"test_stdlib_only": PASSING_SUITE, "test_tool_schemas": VENV_SUITE})
        git(main, "init", "-q")
        git(main, "add", "-A")
        git(main, "commit", "-q", "-m", "fixture")
        main_venv = make_venv(os.path.join(main, ".venv"))
        wt = os.path.join(d, "wt")
        git(main, "worktree", "add", "-q", wt)
        assert not os.path.exists(os.path.join(wt, ".venv"))
        code, out = run_runner(wt)
        prefix = ran_prefix(out)
        assert code == 0, out
        assert prefix and same_path(prefix, main_venv), out
        assert "(from the main checkout)" in out, out
        with open(os.path.join(wt, "requirements.txt"), "a", encoding="utf-8") as f:
            f.write("uvicorn==9.9.9\n")
        code, out = run_runner(wt)
    assert code == 2, (code, out)
    assert "requirements.txt" in out, out
    assert VENV_MARK not in out, out


def rt_06_venv_python_layouts():
    """RT-06: the interpreter path inside a venv, per OS (values, not mocks)."""
    vp = load_run_all().venv_python
    assert vp(PurePosixPath("/v"), "linux") == PurePosixPath("/v/bin/python")
    assert vp(PurePosixPath("/v"), "darwin") == PurePosixPath("/v/bin/python")
    assert vp(PureWindowsPath(r"C:\v"), "windows") == PureWindowsPath(r"C:\v\Scripts\python.exe")


def rt_07_gitignore_ignores_a_venv_link():
    """RT-07: a .venv link (the kind this system has: igorlm/hostos/links.py) is ignored by
    the real .gitignore, so it can never be committed."""
    with tempfile.TemporaryDirectory() as d:
        repo, target = os.path.join(d, "repo"), os.path.join(d, "elsewhere")
        os.makedirs(repo)
        os.makedirs(target)
        shutil.copy2(os.path.join(ROOT, ".gitignore"), os.path.join(repo, ".gitignore"))
        git(repo, "init", "-q")
        hostlinks.directory(target, os.path.join(repo, ".venv"))
        p = subprocess.run(["git", "check-ignore", "-q", ".venv"], cwd=repo, env=scrubbed_env(),
                           capture_output=True, timeout=RUN_TIMEOUT)
    assert p.returncode == 0, ("a .venv link is not ignored", p.returncode, p.stderr)


def rt_08_failing_suite_fails_the_run():
    """RT-08: characterisation guard: a failing suite still fails the run."""
    with tempfile.TemporaryDirectory() as d:
        tree = make_tree(d, {"test_ok": PASSING_SUITE, "test_broken": FAILING_SUITE})
        code, out = run_runner(tree)
    assert code != 0, out
    assert "SUITE FAILURES" in out, out
    assert "ALL SUITES PASSED" not in out, out


def rt_09_every_suite_gets_a_throwaway_models_file():
    """RT-09: the runner overrides IGORLM_MODELS_FILE with a path that never exists."""
    with tempfile.TemporaryDirectory() as d:
        callers = os.path.join(d, "callers-models.json")
        open(callers, "w").close()
        tree = make_tree(os.path.join(d, "tree"), {"test_models": MODELS_SUITE})
        code, out = run_runner(tree, scrubbed_env(IGORLM_MODELS_FILE=callers))
    seen = [ln.split("=", 1)[1] for ln in out.splitlines() if ln.startswith("MODELS-FILE=")]
    assert code == 0 and len(seen) == 1, out
    path = seen[0]
    assert path and path != callers, out
    assert path.endswith(os.path.join("absent", "models.json")), path
    assert ".local/state" not in path, path
    assert "MODELS-FILE-EXISTS=False" in out, out     # checked inside the suite, mid-run


TESTS = [rt_01_no_venv_is_not_a_pass, rt_02_allow_skip_counts_the_skips,
         rt_03_explicit_venv_is_used, rt_04_absent_explicit_venv_is_an_error,
         rt_04b_explicit_venv_failing_the_probe_is_an_error,
         rt_05_worktree_finds_the_main_checkouts_venv, rt_06_venv_python_layouts,
         rt_07_gitignore_ignores_a_venv_link, rt_08_failing_suite_fails_the_run,
         rt_09_every_suite_gets_a_throwaway_models_file]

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
