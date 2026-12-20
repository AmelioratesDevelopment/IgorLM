#!/usr/bin/env python3
"""Run every tests/test_*.py suite with the interpreter it needs (bug_run_tests_venv_skip).

Stdlib only; ./run-tests.sh execs it. Suites that import igorlm/server.py (VENV_SUITES)
need a venv with mcp and uvicorn; every other suite runs on the interpreter that launched
this script. The venv is the first of these whose python imports mcp and uvicorn:

  1. IGORLM_VENV (a venv directory). Set but unusable is an error (exit 2), never a
     silent fallback. Set to the empty string counts as unset.
  2. <this checkout>/.venv
  3. the main checkout's .venv, when this checkout is a linked git worktree. Refused (exit 2)
     when the two checkouts' requirements.txt differ.

VIRTUAL_ENV is deliberately not a candidate: it can name any unrelated venv.

The verdict has three states. ALL SUITES PASSED (exit 0) means every collected suite ran and
passed. SUITE FAILURES (exit 1) means at least one ran and failed. A venv suite that could not
run makes the result INCOMPLETE (exit 2) unless --allow-skip or IGORLM_ALLOW_SKIP=1 is
given; then the run ends "PASSED, N SKIPPED" with exit 0. Configuration errors exit 2.

Every suite sees IGORLM_MODELS_FILE pointed at a file that never exists
(feature_lmstudio_multi_engine FR-2, T-39), so no suite reads the user's own selection.

Windows. IgorLM is one code base for Linux and Windows, and this runner is what holds it to
that: on both systems every suite must pass. While the Windows port is under way,
tests/windows_pending.txt lists the suites that do not pass there yet. On Windows a listed
suite is not run and the verdict counts it ("N PENDING ON WINDOWS"); every other suite must
pass, so a suite written for a new feature fails the run until the feature works on Windows.
`--pending` runs only the listed suites and exits 1 when one of them passes, naming it: a
suite that works is taken off the list, so the list can only shrink. A listed name that is
no suite is a configuration error (exit 2). On Linux the list is never read. Suites run in
Python's UTF-8 mode on Windows, as every IgorLM launcher there runs Python.

Retry. A suite that fails is run once more (unless --no-retry). If the second run passes, the
suite counts as passed, and the run says so three times, so that nobody takes it for fine: a
"PASSED ON RETRY" line where it happened, a line in the summary, and its name in the final
line ("ALL SUITES PASSED, 1 PASSED ON RETRY (test_x)"). On GitHub Actions it is a warning
annotation holding the first run's failing cases. Timing budgets fail now and then on a busy
or a hosted machine; a suite that passes on retry again and again has a real fault and is to
be fixed, not ignored. A suite that fails both runs fails the run as before.
"""
import argparse
import concurrent.futures
import os
import platform
import subprocess
import sys
import tempfile
from pathlib import Path, PurePath
from typing import NamedTuple

VENV_SUITES = frozenset({
    "test_routing_mode", "test_ledger_telemetry", "test_clew_digest", "test_clew_explore",
    "test_igorlm_describe", "test_vision_resolution", "test_evidence_wiring",
    "test_search_output", "test_context_overflow", "test_served_engine",
    "test_gpu_priority", "test_lmstudio_launch", "test_locate_tool",
    "test_tool_schemas", "test_heartbeat", "test_run_and_digest",
    "test_capacity_footer", "test_daemon_selection", "test_daemon_budget",
    "test_settings_api", "test_settings_tabs", "test_catalog_api",
    "test_setup_api", "test_setup_cli", "test_setup_actions", "test_bind_refusal",
    "test_clew_build", "test_settings_client", "test_settings_tui_pty",
    "test_launch_execute", "test_dashboard_api", "test_dashboard_restart",
    "test_dashboard_autostart", "test_dashboard_power", "test_performance_data",
    "test_history_scan_daemon", "test_history_scan_api", "test_vision_cpu_engine",
    "test_dashboard_stop_order", "test_dashboard_stop_pending", "test_daemon_sigterm", "test_dashboard_update",
    "test_doctor_cli", "test_doctor_balancer_line", "test_catalog_jobs", "test_lmstudio_api",
    "test_vision_placement_wiring", "test_profiles_routes",
    "test_catalog_healer", "test_bench_stage", "test_bench_engine", "test_bench_session",
    "test_lmstudio_owner", "test_keeper", "test_bench_shared",
    "test_bench_settings_gate", "test_gather_directories",
    "test_release_verify", "test_release_build", "test_release_publish", "test_release_signing",
    "test_release_check", "test_release_update",
    "test_update_result", "test_install_release", "test_release_migrate",
    "test_igorlmctl_release", "test_release_dashboard",
    "test_keeper_lease", "test_favicon",
})
PROBE = "import mcp, uvicorn"      # the same probe install.sh uses
PROBE_TIMEOUT = 60
GIT_TIMEOUT = 10
ALLOW_SKIP_ENV = "IGORLM_ALLOW_SKIP"
VENV_ENV = "IGORLM_VENV"
EXIT_PASSED, EXIT_FAILED, EXIT_INCOMPLETE = 0, 1, 2
HOW_TO_GET_A_VENV = (f"set {VENV_ENV}=<venv dir>, or build one: "
                     "python3 -m venv .venv && .venv/bin/pip install -r requirements.txt")
PENDING_FILE = "windows_pending.txt"     # beside this file: suites not yet passing on Windows
PENDING_TIMEOUT = 120                    # --pending: a listed suite that hangs still fails
PENDING_JOBS = 4                         # --pending: suites checked at a time
ACTIONS_ENV = "GITHUB_ACTIONS"           # "true" on a GitHub Actions machine
ANNOTATION_LINES = 6                     # failing cases named per suite in an annotation


class VenvError(Exception):
    """The venv configuration is wrong; the run stops with exit 2 before any suite runs."""


class Venv(NamedTuple):
    """The chosen venv interpreter and where it came from (shown in the header)."""
    python: Path
    origin: str


def venv_python(venv_dir: PurePath, system: str) -> PurePath:
    """The interpreter inside `venv_dir` for `system` (platform.system().lower()).

    Pure: no filesystem access, so the Windows layout can be checked on any OS.
    """
    if system == "windows":
        return venv_dir / "Scripts" / "python.exe"
    return venv_dir / "bin" / "python"


def probe(python: Path) -> bool:
    """True when `python` exists and imports mcp and uvicorn."""
    if not python.is_file():
        return False
    try:
        p = subprocess.run([str(python), "-c", PROBE], capture_output=True,
                           timeout=PROBE_TIMEOUT)
    except (OSError, subprocess.TimeoutExpired):
        return False
    return p.returncode == 0


def main_worktree(root: Path) -> Path | None:
    """The main checkout of the repository holding `root` (the first entry of
    `git worktree list --porcelain`), or None when `root` is not in a git repository."""
    try:
        p = subprocess.run(["git", "-C", str(root), "worktree", "list", "--porcelain"],
                           capture_output=True, text=True, timeout=GIT_TIMEOUT)
    except (OSError, subprocess.TimeoutExpired):
        return None
    if p.returncode != 0:
        return None
    for line in p.stdout.splitlines():
        if line.startswith("worktree "):
            return Path(line[len("worktree "):])
    return None


def _read_or_none(path: Path) -> bytes | None:
    """The file's bytes, None when it does not exist; VenvError when it cannot be read."""
    try:
        return path.read_bytes()
    except FileNotFoundError:
        return None
    except OSError as e:
        raise VenvError(f"cannot read {path} to compare the checkouts' requirements: {e}") from e


def _explicit_venv(value: str, system: str, check) -> Venv:
    """The IGORLM_VENV candidate, or VenvError: an explicit setting never falls through."""
    python = Path(venv_python(Path(value), system))
    if not python.is_file():
        raise VenvError(f"{VENV_ENV}={value} has no interpreter at {python}")
    if not check(python):
        raise VenvError(f"{VENV_ENV}={value}: {python} cannot run `{PROBE}`")
    return Venv(python, VENV_ENV)


def _main_checkout_venv(root: Path, main_root: Path, system: str, check) -> Venv | None:
    """The main checkout's venv for a linked worktree, or None; VenvError on version skew."""
    python = Path(venv_python(main_root / ".venv", system))
    if not python.is_file():
        return None
    if _read_or_none(root / "requirements.txt") != _read_or_none(main_root / "requirements.txt"):
        raise VenvError(
            f"{root / 'requirements.txt'} differs from {main_root / 'requirements.txt'}, so the "
            f"main checkout's venv ({python}) may hold other package versions than this branch "
            f"needs. Build this checkout's own venv, or {HOW_TO_GET_A_VENV}")
    if not check(python):
        print(f"venv: {python} rejected (cannot run `{PROBE}`)")
        return None
    return Venv(python, "from the main checkout")


def resolve_venv(env, root: Path, main_root: Path | None, system: str,
                 check=probe) -> Venv | None:
    """The venv for the venv suites, in the order of the module docstring, or None.

    Raises VenvError for an unusable IGORLM_VENV or a requirements.txt skew with the main
    checkout. `check` is the import probe.
    """
    explicit = env.get(VENV_ENV)
    if explicit:
        return _explicit_venv(explicit, system, check)
    own = Path(venv_python(root / ".venv", system))
    if own.is_file():
        if check(own):
            return Venv(own, "this checkout")
        print(f"venv: {own} rejected (cannot run `{PROBE}`)")
    if main_root is None or main_root.resolve() == root.resolve():
        return None
    return _main_checkout_venv(root, main_root, system, check)


def pending_suites(tests_dir: Path, system: str, suites: list[str]) -> frozenset[str]:
    """The suites PENDING_FILE lists as not yet passing on `system` (windows only; empty
    elsewhere and when there is no file). One name per line; `#` starts a comment.

    Raises VenvError (a configuration error, exit 2) for a listed name that is not a suite.
    """
    if system != "windows":
        return frozenset()
    try:
        text = (tests_dir / PENDING_FILE).read_text(encoding="utf-8")
    except FileNotFoundError:
        return frozenset()
    names = {line.split("#", 1)[0].strip() for line in text.splitlines()} - {""}
    unknown = sorted(names - set(suites))
    if unknown:
        raise VenvError(f"{PENDING_FILE} lists names that are not suites: {', '.join(unknown)}")
    return frozenset(names)


def failing_cases(lines: list[str]) -> list[str]:
    """One entry per failing case in a suite's output: its FAIL or ERROR line, and when the
    case's message runs over several lines (an assertion that shows a whole usage text) also
    the message's last line, which is usually the fact."""
    blocks: list[list[str]] = []
    current: list[str] | None = None
    for ln in lines:
        if ln.startswith(("FAIL", "ERROR")):
            current = [ln]
            blocks.append(current)
        elif ln.startswith("PASS") or ln.endswith(" passed"):
            current = None
        elif current is not None and ln:
            current.append(ln)
    return [b[0] if len(b) == 1 else f"{b[0]} [...] {b[-1]}" for b in blocks]


def annotation(suite: str, output: str, code: int, retried: bool = False) -> str:
    """The GitHub Actions annotation for a failed suite: its first failing cases (the lines
    starting FAIL or ERROR), else the end of its output. An error, or with `retried` (the
    suite then passed on its second run) a warning. A run's log needs a signed-in reader; its
    annotations do not, so this is how a failure is read from outside."""
    lines = [ln.strip() for ln in output.splitlines()]
    cases = failing_cases(lines)
    shown = cases[:ANNOTATION_LINES] if cases else [ln for ln in lines if ln][-ANNOTATION_LINES:]
    text = "\n".join(ln if len(ln) <= 320 else f"{ln[:150]} ... {ln[-160:]}" for ln in shown) \
        or f"exit {code}, no output"
    escaped = text.replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")
    if retried:
        return f"::warning title={suite} passed on retry (first run: exit {code})::{escaped}"
    return f"::error title={suite} failed (exit {code})::{escaped}"


def run_one(python: str, suite: Path, env: dict[str, str]) -> tuple[int, str | None]:
    """Run one suite: (its exit code, its output or None). On GitHub Actions its output is
    also read, so that a failure can be annotated; everywhere else the suite writes straight
    through and there is no output to return."""
    if env.get(ACTIONS_ENV) != "true":
        return subprocess.run([python, str(suite)], env=env).returncode, None
    p = subprocess.run([python, str(suite)], env=env, stdout=subprocess.PIPE,
                       stderr=subprocess.STDOUT)
    output = p.stdout.decode("utf-8", "replace")
    sys.stdout.write(output)
    return p.returncode, output


class Tally(NamedTuple):
    """How a run went: how many suites ran, which failed, which venv suites could not run,
    how many were left out as pending on Windows, and which passed only on their second run."""
    ran: int
    failed: list[str]
    not_run: list[str]
    pending: int = 0
    retried: tuple[str, ...] = ()


def run_suites(suites: list[Path], venv: Venv | None, env: dict[str, str],
               skip_word: str, pending: frozenset[str] = frozenset(),
               retry: bool = True) -> Tally:
    """Run each suite on its interpreter; a venv suite with no venv is listed, not run, and
    neither is a suite in `pending`. With `retry` a suite that fails is run once more (module
    docstring, "Retry")."""
    ran, failed, not_run, left_out, retried = 0, [], [], 0, []
    annotate = env.get(ACTIONS_ENV) == "true"
    for suite in suites:
        name = suite.stem
        if name in pending:
            print(f"── {name} PENDING (not yet passing on Windows: tests/{PENDING_FILE})")
            left_out += 1
            continue
        python = sys.executable
        if name in VENV_SUITES:
            if venv is None:
                print(f"── {name} {skip_word} (no venv found)")
                not_run.append(name)
                continue
            python = str(venv.python)
        print(f"── {name} ({python})")
        ran += 1
        code, output = run_one(python, suite, env)
        if code != 0 and retry:
            print(f"── {name} FAILED (exit {code}): running it once more")
            first_code, first_output = code, output
            code, output = run_one(python, suite, env)
            if code == 0:
                retried.append(name)
                print(f"── {name} PASSED ON RETRY: it failed once and passed once. That is an "
                      "unreliable suite, not a passing one: find out why.")
                if annotate:
                    print(annotation(name, first_output or "", first_code, retried=True))
        if code != 0:
            failed.append(name)
            if annotate:
                print(annotation(name, output or "", code))
    return Tally(ran, failed, not_run, left_out, tuple(retried))


def _passes(python: str, suite: Path, env: dict[str, str]) -> bool:
    """Whether one pending suite exits 0 within PENDING_TIMEOUT. One that outlasts it is
    stopped with everything it started (pending suites are Windows-only, so taskkill)."""
    p = subprocess.Popen([python, str(suite)], env=env, stdout=subprocess.DEVNULL,
                         stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL)
    try:
        return p.wait(timeout=PENDING_TIMEOUT) == 0
    except subprocess.TimeoutExpired:
        if os.name == "nt":
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(p.pid)], capture_output=True)
        p.kill()
        p.wait()
        return False


def run_pending(suites: list[Path], venv: Venv | None, env: dict[str, str]) -> int:
    """--pending: run the listed suites, PENDING_JOBS at a time; exit 1 naming those that
    pass (take them off the list), else 0. A venv suite with no venv, and one that outlasts
    PENDING_TIMEOUT, counts as not passing."""
    def check(suite: Path) -> tuple[str, bool | None]:
        name = suite.stem
        if name in VENV_SUITES and venv is None:
            return name, None
        python = str(venv.python) if name in VENV_SUITES else sys.executable
        return name, _passes(python, suite, env)

    passing = []
    with concurrent.futures.ThreadPoolExecutor(PENDING_JOBS) as pool:
        for name, ok in pool.map(check, suites):
            if ok:
                passing.append(name)
            state = "PASSES NOW" if ok else "still pending" + (" (no venv found)" if ok is None
                                                               else "")
            print(f"── {name} {state}")
    print(f"pending suites: {len(suites)} listed, {len(passing)} pass now")
    if passing:
        print(f"REMOVE FROM tests/{PENDING_FILE}: {', '.join(passing)}")
        if env.get(ACTIONS_ENV) == "true":      # readable without the log (see annotation())
            print(f"::warning title={len(passing)} pending suites pass on this machine::"
                  + ", ".join(passing))
        return EXIT_FAILED
    print("NO PENDING SUITE PASSES YET")
    return EXIT_PASSED

def verdict(tally: Tally, allow_skip: bool) -> int:
    """Print the counts and the final line, and return the exit code (module docstring)."""
    n = len(tally.not_run)
    print(f"suites: {tally.ran} ran, {len(tally.failed)} failed, {n} not run")
    again = ""
    if tally.retried:
        again = f", {len(tally.retried)} PASSED ON RETRY ({', '.join(tally.retried)})"
        print(f"PASSED ON RETRY: {', '.join(tally.retried)} (each failed once, then passed)")
    if tally.failed:
        print(f"FAILED: {', '.join(tally.failed)}")
        if n:
            print(f"NOT RUN: {n} venv suites (no venv found)")
        print("SUITE FAILURES — see above")
        return EXIT_FAILED
    waiting = f", {tally.pending} PENDING ON WINDOWS (tests/{PENDING_FILE})" if tally.pending else ""
    if not n:
        print((f"ALL PORTED SUITES PASSED{waiting}" if tally.pending else "ALL SUITES PASSED")
              + again)
        return EXIT_PASSED
    if allow_skip:
        print(f"PASSED, {n} SKIPPED (venv suites; no venv found — {HOW_TO_GET_A_VENV})"
              f"{waiting}{again}")
        return EXIT_PASSED
    print(f"NOT RUN: {n} venv suites (no venv found — {HOW_TO_GET_A_VENV}) — RESULT: INCOMPLETE")
    return EXIT_INCOMPLETE


def main(argv: list[str]) -> int:
    """Collect, resolve the venv, run, and return the exit code."""
    parser = argparse.ArgumentParser(description="Run every IgorLM test suite.")
    parser.add_argument("--allow-skip", action="store_true",
                        help="exit 0 even when venv suites could not run (never in CI)")
    parser.add_argument("--pending", action="store_true",
                        help=f"Windows: run only the suites tests/{PENDING_FILE} lists; exit 1 "
                             "when one passes (take it off the list)")
    parser.add_argument("--no-retry", action="store_true",
                        help="a suite that fails is not run a second time")
    args = parser.parse_args(argv)
    # Our lines interleave with the suites'. UTF-8 whatever the console's code page is: the
    # header lines hold box-drawing characters, which a Windows pipe's default cannot encode.
    sys.stdout.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
    allow_skip = args.allow_skip or os.environ.get(ALLOW_SKIP_ENV) == "1"
    root = Path(__file__).resolve().parent.parent
    suites = sorted((root / "tests").glob("test_*.py"))
    system = platform.system().lower()
    try:
        pending = pending_suites(root / "tests", system, [s.stem for s in suites])
        venv = resolve_venv(os.environ, root, main_worktree(root), system)
    except VenvError as e:
        print(f"run-tests: {e}", file=sys.stderr)
        print("RESULT: NOT RUN (venv configuration error)")
        return EXIT_INCOMPLETE
    if venv:
        print(f"venv: {venv.python} ({venv.origin})")
    else:
        print(f"venv: none found ({HOW_TO_GET_A_VENV})")
    with tempfile.TemporaryDirectory() as models_dir:
        env = dict(os.environ,
                   IGORLM_MODELS_FILE=os.path.join(models_dir, "absent", "models.json"))
        if system == "windows":
            env.setdefault("PYTHONUTF8", "1")
        # No suite may open anything on the desktop of whoever runs the tests (a browser page
        # on Windows really opens their browser). A test that must observe an open clears
        # this for its own child and uses a stand-in opener.
        env["IGORLM_NO_OPEN"] = "1"
        if args.pending:
            return run_pending([s for s in suites if s.stem in pending], venv, env)
        tally = run_suites(suites, venv, env, "SKIPPED" if allow_skip else "NOT RUN", pending,
                           retry=not args.no_retry)
    return verdict(tally, allow_skip)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
