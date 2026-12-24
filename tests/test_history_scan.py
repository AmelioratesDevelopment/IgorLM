#!/usr/bin/env python3
"""feature_dashboard Task 1.1 (FR-9, NFR-1, U-8): the daemon's history-scan scheduler.

igorlm/history_scan.py owns FR-9. Its pure `next_wait` decides every wait (T-01). Its
`--once` CLI runs `due_for_scan` + `background_scan` and prints one JSON line (T-02, RT-2).
Its `Scheduler` thread runs that CLI as a child process, never the scan in its own process,
logs one journal line, and kills a child at its limit (T-03). `start()` is the one
switchable entry (T-04, stdlib half; the import half needs the daemon's venv and lives in
test_history_scan_daemon.py with IT-1). T-05 pins NFR-1 structurally. Two concurrent scans
of one state count every record once (Design Risk 1.1: an overlap of scanners).

HERMETIC: the home (HOME, and USERPROFILE where the system names it there) points into a
throwaway directory before igorlm is imported, and every child gets an environment whose
home is a staged directory, so no test reads ~/.claude or writes ~/.local/state. Every
transcript is a real JSONL file, every child the real CLI.

MOCKING (RULE 5): none. The slow child of T-03 is the real CLI on a real transcript tree large
enough to outlast the limit; the crashing child is the real argv run from a directory that
holds no `igorlm` package; the failing scan is a real scan of a state dir that refuses new
files (tests/file_trouble.py makes one on both systems).

Run: python3 tests/test_history_scan.py
"""
import ast
import datetime as dt
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))
import bench_fixture  # noqa: E402  home_vars: every variable that names the home here
import file_trouble  # noqa: E402  a directory that refuses new files, on both systems
from igorlm.hostos import procs as hostprocs  # noqa: E402
_SANDBOX = tempfile.mkdtemp(prefix="igorlm-history-scan-")
OWN_HOME = os.path.join(_SANDBOX, "home")
os.environ.update(bench_fixture.home_vars(OWN_HOME))
os.makedirs(OWN_HOME)
_OVERRIDES = ("IGORLM_CLAUDE_PROJECTS", "IGORLM_EFF_INDEX", "IGORLM_USAGE_INDEX",
              "IGORLM_LEDGER", "IGORLM_PRICING", "IGORLM_HISTORY_SCAN",
              "IGORLM_HISTORY_SCAN_FIRST_S", "IGORLM_HISTORY_SCAN_EVERY", "XDG_STATE_HOME",
              "CLEW_STATE_HOME")
for _k in _OVERRIDES:
    os.environ.pop(_k, None)
try:
    from igorlm import history_scan as hs
except ImportError as _exc:                       # the red phase: each test fails on its own
    print(f"igorlm.history_scan not importable: {_exc}")
    hs = None
try:
    from igorlm import scan_cadence as sc
except ImportError as _exc:
    print(f"igorlm.scan_cadence not importable: {_exc}")
    sc = None

HS_PY = os.path.join(ROOT, "igorlm", "history_scan.py")
SERVER_PY = os.path.join(ROOT, "igorlm", "server.py")
STATE_REL = os.path.join(".local", "state", "igorlm")
INDEX = "effectiveness-index.json"
LINE_RE = re.compile(r"^igorlm: history scan (ok|FAILED): cost (\S+)(?: \(.*?\))?; "
                     r"effectiveness (\S+)(?: \(.*\))?$")
WAIT_S = 60


def iso(t):
    return dt.datetime.fromtimestamp(t, dt.timezone.utc).isoformat().replace("+00:00", "Z")


def _rows(tag, n, t0, result_lines):
    out = []
    for i in range(n):
        tid = f"toolu_{tag}_{i:04d}"
        out.append({"type": "assistant", "cwd": "/w", "timestamp": iso(t0 + i),
                    "message": {"id": "msg_" + tid, "model": "claude-opus-5-5",
                                "content": [{"type": "tool_use", "id": tid, "name": "Read",
                                             "input": {"file_path": f"/w/f{i}.py"}}],
                                "usage": {"input_tokens": 10, "output_tokens": 5}}})
        out.append({"type": "user", "timestamp": iso(t0 + i + 0.5),
                    "message": {"content": [{"type": "tool_result", "tool_use_id": tid,
                                             "content": "output line\n" * result_lines}]}})
    return out


def stage_home(files=0, rows=20, result_lines=5):
    """A staged HOME: `files` settled main transcripts under ~/.claude/projects (the roots
    exist even when empty) and no state yet. Returns the HOME path."""
    home = tempfile.mkdtemp(prefix="home-", dir=_SANDBOX)
    proj = os.path.join(home, ".claude", "projects", "-w")
    os.makedirs(proj)
    t0 = time.time() - 3 * 86400
    for k in range(files):
        path = os.path.join(proj, f"s{k:04d}.jsonl")
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            f.write("".join(json.dumps(r) + "\n" for r in _rows(f"s{k}", rows, t0, result_lines)))
        os.utime(path, (t0 + 3600, t0 + 3600))
    return home


def env_for(home):
    env = {k: v for k, v in os.environ.items() if k not in _OVERRIDES}
    env.update(bench_fixture.home_vars(home))
    return env


def state_dir(home):
    return os.path.join(home, STATE_REL)


def run_once(home, cwd=ROOT):
    return subprocess.run([sys.executable, "-m", "igorlm.history_scan", "--once"], cwd=cwd,
                          env=env_for(home), capture_output=True, text=True, timeout=WAIT_S)


def wait_runs(sched, n, timeout=WAIT_S):
    """The scheduler's snapshot once it has finished `n` runs (AssertionError on timeout)."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        snap = sched.snapshot()
        if snap["runs"] >= n:
            return snap
        time.sleep(0.05)
    raise AssertionError(f"the scheduler finished {sched.snapshot()['runs']} of {n} runs")


def journal(path):
    with open(path, encoding="utf-8") as f:
        return [ln for ln in f.read().splitlines() if ln]


class scheduler:
    """`with scheduler(home, timing) as (sched, log):` a started Scheduler whose journal goes
    to a real file at `log`; on exit the scheduler is stopped and the file closed."""

    def __init__(self, home, timing, cwd=ROOT):
        self.log = os.path.join(home, "journal.log")
        self.stream = open(self.log, "a", buffering=1, encoding="utf-8")
        self.sched = hs.Scheduler(timing, cwd=cwd, env=env_for(home), stream=self.stream)

    def __enter__(self):
        self.sched.start()
        return self.sched, self.log

    def __exit__(self, *exc):
        self.sched.stop()
        self.stream.close()


def not_refused(refused):
    """True (with a SKIP line) when file_trouble.refusing could not close the directory: root
    writes into any directory, so the case cannot be made for that user."""
    if not refused:
        print("  SKIP: this user (root) writes into a directory that refuses files; the "
              "case runs for every other user")
    return not refused


# ---- T-01: the pure timing rule ------------------------------------------------------------
def t01_next_wait_first_ok_not_due_and_every_failure():
    t = hs.Timing()
    assert (t.first_s, t.every_s, t.backoff_s, t.limit_s) == (120, 3600, 6 * 3600, 1800), t
    assert hs.next_wait(t, None) == 120, "the first check is 120 s after start"
    assert hs.next_wait(t, hs.OK) == 3600 and hs.next_wait(t, hs.NOT_DUE) == 3600
    for bad in (hs.FAILED, hs.CRASHED, hs.TIMEOUT, "something-new"):
        assert hs.next_wait(t, bad) == 21600, (bad, hs.next_wait(t, bad))
    short = hs.Timing(first_s=0.1, every_s=0.2, backoff_s=0.3, limit_s=1)
    assert [hs.next_wait(short, o) for o in (None, hs.OK, hs.TIMEOUT)] == [0.1, 0.2, 0.3]
    ran = {"ok": True, "cost": {"status": "ok"}, "effectiveness": {"status": "ok"}}
    assert hs.journal_line(ran, ok=False).startswith("igorlm: history scan FAILED: "), \
        "the verdict is the scheduler's (a non-zero exit fails even when the child said ok)"


# ---- T-02 / RT-2: the --once CLI -----------------------------------------------------------
def t02_once_on_staged_empty_roots_writes_scan_status():
    home = stage_home()
    p = run_once(home)
    assert p.returncode == 0, (p.returncode, p.stdout, p.stderr[-2000:])
    lines = p.stdout.splitlines()
    assert len(lines) == 1, lines
    out = json.loads(lines[0])
    assert out["due"] is True and out["ok"] is True, out
    assert out["cost"]["status"] == "ok" and out["effectiveness"]["status"] == "ok", out
    assert isinstance(out["pid"], int) and out["pid"] != os.getpid(), out
    with open(os.path.join(state_dir(home), INDEX + ".status")) as f:
        st = json.load(f)
    assert st["last_success"] and not st.get("last_error"), st
    assert not os.path.exists(os.path.join(OWN_HOME, STATE_REL)), \
        "the child wrote into the test's own HOME, not the staged one"


def rt2_a_second_once_is_not_due_and_keeps_last_scan():
    home = stage_home(files=2)
    assert run_once(home).returncode == 0
    with open(os.path.join(state_dir(home), INDEX)) as f:
        first = json.load(f)["last_scan"]
    p = run_once(home)
    assert p.returncode == 0, (p.stdout, p.stderr[-2000:])
    out = json.loads(p.stdout)
    assert out["due"] is False and out["ok"] is True and "cost" not in out, out
    with open(os.path.join(state_dir(home), INDEX)) as f:
        assert json.load(f)["last_scan"] == first, "a not-due run must not stamp a scan"


def t02_once_on_a_read_only_state_dir_exits_1():
    home = stage_home(files=1)
    os.makedirs(state_dir(home))
    with file_trouble.refusing(state_dir(home)) as refused:
        if not_refused(refused):
            return
        p = run_once(home)
    assert p.returncode == 1, (p.returncode, p.stdout, p.stderr[-2000:])
    out = json.loads(p.stdout)
    assert out["due"] is True and out["ok"] is False, out
    assert out["effectiveness"]["status"] != "ok" and out["effectiveness"]["error"], out


# ---- T-03: the scheduler runs the real child -----------------------------------------------
def t03_the_scheduler_runs_a_real_child_and_logs_the_journal_line():
    home = stage_home(files=3)
    with scheduler(home, hs.Timing(first_s=0.1, every_s=0.2, backoff_s=30,
                                   limit_s=WAIT_S)) as (sched, log):
        first = wait_runs(sched, 1)
        second = wait_runs(sched, 2)
    assert first["outcome"] == hs.OK and first["next_wait_s"] == 0.2, first
    assert first["pid"] and first["pid"] != os.getpid(), "the scan ran in the scheduler's process"
    assert second["outcome"] == hs.NOT_DUE and second["next_wait_s"] == 0.2, second
    lines = journal(log)
    assert len(lines) == 1, f"one journal line per scan that ran, none when not due: {lines}"
    m = LINE_RE.match(lines[0])
    assert m and m.groups() == ("ok", "ok", "ok"), lines[0]
    assert os.path.exists(os.path.join(state_dir(home), INDEX + ".status"))
    assert not sched.alive(), "stop() leaves no scheduler thread behind"


def t03_a_child_past_its_limit_is_killed_and_backs_off():
    home = stage_home(files=400, rows=60, result_lines=40)      # ~24 MB: about 2 s to scan
    t = time.monotonic()
    with scheduler(home, hs.Timing(first_s=0.05, every_s=30, backoff_s=40,
                                   limit_s=0.2)) as (sched, log):
        snap = wait_runs(sched, 1)
    assert snap["outcome"] == hs.TIMEOUT and snap["next_wait_s"] == 40, snap
    assert time.monotonic() - t < 15, "the child was not killed at its limit"
    assert hostprocs.killed(snap["returncode"]), snap
    assert not hostprocs.alive(snap["pid"]), f"child {snap['pid']} still runs after its limit"
    lines = journal(log)
    assert len(lines) == 1 and lines[0].startswith("igorlm: history scan FAILED: "), lines
    assert "killed" in lines[0] and "0.2 s" in lines[0], lines[0]


def t03_stop_kills_a_running_child():
    home = stage_home(files=400, rows=60, result_lines=40)      # ~24 MB: about 2 s to scan
    with scheduler(home, hs.Timing(first_s=0.01, every_s=30, backoff_s=40,
                                   limit_s=WAIT_S)) as (sched, log):
        deadline = time.monotonic() + WAIT_S
        while sched.running_child() is None and time.monotonic() < deadline:
            time.sleep(0.005)
        child = sched.running_child()
        assert child is not None, "the child never started"
        t = time.monotonic()
    assert time.monotonic() - t < 5 and not sched.alive(), "stop() waited for the scan"
    assert hostprocs.killed(child.returncode), child.returncode
    assert journal(log) == [], "a child killed by stop() is not journaled as a failure"


def t03_a_crashed_child_counts_as_a_failure():
    home = stage_home()
    nowhere = tempfile.mkdtemp(prefix="no-package-", dir=_SANDBOX)
    with scheduler(home, hs.Timing(first_s=0.05, every_s=30, backoff_s=40, limit_s=WAIT_S),
                   cwd=nowhere) as (sched, log):
        snap = wait_runs(sched, 1)
    assert snap["outcome"] == hs.CRASHED and snap["next_wait_s"] == 40, snap
    lines = journal(log)
    assert len(lines) == 1 and lines[0].startswith("igorlm: history scan FAILED: "), lines
    assert "without a result" in lines[0] and "ModuleNotFoundError" in lines[0], lines[0]


def t03_a_failed_scan_logs_each_index_status_and_backs_off():
    home = stage_home(files=1)
    os.makedirs(state_dir(home))
    with file_trouble.refusing(state_dir(home)) as refused:
        if not_refused(refused):
            return
        with scheduler(home, hs.Timing(first_s=0.05, every_s=30, backoff_s=40,
                                       limit_s=WAIT_S)) as (sched, log):
            snap = wait_runs(sched, 1)
    assert snap["outcome"] == hs.FAILED and snap["next_wait_s"] == 40, snap
    lines = journal(log)
    assert len(lines) == 1, lines
    m = LINE_RE.match(lines[0])
    assert m and m.group(1) == "FAILED" and m.group(3) != "ok", lines[0]
    assert "not writable" in lines[0], lines[0]


# ---- T-04 (stdlib half): the switch and the single scheduler -------------------------------
def _scan_threads():
    return [t for t in threading.enumerate() if t.name == hs.THREAD_NAME]


def t04_start_honours_the_switch_and_starts_one_scheduler():
    assert hs.start({"IGORLM_HISTORY_SCAN": "0"}) is None
    assert not _scan_threads(), "IGORLM_HISTORY_SCAN=0 must start nothing"
    env = {"IGORLM_HISTORY_SCAN_FIRST_S": "3600"}
    try:
        a = hs.start(env)
        b = hs.start(env)
        assert a is not None and a is b, "one scheduler per process"
        assert len(_scan_threads()) == 1, _scan_threads()
        assert a.timing.first_s == 3600 and a.timing.every_s == 3600, a.timing
    finally:
        hs.stop()
    assert not _scan_threads(), "stop() ends the thread"
    for bad in ("bogus", "inf", "nan", "-1", "1e300"):
        try:
            c = hs.start({"IGORLM_HISTORY_SCAN_FIRST_S": bad})
            assert c.timing.first_s == 120, f"override {bad!r} must fall back to the default"
        finally:
            hs.stop()
    assert hs.current() is None and not _scan_threads()


# ---- T-05: NFR-1, structurally ---------------------------------------------------------------
_SCAN_NAMES = {"background_scan", "due_for_scan", "last_scan_time"}


def _enclosing_functions(tree):
    """{id(node): name of the innermost enclosing def} for every node of `tree`."""
    owner = {}

    def walk(node, fn):
        for child in ast.iter_child_nodes(node):
            inner = child.name if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)) else fn
            owner[id(child)] = inner
            walk(child, inner)
    walk(tree, None)
    return owner


def _imported_modules(node):
    if isinstance(node, ast.Import):
        return [a.name for a in node.names]
    if isinstance(node, ast.ImportFrom):
        mod = node.module or ""
        return [f"{mod}.{a.name}" if mod else a.name for a in node.names]
    return []


def t05_the_scan_runs_only_in_the_once_entry_never_in_the_daemon():
    with open(HS_PY, encoding="utf-8") as f:
        tree = ast.parse(f.read())
    owner = _enclosing_functions(tree)
    for node in ast.walk(tree):
        for mod in _imported_modules(node):
            assert "performance" not in mod, f"history_scan imports {mod} (line {node.lineno})"
            if "effectiveness" in mod:
                assert owner.get(id(node)) == "once", \
                    f"effectiveness imported outside once() at line {node.lineno}"
        name = node.attr if isinstance(node, ast.Attribute) else \
            node.id if isinstance(node, ast.Name) else None
        if name in _SCAN_NAMES:
            assert owner.get(id(node)) == "once", \
                f"{name} used outside the --once entry at line {node.lineno}"
    argv = hs.child_argv()
    assert argv == [sys.executable, "-m", "igorlm.history_scan", "--once"], argv


def t05_the_daemon_starts_the_scheduler_only_in_its_http_branch():
    with open(SERVER_PY, encoding="utf-8") as f:
        src = f.read()
    tree = ast.parse(src)
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
             and isinstance(n.func, ast.Attribute) and n.func.attr == "start"
             and isinstance(n.func.value, ast.Name) and n.func.value.id == "history_scan"]
    assert len(calls) == 1, f"history_scan.start() call sites in server.py: {len(calls)}"
    http = [n for n in ast.walk(tree) if isinstance(n, ast.If)
            and ast.unparse(n.test) == "a.transport == 'http'"]
    inside = [b for b in http if any(c is calls[0] for c in ast.walk(b))]
    assert len(inside) == 1, "history_scan.start() is not inside `if a.transport == 'http':`"
    top = [n for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom))]
    assert any("history_scan" in m for n in top for m in _imported_modules(n)), \
        "server.py imports history_scan at module level (importing it starts nothing: T-04)"
    assert "background_scan" not in src, "server.py must never run the scan in its own process"


# ---- Phase 6 (FR-20..FR-22, EC-31): the cadence setting, Off, the on-demand scan -------------
def write_cadence(home, value):
    """The cadence in a staged HOME's state dir, written by the real Setting."""
    sc.cadence_setting(state_dir(home)).write(value)


def staged_interval(home):
    """The real cadence reader on a staged HOME's state file (what the daemon's own reader
    does on its own HOME)."""
    return lambda: sc.current_interval_s(state_dir(home), env={})


def run_cli(home, *args):
    return subprocess.run([sys.executable, "-m", "igorlm.history_scan", *args], cwd=ROOT,
                          env=env_for(home), capture_output=True, text=True, timeout=WAIT_S)


def wait_until(pred, timeout=WAIT_S, what="the condition"):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        value = pred()
        if value:
            return value
        time.sleep(0.05)
    raise AssertionError(f"{what} did not happen within {timeout} s")


def t60_once_reads_the_cadence_and_off_scans_nothing():
    home = stage_home(files=2)
    write_cadence(home, "off")
    p = run_cli(home, "--once")
    assert p.returncode == 0, (p.stdout, p.stderr[-2000:])
    out = json.loads(p.stdout)
    assert out["due"] is False and out["ok"] is True and out.get("off") is True, out
    assert not os.path.exists(os.path.join(state_dir(home), INDEX)), "Off scanned anyway"
    write_cadence(home, "1")
    out = json.loads(run_cli(home, "--once").stdout)
    assert out["due"] is True and out["ok"] is True and "off" not in out, out


def t60_once_takes_the_interval_and_now_from_its_argv():
    home = stage_home(files=2)
    assert run_cli(home, "--once", "--now").returncode == 0
    out = json.loads(run_cli(home, "--once", "--every", "3600").stdout)
    assert out["due"] is False, f"scanned a second ago, 1 h interval: {out}"
    time.sleep(1.1)
    out = json.loads(run_cli(home, "--once", "--every", "1").stdout)
    assert out["due"] is True and out["ok"] is True, f"1 s interval, 1.1 s later: {out}"
    out = json.loads(run_cli(home, "--once", "--now").stdout)
    assert out["due"] is True, f"--now scans whatever the last scan: {out}"
    write_cadence(home, "off")
    out = json.loads(run_cli(home, "--once", "--now").stdout)
    assert out["due"] is True, "the caller (the run route) is the one that honours Off"
    for bad in (["--once", "--every", "0"], ["--once", "--every", "x"],
                ["--once", "--every", "inf"], ["--once", "--now", "--every", "5"],
                ["--once", "--every"], ["--now"]):
        p = run_cli(home, *bad)
        assert p.returncode == 2 and "usage" in p.stderr, (bad, p.returncode, p.stderr)
    assert hs.child_argv(every_s=7200) == hs.child_argv() + ["--every", "7200"]
    assert hs.child_argv(now=True) == hs.child_argv() + ["--now"]


def t61_the_scheduler_honours_the_setting_without_a_restart():
    home = stage_home(files=3)
    write_cadence(home, "off")
    log = os.path.join(home, "journal.log")
    with open(log, "a", buffering=1, encoding="utf-8") as stream:
        sched = hs.Scheduler(hs.Timing(first_s=0.05, every_s=0.2, backoff_s=30, limit_s=WAIT_S),
                             cwd=ROOT, env=env_for(home), stream=stream,
                             interval=staged_interval(home))
        sched.start()
        try:
            off = wait_runs(sched, 2)
            assert off["outcome"] == hs.SWITCHED_OFF and off["pid"] is None, off
            assert off["next_wait_s"] == 0.2, "Off keeps checking: the next check re-reads it"
            assert not os.path.exists(os.path.join(state_dir(home), INDEX)), "Off scanned"
            write_cadence(home, "1")                 # no restart: the next check reads it
            ran = wait_until(lambda: (lambda s: s if s["outcome"] == hs.OK else None)(
                sched.snapshot()), what="a scan after the cadence became 1 h")
            assert ran["pid"] and ran["pid"] != os.getpid(), ran
            runs = ran["runs"]
            later = wait_runs(sched, runs + 1)
            assert later["outcome"] == hs.NOT_DUE and later["pid"], later
            write_cadence(home, "off")
            back = wait_runs(sched, later["runs"] + 2)
            assert back["outcome"] == hs.SWITCHED_OFF and back["pid"] is None, back
        finally:
            sched.stop()
    lines = journal(log)
    assert len(lines) == 1 and LINE_RE.match(lines[0]), f"one scan ran, one line: {lines}"


def t61_the_default_reader_is_this_process_cadence():
    home = stage_home(files=1)
    own_state = os.path.join(OWN_HOME, STATE_REL)
    sc.cadence_setting(own_state).write("off")
    try:
        sched = hs.Scheduler(hs.Timing(first_s=0.05, every_s=0.2, backoff_s=30, limit_s=WAIT_S),
                             cwd=ROOT, env=env_for(home))
        sched.start()
        try:
            snap = wait_runs(sched, 1)
        finally:
            sched.stop()
        assert snap["outcome"] == hs.SWITCHED_OFF and snap["pid"] is None, snap
    finally:
        sc.cadence_setting(own_state).clear()
        shutil.rmtree(os.path.join(OWN_HOME, ".local"), ignore_errors=True)


def t63_the_on_demand_scan_is_single_flight_and_runs_in_a_child():
    home = stage_home(files=200, rows=40, result_lines=20)
    log = os.path.join(home, "journal.log")
    with open(log, "a", buffering=1, encoding="utf-8") as stream:
        now = hs.OnDemand(limit_s=WAIT_S, cwd=ROOT, env=env_for(home), stream=stream,
                          interval=staged_interval(home))
        try:
            assert now.trigger(environ={}) == hs.STARTED
            assert now.trigger(environ={}) == hs.ALREADY, "a second trigger started a scan"
            assert now.running()
            snap = wait_until(lambda: (lambda s: s if s["runs"] == 1 else None)(
                now.snapshot()), what="the on-demand scan's end")
        finally:
            now.stop()
    assert not now.running()
    assert snap["outcome"] == hs.OK and snap["pid"] and snap["pid"] != os.getpid(), snap
    lines = journal(log)
    assert len(lines) == 1 and LINE_RE.match(lines[0]), lines
    assert os.path.exists(os.path.join(state_dir(home), INDEX + ".status"))


def t63_off_and_the_kill_switch_start_nothing():
    home = stage_home(files=1)
    write_cadence(home, "off")
    now = hs.OnDemand(limit_s=WAIT_S, cwd=ROOT, env=env_for(home),
                      interval=staged_interval(home))
    assert now.trigger(environ={}) == hs.TRIGGER_OFF
    write_cadence(home, "4")
    assert now.trigger(environ={hs.ENV_SWITCH: "0"}) == hs.TRIGGER_OFF
    assert not now.running() and now.snapshot()["runs"] == 0, now.snapshot()
    assert not os.path.exists(os.path.join(state_dir(home), INDEX))


def t63_a_scheduled_child_counts_as_already_running():
    home = stage_home(files=400, rows=60, result_lines=40)      # ~24 MB: about 2 s to scan
    with scheduler(home, hs.Timing(first_s=0.05, every_s=30, backoff_s=40,
                                   limit_s=WAIT_S)) as (sched, _log):
        wait_until(sched.running_child, what="the scheduled child")
        now = hs.OnDemand(limit_s=WAIT_S, cwd=ROOT, env=env_for(home),
                          interval=staged_interval(home))
        assert now.trigger(environ={}) == hs.ALREADY
        assert now.running(), "running() counts the scheduler's child too"
    assert now.snapshot()["runs"] == 0


def t63_a_scheduled_check_during_an_on_demand_scan_starts_no_child():
    """The other direction of the single flight (the launch scan on a cold history outlives
    the scheduler's first check): the check finds the slot held and starts nothing."""
    home = stage_home(files=400, rows=60, result_lines=40)      # ~24 MB: about 2 s to scan
    now = hs.OnDemand(limit_s=WAIT_S, cwd=ROOT, env=env_for(home),
                      interval=staged_interval(home))
    try:
        assert now.trigger(environ={}) == hs.STARTED
        with scheduler(home, hs.Timing(first_s=0.05, every_s=30, backoff_s=40,
                                       limit_s=WAIT_S)) as (sched, log):
            sched_snap = wait_runs(sched, 1)
            assert now.running(), "the on-demand scan ended before the check: stage more"
        assert sched_snap["outcome"] == hs.BUSY and sched_snap["pid"] is None, sched_snap
        assert sched_snap["next_wait_s"] == 30, "busy is on schedule, not a failure"
        assert journal(log) == [], "a busy check logs nothing"
        done = wait_until(lambda: (lambda s: s if s["runs"] == 1 else None)(now.snapshot()),
                          what="the on-demand scan's end")
        assert done["outcome"] == hs.OK, done
    finally:
        now.stop()
    assert not hs.SLOT.busy(), "the slot is free once both runners are done"


def t63_stop_kills_a_running_on_demand_child_and_the_singleton_is_renewed():
    home = stage_home(files=400, rows=60, result_lines=40)
    now = hs.OnDemand(limit_s=WAIT_S, cwd=ROOT, env=env_for(home),
                      interval=staged_interval(home))
    assert now.trigger(environ={}) == hs.STARTED
    child = wait_until(lambda: now._child, what="the on-demand child")  # noqa: SLF001
    t = time.monotonic()
    now.stop()
    assert time.monotonic() - t < 10, "stop() did not kill the child"
    assert child.poll() is not None and hostprocs.killed(child.returncode), child.returncode
    assert not now.running() and not now.alive()
    assert now.trigger(environ={}) == hs.TRIGGER_OFF, "a stopped runner starts nothing"
    first = hs.on_demand()
    assert hs.on_demand() is first, "one runner per process"
    hs.stop()
    assert hs.on_demand() is not first, "stop() forgets an idle runner"
    hs.stop()


def ec31_off_while_a_scan_runs_lets_it_finish_and_starts_no_new_one():
    home = stage_home(files=200, rows=40, result_lines=20)
    now = hs.OnDemand(limit_s=WAIT_S, cwd=ROOT, env=env_for(home),
                      interval=staged_interval(home))
    try:
        assert now.trigger(environ={}) == hs.STARTED
        write_cadence(home, "off")
        snap = wait_until(lambda: (lambda s: s if s["runs"] == 1 else None)(now.snapshot()),
                          what="the running scan's end")
        assert snap["outcome"] == hs.OK and snap["returncode"] == 0, "Off killed the scan"
        assert now.trigger(environ={}) == hs.TRIGGER_OFF
    finally:
        now.stop()


def t05_no_daemon_side_module_runs_the_scan():
    """NFR-1 beyond history_scan.py: the daemon-side modules that serve the history scan's
    routes never name the scan's entry points (only the --once child does)."""
    banned = _SCAN_NAMES | {"update_index", "update_usage_index"}
    for name in ("history_scan_api.py", "dashboard_api.py", "settings_page.py", "server.py",
                 "scan_cadence.py"):
        with open(os.path.join(ROOT, "igorlm", name), encoding="utf-8") as f:
            tree = ast.parse(f.read())
        for node in ast.walk(tree):
            ident = node.attr if isinstance(node, ast.Attribute) else \
                node.id if isinstance(node, ast.Name) else None
            assert ident not in banned, f"{name} names {ident} at line {node.lineno}"


# ---- Design Risk 1.1: an overlap of scanners is a no-op --------------------------------------
def _counts(home):
    with open(os.path.join(state_dir(home), INDEX)) as f:
        days = json.load(f)["days"]
    with open(os.path.join(state_dir(home), "usage-index.json")) as f:
        buckets = json.load(f)["buckets"]
    return days, buckets


def overlap_two_concurrent_scans_count_every_record_once():
    one = stage_home(files=60, rows=40, result_lines=20)
    two = os.path.join(_SANDBOX, "overlap-twin")
    shutil.copytree(one, two, symlinks=True)
    for dirpath, _dirs, names in os.walk(os.path.join(one, ".claude")):
        for n in names:                            # copytree keeps mtimes; be explicit anyway
            src = os.path.join(dirpath, n)
            st = os.stat(src)
            os.utime(os.path.join(two, os.path.relpath(src, one)), (st.st_atime, st.st_mtime))
    argv = [sys.executable, "-m", "igorlm.history_scan", "--once"]
    procs = [subprocess.Popen(argv, cwd=ROOT, env=env_for(two), stdout=subprocess.PIPE,
                              stderr=subprocess.PIPE, text=True) for _ in range(2)]
    outs = [p.communicate(timeout=WAIT_S) for p in procs]
    for p, (out, err) in zip(procs, outs):
        assert p.returncode == 0, (p.returncode, out, err[-2000:])
        assert json.loads(out)["ok"] is True, out
    assert run_once(one).returncode == 0
    # The roots differ by path, so compare what was counted, not where it was read from.
    assert _counts(one) == _counts(two), "two overlapping scans counted a record twice"


TESTS = [t01_next_wait_first_ok_not_due_and_every_failure,
         t02_once_on_staged_empty_roots_writes_scan_status,
         rt2_a_second_once_is_not_due_and_keeps_last_scan,
         t02_once_on_a_read_only_state_dir_exits_1,
         t03_the_scheduler_runs_a_real_child_and_logs_the_journal_line,
         t03_a_child_past_its_limit_is_killed_and_backs_off,
         t03_stop_kills_a_running_child,
         t03_a_crashed_child_counts_as_a_failure,
         t03_a_failed_scan_logs_each_index_status_and_backs_off,
         t04_start_honours_the_switch_and_starts_one_scheduler,
         t05_the_scan_runs_only_in_the_once_entry_never_in_the_daemon,
         t05_the_daemon_starts_the_scheduler_only_in_its_http_branch,
         t60_once_reads_the_cadence_and_off_scans_nothing,
         t60_once_takes_the_interval_and_now_from_its_argv,
         t61_the_scheduler_honours_the_setting_without_a_restart,
         t61_the_default_reader_is_this_process_cadence,
         t63_the_on_demand_scan_is_single_flight_and_runs_in_a_child,
         t63_off_and_the_kill_switch_start_nothing,
         t63_a_scheduled_child_counts_as_already_running,
         t63_a_scheduled_check_during_an_on_demand_scan_starts_no_child,
         t63_stop_kills_a_running_on_demand_child_and_the_singleton_is_renewed,
         t05_no_daemon_side_module_runs_the_scan,
         ec31_off_while_a_scan_runs_lets_it_finish_and_starts_no_new_one,
         overlap_two_concurrent_scans_count_every_record_once]


def main():
    failed = 0
    try:
        for t in TESTS:
            try:
                t()
                print(f"PASS {t.__name__}")
            except Exception as e:                                   # report and go on
                failed += 1
                print(f"FAIL {t.__name__}: {type(e).__name__}: {e}")
    finally:
        shutil.rmtree(_SANDBOX, ignore_errors=True)
    print(f"{len(TESTS) - failed}/{len(TESTS)} passed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
