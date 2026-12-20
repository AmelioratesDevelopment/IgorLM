#!/usr/bin/env python3
"""Tests for the hardened `igorlmctl performance --html` (feature_headless_report_refresh).

A headless host never got a report, and a program had no safe way to ask for one. The
command now serves a non-interactive caller:

  * `--max-age MIN` skips the rebuild when the report at PATH is a stamped one, younger than
    MIN, built for the same window by the same code (T-01..T-04, EC-01),
  * no browser is opened by a process without a desktop and one is by a process on a
    desktop, on Linux and on Windows, each staged for real (tests/desktop_stage.py); the
    rule is ONE function (igorlm/desktop_rule.py), which `igorlmctl headless` and the
    report both ask, and the command's answer is put beside the report's (T-08, T-09),
  * `--html` and `--json` work together (T-06) and stdout/exit codes follow one contract
    (T-05, T-07),
  * a whole-run lock on `PATH.lock` with `--wait`: busy exits 3 (T-10..T-12, T-15, EC-02),
  * an unattended run never swaps a good report for a progress or an error page (T-13, T-14),
  * the README's dashboard command works as written (T-20),
  * `--html PATH` also writes PATH's data file (`performance-report.json` beside
    `performance-report.html`): the dict `--json` prints, and only with a finished report
    (feature_dashboard FR-60, T-101).

TM-01 (approved 2026-10-25, feature_headless_report_refresh "User decisions"): a one-line fake
opener that appends its argument to a file, to observe that a headless run does not launch a
browser and a desktop run does. It is installed by tests/desktop_stage.py and named in
IGORLM_OPEN_COMMAND, the opener's explicit override, so a run that is watched can start
nothing else. It is the ONLY test double here: everything else is a real subprocess, a real
lock, a real timestamp (os.utime), a real temp tree, and a directory that really refuses files.

NOTHING HERE REACHES A REAL BROWSER. Every child process gets IGORLM_NO_OPEN=1 (clean_env),
except the few runs of T-08 that must be seen to open or not: those get the stand-in opener
instead (desktop_stage.watched). On Windows this test process is itself on the desktop, so
without that a run would hand the report to the real browser.

Hermetic (NFR-9 of the performance report): every IGORLM_* path and HOME point into a temp
tree BEFORE any igorlm import, so nothing here reads ~/.claude, ~/.config/igorlm or
~/.local/state/igorlm.

Run: python3 tests/test_performance_refresh.py
"""
import atexit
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
import ctl_fixture  # noqa: E402
import desktop_stage  # noqa: E402
import file_trouble  # noqa: E402
from igorlm.hostos import locks  # noqa: E402
from igorlm.hostos import procs as hostprocs  # noqa: E402
from igorlm.hostos import tools as hosttools  # noqa: E402

SAFE = tempfile.mkdtemp(prefix="igorlm-refresh-test-")
atexit.register(shutil.rmtree, SAFE, True)
HOME = os.path.join(SAFE, "home")
STATE = os.path.join(HOME, ".local", "state", "igorlm")
PROJECTS = os.path.join(SAFE, "projects")
ENV = {"HOME": HOME,
       "IGORLM_USAGE_INDEX": os.path.join(STATE, "usage-index.json"),
       "IGORLM_EFF_INDEX": os.path.join(STATE, "effectiveness-index.json"),
       "IGORLM_LEDGER": os.path.join(STATE, "ledger.jsonl"),
       "IGORLM_CLAUDE_PROJECTS": PROJECTS,
       "IGORLM_CLAUDE_SETTINGS": os.path.join(SAFE, "settings.json"),
       "IGORLM_PRICING": os.path.join(SAFE, "pricing.toml"),
       "IGORLM_BACKENDS": os.path.join(SAFE, "backends.toml"),
       "IGORLM_MODE_FILE": os.path.join(STATE, "mode"),
       "IGORLM_EFF_SETTLE_S": "0",
       "IGORLM_NO_OPEN": "1"}          # nothing this suite starts may open a real browser
os.environ.update(ENV)
os.environ.pop("IGORLM_MODE", None)
from igorlm import perf_progress as pp  # noqa: E402
from igorlm import perf_render as pr  # noqa: E402
from igorlm import performance as perf  # noqa: E402

PERF = os.path.join(ROOT, "igorlm", "performance.py")
CTL = os.path.join(ROOT, "bin", "igorlmctl")
README = os.path.join(ROOT, "README.md")
TODAY = dt.date.today()
LABELLED = ('[engine.local]\nurl = "http://127.0.0.1:1234"\nmodel = "m"\ncontext_budget = 8192\n'
            '\n[engine.remote]\nurl = "http://127.0.0.1:1235"\nmodel = "r"\n'
            'context_budget = 8192\nlabel = "PeerBox"\n')
STAMP = re.compile(r"<!-- igorlm-performance-report v1 days=(\d+|all) code=([0-9a-f]{40}) -->")
_counter = [0]


# ---- fixtures ------------------------------------------------------------------------------
def write(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(text)
    return path


def iso(t):
    return dt.datetime.fromtimestamp(t, dt.timezone.utc).isoformat().replace("+00:00", "Z")


def at(days_ago, hh=12):
    return dt.datetime.combine(TODAY - dt.timedelta(days=days_ago), dt.time(hh, 0)).timestamp()


def transcript(n, tag):
    """One main transcript `n` days ago: a digest and a Read, each with usage."""
    rows, t = [], at(n)
    for i, (name, inp, res) in enumerate((
            ("mcp__igorlm__digest", {"paths": ["/w/a.c"], "question": "q"}, "a.c:3 does x"),
            ("Read", {"file_path": "/w/a.c"}, "x" * 50))):
        tid = f"toolu_{tag}_{i}"
        rows.append({"type": "assistant", "cwd": "/w", "timestamp": iso(t + i),
                     "requestId": "req_" + tid,
                     "message": {"id": "msg_" + tid, "model": "claude-opus-5", "content": [
                         {"type": "tool_use", "id": tid, "name": name, "input": inp}],
                         "usage": {"input_tokens": 10, "output_tokens": 2000,
                                   "cache_read_input_tokens": 100_000}}})
        rows.append({"type": "user", "timestamp": iso(t + i + 0.5), "message": {"content": [
            {"type": "tool_result", "tool_use_id": tid, "content": res}]}})
    write(os.path.join(PROJECTS, "p", f"{tag}.jsonl"), "".join(json.dumps(r) + "\n" for r in rows))


def world():
    """A fresh temp world: settings, backends, a mode file, transcripts for days 1-3 and a
    small ledger. The first report in it rebuilds both indexes from scratch."""
    for p in (STATE, PROJECTS):
        shutil.rmtree(p, ignore_errors=True)
        os.makedirs(p)
    write(ENV["IGORLM_CLAUDE_SETTINGS"], json.dumps({"cleanupPeriodDays": 30}))
    write(ENV["IGORLM_BACKENDS"], LABELLED)
    write(ENV["IGORLM_MODE_FILE"], "local-first\n")
    for n in range(1, 4):
        transcript(n, f"d{n}")
    rows = [{"ts": at(n, 10), "tool": "digest", "source_bytes": 4000, "prompt_tokens": 10,
             "completion_tokens": 5, "returned_chars": 40, "est_claude_tokens_avoided": 5000,
             "ms": 2000, "note": "", "ok": True, "engine": "local", "flags": []}
            for n in range(1, 4)]
    write(ENV["IGORLM_LEDGER"], "".join(json.dumps(r) + "\n" for r in rows))


_world_ready = [False]


def shared_world():
    """The world once per run: later reports in it only catch up, so they take seconds."""
    if not _world_ready[0]:
        world()
        _world_ready[0] = True


def out_path(name="report.html"):
    """A fresh report path of its own, in a directory of its own."""
    _counter[0] += 1
    return os.path.join(SAFE, "out", f"t{_counter[0]}", name)


def clean_env(extra=None, drop=()):
    """The environment of a child that opens nothing: no variable of the desktop rule, and
    IGORLM_NO_OPEN=1 (desktop_stage.closed)."""
    env = desktop_stage.closed(extra=extra)
    for k in drop:
        env.pop(k, None)
    return env


def run(*args, env=None, cwd=None, timeout=300):
    """`performance.py ARGS` as a real child process (headless env unless `env` says else)."""
    return subprocess.run([sys.executable, PERF, *args], capture_output=True, text=True,
                          encoding="utf-8", timeout=timeout, cwd=cwd,
                          env=clean_env() if env is None else env)


def build(path, *extra, env=None):
    r = run("--html", path, "--no-open", *extra, env=env)
    assert r.returncode == 0, r.stderr[-2000:]
    return r


def kind(r):
    """built | fresh | busy, from the one status line on stderr ('fresh' also occurs in paths)."""
    found = re.findall(r"^performance report: (built|fresh|busy) ", r.stderr, re.M)
    assert len(found) == 1, r.stderr
    return found[0]


def stamp_of(path):
    with open(path, "rb") as f:
        return STAMP.search(f.read().decode("utf-8", "replace"))


def read(path):
    with open(path, encoding="utf-8") as f:
        return f.read()


def identity(path):
    st = os.stat(path)
    return st.st_ino, st.st_mtime_ns


def age_by(path, minutes):
    old = time.time() - minutes * 60
    os.utime(path, (old, old))


class Held:
    """A real flock on `<path>.lock`, held by this process until released."""

    def __init__(self, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.f = open(path + ".lock", "a")
        locks.acquire(self.f.fileno())

    def release(self):
        if not self.f.closed:
            locks.release(self.f.fileno())
            self.f.close()


def fake_opener(tmp):
    """TM-01: the stand-in opener (desktop_stage.recording_opener). Returns (the program to
    name in IGORLM_OPEN_COMMAND, the log's path)."""
    return desktop_stage.recording_opener(os.path.join(tmp, "bin"))


opened_with = desktop_stage.opened


# ---- T-01..T-04: --max-age -----------------------------------------------------------------
def t01_a_fresh_report_is_not_rebuilt():
    shared_world()
    p = out_path()
    build(p)
    assert stamp_of(p), "a built report carries the stamp"
    before = identity(p)
    r = run("--html", p, "--no-open", "--max-age", "10")
    assert r.returncode == 0, r.stderr[-2000:]
    assert r.stdout == p + "\n", repr(r.stdout)
    assert identity(p) == before, "a fresh report must not be touched"
    assert kind(r) == "fresh", r.stderr
    assert sorted(os.listdir(os.path.dirname(p))) == [      # the data file: FR-60, T-101
        "report.html", "report.html.lock", "report.json"]
    gone = []                                      # NFR-3: the skip reads no index at all
    for index in (ENV["IGORLM_USAGE_INDEX"], ENV["IGORLM_EFF_INDEX"]):
        os.rename(index, index + ".gone")
        gone.append(index)
    try:
        r = run("--html", p, "--no-open", "--max-age", "10")
        assert r.returncode == 0 and kind(r) == "fresh", r.stderr
        assert not any(os.path.exists(i) for i in gone), "a skipped run must not build an index"
    finally:
        for index in gone:
            os.rename(index + ".gone", index)


def t02_an_old_report_is_rebuilt():
    shared_world()
    p = out_path()
    build(p)
    age_by(p, 11)
    old = identity(p)
    r = run("--html", p, "--no-open", "--max-age", "10")
    assert r.returncode == 0, r.stderr[-2000:]
    assert identity(p)[1] > old[1] + 10 * 60 * 10 ** 9, "the rebuild must replace the old file"
    assert stamp_of(p) and kind(r) == "built", r.stderr
    assert r.stdout == p + "\n"
    age_by(p, 9)                                   # younger than the limit again: skipped
    assert kind(run("--html", p, "--no-open", "--max-age", "10")) == "fresh"
    age_by(p, 9)
    assert kind(run("--html", p, "--no-open", "--max-age", "0")) == "built", "0 never skips"


def t03_another_window_or_other_code_is_a_miss():
    shared_world()
    p = out_path()
    build(p)                                       # 30 days
    seen = []
    for window in (["--days", "7"], ["--days", "7"], ["--all"], ["--all"], ["--days", "0"]):
        r = run("--html", p, "--no-open", "--max-age", "10", *window)
        assert r.returncode == 0, r.stderr[-2000:]
        seen.append(kind(r))
    assert seen == ["built", "fresh", "built", "fresh", "fresh"], seen   # 0 days = all time
    assert stamp_of(p).group(1) == "all"
    write(p, re.sub(r"code=[0-9a-f]{40}", "code=" + "0" * 40, read(p)))   # another code version
    r = run("--html", p, "--no-open", "--max-age", "10", "--all")
    assert kind(r) == "built", r.stderr
    assert stamp_of(p).group(2) != "0" * 40
    assert kind(run("--html", p, "--no-open", "--max-age", "10", "--all")) == "fresh"


def t04_a_progress_or_error_page_is_not_a_report():
    shared_world()
    steps = [(label, "pending") for label in perf.STEPS]
    for text in (pr.progress_page(steps, 1.0), pr.error_page("boom", "igorlmctl performance")):
        p = out_path()
        write(p, text)                             # fresh mtime, no stamp
        assert perf.read_stamp(p) is None
        r = run("--html", p, "--no-open", "--max-age", "10")
        assert r.returncode == 0 and kind(r) == "built", r.stderr
        assert stamp_of(p) and "<h1>IgorLM performance</h1>" in read(p)


def ec01_a_report_from_the_future_is_stale():
    shared_world()
    p = out_path()
    build(p)
    future = time.time() + 3600
    os.utime(p, (future, future))
    r = run("--html", p, "--no-open", "--max-age", "10")
    assert kind(r) == "built", r.stderr
    assert os.stat(p).st_mtime < time.time() + 60, "the rebuild replaces the future-dated file"
    soon = time.time() + 20                        # clock skew within a minute is tolerated
    os.utime(p, (soon, soon))
    assert kind(run("--html", p, "--no-open", "--max-age", "10")) == "fresh"


def ec03_a_directory_as_the_path_fails_without_hanging():
    shared_world()
    d = out_path("a-directory")
    os.makedirs(d)
    t0 = time.monotonic()
    r = run("--html", d, "--no-open", "--max-age", "0", timeout=120)
    assert r.returncode == 1, (r.returncode, r.stderr[-1500:])
    assert time.monotonic() - t0 < 100 and r.stdout == "", r.stdout
    assert os.path.isdir(d)


# ---- T-05..T-07: the contract ---------------------------------------------------------------
def t05_bad_arguments_are_usage_errors_that_write_nothing():
    p = out_path()
    bad = [["--max-age", "10"],                                   # needs --html
           ["--html", p, "--json", "--max-age", "10"],
           ["--html", p, "--full", "--max-age", "10"],
           ["--html", p, "--max-age", "-1"], ["--html", p, "--max-age", "abc"],
           ["--html", p, "--max-age", "nan"], ["--html", p, "--max-age", "inf"],
           ["--html", p, "--max-age"], ["--html", p, "--wait", "x"],
           ["--html", p, "--wait", "-3"], ["--html", p, "--wait"]]
    for argv in bad:
        r = run(*argv)
        assert r.returncode == 2, (argv, r.returncode, r.stderr[-300:])
        assert "usage:" in r.stderr and r.stdout == "", (argv, r.stdout, r.stderr)
        assert not os.path.exists(os.path.dirname(p)), f"{argv} wrote something"
    ok = run("--help")
    assert ok.returncode == 0 and "--max-age" in ok.stdout, ok.stdout
    for word in ("exit", "busy", "--wait", "3"):
        assert word in ok.stdout, word


def t06_html_and_json_in_one_run():
    shared_world()
    alone = run("--json")
    assert alone.returncode == 0, alone.stderr[-1500:]
    p = out_path()
    r = run("--html", p, "--json", "--no-open")
    assert r.returncode == 0, r.stderr[-2000:]
    both = json.loads(r.stdout)                    # stdout is the JSON and nothing else
    assert set(both) == set(json.loads(alone.stdout)), (set(both), set(json.loads(alone.stdout)))
    assert stamp_of(p), "the report is written too"
    assert p in r.stderr, r.stderr


def t101_html_writes_the_json_dict_beside_the_report():
    shared_world()
    p = out_path("performance-report.html")
    r = run("--html", p, "--json", "--no-open")
    assert r.returncode == 0, r.stderr[-2000:]
    data_file = os.path.join(os.path.dirname(p), "performance-report.json")
    assert perf.data_path_for(p) == data_file
    with open(data_file, encoding="utf-8") as f:
        assert json.load(f) == json.loads(r.stdout), "the file is the dict --json prints"
    q = out_path()
    r = build(q, "--progress")
    assert r.stdout.splitlines()[-1] == pp.done(q), "the job's stdout contract is unchanged"
    assert os.path.isfile(perf.data_path_for(q)) and sorted(os.listdir(os.path.dirname(q))) == \
        ["report.html", "report.html.lock", "report.json"], os.listdir(os.path.dirname(q))
    assert perf.data_path_for("/x/report") == "/x/report.json"
    assert perf.data_path_for("/x/r.htm") == "/x/r.json"
    assert perf.data_path_for("/x/odd.json") == "/x/odd.json.json", "never the page itself"
    alone = out_path()
    r = run("--json")
    assert r.returncode == 0 and not os.path.exists(os.path.dirname(alone)), \
        "--json alone writes no file"


def t101_a_run_that_keeps_the_old_report_keeps_its_data_too():
    """The final write is the page and its data together: an unattended run whose sections
    all failed keeps the stamped report (T-14) and the data beside it, so the cards and the
    frame never show two different builds. `ok` is a real gather() of the shared world;
    `failed` is the same data with every section an error (as T-14)."""
    shared_world()
    run_, scan, idx = perf.refresh()
    ok = perf.gather(days=30, run=run_, scan=scan, eff_idx=idx)
    failed = dict(ok, **{name: {"error": "RuntimeError: x"} for name, _ in perf.SECTIONS})
    p = out_path()
    os.makedirs(os.path.dirname(p))
    assert perf._write_final(p, ok, True, 30, "a" * 40) is True, "a first report is written"
    with open(p, "rb") as f:
        page = f.read()
    with open(perf.data_path_for(p), "rb") as f:
        data = f.read()
    assert json.loads(data) == json.loads(json.dumps(ok, default=str)), "gather()'s dict"
    assert perf._write_final(p, failed, True, 30, "a" * 40) is False, "unattended: kept"
    for path, old in ((p, page), (perf.data_path_for(p), data)):
        with open(path, "rb") as f:
            assert f.read() == old, f"{path} stays as it was"
    assert perf._write_final(p, failed, False, 30, "a" * 40) is True, "attended: replaced"
    with open(perf.data_path_for(p), encoding="utf-8") as f:
        assert json.load(f)["headline"] == {"error": "RuntimeError: x"}, "the pair moves together"
    blocked = out_path("blocked.html")                  # a directory where the page goes
    os.makedirs(blocked)
    try:
        perf._write_final(blocked, ok, True, 30, "a" * 40)
        raise AssertionError("a page that cannot be written is a failed run")
    except OSError:
        pass
    assert not os.path.exists(perf.data_path_for(blocked)), "no new data beside no new page"


def t07_stdout_is_one_absolute_path_or_the_progress_lines():
    shared_world()
    p = out_path()
    r = build(p)
    assert r.stdout == p + "\n" and kind(r) == "built" and p in r.stderr, (r.stdout, r.stderr)
    tmp = out_path("x")
    os.makedirs(os.path.dirname(tmp))
    r = run("--html", "rel.html", "--no-open", cwd=os.path.dirname(tmp))
    want = os.path.join(os.path.dirname(tmp), "rel.html")
    assert r.returncode == 0 and r.stdout == want + "\n", (r.stdout, r.stderr[-500:])
    assert os.path.isfile(want)
    q = out_path()                                 # --progress: the report job's lines, as before
    r = run("--html", q, "--no-open", "--progress")
    assert r.returncode == 0, r.stderr[-1500:]
    lines = r.stdout.splitlines()
    events = [pp.parse(ln) for ln in lines]
    steps = [e for e in events if e and e[0] == "progress"]
    n = len(perf.STEPS)
    assert steps and all(e[2] == n for e in steps), lines
    assert [e[1] for e in steps] == sorted(e[1] for e in steps) and steps[0][1] == 1, lines
    assert steps[-1][1] == n, lines                 # 1/6 ... 6/6, as before this change
    assert events[-1] == ("done", q), lines
    assert lines[-2] == f"performance report written to {q} (not opened)", lines
    assert events.count(None) == 1, "only the 'written to' line is not an event"


# ---- T-08, T-09: the headless rule ---------------------------------------------------------
def run_watched(opener, desktop, *args, extra=None):
    """`performance.py ARGS` as a real child process that has a desktop, or has none
    (desktop_stage.command), whose only opener is the stand-in `opener`. Returns (the
    finished process, the reason it must give for opening nothing, or None)."""
    argv, env, reason = desktop_stage.command([PERF, *args], desktop)
    r = subprocess.run(argv, capture_output=True, text=True, encoding="utf-8", timeout=300,
                       env=desktop_stage.watched(opener, extra={**env, **(extra or {})}))
    return r, reason


def t08_no_browser_on_a_headless_host_and_one_on_a_desktop():
    """A process without a desktop opens nothing and says why; one on a desktop hands the
    report to the opener once; --no-open and IGORLM_NO_OPEN=1 each win on a desktop. Both
    kinds of process are made for real on each system (the environment on Linux, the window
    station on Windows), and the opener is the stand-in throughout."""
    shared_world()
    opener, log = fake_opener(os.path.join(SAFE, "tm01a"))

    def fresh_log():
        if os.path.exists(log):
            os.remove(log)

    p = out_path()
    r, reason = run_watched(opener, False, "--html", p)
    assert r.returncode == 0, r.stderr[-1500:]
    assert opened_with(log, wait_s=0.7) == [], "a process with no desktop opened the report"
    assert f"not opened: {reason}" in r.stderr, (reason, r.stderr)
    try:
        fresh_log()
        p = out_path()
        r, reason = run_watched(opener, True, "--html", p)
    except desktop_stage.NoDesktop as why:
        print(f"SKIP t08's desktop half: {why}")
        return
    assert r.returncode == 0 and reason is None, r.stderr[-1500:]
    assert opened_with(log, wait_s=5.0) == [p], opened_with(log)
    assert "not opened" not in r.stderr, r.stderr
    fresh_log()
    r, _ = run_watched(opener, True, "--html", out_path(), "--no-open")
    assert "not opened: --no-open" in r.stderr and opened_with(log, 0.7) == [], r.stderr
    r, _ = run_watched(opener, True, "--html", out_path(), extra={"IGORLM_NO_OPEN": "1"})
    assert r.returncode == 0 and "not opened: IGORLM_NO_OPEN is set" in r.stderr, r.stderr
    assert opened_with(log, 0.7) == [], "IGORLM_NO_OPEN=1 did not stop the opener"


def t08b_the_environment_rule_decides_a_real_run_where_the_system_has_no_session_fact():
    """The two ssh cases through a real run: X forwarded over ssh is not the desktop, ssh
    inside the local graphical login is. They exist only where the environment is what
    decides (Linux). Where the system knows the session itself (Windows) these variables
    are not read at all, which is asserted instead: the same run opens the report whatever
    they say. The opener is the stand-in throughout."""
    shared_world()
    opener, log = fake_opener(os.path.join(SAFE, "tm01b"))
    forwarded = {"SSH_CONNECTION": "1 2 3 4", "DISPLAY": "localhost:10.0",
                 "XDG_SESSION_TYPE": "x11"}
    local_login = {"SSH_CONNECTION": "1 2 3 4", "DISPLAY": ":0", "XDG_SESSION_TYPE": "x11"}
    cases = [("ssh with X forwarded", forwarded, False, "this is an ssh session"),
             ("ssh inside the local x11 login", local_login, True, None)]
    if not desktop_stage.ENVIRONMENT_DECIDES:
        if perf.no_desktop_reason(desktop_stage.clean()) is not None:
            print("SKIP t08b: this test run has no desktop session of its own")
            return
        cases = [(name, extra, True, None) for name, extra, _opens, _why in cases]
    for name, extra, opens, reason in cases:
        if os.path.exists(log):
            os.remove(log)
        p = out_path()
        r = run("--html", p, env=desktop_stage.watched(opener, extra=extra))
        assert r.returncode == 0, (name, r.stderr[-1500:])
        got = opened_with(log, wait_s=5.0 if opens else 0.7)
        if opens:
            assert got == [p] and "not opened" not in r.stderr, (name, got, r.stderr)
        else:
            assert got == [] and f"not opened: {reason}" in r.stderr, (name, got, r.stderr)


PARITY_CASES = [
    ("nothing set", {}),
    ("DISPLAY only", {"DISPLAY": ":0"}),
    ("WAYLAND only", {"WAYLAND_DISPLAY": "wayland-0"}),
    ("ssh + DISPLAY :0, no session type", {"SSH_CONNECTION": "1 2 3 4", "DISPLAY": ":0"}),
    ("ssh + x11 + :0", {"SSH_CONNECTION": "1 2 3 4", "DISPLAY": ":0", "XDG_SESSION_TYPE": "x11"}),
    ("ssh + wayland session", {"SSH_CONNECTION": "1 2 3 4", "WAYLAND_DISPLAY": "wayland-0",
                               "XDG_SESSION_TYPE": "wayland"}),
    ("ssh + x11 + localhost:10.0", {"SSH_CONNECTION": "1 2 3 4", "DISPLAY": "localhost:10.0",
                                    "XDG_SESSION_TYPE": "x11"}),
    ("ssh + tty + :0", {"SSH_CONNECTION": "1 2 3 4", "DISPLAY": ":0", "XDG_SESSION_TYPE": "tty"}),
    ("SSH_TTY only + :0", {"SSH_TTY": "/dev/pts/3", "DISPLAY": ":0"}),
    ("ssh + wayland session, DISPLAY :0 only", {"SSH_CONNECTION": "1 2 3 4", "DISPLAY": ":0",
                                                "XDG_SESSION_TYPE": "wayland"}),
    ("ssh + x11, WAYLAND_DISPLAY only", {"SSH_CONNECTION": "1 2 3 4",
                                         "WAYLAND_DISPLAY": "wayland-0",
                                         "XDG_SESSION_TYPE": "x11"}),
    ("ssh + empty session type + :0", {"SSH_CONNECTION": "1 2 3 4", "DISPLAY": ":0",
                                       "XDG_SESSION_TYPE": ""}),
    ("empty SSH_CONNECTION + :0", {"SSH_CONNECTION": "", "DISPLAY": ":0"}),
]


def t09_the_python_rule_and_the_shell_rule_agree():
    """`igorlmctl headless` and the report give the same verdict and the same words for every
    case: both ask igorlm/desktop_rule.py (the command had a bash copy of the rule over the
    environment, held equal to performance.environment_desktop_reason by this case). Where
    the system itself says whether a process has a desktop (Windows), that is the answer for
    every case, as t09b pins for the report. The opener's switch (IGORLM_NO_OPEN=1, which
    clean_env sets) is not part of `headless`: it asks about the session, and the installer
    decides the report timer by it."""
    verdicts = set()
    seen = desktop_stage.hostdesktop.session()
    for name, extra in PARITY_CASES:
        r = subprocess.run(ctl_fixture.argv(ROOT, "headless"), capture_output=True, text=True,
                           encoding="utf-8", timeout=60, env=clean_env(extra))
        want = perf.environment_desktop_reason(clean_env(extra)) if seen is None else \
            (None if seen else desktop_stage.hostdesktop.NO_SESSION)
        if want is None:
            assert (r.returncode, r.stdout) == (1, ""), (name, r.returncode, r.stdout)
        else:
            assert r.returncode == 0 and r.stdout == want + "\n", (name, r.returncode, r.stdout,
                                                                    want)
        verdicts.add(want is None)
    assert verdicts == {True, False} or seen is not None, "the matrix must hold both verdicts"
    assert len(PARITY_CASES) >= 10


def t09b_the_switch_then_the_systems_own_answer_then_the_environment():
    """no_desktop_reason(): IGORLM_NO_OPEN=1 forbids opening whatever else is true; then the
    host layer's answer where the system has one (Windows: the window station; the
    environment is not read); then the environment rule where it has none (Linux). One
    assertion, both systems."""
    seen = desktop_stage.hostdesktop.session()
    assert seen in (None, True, False)
    for _name, extra in PARITY_CASES:
        env = desktop_stage.clean(extra=extra)
        want = perf.environment_desktop_reason(env) if seen is None else \
            (None if seen else desktop_stage.hostdesktop.NO_SESSION)
        assert perf.no_desktop_reason(env) == want, (extra, seen)
        assert perf.no_desktop_reason({**env, "IGORLM_NO_OPEN": "1"}) == \
            "IGORLM_NO_OPEN is set", extra
        assert perf.no_desktop_reason({**env, "IGORLM_NO_OPEN": "0"}) == want, \
            "only the value 1 is the switch"


# ---- T-10..T-12, T-15, EC-02: the run lock -------------------------------------------------
def t10_a_held_lock_is_busy_and_exits_3():
    shared_world()
    p = out_path()
    build(p)
    before = read(p)
    held = Held(p)
    try:
        r = run("--html", p, "--no-open", "--wait", "0", "--max-age", "0")
        assert r.returncode == 3, (r.returncode, r.stderr[-800:])
        assert r.stdout == p + "\n" and kind(r) == "busy", (r.stdout, r.stderr)
        assert "min old" in r.stderr, r.stderr
        assert read(p) == before, "a busy run must not touch the report"
        r = run("--html", p, "--no-open", "--wait", "0", "--progress")
        assert r.returncode == 3 and "error another performance run is in progress" in r.stdout
        fresh = out_path()                         # nothing stamped there: no path on stdout
        held.release()
        held = Held(fresh)
        r = run("--html", fresh, "--no-open", "--wait", "0")
        assert r.returncode == 3 and r.stdout == "" and kind(r) == "busy", (r.stdout, r.stderr)
        assert not os.path.exists(fresh), "no page may appear while another run holds the lock"
    finally:
        held.release()


def t11_a_waiting_run_starts_after_the_holder_lets_go():
    shared_world()
    p = out_path()
    held, state = Held(p), {}

    def hold_one_second():
        time.sleep(1.2)
        state["absent_while_held"] = not os.path.exists(p)
        state["released_at"] = time.monotonic()
        held.release()

    th = threading.Thread(target=hold_one_second)
    th.start()
    try:
        r = run("--html", p, "--no-open", "--wait", "60", "--max-age", "10")
    finally:
        th.join()
        held.release()
    assert r.returncode == 0, r.stderr[-1500:]
    assert time.monotonic() >= state["released_at"], "it cannot finish before the lock was free"
    assert state["absent_while_held"], "the waiting run wrote a page before it held the lock"
    assert kind(r) == "built" and stamp_of(p), r.stderr


def t12_two_simultaneous_runs_build_once():
    shared_world()
    p = out_path()
    cmd = [sys.executable, PERF, "--html", p, "--no-open", "--max-age", "10", "--wait", "120"]
    procs = [subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                              encoding="utf-8", env=clean_env()) for _ in range(2)]
    outs = [x.communicate(timeout=300) for x in procs]
    assert [x.returncode for x in procs] == [0, 0], outs
    kinds = sorted(re.findall(r"^performance report: (\w+) ", err, re.M)[0] for _, err in outs)
    assert kinds == ["built", "fresh"], outs
    assert all(o == p + "\n" for o, _ in outs)


def t15_an_unwritable_directory_is_a_failure_not_busy():
    shared_world()
    fresh = os.path.join(SAFE, "out", "readonly-new")      # no lock file there yet
    os.makedirs(fresh)
    with file_trouble.refusing(fresh) as refused:
        if not refused:
            print("  SKIPPED: this user is not refused by a directory's permissions (root)")
            return
        r = run("--html", os.path.join(fresh, "report.html"), "--no-open")
        assert r.returncode == 1 and r.stdout == "", (r.returncode, r.stdout, r.stderr[-800:])
        assert "cannot lock" in r.stderr, r.stderr
        r = run("--html", os.path.join(fresh, "report.html"), "--no-open", "--progress")
        assert r.returncode == 1 and "error cannot lock" in r.stdout, r.stdout
    d = os.path.join(SAFE, "out", "readonly")              # a report and its lock file exist
    p = os.path.join(d, "report.html")
    build(p)
    before = read(p)
    with file_trouble.refusing(d):
        r = run("--html", p, "--no-open", "--max-age", "0", timeout=120)
        assert r.returncode == 1 and r.stdout == "", (r.returncode, r.stdout, r.stderr[-800:])
        assert "kept the previous report" in r.stderr, r.stderr
        assert read(p) == before, "the failed rebuild must leave the good report alone"
        r = run("--html", p, "--no-open", "--max-age", "10")       # reading needs no lock
        assert r.returncode == 0 and kind(r) == "fresh", r.stderr


def ec02_a_killed_run_leaves_the_lock_free_and_the_page_whole():
    """A real run is held mid-build by a real lock on the usage index (its catch-up waits
    for that lock), killed at once (hostprocs.kill), and the next run still gets the report
    lock."""
    shared_world()
    p = out_path()
    cmd = [sys.executable, PERF, "--html", p, "--no-open", "--max-age", "10", "--wait", "0"]
    index_lock = Held(ENV["IGORLM_USAGE_INDEX"])
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                            env=clean_env())
    try:
        deadline = time.monotonic() + 60
        while not os.path.exists(p) and time.monotonic() < deadline:
            time.sleep(0.005)
        assert os.path.exists(p), "the run never wrote its progress page"
        time.sleep(0.3)
        assert proc.poll() is None, "the run must still be blocked on the index lock"
        r = run("--html", p, "--no-open", "--wait", "0")
        assert r.returncode == 3 and kind(r) == "busy", (r.returncode, r.stderr[-800:])
        hostprocs.kill(proc.pid)
    finally:
        proc.kill()
        proc.communicate()
        index_lock.release()
    text = read(p)
    assert text.rstrip().endswith("</html>") and not STAMP.search(text), \
        "a kill leaves the whole progress page, not half a page and not a report"
    r = run("--html", p, "--no-open", "--wait", "0", "--max-age", "10")
    assert r.returncode == 0 and kind(r) == "built", \
        "the kernel released the lock with the process: " + r.stderr[-500:]
    assert stamp_of(p) and read(p).rstrip().endswith("</html>")


def m2_a_lock_file_this_user_cannot_open_is_a_failure_not_busy():
    """Gate M2: a `PATH.lock` that statefile.state_lock cannot open for append is a real
    failure (exit 1, naming the file and the fix), never "busy" (exit 3): the service treats 3
    as success, so a root-owned lock file left by a sudo run would otherwise hide a report that
    never refreshes. Real reproductions, no doubles: a read-only lock file (mode 0444, which
    a user who is not root cannot open for writing, whoever owns it; on Windows the same
    chmod sets the read-only flag) and a directory sitting where the lock file goes."""
    shared_world()
    p = out_path()
    build(p)
    before = read(p)
    lock = p + ".lock"
    os.chmod(lock, 0o444)                          # read-only, on Linux and on Windows
    try:
        open(lock, "a").close()
        refused = False                            # root opens it anyway: nothing to test
    except OSError:
        refused = True
    if refused:
        try:
            r = run("--html", p, "--no-open", "--wait", "0", "--max-age", "0")
            assert r.returncode == 1 and r.stdout == "", (r.returncode, r.stdout, r.stderr[-800:])
            assert "cannot lock" in r.stderr and lock in r.stderr, r.stderr
            assert "remove it or chown it" in r.stderr, r.stderr
            assert "busy" not in r.stderr, r.stderr
            assert read(p) == before, "the good report stays"
            r = run("--html", p, "--no-open", "--wait", "0", "--progress")
            assert r.returncode == 1 and "error cannot lock" in r.stdout, (r.returncode, r.stdout)
            assert kind(run("--html", p, "--no-open", "--max-age", "10")) == "fresh", \
                "a fresh report needs no lock, so it is still served"
        finally:
            os.chmod(lock, 0o644)
    q = out_path()
    os.makedirs(q + ".lock")                       # works for root too
    r = run("--html", q, "--no-open", "--wait", "0")
    assert r.returncode == 1 and r.stdout == "", (r.returncode, r.stdout, r.stderr[-800:])
    assert "cannot lock" in r.stderr and q + ".lock" in r.stderr, r.stderr
    assert "remove it or chown it" in r.stderr and "busy" not in r.stderr, r.stderr
    # ...while a lock that is merely HELD, by a real process, is still busy (exit 3).
    shutil.rmtree(q + ".lock")
    held = Held(q)
    try:
        r = run("--html", q, "--no-open", "--wait", "0")
        assert r.returncode == 3 and kind(r) == "busy", (r.returncode, r.stderr[-500:])
    finally:
        held.release()


# ---- T-13, T-14: never replace a good report ------------------------------------------------
class Reader(threading.Thread):
    """Reads the page as fast as it can (1 ms apart), the way a dashboard might. A read that
    cannot open the file at all is no read: before the first page there is no file, and on
    Windows the file cannot be opened for the instant in which it is being replaced (a
    browser retries, and so does this). Every read that does happen is kept and judged."""

    def __init__(self, path):
        super().__init__()
        self.path, self.stop, self.reads = path, threading.Event(), []

    def run(self):
        while not self.stop.is_set():
            try:
                with open(self.path, "rb") as f:
                    self.reads.append(f.read().decode("utf-8"))
            except (FileNotFoundError, PermissionError):
                pass
            time.sleep(0.001)


def _slow_build(path, *extra, hold_s=1.0):
    """A build kept busy for about `hold_s`: its usage-index catch-up waits for a real flock
    this process lets go of after that long. Returns the pages a Reader saw meanwhile."""
    reader, index_lock = Reader(path), Held(ENV["IGORLM_USAGE_INDEX"])
    timer = threading.Timer(hold_s, index_lock.release)
    reader.start()
    timer.start()
    try:
        build(path, *extra)
        time.sleep(0.1)
    finally:
        timer.cancel()
        index_lock.release()
        reader.stop.set()
        reader.join()
    return reader.reads


def _check_reads(reads, first_build):
    assert len(reads) >= 20, len(reads)
    seen_stamped = False
    for i, text in enumerate(reads):
        assert text.startswith("<!doctype html>") and text.rstrip().endswith("</html>"), \
            (i, text[:60], text[-80:])
        if STAMP.search(text):
            seen_stamped = True
        elif seen_stamped:
            raise AssertionError(f"read {i}: a stamped report was replaced by an unstamped page")
    assert seen_stamped, "the finished report must be what the last reads see"


def t13_readers_always_see_a_whole_page_and_a_good_report_stays():
    shared_world()
    p = out_path()
    reads = _slow_build(p)                          # a first build: progress pages, then the report
    _check_reads(reads, first_build=True)
    assert any('http-equiv="refresh"' in t for t in reads), \
        "a first run still shows the self-refreshing progress page"
    assert STAMP.search(reads[-1]), "the last read is the finished report"
    reads = _slow_build(p, "--max-age", "0")        # a forced rebuild of a good report
    _check_reads(reads, first_build=False)
    assert all(STAMP.search(t) for t in reads), "no progress page may replace the report"


def t14_may_replace_truth_table():
    d = os.path.join(SAFE, "out", "mayreplace")
    stamped, plain, missing = (os.path.join(d, n)
                               for n in ("stamped.html", "plain.html", "no.html"))
    write(stamped, "<html></html>\n" + perf.stamp_for(30, "a" * 40) + "\n")
    write(plain, pr.error_page("boom", "x"))
    os.makedirs(os.path.join(d, "dir.html"))
    for unattended in (False, True):
        assert perf._may_replace(plain, unattended) is True
        assert perf._may_replace(missing, unattended) is True
        assert perf._may_replace(os.path.join(d, "dir.html"), unattended) is True
        assert perf._may_replace(stamped, unattended) is (not unattended), unattended
    # The third call site: the page an all-sections-failed run would write. `ok` is a real
    # gather() of the shared world; `failed` is the same data with every section an error.
    shared_world()
    run_, scan, idx = perf.refresh()
    ok = perf.gather(days=30, run=run_, scan=scan, eff_idx=idx)
    failed = dict(ok, **{name: {"error": "RuntimeError: x"} for name, _ in perf.SECTIONS})
    assert perf._all_failed(failed) and not perf._all_failed(ok)
    for path, unattended, has_page in ((stamped, True, False), (stamped, False, True),
                                       (plain, True, True), (missing, True, True)):
        page = perf._final_page(failed, path, unattended, 30, "a" * 40)
        assert (page is not None) is has_page, (path, unattended)
        if page is not None:
            assert STAMP.search(page) is None, "an all-failed page is never a stamped report"
    page = perf._final_page(ok, stamped, True, 30, "a" * 40)
    assert page is not None and STAMP.search(page), "a good report is stamped and replaces"
    assert page.rstrip().endswith("</html>") and perf.read_stamp(write(missing, page)) == (
        "30", "a" * 40)


# ---- T-20: the README's dashboard command ------------------------------------------------
def t20_the_readme_dashboard_command_works_as_written():
    shared_world()
    text = read(README)
    head = "### Headless hosts: refreshing the Performance report"
    assert head in text, "the README section is missing"
    section = text[text.index(head):]
    section = section[:section.index("\n## ")] if "\n## " in section else section
    cmds = [ln for ln in section.splitlines()
            if ln.startswith("/home/USER/.local/bin/igorlmctl performance --html --no-open "
                             "--max-age 10")]
    assert cmds, "the section must show the dashboard command"
    ctl = hosttools.slashed(CTL)                    # as a shell is given a path
    line = cmds[0].replace("/home/USER/.local/bin/igorlmctl", ctl)
    assert ctl in line, line
    home = os.path.join(SAFE, "readme-home")
    os.makedirs(home)
    # the home, by every variable that names it on this system (Python on Windows reads
    # USERPROFILE)
    env = clean_env({"HOME": home, **({"USERPROFILE": home} if "USERPROFILE" in os.environ
                                      else {})})
    r = subprocess.run([hosttools.bash(), "-c", line], capture_output=True, text=True,
                       encoding="utf-8", timeout=300, env=env)
    assert r.returncode == 0, r.stderr[-1500:]
    path = r.stdout.strip()
    want = os.path.join(home, ".local", "state", "igorlm", "performance-report.html")
    assert path == want and stamp_of(path), (path, want)
    for term in ("exit", "3", "--max-age", "--wait", "IGORLM_REPORT_TIMER", "mask",
                 "igorlm-report.timer", "headless", "journalctl"):
        assert term in section, f"the README section never mentions {term!r}"


def t21_igorlmctl_documents_the_new_surface():
    r = subprocess.run(ctl_fixture.argv(ROOT, "--help"), capture_output=True, text=True,
                       encoding="utf-8", timeout=60)
    for term in ("headless", "--max-age", "--wait"):
        assert term in r.stdout, f"igorlmctl --help never mentions {term}"


TESTS = [t01_a_fresh_report_is_not_rebuilt, t02_an_old_report_is_rebuilt,
         t03_another_window_or_other_code_is_a_miss,
         t04_a_progress_or_error_page_is_not_a_report, ec01_a_report_from_the_future_is_stale,
         ec03_a_directory_as_the_path_fails_without_hanging,
         t05_bad_arguments_are_usage_errors_that_write_nothing, t06_html_and_json_in_one_run,
         t101_html_writes_the_json_dict_beside_the_report,
         t101_a_run_that_keeps_the_old_report_keeps_its_data_too,
         t07_stdout_is_one_absolute_path_or_the_progress_lines,
         t08_no_browser_on_a_headless_host_and_one_on_a_desktop,
         t08b_the_environment_rule_decides_a_real_run_where_the_system_has_no_session_fact,
         t09_the_python_rule_and_the_shell_rule_agree,
         t09b_the_switch_then_the_systems_own_answer_then_the_environment,
         t10_a_held_lock_is_busy_and_exits_3,
         t11_a_waiting_run_starts_after_the_holder_lets_go, t12_two_simultaneous_runs_build_once,
         t15_an_unwritable_directory_is_a_failure_not_busy,
         ec02_a_killed_run_leaves_the_lock_free_and_the_page_whole,
         m2_a_lock_file_this_user_cannot_open_is_a_failure_not_busy,
         t13_readers_always_see_a_whole_page_and_a_good_report_stays, t14_may_replace_truth_table,
         t20_the_readme_dashboard_command_works_as_written,
         t21_igorlmctl_documents_the_new_surface]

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
