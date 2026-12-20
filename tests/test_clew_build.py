#!/usr/bin/env python3
"""Tests for the daemon side of feature_clew_index_build (IgorLM may build a clew index).

Phase 1: clew DETECTION (T-01, FR-1), the SPAWN RULE as a pure function (T-10, FR-10) and
doctor's doxygen line (P1-B, FR-15). The eligibility rule, the doxygen preflight, index
health and the refresh-reply reader are pinned in tests/test_clew_state.py, which runs on
the system python3; this suite imports igorlm/server.py and needs the venv.

Phase 2: the BUILD JOB (Tasks 2.1-2.5): the one job launcher, the spawn guard with its one
build call site, the child's inputs (T-25), the build-session tool rule (T-26), the
process-tree stop (T-27, T-28) and the job body with its repair path, driven through
`server._build_start` and `server._build_cancel`.

Phase 3: the `clew_build` TOOL and the one entry check of the query tools (Tasks 3.1, 3.2):
T-11..T-13, T-17, T-29, T-30, EC-05, EC-06, TM-04, TM-05, TM-09, TM-10, TM-14, TM-15,
TM-17, EC-07, EC-09, EC-10, EC-12, EC-14, and the two LOW findings of the Phase 2 gate (N2,
N3). The tool is called as Claude calls it, `server.clew_build(...)`. Phase 4: the doctrine
budget (T-16), SC-5 and the docstrings. The schema golden (T-15) is in
tests/test_tool_schemas.py. After the 2026-11-16 live run: the leftover report of D-B13
(db13a, db13b, and tm16b's wording), where a `clew.db.<pid>.tmp` is said to accumulate and
doxygen's sqlite is named by its real path and size.

STAND-INS, each approved by the user (RULE 5). Nothing else in this file replaces
behaviour: the fixtures only point module attributes at temp directories.
  - Double B1, the scripted build session installed as `server._ClewSession`: approved
    2026-11-16 for TM-01..TM-11 and EC-07..EC-11; re-approved the same day with B1-a..B1-e
    (JSON refresh body, the `repair` argument, `survivors`, a registry write on a force
    refresh, and TM-12..TM-17, EC-12..EC-14).
  - B2, a "doxygen" shell script that prints GENERATE_SQLITE3 and exits 0: approved
    2026-11-16 (second set of decisions). It is `server.DOXYGEN` in every B1 test and in
    the doctor-line test of P1-B.
  - The fail-if-called stand-in for `server._chat` and `server._chat_turn` (TM-11):
    approved 2026-11-16.

  - The `git` on the build tests' narrowed PATH (`_world`): a program that starts the real
    git with its own arguments (tests/standin.py). It was a link to the real git while
    IgorLM was Linux-only; a link needs a privilege on Windows, and Git for Windows does
    not run through one. The real git still counts the files.

Everything else is real: temp directories that lie in no repository (tests/unenclosed.py:
the system temp directory, unless a checkout encloses it), a real `git init` inside them, a
temp HOME, a temp PATH holding a real executable file named `clew-mcp` (as this system names
a program) that is never run, a temp CLEW_STATE_HOME holding its own targets.json and an
empty clew.db, and a temp ledger directory. T-27 and T-28 start real `sh` and `sleep` processes and signal only those. No
clew-mcp and no doxygen build is ever started, nothing under ~/.local/state/clew is read
or written, and no model, balancer or live daemon is contacted.

Run: .venv/bin/python tests/test_clew_build.py
"""
import ast
import contextlib
import copy
import inspect
import io
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import threading
import time
import types

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

LOCAL_ONLY_CONFIG = """
[engine.local]
url = "http://127.0.0.1:1234"
model = "test-local-model"
context_budget = 8192
"""

# Both are set BEFORE the import: server.py loads backends at module level, and nothing
# here may read the host's backends.toml or the real clew state home (NFR-4).
_BOOT = tempfile.TemporaryDirectory(prefix="igorlm-clew-build-")
with open(os.path.join(_BOOT.name, "backends.toml"), "w") as _f:
    _f.write(LOCAL_ONLY_CONFIG)
os.environ["IGORLM_BACKENDS"] = os.path.join(_BOOT.name, "backends.toml")
os.environ["CLEW_STATE_HOME"] = os.path.join(_BOOT.name, "clew-state")
# A program that exists on every system and that this user may start. It only marks clew as
# "detected" (os.access); it is never run as clew. (/bin/sh while IgorLM was Linux-only.)
AN_EXECUTABLE = sys.executable
os.environ["IGORLM_CLEW_MCP"] = AN_EXECUTABLE   # exists + executable, never run
from igorlm import clew_state, server  # noqa: E402
from igorlm.hostos import procs as hostprocs  # noqa: E402
from igorlm.hostos import tools as hosttools  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from clew_install import installed_clew_here  # noqa: E402
import standin  # noqa: E402  (stand-in programs both systems can start)
import unenclosed  # noqa: E402  (a temp directory that lies in no repository)

GIT = shutil.which("git") or "git"       # resolved before any test narrows PATH
# The `git` a narrowed PATH holds: the real git, started with the same arguments.
GIT_PROGRAM = ("import subprocess, sys\n"
               f"sys.exit(subprocess.call([{GIT!r}] + sys.argv[1:]))\n")
_GIT_ID = ("-c", "user.name=igorlm-test", "-c", "user.email=test@example.invalid",
           "-c", "init.defaultBranch=main", "-c", "commit.gpgsign=false")


@contextlib.contextmanager
def _env(**values):
    """Set (or, with None, unset) environment variables; restore them on exit."""
    saved = {k: os.environ.get(k) for k in values}
    try:
        for k, v in values.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        yield
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


@contextlib.contextmanager
def _sandbox():
    """A temp directory (realpath'd) that lies in no repository, holding a temp HOME, an
    empty temp PATH directory and an empty clew state home; the clew switches are unset.
    Yields the directory."""
    with unenclosed.tempdir() as tmp:
        d = os.path.realpath(tmp)
        for name in ("home", "bin", "clew-state"):
            os.makedirs(os.path.join(d, name))
        with _env(HOME=os.path.join(d, "home"), USERPROFILE=os.path.join(d, "home"),
                  PATH=os.path.join(d, "bin"),
                  CLEW_STATE_HOME=os.path.join(d, "clew-state"),
                  IGORLM_CLEW_MCP=None, IGORLM_CLEW_BUILD=None,
                  IGORLM_CLEW_BUILD_MAX_FILES=None):
            yield d


def _executable(*parts):
    """A real executable file, named as this system names a program (`clew-mcp.exe` on
    Windows). It is only ever looked at (os.access), never run."""
    path = os.path.join(*parts[:-1], hosttools.exe_name(parts[-1]))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write("#!/bin/sh\nexit 0\n")
    os.chmod(path, os.stat(path).st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return path


def _git_repo(parent, name):
    """A real git repository with one staged file, inside the sandbox."""
    root = os.path.join(parent, name)
    os.makedirs(root)
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env.update(GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_NOSYSTEM="1", PATH=os.defpath)
    with open(os.path.join(root, "a.py"), "w") as f:
        f.write("x = 1\n")
    for args in (("init", "-q"), ("add", "-A")):
        subprocess.run((GIT,) + _GIT_ID + args, cwd=root, env=env, check=True,
                       stdin=subprocess.DEVNULL, capture_output=True)
    return root


def _register_built(root):
    """Register `root` in the sandbox's clew registry with a real, empty clew.db."""
    home = clew_state.state_home()
    db = os.path.join(home, "targets", "proj-abc123", "clew.db")
    os.makedirs(os.path.dirname(db))
    open(db, "w").close()
    with open(os.path.join(home, "targets.json"), "w") as f:
        json.dump({"proj-abc123": {"db_path": db, "repo_path": root,
                                   "slug": "proj-abc123"}}, f)


@contextlib.contextmanager
def _clew_mcp(path):
    """server.CLEW_MCP assigned for one test, as the other suites assign it."""
    saved = server.CLEW_MCP
    server.CLEW_MCP = path
    try:
        yield
    finally:
        server.CLEW_MCP = saved


# ---- T-01 (FR-1): detection order ----------------------------------------------------
def t01a_the_override_wins_over_the_default_and_path():
    with _sandbox() as d:
        _executable(d, "home", ".local", "bin", "clew-mcp")
        _executable(d, "bin", "clew-mcp")
        mine = _executable(d, "elsewhere", "my-clew")
        with _env(IGORLM_CLEW_MCP=mine):
            found = server._clew_find()
        gone = os.path.join(d, "elsewhere", "not-there")
        with _env(IGORLM_CLEW_MCP=gone):
            unresolved = server._clew_find()
            with _clew_mcp(unresolved):
                detected = server._clew_available()
    assert found == mine, found
    # An override that does not resolve is NOT replaced by a fallback: as before, the
    # user's explicit path is the one that is reported missing.
    assert unresolved == gone and detected is False, (unresolved, detected)


def t01b_the_default_path_wins_over_path():
    with _sandbox() as d:
        default = _executable(d, "home", ".local", "bin", "clew-mcp")
        _executable(d, "bin", "clew-mcp")
        found = server._clew_find()
    assert found == default, found


def t01c_path_is_the_fallback_when_the_default_is_absent():
    with _sandbox() as d:
        on_path = _executable(d, "bin", "clew-mcp")
        found = server._clew_find()
        with _clew_mcp(found):
            detected = server._clew_available()
    assert found == on_path, found
    assert detected is True


def t01d_nothing_found_is_not_detected_and_says_where_it_looked():
    with _sandbox() as d:
        found = server._clew_find()
        with _clew_mcp(found):
            detected, message = server._clew_available(), server._clew_missing()
    assert found == os.path.join(d, "home", ".local", "bin",
                                 hosttools.exe_name("clew-mcp")), found
    assert detected is False
    assert message.startswith("IGORLM ERROR: clew-mcp not found at " + found), message
    for searched in ("IGORLM_CLEW_MCP", ".local", "PATH", "pipx install clew-trace"):
        assert searched in message, (searched, message)


def t01e_one_function_decides_for_an_assigned_clew_mcp():
    """`server.CLEW_MCP` stays a module attribute the suites assign."""
    with _sandbox() as d:
        with _clew_mcp(AN_EXECUTABLE):
            present = server._clew_available()
        with _clew_mcp(os.path.join(d, "no-clew-mcp")):
            absent = server._clew_available()
        with _clew_mcp(""):
            empty = server._clew_available()
    assert (present, absent, empty) == (True, False, False), (present, absent, empty)


def t01f_the_hand_written_checks_are_gone():
    """FR-1: the three `os.access(CLEW_MCP, …)` sites became one, and that one asks the
    host layer (hosttools.is_program: os.access says "executable" of every file on
    Windows)."""
    with open(server.__file__, encoding="utf-8") as f:
        src = f.read()
    assert src.count("hosttools.is_program(CLEW_MCP)") == 1 and "os.access(CLEW_MCP" not in src, \
        (src.count("hosttools.is_program(CLEW_MCP)"), src.count("os.access(CLEW_MCP"))
    assert src.count("clew-mcp not found at") == 1, src.count("clew-mcp not found at")


# ---- T-10 (FR-10): the spawn rule, as a pure function --------------------------------
def t10a_a_query_session_needs_an_indexed_root():
    with _sandbox() as d:
        root = _git_repo(d, "proj")
        refused = server._spawn_refusal(root, for_build=False)
        _register_built(root)
        allowed = server._spawn_refusal(root, for_build=False)
    assert "not indexed" in refused, refused
    assert allowed == "", allowed


def t10b_a_build_session_needs_an_eligible_unindexed_root():
    with _sandbox() as d:
        root = _git_repo(d, "proj")
        plain = os.path.join(d, "plain")
        os.makedirs(plain)
        eligible = server._spawn_refusal(root, for_build=True)
        ineligible = server._spawn_refusal(plain, for_build=True)
        home = server._spawn_refusal(os.path.join(d, "home"), for_build=True)
        _register_built(root)
        indexed = server._spawn_refusal(root, for_build=True)
    assert eligible == "", eligible
    assert "not a repository root" in ineligible, ineligible
    assert "home directory" in home, home
    assert "already indexed" in indexed, indexed


def t10c_a_build_session_is_keyed_by_the_repository_root_itself():
    """A path inside an eligible repo is not a root to spawn `clew-mcp --repo` on."""
    with _sandbox() as d:
        root = _git_repo(d, "proj")
        sub = os.path.join(root, "pkg")
        os.makedirs(sub)
        refused = server._spawn_refusal(sub, for_build=True)
    assert refused and root in refused, refused


def t10d_the_switch_refuses_every_build_session():
    """FR-13: IGORLM_CLEW_BUILD=never."""
    with _sandbox() as d:
        root = _git_repo(d, "proj")
        with _env(IGORLM_CLEW_BUILD="never"):
            build = server._spawn_refusal(root, for_build=True)
            query = server._spawn_refusal(root, for_build=False)
    assert "IGORLM_CLEW_BUILD=never" in build, build
    assert "not indexed" in query and "clew_build" not in query, query


# ---- P1-B (FR-15): server.DOXYGEN and doctor's doxygen line ---------------------------
def _fake_doxygen(directory, name="doxygen", prints="GENERATE_SQLITE3 = NO"):
    """Stand-in B2 (approved by the user 2026-11-16): a "doxygen" program that prints
    one line containing GENERATE_SQLITE3 and exits 0. It builds nothing. (Installed by
    tests/standin.py so that Linux and Windows both start it by path; it was a shell script
    while IgorLM was Linux-only.)"""
    return standin.program(directory, name, f"print({prints!r})\n")


@contextlib.contextmanager
def _doxygen(path):
    """server.DOXYGEN assigned for one test, as CLEW_MCP is."""
    saved = server.DOXYGEN
    server.DOXYGEN = path
    try:
        yield
    finally:
        server.DOXYGEN = saved


def p1b_doxygen_is_an_assignable_module_attribute():
    assert server.DOXYGEN == "doxygen", server.DOXYGEN


def p1b_doctor_prints_a_doxygen_line_only_when_clew_is_detected():
    with _sandbox() as d:
        good = _fake_doxygen(d)
        with _clew_mcp(AN_EXECUTABLE):
            with _doxygen(good):
                ready = server._doctor_clew_lines()
            with _doxygen(os.path.join(d, "no-doxygen")):
                missing = server._doctor_clew_lines()
            with _doxygen(_fake_doxygen(d, "echo-only", prints="-g -")):     # as /bin/echo
                no_tag = server._doctor_clew_lines()
        with _clew_mcp(os.path.join(d, "no-clew-mcp")), _doxygen(good):
            absent = server._doctor_clew_lines()
    assert len(ready) == 2 and ready[0].startswith("clew       : available"), ready
    assert ready[1] == f"doxygen    : ok ({good})", ready
    assert len(missing) == 2 and missing[1].startswith("doxygen    : MISSING"), missing
    for needed in ("clew_build cannot build an index", "sudo apt install doxygen",
                   "GENERATE_SQLITE3"):
        assert needed in missing[1], (needed, missing[1])
    assert no_tag[1].startswith("doxygen    : UNUSABLE"), no_tag
    assert "GENERATE_SQLITE3" in no_tag[1], no_tag
    assert len(absent) == 1 and absent[0].startswith("clew       : not installed"), absent


# ======================================================================================
# Phase 2: the build job (Tasks 2.1-2.5). These tests drive the job through its own
# entry points: server._build_start, server._build_cancel and the job record. What a
# caller is TOLD is asserted on the record's `detail`, which is the text the tool shows
# (the Phase 3 tests below call the tool itself).
# ======================================================================================
REAL_SESSION = server._ClewSession       # kept: the fixture below replaces the attribute
# The interpreter itself, not a venv's launcher: on Windows a venv's python.exe starts the
# real interpreter as a child, which would add a process to every tree counted below.
PYTHON = getattr(sys, "_base_executable", None) or sys.executable
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SLEEPER = [PYTHON, "-c", "import time; time.sleep(300)"]
# A parent that starts two sleeping children and waits: one the head of its own group (as
# clew starts doxygen: hostprocs.group_kwargs, a new session on Linux) and one in the
# parent's own group (as clew starts its parse workers).
TREE_PARENT = (
    "import subprocess, sys, time; sys.path.insert(0, sys.argv[1]); "
    "from igorlm.hostos import procs; "
    "quiet = dict(stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL); "
    "sleeper = [sys.executable, '-c', 'import time; time.sleep(300)']; "
    "subprocess.Popen(sleeper, **quiet, **procs.group_kwargs()); "
    "subprocess.Popen(sleeper, **quiet); time.sleep(300)")

HEALTHY_STATUS = {
    "exists": True, "build_version": 7, "expected_build_version": 7, "stale": False,
    "source_changed_files": 0,
    "code": {"package_version": "1.3.0", "matches_source": True},
    "scope": {"files_in_scope": "131"}, "coverage": {"indexed_files": "117"},
    "refresh": {"duration_ms": "5464"}, "diagnostics": {"doxygen": "ran"}}
EMPTY_STATUS = dict(HEALTHY_STATUS, coverage={"indexed_files": "0"},
                    diagnostics={"doxygen": "failed"}, staleness=[{"axis": "partial"}])
PARTIAL_STATUS = dict(HEALTHY_STATUS, staleness=[{"axis": "partial"}])


def _reply(**kw):
    """A refresh reply as clew-trace 1.3.0 sends it: a JSON TEXT body (B1-a)."""
    reply = {"ok": True, "built": True, "status": HEALTHY_STATUS,
             "tools": ["index", "propose_declaration", "dossier", "search"],
             "duration_ms": 5512, "target": "/tmp/proj", "action": "refresh"}
    reply.update(kw)
    return json.dumps(reply)


def _register(root, built=True):
    """Write `root` into the sandbox's clew registry, with an empty clew.db if `built`."""
    home = clew_state.state_home()
    db = os.path.join(home, "targets", "proj-abc123", "clew.db")
    os.makedirs(os.path.dirname(db), exist_ok=True)
    if built:
        open(db, "w").close()
    with open(os.path.join(home, "targets.json"), "w") as f:
        json.dump({"proj-abc123": {"db_path": db, "repo_path": root,
                                   "slug": "proj-abc123"}}, f)


class _B1Session:
    """One scripted session of double B1. It never starts a process."""

    def __init__(self, factory, root):
        self.factory, self.root = factory, root
        self.calls, self.closes = [], []
        self.survivors = factory.survivors          # B1-c: read after close(cancel=True)
        self._cancelled = threading.Event()

    def __enter__(self):
        if self.factory.open_error is not None:
            raise self.factory.open_error
        return self

    def __exit__(self, *exc):
        self.close()
        return False

    def close(self, cancel=False):
        self.closes.append(cancel)
        if cancel:
            self._cancelled.set()

    def call(self, tool, args, timeout=None):
        f = self.factory
        self.calls.append((tool, copy.deepcopy(args)))
        if tool == "index" and args.get("action") == "status":
            if isinstance(f.status, Exception):          # TM-14: the status call raises
                raise f.status
            return tool, f.status, False
        f.entered.set()
        while f.block is not None and not f.block.wait(0.01):
            if self._cancelled.is_set():
                raise server.ClewSessionDead("scripted: the session was cancelled")
        if f.raises is not None:
            raise f.raises
        if f.write:
            _register(self.root, built=f.write == "built")
        text, is_error = f.refresh
        return tool, text, is_error


class B1:
    """Double B1, the "scripted build session": installed as `server._ClewSession`.

    APPROVED by the user on 2026-11-16 for TM-01..TM-11 and EC-07..EC-11, and re-approved
    the same day (second set of decisions) with B1-a..B1-e: the refresh answer is a JSON
    text body with is_error=False (B1-a); it records `repair` next to (root, for_build)
    (B1-b); it carries a scriptable `survivors` list (B1-c); its scripted "build" may
    write the registry on a force refresh of an indexed root (B1-d); and it serves
    TM-12..TM-17 and EC-12..EC-14 (B1-e).

    It records (root, for_build, repair) per open and every call(tool, args); answers
    `index refresh` and `index status` from the script; can hold the refresh on a
    threading.Event; can, as the scripted "build", write a registry entry and an empty
    clew.db into the test's temp CLEW_STATE_HOME; can raise ClewSessionDead or
    ClewCallTimeout; and counts close(cancel=…). It never starts a process.
    """

    def __init__(self, refresh=None, raises=None, open_error=None, block=False,
                 write=None, status=None, survivors=()):
        self.refresh = refresh if refresh is not None else (_reply(), False)
        self.raises, self.open_error, self.write = raises, open_error, write
        self.block = threading.Event() if block else None
        self.status = status if status is not None else json.dumps(HEALTHY_STATUS)
        self.survivors = None if survivors is None else list(survivors)
        self.entered = threading.Event()             # a refresh call has begun
        self.opens, self.sessions = [], []

    def __call__(self, root, open_timeout=60, for_build=False, repair=False):
        self.opens.append((root, for_build, repair))
        self.sessions.append(_B1Session(self, root))
        return self.sessions[-1]

    def release(self):
        if self.block is not None:
            self.block.set()


@contextlib.contextmanager
def _world(real_session=False, **script):
    """The sandbox plus everything a build job touches, all temporary: the ledger and
    transcript directory, B1 as `server._ClewSession` (the real class when
    `real_session`), stand-in B2 as `server.DOXYGEN`, an empty job table and one
    eligible git repository. The sandbox's PATH holds one program, `git`, which the size
    rule counts files with: it starts the real git with the same arguments (see STAND-INS
    in the module docstring)."""
    with _sandbox() as d:
        standin.program(os.path.join(d, "bin"), "git", GIT_PROGRAM)
        saved = (server._ClewSession, server.LEDGER_DIR, server.LEDGER, server.DOXYGEN,
                 server.CLEW_MCP, dict(server._clew_jobs))
        b1 = B1(**script)
        server._ClewSession = REAL_SESSION if real_session else b1
        server.LEDGER_DIR = os.path.join(d, "state")
        server.LEDGER = os.path.join(server.LEDGER_DIR, "ledger.jsonl")
        server.DOXYGEN = _fake_doxygen(d)
        server.CLEW_MCP = AN_EXECUTABLE                # exists + executable, never run
        server._clew_jobs.clear()
        world = types.SimpleNamespace(d=d, b1=b1, root=_git_repo(d, "proj"))
        try:
            yield world
        finally:
            b1.release()
            for job in list(server._clew_jobs.values()):
                job["thread"].join(10)
            (server._ClewSession, server.LEDGER_DIR, server.LEDGER, server.DOXYGEN,
             server.CLEW_MCP) = saved[:5]
            server._clew_jobs.clear()
            server._clew_jobs.update(saved[5])


def _facts(root):
    """What the tool will hand the job for its transcript (Phase 3 does this)."""
    return {"eligibility": clew_state.build_eligible(root)._asdict(),
            "doxygen": clew_state.doxygen_ready(server.DOXYGEN)._asdict()}


def _run(world, root=None, **kw):
    """Start a build job and wait for its end; (job, how)."""
    job, how = server._build_start(root or world.root, **kw)
    job["thread"].join(15)
    assert not job["thread"].is_alive(), "the build job did not end"
    return job, how


def _rows():
    if not os.path.exists(server.LEDGER):
        return []
    with open(server.LEDGER) as f:
        return [json.loads(line) for line in f if line.strip()]


def _transcript(job):
    with open(job["transcript"]) as f:
        return json.load(f)


# ---- Task 2.1: the one job launcher ---------------------------------------------------
def sj1_one_live_job_per_root_and_a_dead_one_is_replaced():
    """Task 2.1: the refresh's own rule, now in one helper. No stand-in: `run` is a real
    function that waits on an Event."""
    gate, ran = threading.Event(), []

    def run(job):
        ran.append(job)
        gate.wait(10)
        job["state"] = "done"

    with _world() as w:
        first, how1 = server._clew_start_job(w.root, "refresh", run, detail="2 changed")
        again, how2 = server._clew_start_job(w.root, "refresh", run)
        name = first["thread"].name
        gate.set()
        first["thread"].join(10)
        third, how3 = server._clew_start_job(w.root, "refresh", run)
        third["thread"].join(10)
        table = server._clew_jobs.get(w.root)
    assert (how1, how2, how3) == ("started", "joined", "started"), (how1, how2, how3)
    assert again is first and third is not first and table is third
    assert name == "igorlm-clew-refresh", name
    assert first["kind"] == "refresh" and first["root"] == w.root, first
    assert first["detail"] == "2 changed" and isinstance(first["ts"], float), first
    assert ran == [first, third]


def sj2_one_build_at_a_time_in_the_daemon():
    """FR-5: a second BUILD for another root is refused and names the one building; a
    refresh is never refused by a build, nor a build by a refresh of another root."""
    gate = threading.Event()

    def run(job):
        gate.wait(10)

    with _world() as w:
        other = _git_repo(w.d, "other")
        third = _git_repo(w.d, "third")
        build, how1 = server._clew_start_job(w.root, "build", run)
        busy, how2 = server._clew_start_job(other, "build", run)
        refresh, how3 = server._clew_start_job(other, "refresh", run)
        gate.set()
        build["thread"].join(10)
        refresh["thread"].join(10)
        gate.clear()
        refresh2, _ = server._clew_start_job(other, "refresh", run)
        after, how4 = server._clew_start_job(third, "build", run)
        gate.set()
    assert (how1, how2, how3, how4) == ("started", "busy", "started", "started")
    assert busy is build and busy["root"] == w.root
    assert refresh is not build and refresh2 is not refresh and after is not build


# ---- T-10, Task 2.2: the spawn rule with `repair`, and its one build call site --------
def t10e_a_repair_session_needs_an_indexed_root():
    with _sandbox() as d:
        root = _git_repo(d, "proj")
        unindexed = server._spawn_refusal(root, for_build=True, repair=True)
        _register(root)
        indexed = server._spawn_refusal(root, for_build=True, repair=True)
        first_build = server._spawn_refusal(root, for_build=True)
        sub = os.path.join(root, "pkg")
        os.makedirs(sub)
        inside = server._spawn_refusal(sub, for_build=True, repair=True)
        query = server._spawn_refusal(root, for_build=False, repair=True)
        with _env(IGORLM_CLEW_BUILD="never"):
            switched_off = server._spawn_refusal(root, for_build=True, repair=True)
    assert "not indexed" in unindexed, unindexed
    assert indexed == "", indexed
    assert "already indexed" in first_build, first_build      # the Phase 1 rule, unchanged
    assert inside and root in inside, inside
    assert query == "", query
    assert "IGORLM_CLEW_BUILD=never" in switched_off, switched_off


def t10f_for_build_is_passed_at_exactly_one_call_site():
    """Task 2.2: only the build job may open a build session, and _clew_call never
    gains the parameter. Read from the syntax tree, so a mention in a comment or a
    docstring neither counts nor hides a call."""
    with open(server.__file__) as f:
        tree = ast.parse(f.read())
    sites = []
    for func in ast.walk(tree):
        if not isinstance(func, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            continue
        for node in ast.walk(func):
            if isinstance(node, ast.Call) and any(k.arg == "for_build"
                                                  for k in node.keywords):
                sites.append((getattr(func, "name", "<lambda>"), node.lineno))
    module_level = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
                    and any(k.arg == "for_build" for k in n.keywords)]
    assert len(module_level) == 1, [n.lineno for n in module_level]
    opens = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
             and getattr(n.func, "id", "") == "_ClewSession"]
    assert len(opens) >= 4 and all(len(n.args) == 1 for n in opens), [
        (n.lineno, len(n.args)) for n in opens]       # for_build cannot slip in by position
    assert {name for name, _ in sites} == {"_build_run"}, sites
    assert list(inspect.signature(server._clew_call).parameters) == [
        "root", "calls", "timeout"]


def tm09a_no_query_session_while_a_build_runs_for_the_root():
    """FR-10 (Task 2.2; B1 holds the build in `running`): the guard itself refuses a
    query session for a root whose build job is running, and says so."""
    with _world(block=True, write="built") as w:
        job, _ = server._build_start(w.root)
        assert w.b1.entered.wait(10)
        refusal = server._spawn_refusal(w.root, for_build=False)
        spelled = server._spawn_refusal(w.root + os.sep, for_build=False)
        raised = ""
        try:
            REAL_SESSION(w.root).__enter__()            # refused before any spawn
        except server.ClewNotIndexed as e:
            raised = str(e)
        w.b1.release()
        job["thread"].join(10)
        after = server._spawn_refusal(w.root, for_build=False)
    for text in (refusal, spelled, raised):
        assert "building" in text and "retry shortly" in text, text
    assert re.search(r"\d+ s so far", refusal), refusal
    assert after == "", after
    assert w.b1.opens == [(w.root, True, False)], w.b1.opens


# ---- T-25 (FR-18): the child's inputs -------------------------------------------------
def t25_the_child_gets_repo_and_never_claude_project_dir():
    with _sandbox() as d:
        root = _git_repo(d, "proj")
        with _env(CLAUDE_PROJECT_DIR=os.path.join(d, "elsewhere"),
                  CLEW_REFRESH_INTERVAL="300"):
            args, env = server._clew_child_params(root, "tok123")
        state, path = clew_state.state_home(), os.environ["PATH"]
    assert args == ["--repo", root], args
    assert "CLAUDE_PROJECT_DIR" not in env, sorted(env)
    assert env["CLEW_REFRESH_INTERVAL"] == "0", env
    assert env["CLEW_STATE_HOME"] == state == os.path.join(d, "clew-state"), env
    assert env["IGORLM_CLEW_SESSION"] == "tok123" and env["PATH"] == path, env
    assert all(isinstance(k, str) and isinstance(v, str) for k, v in env.items())


# ---- T-26 (FR-10): what a build session may call --------------------------------------
def t26_a_build_session_sends_index_only():
    """A real, UNOPENED session: nothing is spawned, no loop exists."""
    with _sandbox() as d:
        root = _git_repo(d, "proj")
        sess = REAL_SESSION(root, for_build=True)
        refused = []
        for tool in ("search", "dossier", "propose_declaration"):
            try:
                sess.call(tool, {"query": "x"})
            except server.ClewToolRefused as e:
                refused.append(str(e))
        not_open = ""
        try:
            sess.call("index", {"action": "refresh"})
        except server.ClewSessionDead as e:
            not_open = str(e)
        query = REAL_SESSION(root)
        query_error = ""
        try:
            query.call("search", {"query": "x"})
        except server.ClewSessionDead as e:
            query_error = str(e)
    assert len(refused) == 3 and all("index" in r for r in refused), refused
    assert "not open" in not_open, not_open
    assert "not open" in query_error, query_error        # a query session is unchanged
    assert sess._thread is None and sess._loop is None and sess._pid is None
    assert not issubclass(server.ClewToolRefused, server.ClewSessionDead)


# ---- T-27, T-28 (FR-7, NFR-8): the process-tree stop ----------------------------------
# Real processes (this interpreter, asleep), started here and stopped here, on Linux and on
# Windows alike. Nothing else is signalled: every pid below is a child (or grandchild) of a
# Popen this test made.
def _alive(pid):
    return server._proc_start(pid) is not None


def _reap(procs, pids=()):
    """Test cleanup: kill only what this test started."""
    for pid in pids:
        hostprocs.end_group(pid, now=True)
    for proc in procs:
        try:
            proc.kill()
        except OSError:
            pass
        proc.wait(5)


def _leads_a_group(pid):
    """Whether `pid` leads its own session (Linux). Windows has no sessions to ask about:
    None."""
    return os.getsid(pid) == pid if hasattr(os, "getsid") else None


def _tree():
    """A parent in its own group, as the MCP SDK starts clew-mcp, with one sleeping child
    that leads a NEW group (as clew starts doxygen) and one in the parent's OWN group (as
    clew starts its parse workers). Returns (parent, listing) once both are listed."""
    parent = subprocess.Popen(
        [PYTHON, "-c", TREE_PARENT, ROOT_DIR],
        stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        **hostprocs.group_kwargs())
    deadline, listing = time.monotonic() + 10, []
    while time.monotonic() < deadline:
        listing = server._descendants(parent.pid) or []
        if len(listing) == 2 and any(_leads_a_group(p) is not False for p, _ in listing):
            break
        time.sleep(0.05)
    return parent, listing


def t27a_the_listed_tree_is_stopped_after_the_parent_is_gone():
    """FR-7 on real processes, on both systems: the two children are listed with their
    start times while the parent lives; killing the parent (as a cancel kills clew-mcp)
    stops neither; _stop_processes then stops both. Where the system has sessions (Linux)
    the two are also checked to be what they stand for: one leads its own session, the
    other is in the parent's group."""
    parent, listing = _tree()
    try:
        pids = [p for p, _ in listing]
        sessions = sorted(_leads_a_group(p) for p in pids) if hasattr(os, "getsid") else None
        groups = (sorted(os.getpgid(p) == parent.pid for p in pids)
                  if hasattr(os, "getpgid") else None)
        starts = [server._proc_start(p) for p in pids]
        parent.kill()                       # as a cancel kills clew-mcp: children orphaned
        parent.wait(5)
        orphaned = [_alive(p) for p in pids]
        survivors = server._stop_processes(listing)
        left = [p for p in pids if _alive(p)]
    finally:
        _reap([parent], [p for p, _ in listing])
    assert len(listing) == 2, listing
    assert sessions in (None, [False, True]), sessions      # doxygen-like: its own session
    assert groups in (None, [False, True]), groups          # worker-like: the parent's group
    assert [s for _, s in listing] == starts and all(starts), (listing, starts)
    assert orphaned == [True, True], orphaned       # killing the parent stopped nothing
    assert survivors == [] and left == [], (survivors, left)


def t27b_a_reused_pid_is_not_signalled():
    """NFR-8: a listed pid whose start time no longer matches is another process."""
    proc = subprocess.Popen(SLEEPER, stdin=subprocess.DEVNULL, **hostprocs.group_kwargs())
    deadline = time.monotonic() + 10
    while server._proc_start(proc.pid) is None and time.monotonic() < deadline:
        time.sleep(0.02)
    try:
        start = server._proc_start(proc.pid)
        wrong = [(proc.pid, start + 1)]
        would = server._stoppable(wrong)
        survivors = server._stop_processes(wrong)
        still = _alive(proc.pid)
        right = server._stoppable([(proc.pid, start)])
    finally:
        _reap([proc])
    assert would == [] and survivors == [], (would, survivors)
    assert still is True, "a process with a different start time was signalled"
    assert right == [(proc.pid, start)], right


def t27c_descendants_of_nothing():
    """A process that has exited has no descendants to list ([]); what is no pid cannot be
    listed (None). The same on Linux and Windows: both can read their process table."""
    done = subprocess.Popen([PYTHON, "-c", "pass"])
    done.wait(20)
    assert server._descendants(done.pid) == []
    assert server._descendants(None) is None
    assert server._descendants(0) is None and server._descendants(-5) is None
    assert server._stop_processes([]) == []


def t27d_the_tree_is_listed_only_from_a_child_that_is_verifiably_alive():
    """Task 2.4: a build's clew-mcp that already died has lost its children to
    re-parenting, so its tree is UNKNOWN (None), never "nothing left" ([]). `sh` plays
    the child as in T-27."""
    parent, listing = _tree()
    try:
        start = server._proc_start(parent.pid)
        alive = server._child_tree(parent.pid, start)
        reused = server._child_tree(parent.pid, start + 1)
        unknown_start = server._child_tree(parent.pid, None)
        never_started = server._child_tree(None, None)
        parent.kill()
        parent.wait(5)
        gone = server._child_tree(parent.pid, start)
        orphans = [_alive(p) for p, _ in listing]
    finally:
        _reap([parent], [p for p, _ in listing])
    assert sorted(alive) == sorted(listing) and len(listing) == 2, (alive, listing)
    assert reused is None and unknown_start is None, (reused, unknown_start)
    assert never_started == [], never_started
    assert gone is None and orphans == [True, True], (gone, orphans)


def t27f_a_sessions_own_child_is_found_by_the_token_in_its_environment():
    """M2 / Task 2.4: a session finds ITS clew-mcp among the daemon's children by the token
    it put in that child's environment (the MCP SDK starts the child, so the session never
    holds its pid). A real child of this process carries the token; it is found by it, a
    sibling with another token is not confused with it, and an unknown token finds nothing.
    The same on Linux (/proc/<pid>/environ) and Windows (the process's parameter block)."""
    def child(token):
        return subprocess.Popen(SLEEPER, stdin=subprocess.DEVNULL,
                                env=dict(os.environ, **{server.CLEW_SESSION_ENV: token}))

    mine, other = child("token-mine"), child("token-other")
    try:
        deadline = time.monotonic() + 10
        while (server._child_with_token("token-other") is None
               or server._child_with_token("token-mine") is None) \
                and time.monotonic() < deadline:
            time.sleep(0.05)
        assert server._child_with_token("token-mine") == mine.pid
        assert server._child_with_token("token-other") == other.pid
        assert server._child_with_token("token-nobody-has") is None
        args, env = server._clew_child_params(os.getcwd(), "tok")
        assert env[server.CLEW_SESSION_ENV] == "tok", "the session's child is given the token"
    finally:
        _reap([mine, other])
    assert server._child_with_token("token-mine") is None, "a child that is gone is not found"


def t27e_a_build_session_that_never_opened_has_nothing_to_stop():
    with _sandbox() as d:
        sess = REAL_SESSION(_git_repo(d, "proj"), for_build=True)
        sess.close(cancel=True)
        sess.close(cancel=True)                 # idempotent
    assert sess.survivors == [] and sess._closed is True


def t28_pid_0_pid_1_this_process_and_a_dead_pid_are_never_signalled():
    done = subprocess.Popen([PYTHON, "-c", "pass"])
    done.wait(20)
    me = os.getpid()
    listing = [(0, 1), (1, server._proc_start(1) or 1), (me, server._proc_start(me)),
               (done.pid, 12345), (-1, 1), ("7", 1), (me,), None]
    would = server._stoppable(listing)
    survivors = server._stop_processes(listing)     # this process is still running after
    assert would == [] and survivors == [], (would, survivors)
    assert server._proc_start(me) is not None


# ---- Task 2.3: the build job body ------------------------------------------------------
def tm01_a_build_is_one_refresh_call_judged_by_its_reply():
    """TM-01 (FR-3, FR-12; B1, B2)."""
    with _world(write="built") as w:
        facts = _facts(w.root)
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            job, how = _run(w, facts=facts)
        indexed = clew_state.lookup(w.root).indexed
        record = _transcript(job)
    sess = w.b1.sessions[0]
    assert how == "started" and job["state"] == "done", (how, job)
    assert w.b1.opens == [(w.root, True, False)], w.b1.opens
    assert sess.calls == [("index", clew_state.build_args())], sess.calls   # no status call
    assert sess.closes == [False], sess.closes           # closed once, nothing to stop
    reply = job["reply"]
    assert (reply.package_version, reply.files_in_scope, reply.indexed_files,
            reply.duration_ms) == ("1.3.0", 131, 117, 5464), reply
    assert indexed and job["db_bytes"] == 0, job
    for shown in ("built", "1.3.0", "131", "117"):
        assert shown in job["detail"], (shown, job["detail"])
    assert job["kind"] == "build" and job["repair"] is False
    assert record["outcome"] == "done" and record["clew_version"] == "1.3.0", record
    assert record["facts"]["doxygen"]["code"] == "ok", record
    assert record["facts"]["eligibility"]["root"] == w.root, record
    assert f"clew build {w.root} -> done" in err.getvalue(), err.getvalue()


def tm02_a_reply_that_built_nothing():
    """TM-02 (FR-12; B1, B2): `ok: true, built: false`."""
    nothing = (_reply(built=False), False)
    with _world(refresh=nothing) as w:
        failed, _ = _run(w)
        rows = _rows()
    with _world(refresh=nothing, write="built") as w2:
        indexed, _ = _run(w2)
        rows2 = _rows()
    assert failed["state"] == "failed" and failed["fail_kind"] == "BuildFailed", failed
    assert "without building" in failed["detail"], failed["detail"]
    assert rows[-1]["ok"] is False and rows[-1]["kind"] == "BuildFailed", rows
    assert indexed["state"] == "indexed", indexed
    assert "already indexed" in indexed["detail"], indexed["detail"]
    assert rows2[-1]["ok"] is True and rows2[-1]["note"] == "job:indexed", rows2


def tm03_built_without_a_registry_entry_is_a_failure():
    """TM-03 (FR-12; B1, B2): the reply says built, `lookup` disagrees."""
    with _world() as w:
        job, _ = _run(w)
    assert job["state"] == "failed" and job["fail_kind"] == "BuildFailed", job
    assert "registry" in job["detail"], job["detail"]
    assert w.b1.sessions[0].closes.count(True) == 1, w.b1.sessions[0].closes


def tm05_a_second_build_for_another_root_is_refused():
    """TM-05 at the job level (FR-5; B1 holds root X in `running`)."""
    with _world(block=True, write="built") as w:
        other = _git_repo(w.d, "other")
        first, how1 = server._build_start(w.root)
        assert w.b1.entered.wait(10)
        busy, how2 = server._build_start(other)
        keys = sorted(server._clew_jobs)
    assert (how1, how2) == ("started", "busy"), (how1, how2)
    assert busy is first and busy["root"] == w.root
    assert keys == [w.root] and w.b1.opens == [(w.root, True, False)], (keys, w.b1.opens)


def tm06_cancel_stops_the_session_once_and_a_later_build_starts_fresh():
    """TM-06 (FR-7, NFR-6; B1 holds the build)."""
    with _world(block=True, write="built") as w:
        job, _ = server._build_start(w.root)
        assert w.b1.entered.wait(10)
        running = server._build_job(w.root)
        cancelled = server._build_cancel(w.root)
        gone = server._build_job(w.root)
        nothing = server._build_cancel(w.root)
        rows = _rows()
        indexed = clew_state.lookup(w.root).indexed
        w.b1.block = None
        again, how = _run(w)
    first = w.b1.sessions[0]
    assert running is job and cancelled is job and gone is None and nothing is None
    assert job["state"] == "cancelled" and not job["thread"].is_alive(), job
    assert first.closes.count(True) == 1, first.closes
    assert "cancelled" in job["detail"], job["detail"]
    assert rows[-1]["note"] == "job:cancelled" and rows[-1]["ok"] is True, rows
    assert indexed is False
    assert how == "started" and again is not job and again["state"] == "done", again
    assert len(w.b1.opens) == 2, w.b1.opens


def tm07_a_timeout_fails_loud_with_a_transcript():
    """TM-07 (FR-6, FR-8; B1 raises ClewCallTimeout)."""
    timeout = server.ClewCallTimeout("clew call index exceeded 3600s")
    with _world(raises=timeout) as w:
        job, _ = _run(w, facts=_facts(w.root))
        rows = _rows()
        inside = os.path.dirname(job["transcript"]) == server.LEDGER_DIR
        record = _transcript(job)
    assert job["state"] == "failed" and job["fail_kind"] == "BuildTimeout", job
    assert "exceeded 3600s" in job["detail"], job["detail"]
    assert job["transcript"] in job["detail"], job["detail"]
    assert rows[-1]["kind"] == "BuildTimeout" and rows[-1]["ok"] is False, rows
    assert rows[-1]["note"] == "job:failed", rows
    assert inside and record["tool"] == "clew_build" and record["root"] == w.root
    assert record["outcome"] == "failed" and record["fail_kind"] == "BuildTimeout"
    assert isinstance(record["ms"], int) and record["started"] > 0, record
    assert record["facts"]["doxygen"]["ok"] is True, record


def tm08_clews_own_failure_is_reported_in_its_words():
    """TM-08 (FR-8, FR-12; B1-a): (a) how clew 1.3.0 really fails, a JSON body with
    is_error=False; (b) a protocol error."""
    error = ("doxygen with sqlite3 support is required to build an index "
             + "and was not found on PATH; " * 12).strip()
    body = json.dumps({"ok": False, "error": error})
    with _world(refresh=(body, False)) as w:
        a, _ = _run(w)
        rows_a = _rows()
        record_a = _transcript(a)
    with _world(refresh=("Internal error: " + "x" * 900, True)) as w2:
        b, _ = _run(w2)
        record_b = _transcript(b)
    assert len(error) > 300
    assert a["state"] == "failed" and a["fail_kind"] == "BuildFailed", a
    assert error in a["detail"], a["detail"]
    assert rows_a[-1]["kind"] == "BuildFailed" and "doxygen" in rows_a[-1]["detail"]
    assert record_a["reply"] == body and record_a["is_error"] is False, record_a
    assert b["state"] == "failed" and "unreadable reply" in b["detail"], b
    assert record_b["is_error"] is True and record_b["reply"].endswith("x" * 900)


def tm10_every_job_end_writes_one_zero_token_row():
    """TM-10 at the job level (FR-11): one `job:<outcome>` row per job, whatever the end."""
    ends = []
    for script, want in (
            (dict(write="built"), "done"),
            (dict(refresh=(_reply(status=PARTIAL_STATUS), False), write="built"), "degraded"),
            (dict(refresh=(_reply(built=False), False), write="built"), "indexed"),
            (dict(refresh=(json.dumps({"ok": False, "error": "no"}), False)), "failed")):
        with _world(**script) as w:
            job, _ = _run(w)
            ends.append((want, job["state"], _rows()))
    with _world(block=True) as w:
        job, _ = server._build_start(w.root)
        assert w.b1.entered.wait(10)
        server._build_cancel(w.root)
        ends.append(("cancelled", job["state"], _rows()))
    for want, state, rows in ends:
        assert state == want and len(rows) == 1, (want, state, rows)
        row = rows[0]
        assert row["tool"] == "clew_build" and row["note"] == f"job:{want}", row
        assert row["ok"] is (want != "failed"), row
        assert row["prompt_tokens"] == 0 and row["completion_tokens"] == 0, row
        assert row["est_claude_tokens_avoided"] == 0 and row["source_bytes"] == 0, row
        assert isinstance(row["ms"], int) and row["ms"] >= 0, row
        assert (row.get("kind") == "BuildFailed") is (want == "failed"), row


def tm11_a_build_makes_no_model_call():
    """TM-11 (NFR-1; B1 plus the approved fail-if-called stand-in for the two model
    functions)."""
    called = []

    def never(*args, **kwargs):
        called.append(args)
        raise AssertionError("the build path called a model function")

    saved = server._chat, server._chat_turn
    server._chat, server._chat_turn = never, never
    try:
        with _world(write="built") as w:
            job, _ = _run(w, facts=_facts(w.root))
            nothing = server._build_cancel(w.root)
    finally:
        server._chat, server._chat_turn = saved
    assert job["state"] == "done" and nothing is None and called == [], (job, called)


def tm12_an_empty_build_is_a_failure_and_a_partial_one_is_degraded():
    """TM-12 (FR-12, FR-16, SC-7, D-B11 b; B1, B2)."""
    with _world(refresh=(_reply(status=EMPTY_STATUS), False), write="built") as w:
        empty, _ = _run(w)
        rows = _rows()
        registered = clew_state.lookup(w.root).indexed
    with _world(refresh=(_reply(status=PARTIAL_STATUS), False), write="built") as w2:
        partial, _ = _run(w2)
        rows2 = _rows()
    assert empty["state"] == "failed" and empty["fail_kind"] == "BuildFailed", empty
    assert registered is True
    for said in ("EMPTY", "registered", "force=True", w.root):
        assert said in empty["detail"], (said, empty["detail"])
    assert rows[-1]["kind"] == "BuildFailed", rows
    assert partial["state"] == "degraded", partial
    assert "DEGRADED" in partial["detail"] and "force=True" in partial["detail"], partial
    assert rows2[-1]["ok"] is True and rows2[-1]["note"] == "job:degraded", rows2
    assert partial["reply"].indexed_files == 117, partial["reply"]


def tm13_an_unreadable_reply_fails_loud_and_keeps_the_raw_text():
    """TM-13 (FR-12; B1, B2)."""
    statusless = json.dumps({"ok": True, "built": True})
    seen = []
    for text in ("refreshed 117 files, all good", statusless):
        with _world(refresh=(text, False), write="built") as w:
            job, _ = _run(w)
            seen.append((text, job, _transcript(job)))
    for text, job, record in seen:
        assert job["state"] == "failed" and job["fail_kind"] == "BuildFailed", job
        assert "unreadable reply" in job["detail"], job["detail"]
        assert record["reply"] == text, record


def tm15_a_repair_is_the_same_job_with_a_forced_refresh():
    """TM-15 at the job level (FR-17; B1-b, B1-d): the repair differs from a first build
    only by `repair=True`. Whether a repair is WANTED is the tool's question (Phase 3)."""
    with _world(write="built") as w:
        _register(w.root)                            # an indexed (degraded) root
        job, how = _run(w, repair=True)
    with _world(write="built") as w2:
        first, _ = _run(w2)                          # unindexed: an ordinary first build
    sess = w.b1.sessions[0]
    assert how == "started" and job["state"] == "done" and job["repair"] is True, job
    assert w.b1.opens == [(w.root, True, True)], w.b1.opens
    assert sess.calls == [("index", {"action": "refresh", "force": True})], sess.calls
    assert "rebuilt" in job["detail"], job["detail"]
    assert w2.b1.opens == [(w2.root, True, False)]
    assert w2.b1.sessions[0].calls == [("index", {"action": "refresh"})]
    assert "rebuilt" not in first["detail"], first["detail"]


def tm16_the_stop_is_counted_once_and_survivors_are_named():
    """TM-16 (FR-6, FR-7, NFR-6; B1-c)."""
    timeout = server.ClewCallTimeout("clew call index exceeded 3600s")
    with _world(block=True, survivors=[4242, 4243]) as w:
        server._build_start(w.root)
        assert w.b1.entered.wait(10)
        cancelled = server._build_cancel(w.root)
    with _world(raises=timeout, survivors=[4242, 4243]) as w2:
        timed_out, _ = _run(w2)
    with _world(raises=timeout) as w3:
        clean, _ = _run(w3)
    with _world(raises=timeout, survivors=None) as w4:
        unlisted, _ = _run(w4)
    for world, job in ((w, cancelled), (w2, timed_out)):
        assert world.b1.sessions[0].closes.count(True) == 1, world.b1.sessions[0].closes
        assert job["survivors"] == [4242, 4243], job
        assert "4242" in job["detail"] and "4243" in job["detail"], job["detail"]
        assert "180 s" in job["detail"], job["detail"]
    assert cancelled["state"] == "cancelled" and timed_out["state"] == "failed"
    assert w3.b1.sessions[0].closes.count(True) == 1
    assert clean["survivors"] == [] and "nothing" in clean["detail"], clean["detail"]
    assert "180 s" not in clean["detail"], clean["detail"]
    assert unlisted["survivors"] is None, unlisted
    assert "could not be listed" in unlisted["detail"], unlisted["detail"]
    assert "180 s" in unlisted["detail"], unlisted["detail"]


def tm16b_the_stop_note_is_one_sentence_builder():
    note = server._build_stop_note
    assert "nothing" in note([], [])
    named = note([11, 12], [])
    assert "11" in named and "12" in named and "180 s" in named, named
    assert "could not be listed" in note(None, []) and "180 s" in note(None, [])
    entry = server._leftover_entry
    left = note([], [entry("/state/targets/p-1/clew.db.77.tmp", 15 * 1024 * 1024, "temp_db")])
    assert "clew.db.77.tmp" in left and "15.0 MB" in left and "not removed" in left, left
    # live run 2026-11-16: a later build does NOT remove a .tmp, so they accumulate
    assert "accumulate" in left and "no later build removes it" in left, left
    for wrong in ("replaces", "overwrites", "next build"):
        assert wrong not in left, left
    assert "doxygen" not in left, left
    dox_path = "/state/targets/p-1/clew.doxygen/sqlite3/doxygen_sqlite3.db"
    dox = note([], [entry(dox_path, 880 * 1024 * 1024, "doxygen_db")])
    assert dox_path in dox and "880.0 MB" in dox and "not removed" in dox, dox
    assert "reuses it" in dox and "rewrites it" in dox and "cache" in dox, dox
    assert "accumulate" not in dox and "overwrites" not in dox, dox
    # stopped mid-build with processes possibly alive: the real path it may appear at
    maybe = note(None, [], doxygen_path=dox_path)
    assert dox_path in maybe and "may" in maybe and "reuses it" in maybe, maybe
    # only a sub-index's database was found: the whole-repo one may still appear (L4)
    sub_path = "/state/targets/p-1.first-party/clew.doxygen/sqlite3/doxygen_sqlite3.db"
    sub_only = note(None, [entry(sub_path, 1024 * 1024, "doxygen_db")], doxygen_path=dox_path)
    assert sub_path in sub_only and f"may yet write its database at {dox_path}" in sub_only
    # everything stopped and no file there: nothing is claimed about doxygen's database
    assert "doxygen_sqlite3" not in note([], [], doxygen_path=dox_path)
    found = note(None, [entry(dox_path, 1024 * 1024, "doxygen_db")], doxygen_path=dox_path)
    assert found.count(dox_path) == 1, found                  # named once, as found
    assert "doxygen" not in note([], []) and "partial database" not in note(None, [])


def _doxygen_db(root):
    """Where clew-trace 1.3.0 puts doxygen's sqlite for `root` (its target_for rule)."""
    import hashlib
    real = os.path.realpath(root)
    slug = f"{os.path.basename(real)}-{hashlib.sha1(real.encode()).hexdigest()[:6]}"
    return os.path.join(clew_state.state_home(), "targets", slug, "clew.doxygen", "sqlite3",
                        "doxygen_sqlite3.db")


def _write(path, size):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(b"\0" * size)


def db13a_leftovers_are_this_builds_temp_db_and_the_roots_doxygen_db():
    """D-B13, live-run follow-ups 1 and 3: real files in the sandbox's state home, read
    by `_build_leftovers` (the fixture installs B1, which is never opened here). Only the
    stopped child's own `clew.db.<pid>.tmp` is named, with the doxygen sqlite of THIS root
    at its real path; each record carries what the file is and what becomes of it. A
    doxygen database older than the build is clew's warm cache from an earlier build, not
    something this stop left, and is not named (gate M1, 2026-11-17)."""
    with _world() as w:
        dox = _doxygen_db(w.root)
        targets = os.path.dirname(os.path.dirname(os.path.dirname(dox)))
        mine = os.path.join(targets, "clew.db.4242.tmp")
        _write(mine, 3)
        _write(os.path.join(targets, "clew.db.4343.tmp"), 4)      # another build's
        _write(dox, 5)
        _write(os.path.join(os.path.dirname(targets), "other-000000", "clew.doxygen",
                            "sqlite3", "doxygen_sqlite3.db"), 6)  # another repo's
        cached = os.path.join(targets + ".vendor", "clew.doxygen", "sqlite3",
                              "doxygen_sqlite3.db")              # an earlier build's cache
        _write(cached, 7)
        os.utime(cached, (time.time() - 3600, time.time() - 3600))
        since = time.time() - 60
        both = server._build_leftovers(4242, w.root, since)
        no_pid = server._build_leftovers(None, w.root, since)
        later = server._build_leftovers(None, w.root, time.time() + 60)
    assert [(e["path"], e["bytes"], e["kind"]) for e in both] == [
        (mine, 3, "temp_db"), (dox, 5, "doxygen_db")], both
    assert [e["path"] for e in no_pid] == [dox], no_pid
    assert later == [], later                   # every doxygen db predates that build
    temp, doxy = both
    assert "accumulate" in temp["fate"] and "rewrite" not in temp["fate"], temp
    assert "reuses it" in doxy["fate"] and "rewrites it" in doxy["fate"], doxy


def db13b_a_cancel_names_the_doxygen_db_in_the_reply_and_the_transcript():
    """D-B13, live-run follow-up 3, through the tool (B1 holds the build): the cancel reply
    and the job's transcript name doxygen's sqlite by its real path and size."""
    with _world(block=True) as w:
        dox = _doxygen_db(w.root)
        _hold(w)
        _write(dox, 2 * 1024 * 1024)              # written by the build B1 is holding
        out = _tool(target=w.root, cancel=True)
        job = server._clew_jobs[w.root]
        record = _transcript(job)
    assert job["state"] == "cancelled", job
    fate = server._LEFTOVER_KINDS["doxygen_db"][1]
    for text in (out, job["detail"], record["detail"]):
        assert dox in text and "2.0 MB" in text and fate in text, text
        assert "replaces it" not in text and "overwrites" not in text, text
    assert [(e["path"], e["bytes"], e["kind"]) for e in record["leftovers"]] == [
        (dox, 2 * 1024 * 1024, "doxygen_db")], record["leftovers"]
    assert record["leftovers"][0]["fate"] == fate, record["leftovers"]


# ---- edge cases ------------------------------------------------------------------------
def ec07_one_job_per_root_however_the_root_is_spelled():
    """EC-07 at the job level (B1): the job is keyed by the canonical root. Deriving the
    root from a file deep in the repo is the tool's step (Phase 3)."""
    with _world(block=True, write="built") as w:
        link = os.path.join(w.d, "link")
        os.symlink(w.root, link)
        first, how1 = server._build_start(w.root)
        assert w.b1.entered.wait(10)
        second, how2 = server._build_start(w.root + os.sep)
        third, how3 = server._build_start(link)
        keys = sorted(server._clew_jobs)
    assert (how1, how2, how3) == ("started", "joined", "joined"), (how1, how2, how3)
    assert second is first and third is first and keys == [w.root], keys
    assert len(w.b1.opens) == 1, w.b1.opens


def ec08_a_session_that_fails_to_open_fails_the_job():
    """EC-08 (B1 raises ClewSessionDead from __enter__)."""
    dead = server.ClewSessionDead("clew-mcp failed to start (FileNotFoundError: x)")
    with _world(open_error=dead) as w:
        job, _ = _run(w)
        rows = _rows()
        exists = os.path.exists(job["transcript"])
    assert job["state"] == "failed" and job["fail_kind"] == "BuildFailed", job
    assert "failed to start" in job["detail"], job["detail"]
    assert w.b1.sessions[0].calls == [] and exists
    assert rows[-1]["kind"] == "BuildFailed", rows


def ec09_a_build_that_ends_with_nobody_waiting_still_reports():
    """EC-09 (B1): the job row and the stderr line need no call in flight."""
    err = io.StringIO()
    with _world(block=True, write="built") as w:
        with contextlib.redirect_stderr(err):
            job, _ = server._build_start(w.root)
            assert w.b1.entered.wait(10)
            before = _rows()
            running = job["state"]
            w.b1.release()
            job["thread"].join(10)
        rows = _rows()
    assert running == "running" and before == [], (running, before)
    assert job["state"] == "done" and len(rows) == 1 and rows[0]["note"] == "job:done"
    assert f"igorlm: clew build {w.root} -> done" in err.getvalue(), err.getvalue()


def ec10_a_build_request_joins_a_live_refresh_of_the_root():
    """EC-10: at most one index-writing job per root. The refresh here is a real job
    started through the launcher, held on an Event."""
    gate = threading.Event()

    def refresh(job):
        gate.wait(10)

    with _world(write="built") as w:
        live, _ = server._clew_start_job(w.root, "refresh", refresh)
        joined, how = server._build_start(w.root)
        build_job = server._build_job(w.root)
        gate.set()
    assert how == "joined" and joined is live and joined["kind"] == "refresh", joined
    assert build_job is None and w.b1.opens == [], w.b1.opens


def ec11_a_root_indexed_meanwhile_is_not_an_error():
    """EC-11: something else built the root between the eligibility check and the job.
    The REAL session class: its guard refuses before any spawn, so nothing is started."""
    with _world(real_session=True) as w:
        _register(w.root)
        job, how = _run(w)
        rows = _rows()
    assert how == "started" and job["state"] == "indexed", job
    assert "already indexed" in job["detail"], job["detail"]
    assert rows[-1]["note"] == "job:indexed" and rows[-1]["ok"] is True, rows
    assert w.b1.opens == []


def ec11b_the_real_guard_refuses_a_build_session_the_rule_refuses():
    """Task 2.2: with the switch off, the real session spawns nothing and the job fails."""
    with _world(real_session=True) as w:
        with _env(IGORLM_CLEW_BUILD="never"):
            job, _ = _run(w)
    assert job["state"] == "failed" and "IGORLM_CLEW_BUILD=never" in job["detail"], job


def ec13_a_failed_build_that_left_a_registry_entry_can_be_retried():
    """EC-13 (B1, B2): `ok: false`, and a registry entry with no db was left behind."""
    body = json.dumps({"ok": False, "error": "doxygen failed"})
    with _world(refresh=(body, False), write="entry") as w:
        job, _ = _run(w)
        indexed = clew_state.lookup(w.root).indexed
        eligible = clew_state.build_eligible(w.root)
        again, how = _run(w)
    assert job["state"] == "failed" and indexed is False, job
    assert eligible.ok and "never finished" in eligible.reason, eligible
    assert how == "started" and again is not job and len(w.b1.opens) == 2


# ======================================================================================
# Phase 3: the `clew_build` tool and the query entry points (Tasks 3.1, 3.2), and
# Phase 4's contract texts. The tool is called as Claude calls it: server.clew_build(...),
# the tracked function, whose answer ends with the footer line.
# ======================================================================================
def _tool(**kw):
    """The tool as Claude calls it; looked up per call, so a missing tool fails one test."""
    return server.clew_build(**kw)


MISSING = "no-such-doxygen-zzqq"


@contextlib.contextmanager
def _no_model():
    """The fail-if-called stand-in for the two model functions (approved 2026-11-16 for
    TM-09 and TM-11). Yields the list of calls, which must stay empty."""
    called = []

    def never(*args, **kwargs):
        called.append(args)
        raise AssertionError("a model function was called")

    saved = server._chat, server._chat_turn
    server._chat, server._chat_turn = never, never
    try:
        yield called
    finally:
        server._chat, server._chat_turn = saved


def _hold(world, **kw):
    """Start a build through the tool and return once B1 holds its refresh call."""
    out = _tool(target=world.root, wait_s=0, **kw)
    assert world.b1.entered.wait(10), "the scripted refresh never began"
    return out


def _finish(world):
    """Release B1 and wait for the build job to record its end."""
    world.b1.release()
    for job in list(server._clew_jobs.values()):
        job["thread"].join(10)
        assert not job["thread"].is_alive(), "the build job did not end"


def _zero(row):
    """FR-11: a clew_build row claims no tokens and no savings."""
    assert row["tool"] == "clew_build", row
    assert row["prompt_tokens"] == 0 and row["completion_tokens"] == 0, row
    assert row["est_claude_tokens_avoided"] == 0 and row["source_bytes"] == 0, row


def _elapsed(out):
    return int(re.search(r"\((\d+) s so far", out).group(1))


# ---- Task 3.2: refusals that start nothing ---------------------------------------------
def t11_an_over_limit_repo_is_refused_with_the_count_and_the_cost():
    """T-11 (FR-3, FR-4, FR-19, D-B12): the count, allow_large=True and the cost sentence;
    with allow_large the same repo builds (B1, B2)."""
    with _world(write="built") as w, _env(IGORLM_CLEW_BUILD_MAX_FILES="2"):
        for name in ("b.py", "c.py"):
            with open(os.path.join(w.root, name), "w") as f:
                f.write("y = 2\n")
        out = _tool(target=w.root)
        rows, jobs, opens = _rows(), dict(server._clew_jobs), list(w.b1.opens)
        allowed = _tool(target=w.root, allow_large=True)
    assert out.startswith("IGORLM ERROR"), out
    for said in ("3 files", "limit of 2", "allow_large=True", server.CLEW_BUILD_COST):
        assert said in out, (said, out)
    assert len(rows) == 1 and rows[0]["kind"] == "BuildRefused" and rows[0]["ok"] is False
    _zero(rows[0])
    assert jobs == {} and opens == [], (jobs, opens)
    assert not allowed.startswith("IGORLM ERROR") and "built the clew index" in allowed
    for said in ("2,000", "5,000", "2 to 5 GB", "does not scale evenly"):
        assert said in server.CLEW_BUILD_COST, (said, server.CLEW_BUILD_COST)


def t12_the_switch_refuses_the_tool():
    """T-12 (FR-13, D-B6)."""
    with _world() as w, _env(IGORLM_CLEW_BUILD="never"):
        out = _tool(target=w.root)
        cancel = _tool(target=w.root, cancel=True)
        rows = _rows()
        jobs = dict(server._clew_jobs)
    for text in (out, cancel):
        assert text.startswith("IGORLM ERROR") and "IGORLM_CLEW_BUILD=never" in text
        assert "clew_build(" not in text, text
    assert "index(action='refresh'" in out, out            # the old contract's remedy
    assert [r["kind"] for r in rows] == ["BuildRefused"] * 2 and jobs == {}, rows
    assert w.b1.opens == []


def t17_cancel_with_nothing_running_is_not_an_error():
    """T-17 (FR-7)."""
    with _world() as w:
        out = _tool(target=w.root, cancel=True)
        rows = _rows()
    assert not out.startswith("IGORLM ERROR") and "no build is running" in out, out
    assert len(rows) == 1 and rows[0]["ok"] is True, rows
    _zero(rows[0])
    assert w.b1.opens == []


def t29_a_missing_doxygen_is_refused_before_anything_starts():
    """T-29 (FR-15, SC-6)."""
    with _world() as w, _doxygen(os.path.join(w.d, MISSING)):
        t0 = time.monotonic()
        out = _tool(target=w.root)
        took = time.monotonic() - t0
        rows, jobs = _rows(), dict(server._clew_jobs)
    assert out.startswith("IGORLM ERROR"), out
    assert "sudo apt install doxygen" in out and "GENERATE_SQLITE3" in out, out
    assert len(rows) == 1 and rows[0]["kind"] == "BuildRefused", rows
    assert jobs == {} and w.b1.opens == [] and took < 5.0, (jobs, w.b1.opens, took)


def ec05_wait_s_is_clamped():
    """EC-05: 0-600, on the pure clamp helper; junk means the default."""
    clamp = server._build_wait_s
    assert [clamp(x) for x in (-5, 0, 60, 600, 100000)] == [0, 0, 60, 600, 600]
    assert clamp("soon") == 60 and clamp(None) == 60 and clamp(2.9) == 2


def ec06_clew_not_detected():
    """EC-06."""
    with _world() as w, _clew_mcp(os.path.join(w.d, "no-clew-mcp")):
        out = _tool(target=w.root)
        rows, jobs = _rows(), dict(server._clew_jobs)
    assert out.startswith("IGORLM ERROR") and "clew-mcp not found" in out, out
    assert len(rows) == 1 and rows[0]["kind"] == "BuildRefused" and jobs == {}, rows
    assert w.b1.opens == []


def p3a_an_ineligible_target_is_refused_with_its_reason():
    """SC-3: a relative path, a non-repo directory and the home directory."""
    with _world() as w:
        plain = os.path.join(w.d, "plain")
        os.makedirs(plain)
        outs = [_tool(target=t) for t in ("some/relative", plain,
                                         os.path.join(w.d, "home"))]
        rows, jobs = _rows(), dict(server._clew_jobs)
    for out, why in zip(outs, ("absolute", "not a repository root", "home directory")):
        assert out.startswith("IGORLM ERROR") and why in out, (why, out)
    assert [r["kind"] for r in rows] == ["BuildRefused"] * 3 and jobs == {}, rows
    assert w.b1.opens == []


# ---- Task 3.2: start, join, wait, report ------------------------------------------------
def tm04_a_long_build_returns_building_and_a_recall_reports_it():
    """TM-04 (FR-3, FR-19, D-B2; B1 holds the refresh)."""
    with _world(block=True, write="built") as w:
        first = _hold(w)
        second = _tool(target=w.root, wait_s=0)
        opens = list(w.b1.opens)
        _finish(w)
        third = _tool(target=w.root, wait_s=0)
        after = list(w.b1.opens)
        fourth = _tool(target=w.root, wait_s=0)
    for out in (first, second):
        assert out.startswith("BUILDING") and "IGORLM ERROR" not in out, out
        assert re.search(r"\d+ s so far", out), out
        for said in (server.CLEW_BUILD_COST, "continues in the background", "re-call",
                     "cancel=True", w.root):
            assert said in out, (said, out)
    assert opens == [(w.root, True, False)], opens            # the second call joined
    assert third.startswith("built the clew index") and "IGORLM ERROR" not in third
    for shown in ("1.3.0", "131 files in scope", "117 indexed"):
        assert shown in third, (shown, third)
    assert after == opens, after                               # reported from the record
    assert "already indexed" in fourth, fourth                 # reported once, then asked


def tm04b_a_short_build_is_reported_by_the_call_that_started_it():
    """FR-3, D-B2: a build that ends inside the wait."""
    with _world(write="built") as w:
        out = _tool(target=w.root, wait_s=30)
        notes = [r["note"] for r in _rows()]
    assert out.startswith("built the clew index of " + w.root), out
    assert "clew_digest" in out, out                           # what to do next
    assert sorted(notes) == ["done", "job:done"], notes


def tm05b_the_tool_refuses_a_build_of_another_root():
    """TM-05 through the tool (FR-5)."""
    with _world(block=True, write="built") as w:
        other = _git_repo(w.d, "other")
        _hold(w)
        out = _tool(target=other, wait_s=0)
        rows = _rows()
        opens = list(w.b1.opens)
    assert out.startswith("IGORLM ERROR") and w.root in out, out
    assert "one index at a time" in out, out
    assert rows[-1]["kind"] == "BuildRefused" and opens == [(w.root, True, False)], rows


def tm09b_questions_during_a_build_are_told_to_retry():
    """TM-09, the call cases (FR-9, FR-10; B1 holds the build, the model stand-in fails
    if called): no question opens a session, starts a job or reaches a model."""
    with _world(block=True, write="built") as w, _no_model() as called:
        _hold(w)
        digest = server.clew_digest("who calls x?", target=w.root, subject="x")
        explore = server.clew_explore("who calls x?", target=w.root)
        enrich = server._clew_enrich("some_ident", w.root)
        rows = _rows()
        opens, jobs = list(w.b1.opens), len(server._clew_jobs)
    for out in (digest, explore):
        assert out.startswith("IGORLM ERROR"), out
        assert "building" in out and "retry shortly" in out and w.root in out, out
        assert re.search(r"\d+ s so far", out), out
    assert enrich == ("", ""), enrich
    kinds = [(r["tool"], r.get("kind")) for r in rows if r["tool"] != "clew_build"]
    assert kinds == [("clew_digest", "Building"), ("clew_explore", "Building")], kinds
    assert opens == [(w.root, True, False)] and jobs == 1 and called == [], (opens, called)


def t13_questions_on_an_unindexed_repo_name_clew_build_and_spawn_nothing():
    """T-13 (FR-9, SC-2): an eligible root is told the call; an ineligible one the reason.
    Recorded by B1 (no open at all) with the model stand-in set to fail if called."""
    with _world() as w, _no_model() as called:
        plain = os.path.join(w.d, "plain")
        os.makedirs(plain)
        digest = server.clew_digest("who calls x?", target=w.root, subject="x")
        explore = server.clew_explore("who calls x?", target=w.root)
        bad = server.clew_digest("who calls x?", target=plain, subject="x")
        enrich = server._clew_enrich("some_ident", w.root)
        rows, jobs = _rows(), dict(server._clew_jobs)
    for out in (digest, explore):
        assert out.startswith("IGORLM ERROR") and "not indexed" in out, out
        assert f"clew_build(target={w.root!r})" in out and "doxygen" not in out, out
        assert "never builds" not in out, out
    assert "not indexed" in bad and "not a repository root" in bad, bad
    assert "clew_build(target=" not in bad, bad
    assert enrich == ("", ""), enrich
    assert [r["kind"] for r in rows] == ["NotIndexed"] * 3, rows
    assert w.b1.opens == [] and jobs == {} and called == [], (w.b1.opens, jobs, called)


def t30_the_refusal_carries_the_doxygen_instruction_when_doxygen_is_missing():
    """T-30 (FR-15): the user is not sent to a call that will refuse. A PATH lookup only."""
    with _world() as w, _doxygen(os.path.join(w.d, MISSING)), _no_model():
        digest = server.clew_digest("who calls x?", target=w.root, subject="x")
        explore = server.clew_explore("who calls x?", target=w.root)
    for out in (digest, explore):
        assert f"clew_build(target={w.root!r})" in out, out
        assert "sudo apt install doxygen" in out and "GENERATE_SQLITE3" in out, out
    assert w.b1.opens == []


def p3b_search_enrichment_gets_only_the_kind_and_writes_no_row():
    """Task 3.1: `_clew_ready` composes a refusal only for a tool. The enrichment path
    gets only the kind: no text is composed, so no eligibility rule runs, nothing looks
    for doxygen, and no ledger row is written."""
    with _world() as w, _doxygen(os.path.join(w.d, MISSING)):
        root, verdict, refusal = server._clew_ready(None, w.root)
        with _clew_mcp(os.path.join(w.d, "no-clew-mcp")):
            absent = server._clew_ready(None, w.root)
        rows = _rows()
    assert root == w.root and verdict.indexed is False, (root, verdict)
    assert refusal == "NotIndexed", refusal                   # the kind, no composed text
    assert absent[2] and rows == [], (absent, rows)            # silent: no ledger row


def tm10b_every_call_writes_one_zero_token_row():
    """TM-10, the call cases (FR-11): started, joined, done (the call's row and the job's),
    refused, failed. Every row has zero tokens and zero tokens avoided."""
    with _world(block=True, write="built") as w:
        other = _git_repo(w.d, "other")
        _hold(w)                                               # started
        _tool(target=w.root, wait_s=0)                         # joined
        _tool(target=other, wait_s=0)                          # refused: one at a time
        _finish(w)                                             # the job's own row
        _tool(target=w.root, wait_s=0)                         # done, from the record
        _tool(target=w.root, wait_s=0)                         # indexed
        rows = _rows()
    failing = (json.dumps({"ok": False, "error": "doxygen failed"}), False)
    with _world(refresh=failing) as w2:
        failed = _tool(target=w2.root, wait_s=30)
        rows2 = _rows()
    seen = [(r["note"], r["ok"], r.get("kind", "")) for r in rows]
    assert seen == [("started", True, ""), ("joined", True, ""),
                    ("refused", False, "BuildRefused"), ("job:done", True, ""),
                    ("done", True, ""), ("indexed", True, "")], seen
    assert failed.startswith("IGORLM ERROR") and "doxygen failed" in failed, failed
    seen2 = sorted((r["note"], r["ok"], r.get("kind", "")) for r in rows2)
    assert seen2 == [("failed", False, "BuildFailed"),
                     ("job:failed", False, "BuildFailed")], seen2
    for row in rows + rows2:
        _zero(row)
        assert "call_id" in row or row["note"].startswith("job:"), row


def tm14_an_indexed_root_is_asked_its_health_and_gets_no_job():
    """TM-14 (FR-17; B1, B2): one ordinary session, one status call, no job."""
    seen = {}
    for name, status in (("healthy", None), ("empty", json.dumps(EMPTY_STATUS)),
                         ("partial", json.dumps(PARTIAL_STATUS)),
                         ("unread", server.ClewSessionDead("scripted: no status"))):
        with _world(status=status) as w:
            _register(w.root)
            out = _tool(target=w.root)
            seen[name] = (out, list(w.b1.opens), [s.calls for s in w.b1.sessions],
                          dict(server._clew_jobs), _rows(), w.root)
    for name, (out, opens, calls, jobs, rows, root) in seen.items():
        assert not out.startswith("IGORLM ERROR") and "already indexed" in out, (name, out)
        assert opens == [(root, False, False)], (name, opens)
        assert calls == [[("index", {"action": "status"})]], (name, calls)
        assert jobs == {} and len(rows) == 1 and rows[0]["note"] == "indexed", (name, rows)
        _zero(rows[0])
    assert "EMPTY" not in seen["healthy"][0] and "force=True" not in seen["healthy"][0]
    assert "EMPTY" in seen["empty"][0] and "force=True" in seen["empty"][0], seen["empty"][0]
    assert "PARTIAL" in seen["partial"][0] and "force=True" in seen["partial"][0]
    assert "health not checked" in seen["unread"][0], seen["unread"][0]
    assert "force=True" not in seen["unread"][0], seen["unread"][0]


def tm15b_force_rebuilds_only_an_index_clew_reports_as_degraded():
    """TM-15 through the tool (FR-17, D-B9 a; B1-b, B1-d)."""
    with _world(status=json.dumps(EMPTY_STATUS), write="built") as w:
        _register(w.root)
        repaired = _tool(target=w.root, force=True, wait_s=30)
        opens = list(w.b1.opens)
        calls = [s.calls for s in w.b1.sessions]
    with _world(write="built") as w2:                          # the status says healthy
        _register(w2.root)
        healthy = _tool(target=w2.root, force=True)
        opens2, jobs2, rows2 = list(w2.b1.opens), dict(server._clew_jobs), _rows()
    with _world(status=server.ClewSessionDead("scripted"), write="built") as w3:
        _register(w3.root)
        unread = _tool(target=w3.root, force=True)
        jobs3 = dict(server._clew_jobs)
    with _world(write="built") as w4:                          # unindexed: a first build
        first = _tool(target=w4.root, force=True, wait_s=30)
        calls4 = [s.calls for s in w4.b1.sessions]
    assert repaired.startswith("rebuilt the clew index of " + w.root), repaired
    assert opens == [(w.root, False, False), (w.root, True, True)], opens
    assert calls == [[("index", {"action": "status"})],
                     [("index", {"action": "refresh", "force": True})]], calls
    assert "healthy, not rebuilt" in healthy and not healthy.startswith("IGORLM"), healthy
    assert opens2 == [(w2.root, False, False)] and jobs2 == {}, (opens2, jobs2)
    assert rows2[-1]["note"] == "indexed", rows2
    assert "not rebuilt" in unread and "health" in unread and jobs3 == {}, unread
    assert first.startswith("built the clew index") and "rebuilt" not in first, first
    assert w4.b1.opens == [(w4.root, True, False)], w4.b1.opens
    assert calls4 == [[("index", {"action": "refresh"})]], calls4


def tm15c_a_repair_asks_the_size_question_too():
    """FR-4 on the repair path: a forced rebuild is a whole-repository build, so the
    limit and allow_large apply to it as to a first build."""
    with _world(status=json.dumps(EMPTY_STATUS), write="built") as w, \
            _env(IGORLM_CLEW_BUILD_MAX_FILES="2"):
        for name in ("b.py", "c.py"):
            with open(os.path.join(w.root, name), "w") as f:
                f.write("y = 2\n")
        _register(w.root)
        refused = _tool(target=w.root, force=True)
        jobs, rows = dict(server._clew_jobs), _rows()
        allowed = _tool(target=w.root, force=True, allow_large=True, wait_s=30)
    assert refused.startswith("IGORLM ERROR") and "3 files" in refused, refused
    assert "allow_large=True" in refused and server.CLEW_BUILD_COST in refused, refused
    assert jobs == {} and rows[-1]["kind"] == "BuildRefused", (jobs, rows)
    assert allowed.startswith("rebuilt the clew index"), allowed


def tm17_status_recalls_send_nothing_to_clew():
    """TM-17 (FR-10, FR-12; B1 holds the build): BUILDING three times with a growing
    elapsed time, and the session saw ONE call. The job's start is moved back between
    calls, so the test needs no sleep."""
    with _world(block=True, write="built") as w:
        _hold(w)
        outs = []
        for _ in range(3):
            server._build_job(w.root)["ts"] -= 7
            outs.append(_tool(target=w.root, wait_s=0))
        opens = list(w.b1.opens)
        calls = [s.calls for s in w.b1.sessions]
    times = [_elapsed(out) for out in outs]
    assert all(out.startswith("BUILDING") for out in outs), outs
    assert times[0] < times[1] < times[2], times
    assert opens == [(w.root, True, False)], opens
    assert calls == [[("index", clew_state.build_args())]], calls


def ec07b_two_files_of_one_repo_share_one_job():
    """EC-07 through the tool: the root is derived from a file deep in the repo."""
    with _world(block=True, write="built") as w:
        deep = os.path.join(w.root, "pkg", "sub")
        os.makedirs(deep)
        files = [os.path.join(w.root, "a.py"), os.path.join(deep, "b.py")]
        with open(files[1], "w") as f:
            f.write("z = 3\n")
        outs = [_tool(target=f, wait_s=0) for f in files]
        keys, opens = sorted(server._clew_jobs), list(w.b1.opens)
    assert all(out.startswith("BUILDING") and w.root in out for out in outs), outs
    assert keys == [w.root] and opens == [(w.root, True, False)], (keys, opens)


def ec09b_a_failure_nobody_waited_for_is_reported_once():
    """FR-3, FR-8: BUILDING promised a status on re-call. A build that fails after its
    caller left is reported by the next call, once; the call after that builds again."""
    failing = (json.dumps({"ok": False, "error": "doxygen crashed mid-build"}), False)
    with _world(block=True, refresh=failing) as w:
        _hold(w)
        _finish(w)
        told = _tool(target=w.root, wait_s=0)
        opens = list(w.b1.opens)
        rows = _rows()
        w.b1.block = None
        again = _tool(target=w.root, wait_s=30)
        opens2 = list(w.b1.opens)
    assert told.startswith("IGORLM ERROR"), told
    assert "doxygen crashed mid-build" in told and "clew-build-" in told, told
    assert opens == [(w.root, True, False)], opens            # nothing new was started
    assert rows[-1]["kind"] == "BuildFailed" and rows[-1]["ok"] is False, rows
    assert len(opens2) == 2 and again.startswith("IGORLM ERROR"), (opens2, again)
    assert "with no call waiting" in told and "to build again" in told, told
    assert "with no call waiting" not in again, again


def ec09c_an_old_or_overridden_unreported_end_does_not_answer_a_new_ask():
    """An end nobody waited for is told once, and only to a plain status call made soon
    after: `force` (or allow_large) is a new ask, and so is any call an hour later."""
    assert inspect.signature(server.clew_build).parameters["wait_s"].default \
        == server.CLEW_BUILD_WAIT
    with _world(block=True, write="built", status=json.dumps(EMPTY_STATUS)) as w:
        _hold(w)
        _finish(w)                                            # done, nobody was told
        forced = _tool(target=w.root, force=True, wait_s=30)
        opens = list(w.b1.opens)
    with _world(block=True, write="built") as w2:
        _hold(w2)
        _finish(w2)
        server._clew_jobs[w2.root]["ended"] -= server.BUILD_REPORT_MAX_AGE + 5
        late = _tool(target=w2.root)
    assert forced.startswith("rebuilt the clew index"), forced   # the health question ran
    assert opens[1:] == [(w.root, False, False), (w.root, True, True)], opens
    assert "already indexed" in late and "ended" not in late, late


def ec12_cancel_wins_over_the_preflight():
    """EC-12, and TM-06 through the tool (FR-7; B1 + B2): a build must be stoppable on a
    machine whose doxygen has just gone."""
    with _world(block=True, write="built") as w:
        _hold(w)
        job = server._build_job(w.root)
        with _doxygen(os.path.join(w.d, MISSING)):
            out = _tool(target=w.root, cancel=True)
            refused = _tool(target=w.root)
        rows = _rows()
        w.b1.block = None
        again = _tool(target=w.root, wait_s=30)
    first = w.b1.sessions[0]
    assert not out.startswith("IGORLM ERROR") and "cancelled" in out, out
    assert "nothing the build started was left running" in out, out
    assert job["state"] == "cancelled" and first.closes.count(True) == 1, (job, first.closes)
    notes = [(r["note"], r["ok"]) for r in rows[:3]]
    assert ("job:cancelled", True) in notes and ("cancelled", True) in notes, notes
    assert refused.startswith("IGORLM ERROR") and "doxygen" in refused, refused
    assert again.startswith("built the clew index") and len(w.b1.opens) == 2, again


def ec14_cancel_wins_over_force():
    """EC-14 (B1 + B2): nothing is started, not even the health question."""
    with _world(status=json.dumps(EMPTY_STATUS), write="built") as w:
        fresh = _tool(target=w.root, cancel=True, force=True)
        _register(w.root)
        degraded = _tool(target=w.root, cancel=True, force=True)
        opens, jobs = list(w.b1.opens), dict(server._clew_jobs)
    with _world(block=True, write="built") as w2:
        _hold(w2)
        running = _tool(target=w2.root, cancel=True, force=True)
        opens2 = list(w2.b1.opens)
    for out in (fresh, degraded):
        assert "no build is running" in out and not out.startswith("IGORLM"), out
    assert opens == [] and jobs == {}, (opens, jobs)
    assert "cancelled" in running and opens2 == [(w2.root, True, False)], (running, opens2)


def ec10b_a_live_refresh_of_the_root_is_reported_not_joined_as_a_build():
    """EC-10 through the tool: a forced rebuild asked for while a refresh of the root is
    running starts nothing and says so."""
    gate = threading.Event()
    with _world(status=json.dumps(EMPTY_STATUS), write="built") as w:
        _register(w.root)
        live, _ = server._clew_start_job(w.root, "refresh", lambda job: gate.wait(10))
        out = _tool(target=w.root, force=True, wait_s=0)
        opens, rows = list(w.b1.opens), _rows()
        gate.set()
        live["thread"].join(10)
    assert not out.startswith("IGORLM ERROR") and "refresh" in out, out
    assert "retry" in out and (w.root, True, True) not in opens, (out, opens)
    assert rows[-1]["note"] == "running", rows


# ---- N2, N3: the two LOW findings of the Phase 2 gate -----------------------------------
def n2_only_a_dead_session_is_relabelled_cancelled():
    """N2: a cancel in flight explains a session that DIED, and nothing else. A guard
    refusal, a refused call or an internal error stays the failure it was, with its
    detail. Pure: literal ends, no session."""
    end = server._BuildEnd
    died = end("failed", "the build's clew session died (x)", "BuildFailed", died=True)
    refused = end("failed", "building is switched off", "BuildFailed")
    timed_out = end("failed", "the build did not finish", "BuildTimeout", died=True)
    replied = end("failed", "clew could not build", "BuildFailed",
                  clew_state.build_reply(json.dumps({"ok": False, "error": "no"})))
    relabel = server._build_after_cancel
    assert relabel(died, True).state == "cancelled" and relabel(died, True).fail_kind == ""
    assert relabel(died, True).detail == died.detail          # kept for the transcript
    assert relabel(died, False) is died
    for kept in (refused, timed_out, replied):
        assert relabel(kept, True) is kept, kept


def n2b_a_cancelled_job_keeps_what_ended_it_in_the_transcript():
    """N2 (B1 holds the build): the reply says cancelled; the transcript also holds the
    session's own last words."""
    with _world(block=True, write="built") as w:
        _hold(w)
        server._build_cancel(w.root)
        job = server._clew_jobs[w.root]
        record = _transcript(job)
    assert job["state"] == "cancelled" and "cancelled" in job["detail"], job
    assert record["outcome"] == "cancelled", record
    assert "session died" in record["cause"] and "scripted" in record["cause"], record


def n3_a_stop_nobody_saw_finish_means_survivors_unknown():
    """N3 (B1 holds the build): the job waits for the canceller's close. When that wait
    runs out, what the stop left behind is not known, and the end says so instead of
    "nothing was left running"."""
    saved = server.STOP_TERM_GRACE
    server.STOP_TERM_GRACE = 0.02
    try:
        with _world(block=True, raises=server.ClewSessionDead("scripted: gone")) as w:
            _hold(w)
            job = server._build_job(w.root)
            with server._clew_lock:
                job["cancel"] = True                 # a canceller whose close never ends
            _finish(w)
    finally:
        server.STOP_TERM_GRACE = saved
    assert job["state"] == "cancelled", job
    assert job["survivors"] is None, job["survivors"]
    assert "could not be listed" in job["detail"] and "180 s" in job["detail"], job["detail"]
    assert "nothing the build started" not in job["detail"], job["detail"]
    assert "the stop had not finished" in job["detail"], job["detail"]
    assert "no /proc" not in job["detail"], job["detail"]


# ---- Phase 4: the contract texts --------------------------------------------------------
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DOCTRINE = os.path.join(REPO_ROOT, "docs", "claude-instructions.md")
# NFR-7: clew_build may grow the doctrine by at most 120 characters. Its whole addition (+59)
# is in the one table row that names it (the clew_digest row), so T-16 measures that row
# against its length before clew_build (867 characters, f35bdec^1) rather than the whole file:
# a whole-file number had to be re-based each time another plan edited the doctrine
# (main's 9,790, the pilot's 10,198, the plugin trim's 9,399). The absolute size limit
# (9,900, the SessionStart cap) is tests/test_doctrine_budget.py's T-10.
CLEW_ROW_BASE = 867
CLEW_ROW_MAX = CLEW_ROW_BASE + 120
OLD_RULE = "never builds an index"


def _read(*parts):
    with open(os.path.join(REPO_ROOT, *parts), encoding="utf-8") as f:
        return f.read()


def t16_the_doctrine_names_clew_build_within_its_budget():
    """T-16 (NFR-7): the row that names clew_build is at most 120 characters longer than it
    was before clew_build (CLEW_ROW_BASE), no new table row, and the doxygen prerequisite
    stays out of the doctrine."""
    text = _read("docs", "claude-instructions.md")
    rows = [line for line in text.splitlines() if line.startswith("| ")]
    assert OLD_RULE not in text and "clew_build" in text, "the doctrine states the old rule"
    assert len(rows) == 10 and "doxygen" not in text, len(rows)
    clew_rows = [row for row in rows if "clew_build" in row]
    assert len(clew_rows) == 1, "clew_build belongs in one row"
    assert len(clew_rows[0]) <= CLEW_ROW_MAX, (
        f"the clew_build row is {len(clew_rows[0])} characters, over {CLEW_ROW_MAX} "
        f"({CLEW_ROW_BASE} before clew_build + 120, NFR-7)")


def sc5_no_shipped_text_states_the_old_rule():
    """SC-5: only the `never` mode's own wording, in clew_state, still says it."""
    import glob
    paths = (glob.glob(os.path.join(REPO_ROOT, "igorlm", "**", "*.py"), recursive=True)
             + glob.glob(os.path.join(REPO_ROOT, "docs", "*.md"))
             + glob.glob(os.path.join(REPO_ROOT, "bin", "*"))
             + [os.path.join(REPO_ROOT, n) for n in ("README.md", "install.sh")])
    hits = []
    for path in paths:
        if not os.path.isfile(path):
            continue
        with open(path, encoding="utf-8", errors="replace") as f:
            for n, line in enumerate(f, 1):
                if OLD_RULE in line or "never builds one" in line:
                    hits.append((os.path.relpath(path, REPO_ROOT), n))
    assert len(paths) > 20, len(paths)
    assert [p for p, _ in hits] == [os.path.join("igorlm", "clew_state.py")], hits


def p4a_the_docstrings_state_the_new_contract():
    """FR-14, FR-19, Task 3.2: what the tool's description must tell the caller."""
    doc = " ".join(server.clew_build.__doc__.split())
    for said in ("doxygen", "sqlite3", "allow_large", "cancel", "force", "wait_s",
                 "2 to 5 GB", "2,000", ".clew.yaml", "No model", "state directory",
                 "5,000", "re-call"):
        assert said in doc, said
    for name in ("clew_digest", "clew_explore"):
        text = " ".join(getattr(server, name).__doc__.split())
        assert "clew_build" in text and "never builds" not in text, (name, text[-400:])
    assert list(inspect.signature(server.clew_build).parameters) == [
        "target", "wait_s", "allow_large", "cancel", "force"]
    lines = server._doctor_clew_lines()
    assert "clew_build" in lines[0], lines
    readme = _read("README.md")
    for said in ("clew_build(", "IGORLM_CLEW_BUILD", "IGORLM_CLEW_BUILD_MAX_FILES",
                 "sudo apt install doxygen", "force=True"):
        assert said in readme, said


# ---- bug_bench_unverified_citations: CLEW_TESTED and the session's clamp -----------------
# No stand-in: the "installed clew" is a real file layout (a venv's bin/clew-mcp script whose
# shebang names the venv, and the dist-info of a version), read and never run; the replies
# are the captured clew 2.1.0 replies the user classed as test data (D4).
_FIXTURES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures")
_RELAY = os.path.join(os.path.dirname(_FIXTURES), "..", "igorlm", "bench_corpus", "0.1",
                      "repos", "relay")


@contextlib.contextmanager
def _ledger_in(d):
    """The ledger and transcripts in the sandbox, for a tool call that writes its row."""
    saved = (server.LEDGER_DIR, server.LEDGER)
    server.LEDGER_DIR = os.path.join(d, "state")
    server.LEDGER = os.path.join(server.LEDGER_DIR, "ledger.jsonl")
    try:
        yield
    finally:
        server.LEDGER_DIR, server.LEDGER = saved


def buc_doctor_warns_about_an_older_clew_and_names_the_version():
    """CLEW_TESTED: doctor names the installed clew-trace version; an older one gets one
    warning line with the upgrade command, the tested one none; no clew is today's one
    line, byte for byte."""
    with _sandbox() as d:
        with _clew_mcp(installed_clew_here(d, "1.3.0")):
            old = server._doctor_clew_lines()
        with _clew_mcp(installed_clew_here(d, "2.1.0")):
            new = server._doctor_clew_lines()
        with _clew_mcp(os.path.join(d, "no-clew-mcp")):
            absent = server._doctor_clew_lines()
    assert "clew-trace 1.3.0" in old[0] and "clew-trace 2.1.0" in new[0], (old, new)
    warn = [line for line in old if clew_state.CLEW_UPGRADE in line]
    assert len(warn) == 1 and "1.3.0" in warn[0] and "2.1.0" in warn[0], old
    assert not any(clew_state.CLEW_UPGRADE in line for line in new), new
    assert len(new) == 2 and new[1].startswith("doxygen    :"), new
    assert absent == ["clew       : not installed — clew_digest/clew_explore fail loud, "
                      "search runs without dossiers (optional)"], absent


def buc_clew_build_replies_carry_the_older_clew_warning():
    """CLEW_TESTED: every clew_build reply from an older clew ends with the warning, and the
    call is never refused for it; a tested clew and no clew reply as today."""
    def body(reply):
        return reply.rsplit("\n[ms:", 1)[0]          # the call's own footer differs per call
    with _sandbox() as d, _ledger_in(d):
        with _clew_mcp(installed_clew_here(d, "1.3.0")):
            old = body(_tool(target="some/relative"))
        with _clew_mcp(installed_clew_here(d, "2.1.0")):
            new = body(_tool(target="some/relative"))
        with _clew_mcp(os.path.join(d, "no-clew-mcp")):
            absent = body(_tool(target="some/relative"))
    assert old.startswith("IGORLM ERROR") and "absolute" in old, old
    assert old.rstrip().endswith(clew_state.CLEW_UPGRADE) and "1.3.0" in old, old
    assert new.startswith("IGORLM ERROR") and clew_state.CLEW_UPGRADE not in new, new
    assert old.startswith(new), "the warning is appended; the reply itself is unchanged"
    assert "clew-mcp not found" in absent and clew_state.CLEW_UPGRADE not in absent, absent


def buc_rt06_the_session_clamps_dossier_and_search_replies_only():
    """Defect B at the one choke point: _ClewSession.call hands back `dossier` and `search`
    replies through the clamp; an error reply, any other tool and a reply that needs no
    change come back as they were."""
    with open(os.path.join(_FIXTURES, "clew_2_1_0_relay.json"), encoding="utf-8") as f:
        replies = json.load(f)["replies"]
    raw = next(r["text"] for r in replies if r["args"].get("subject") == "checksum")
    serve = next(r["text"] for r in replies if r["args"].get("subject") == "serve")
    relay = os.path.realpath(_RELAY)
    tool, text, err = server._clew_reply(relay, ("dossier", raw, False))
    assert (tool, err) == ("dossier", False) and json.loads(text)["line_end"] == 31, text
    assert server._clew_reply(relay, ("dossier", raw, True)) == ("dossier", raw, True)
    assert server._clew_reply(relay, ("index", raw, False)) == ("index", raw, False)
    assert server._clew_reply(relay, ("dossier", serve, False)) == ("dossier", serve, False)
    assert server._clew_reply(relay, ("search", raw, False))[1] != raw, "search too"
    assert "_clew_reply(" in inspect.getsource(server._ClewSession.call)


TESTS = [buc_doctor_warns_about_an_older_clew_and_names_the_version,
         buc_clew_build_replies_carry_the_older_clew_warning,
         buc_rt06_the_session_clamps_dossier_and_search_replies_only,
         t01a_the_override_wins_over_the_default_and_path,
         t01b_the_default_path_wins_over_path,
         t01c_path_is_the_fallback_when_the_default_is_absent,
         t01d_nothing_found_is_not_detected_and_says_where_it_looked,
         t01e_one_function_decides_for_an_assigned_clew_mcp,
         t01f_the_hand_written_checks_are_gone,
         t10a_a_query_session_needs_an_indexed_root,
         t10b_a_build_session_needs_an_eligible_unindexed_root,
         t10c_a_build_session_is_keyed_by_the_repository_root_itself,
         t10d_the_switch_refuses_every_build_session,
         p1b_doxygen_is_an_assignable_module_attribute,
         p1b_doctor_prints_a_doxygen_line_only_when_clew_is_detected,
         sj1_one_live_job_per_root_and_a_dead_one_is_replaced,
         sj2_one_build_at_a_time_in_the_daemon,
         t10e_a_repair_session_needs_an_indexed_root,
         t10f_for_build_is_passed_at_exactly_one_call_site,
         tm09a_no_query_session_while_a_build_runs_for_the_root,
         t25_the_child_gets_repo_and_never_claude_project_dir,
         t26_a_build_session_sends_index_only,
         t27a_the_listed_tree_is_stopped_after_the_parent_is_gone,
         t27b_a_reused_pid_is_not_signalled,
         t27c_descendants_of_nothing,
         t27f_a_sessions_own_child_is_found_by_the_token_in_its_environment,
         t27d_the_tree_is_listed_only_from_a_child_that_is_verifiably_alive,
         t27e_a_build_session_that_never_opened_has_nothing_to_stop,
         t28_pid_0_pid_1_this_process_and_a_dead_pid_are_never_signalled,
         tm01_a_build_is_one_refresh_call_judged_by_its_reply,
         tm02_a_reply_that_built_nothing,
         tm03_built_without_a_registry_entry_is_a_failure,
         tm05_a_second_build_for_another_root_is_refused,
         tm06_cancel_stops_the_session_once_and_a_later_build_starts_fresh,
         tm07_a_timeout_fails_loud_with_a_transcript,
         tm08_clews_own_failure_is_reported_in_its_words,
         tm10_every_job_end_writes_one_zero_token_row,
         tm11_a_build_makes_no_model_call,
         tm12_an_empty_build_is_a_failure_and_a_partial_one_is_degraded,
         tm13_an_unreadable_reply_fails_loud_and_keeps_the_raw_text,
         tm15_a_repair_is_the_same_job_with_a_forced_refresh,
         tm16_the_stop_is_counted_once_and_survivors_are_named,
         tm16b_the_stop_note_is_one_sentence_builder,
         db13a_leftovers_are_this_builds_temp_db_and_the_roots_doxygen_db,
         db13b_a_cancel_names_the_doxygen_db_in_the_reply_and_the_transcript,
         ec07_one_job_per_root_however_the_root_is_spelled,
         ec08_a_session_that_fails_to_open_fails_the_job,
         ec09_a_build_that_ends_with_nobody_waiting_still_reports,
         ec10_a_build_request_joins_a_live_refresh_of_the_root,
         ec11_a_root_indexed_meanwhile_is_not_an_error,
         ec11b_the_real_guard_refuses_a_build_session_the_rule_refuses,
         ec13_a_failed_build_that_left_a_registry_entry_can_be_retried,
         t11_an_over_limit_repo_is_refused_with_the_count_and_the_cost,
         t12_the_switch_refuses_the_tool,
         t17_cancel_with_nothing_running_is_not_an_error,
         t29_a_missing_doxygen_is_refused_before_anything_starts,
         ec05_wait_s_is_clamped,
         ec06_clew_not_detected,
         p3a_an_ineligible_target_is_refused_with_its_reason,
         tm04_a_long_build_returns_building_and_a_recall_reports_it,
         tm04b_a_short_build_is_reported_by_the_call_that_started_it,
         tm05b_the_tool_refuses_a_build_of_another_root,
         tm09b_questions_during_a_build_are_told_to_retry,
         t13_questions_on_an_unindexed_repo_name_clew_build_and_spawn_nothing,
         t30_the_refusal_carries_the_doxygen_instruction_when_doxygen_is_missing,
         p3b_search_enrichment_gets_only_the_kind_and_writes_no_row,
         tm10b_every_call_writes_one_zero_token_row,
         tm14_an_indexed_root_is_asked_its_health_and_gets_no_job,
         tm15b_force_rebuilds_only_an_index_clew_reports_as_degraded,
         tm15c_a_repair_asks_the_size_question_too,
         tm17_status_recalls_send_nothing_to_clew,
         ec07b_two_files_of_one_repo_share_one_job,
         ec09b_a_failure_nobody_waited_for_is_reported_once,
         ec09c_an_old_or_overridden_unreported_end_does_not_answer_a_new_ask,
         ec12_cancel_wins_over_the_preflight,
         ec14_cancel_wins_over_force,
         ec10b_a_live_refresh_of_the_root_is_reported_not_joined_as_a_build,
         n2_only_a_dead_session_is_relabelled_cancelled,
         n2b_a_cancelled_job_keeps_what_ended_it_in_the_transcript,
         n3_a_stop_nobody_saw_finish_means_survivors_unknown,
         t16_the_doctrine_names_clew_build_within_its_budget,
         sc5_no_shipped_text_states_the_old_rule,
         p4a_the_docstrings_state_the_new_contract]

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
    _BOOT.cleanup()
    sys.exit(1 if failed else 0)
