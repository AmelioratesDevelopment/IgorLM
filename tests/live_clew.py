#!/usr/bin/env python3
"""Manual integration tests for the clew bridge against the REAL stack: the local LLM
behind the balancer (:1235) and the real clew index of THIS repository.

Deliberately NOT named test_*.py — run-tests.sh must stay deterministic and hermetic, and
these need live services, take minutes, and judge model text by substring.

SAFETY: nothing here points clew-mcp at an unindexed GIT repository (clew would start a
whole-repo first build). The "unindexed" target is a fresh NON-git temp dir, which clew
itself refuses to auto-build, so IT-01 is safe even if the fix regressed. The ledger and
transcripts go to a throwaway directory, never ~/.local/state/igorlm.
IT-13 is the one IT-* test that builds an index: of a throwaway repository, in a throwaway
CLEW_STATE_HOME, so the host's registry and this repo's index are never touched by it.

NOTE: querying this repo's index lets clew (and IgorLM's freshness policy) refresh it
when sources changed since its last build — the normal behaviour for an indexed repo.

BUILD TESTS (feature_clew_index_build, added 2026-11-16). `CB-IT-*` are that plan's
IT-01..IT-08, prefixed because this file already has an IT-01. They run REAL clew builds,
but only of a temp git repo, into a temp CLEW_STATE_HOME: the real clew state home is never
read or written by them, and none calls a model. They need clew AND a doxygen with sqlite3
support. They are opt-in: name them, or pass `build` for all of them. CB-IT-01, -04, -07
and -08 drive the build JOB (`server._build_start` / `server._build_cancel`); CB-IT-03 (no
model reachable) and CB-IT-06 (the doxygen refusal) call the `clew_build` TOOL, added in
Phase 3. All six passed on 2026-11-16 (HEAD d7afb84); CB-IT-04 was then made to cancel
inside a build phase, during doxygen and during the parse workers.

Run: .venv/bin/python tests/live_clew.py [IT-01 IT-02 ...]   (default: all but CB-IT-*)
     .venv/bin/python tests/live_clew.py build               (every CB-IT-*)
"""
import contextlib
import glob
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from igorlm import clew_state  # noqa: E402
from igorlm import server  # noqa: E402

_STATE = tempfile.mkdtemp(prefix="igorlm-live-clew-")
server.LEDGER_DIR = _STATE
server.LEDGER = os.path.join(_STATE, "ledger.jsonl")

DIGEST = getattr(server.clew_digest, "fn", server.clew_digest)
SEARCH = getattr(server.search, "fn", server.search)
EXPLORE = getattr(getattr(server, "clew_explore", None), "fn",
                  getattr(server, "clew_explore", None))


def _registry_hash():
    path = os.path.join(clew_state.state_home(), "targets.json")
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def _clew_children():
    """PIDs of direct children of this process whose command line names clew-mcp."""
    kids = set()
    for p in glob.glob(f"/proc/{os.getpid()}/task/*/children"):
        try:
            with open(p) as f:
                kids.update(int(x) for x in f.read().split())
        except OSError:
            pass
    out = []
    for pid in kids:
        try:
            with open(f"/proc/{pid}/cmdline", "rb") as f:
                if b"clew-mcp" in f.read():
                    out.append(pid)
        except OSError:
            pass
    return out


class Skipped(Exception):
    """A test that could not run on this host. Reported as SKIP, never counted as passed."""


def _check(cond, msg):
    if not cond:
        raise AssertionError(msg)


def _transcript(out):
    m = re.search(r"transcript: (\S+\.json)", out)
    _check(m, f"no transcript path: {out[:300]}")
    with open(m.group(1)) as f:
        return json.load(f)


def it01_unindexed_dir_refused_registry_unchanged():
    before = _registry_hash()
    d = tempfile.mkdtemp(prefix="igorlm-it01-nongit-")
    out1 = DIGEST("who calls x?", target=d, subject="x")
    _check(out1.startswith("IGORLM ERROR") and "not indexed" in out1, out1[:300])
    if EXPLORE is not None:
        out2 = EXPLORE("who calls x?", target=d)
        _check(out2.startswith("IGORLM ERROR") and "not indexed" in out2, out2[:300])
    _check(_registry_hash() == before, "targets.json changed")
    os.rmdir(d)
    return "refused; targets.json byte-identical"


def it02_one_session_one_child():
    _check(_clew_children() == [], f"clew-mcp children before: {_clew_children()}")
    during = []
    with server._ClewSession(REPO) as s:
        r1 = s.call("search", {"text": "repo root", "limit": 3})
        during.append(len(_clew_children()))
        r2 = s.call("dossier", {"subject": "_repo_root", "max_body_lines": 5})
        r3 = s.call("dossier", {"subject": "_repo_root", "direction": "backward", "depth": 2,
                                "max_body_lines": 5})
        during.append(len(_clew_children()))
    for r in (r1, r2, r3):
        _check(not r[2], f"clew error: {r[1][:200]}")
    time.sleep(0.5)
    after = _clew_children()
    _check(during == [1, 1], f"children during: {during}")
    _check(after == [], f"children after close: {after}")
    return f"3 results ok; children during={during}, after={len(after)}"


def it03_status_through_reexpressed_clew_call():
    (tool, txt, err), = server._clew_call(REPO, [("index", {"action": "status"})])
    _check(tool == "index" and not err, txt[:200])
    json.loads(txt)
    state, detail = server._clew_status(REPO)
    _check(state in ("current", "data"), f"state={state} ({detail})")
    return f"status ok; state={state} ({detail})"


def it04_digest_with_file_target():
    out = DIGEST("where is _repo_root defined and who calls it?",
                 target=os.path.join(REPO, "igorlm", "server.py"), subject="_repo_root")
    _check("IGORLM ERROR" not in out, out[:400])
    _check("igorlm/server.py" in out or "server.py" in out, out[:600])
    return out[-600:]


def it05_explore_who_calls():
    t0 = time.monotonic()
    out = EXPLORE("Who calls _repo_root, and what does each caller do with the root it "
                  "returns?", target=REPO)
    secs = time.monotonic() - t0
    _check("IGORLM ERROR" not in out, out[:600])
    _check("server.py" in out, out[:600])
    names = [n for n in ("clew_digest", "_clew_enrich", "_clew_target", "clew_explore")
             if n in out]
    _check(names, f"no caller named: {out[:800]}")
    tr = _transcript(out)
    calls = [r for r in tr["records"] if r["type"] == "call"]
    _check(any(r["tool"] == "dossier" for r in calls), "no dossier call in transcript")
    return f"{secs:.1f}s, names={names}, calls={len(calls)}\n{out[-900:]}"


def it06_explore_multi_hop():
    out = EXPLORE("Trace the call path from the search tool down to where the clew-mcp "
                  "process is spawned.", target=REPO)
    _check("IGORLM ERROR" not in out, out[:600])
    hit = [n for n in ("_clew_enrich", "_clew_call", "_ClewSession") if n in out]
    _check(hit, f"chain not named: {out[:800]}")
    return f"named {hit} (MANUAL judgment needed)\n{out[-900:]}"


def it07_explore_absent_symbol():
    out = EXPLORE("Who calls frobnicate_widget_qq?", target=REPO)
    if out.startswith("IGORLM ERROR"):
        return "refused (expected): " + out[:300]
    _check("not found" in out.lower() or "no " in out.lower(), out[:600])
    return "answered (gated) — " + out[-400:]


def it08_search_enrichment():
    out = SEARCH("_repo_root", [os.path.join(REPO, "igorlm")], "where is it defined?")
    _check("clew dossier attached" in out, out[:400])
    return out[:300]


def it09_explore_smart():
    out = EXPLORE("Who calls _repo_root, and what does each caller do with the root it "
                  "returns?", target=REPO, model="smart")
    _check("IGORLM ERROR" not in out, out[:600])
    return out[-700:]


def it11_child_death_is_session_death():
    """RT for evaluator finding H1: when the clew-mcp child dies, mcp 2.0.0 raises
    MCPError(CONNECTION_CLOSED), not a transport error. The session must take that as
    death. The REAL child is killed while IDLE (between calls, so no build is touched)."""
    import signal
    with server._ClewSession(REPO) as s:
        s.call("search", {"text": "repo root", "limit": 1})
        kids = _clew_children()
        _check(len(kids) == 1, f"children: {kids}")
        os.kill(kids[0], signal.SIGKILL)
        time.sleep(0.5)
        try:
            s.call("search", {"text": "repo root", "limit": 1}, timeout=20)
            raise AssertionError("a call on a dead child returned a result")
        except server.ClewSessionDead as e:
            first = str(e)
        _check(s.dead, "session not marked dead")
        t0 = time.monotonic()
        try:
            s.call("search", {"text": "x"})
            raise AssertionError("a later call was not refused")
        except server.ClewSessionDead:
            pass
        _check(time.monotonic() - t0 < 1, "later call did not fail fast")
    time.sleep(0.5)
    _check(_clew_children() == [], f"children after close: {_clew_children()}")
    return f"ClewSessionDead ({first}); later call refused at once; 0 children"


def it12_detach_lets_the_child_finish_on_its_own():
    """M2 plumbing on a REAL child: the session finds its own child's pid, the child runs
    with clew's background refresh loop off, and a DETACHED session returns at once while
    the child ends through the normal teardown (no kill). (A real mid-build timeout cannot
    be staged on this repo: a forced rebuild takes ~0.6 s.)"""
    s = server._ClewSession(REPO).__enter__()
    s.call("search", {"text": "repo root", "limit": 1})
    kids = _clew_children()
    _check(s._pid is not None and kids == [s._pid], f"pid {s._pid} vs children {kids}")
    with open(f"/proc/{s._pid}/environ", "rb") as f:
        env = f.read().split(b"\0")
    _check(b"CLEW_REFRESH_INTERVAL=0" in env, "background refresh loop not disabled")
    _check(s._pid not in server._flock_holders(), "idle child holds a build lock")
    t0 = time.monotonic()
    s._detach()
    _check(time.monotonic() - t0 < 0.5 and s.detached, "detach waited")
    for _ in range(40):
        if not _clew_children():
            break
        time.sleep(0.25)
    _check(_clew_children() == [], f"detached child still running: {_clew_children()}")
    s._thread.join(5)
    _check(not s._thread.is_alive(), "session thread did not end")
    return f"pid found, loop off, detached child exited on its own in {time.monotonic()-t0:.1f}s"


def _stopped_inflight_session():
    """A real session whose child is SIGSTOPped with one request in flight (on a thread)."""
    import signal
    import threading
    s = server._ClewSession(REPO).__enter__()
    s.call("search", {"text": "repo root", "limit": 1})
    os.kill(s._pid, signal.SIGSTOP)
    box = {}

    def _call():
        try:
            box["result"] = s.call("search", {"text": "repo root", "limit": 1}, timeout=60)
        except Exception as e:                    # noqa: BLE001 — reported by the IT
            box["error"] = e
    t = threading.Thread(target=_call, daemon=True)
    t.start()
    time.sleep(0.5)
    return s, t, box


def it12b_detached_inflight_request_completes_then_child_exits():
    """M2 in-flight path: detach while a request is in flight; the child finishes it and
    then exits on its own (no kill)."""
    import signal
    s, t, box = _stopped_inflight_session()
    s._detach()
    os.kill(s._pid, signal.SIGCONT)
    t.join(30)
    _check("result" in box and not box["result"][2], f"in-flight call not served: {box}")
    for _ in range(40):
        if not _clew_children():
            break
        time.sleep(0.25)
    _check(_clew_children() == [], f"child still running: {_clew_children()}")
    return "in-flight request served after detach; child exited on its own"


def it12c_detached_child_is_capped_by_its_lifetime():
    """M2 cap: a detached child that never finishes is ended when its lifetime runs out."""
    s, t, box = _stopped_inflight_session()
    saved = server.CLEW_CHILD_MAX_LIFETIME
    server.CLEW_CHILD_MAX_LIFETIME = 1           # a constant, not a double
    try:
        s._detach()
        s._thread.join(30)
    finally:
        server.CLEW_CHILD_MAX_LIFETIME = saved
    _check(not s._thread.is_alive(), "owner task not cancelled at the lifetime cap")
    time.sleep(0.5)
    _check(_clew_children() == [], f"capped child still running: {_clew_children()}")
    t.join(5)
    return f"capped; 0 children; in-flight caller got {type(box.get('error')).__name__}"


def itb1_digest_resolves_misspelt_dotted_and_ambiguous_names():
    """IT-B1 (feature_igorlm_share_boost FR-18/FR-19): against this repository's real
    index, a misspelt and a dotted name are answered for what they meant (the head says
    so), and an ambiguous name the question qualifies is answered for that identity."""
    done = []
    for subject, question, want in (
            ("clew_digset", "where is clew_digset defined?", "answered for `clew_digest`"),
            ("_ClewSession.call", "what happens in _ClewSession.call on a timeout?",
             "answered for `call`"),
            ("main", "what does main in routing_mode.py do?", "routing_mode")):
        out = DIGEST(question, target=REPO, subject=subject)
        _check("IGORLM ERROR" not in out, out[:400])
        _check(want in out, f"{subject}: {out[:600]}")
        done.append(subject)
    return "answered: " + ", ".join(done)


def _split_repo(tmp):
    """A throwaway git repo with one source file and one nested git tree (so clew splits
    it into `first-party` and a vendored part). Returns its real path."""
    repo = os.path.realpath(os.path.join(tmp, "repo"))
    files = {"src/a.c": "int alpha_add(int a, int b) { return a + b; }\n"
                        "int alpha_twice(int a) { return alpha_add(a, a); }\n",
             "vendor/zlib/z.c": "int zeta_inflate(int n) { return n + 1; }\n"}
    for rel, text in files.items():
        path = os.path.join(repo, rel)
        os.makedirs(os.path.dirname(path))
        with open(path, "w") as f:
            f.write(text)
    git = ["git", "-c", "user.name=it13", "-c", "user.email=it13@example.invalid",
           "-c", "commit.gpgsign=false"]
    env = dict(os.environ, GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_NOSYSTEM="1")
    for d in (os.path.join(repo, "vendor", "zlib"), repo):       # the nested tree first
        for cmd in (["init", "-q"], ["add", "-A"], ["commit", "-q", "-m", "it13"]):
            done = subprocess.run(git + cmd, cwd=d, env=env, capture_output=True, text=True,
                                  timeout=60)
            _check(done.returncode == 0, f"git {cmd[0]} in {d}: {done.stderr[:300]}")
    return repo


def _clew_build_first_party(repo):
    """One REAL clew-mcp child (not through _ClewSession, which refuses a root that is not
    indexed yet) sent one index(refresh) for `first-party`. Returns (text, is_error). The
    child reads CLEW_STATE_HOME from this process's environment, which IT-13 has pointed
    at its throwaway directory."""
    import asyncio
    from mcp import ClientSession
    from mcp.client.stdio import StdioServerParameters, get_default_environment, stdio_client

    async def _run():
        env = dict(get_default_environment(), CLEW_STATE_HOME=clew_state.state_home(),
                   CLEW_REFRESH_INTERVAL="0")
        params = StdioServerParameters(command=server.CLEW_MCP, args=["--repo", repo], env=env)
        async with stdio_client(params) as (r, w), ClientSession(r, w) as sess:
            await sess.initialize()
            res = await sess.call_tool("index", {"action": "refresh", "target": repo,
                                                 "sub_index": "first-party"})
        text = "\n".join(c.text for c in res.content if getattr(c, "type", "") == "text")
        return text, bool(getattr(res, "is_error", False))
    return asyncio.run(asyncio.wait_for(_run(), 300))


def _built_parts():
    """{registry key: (mtime_ns, size) of its clew.db} for every part that has one, in the
    CLEW_STATE_HOME now in force. A new key is a first build; a changed pair a rebuild."""
    with open(os.path.join(clew_state.state_home(), "targets.json")) as f:
        reg = json.load(f)
    out = {}
    for key, e in reg.items():
        db = str(e.get("db_path", "")) if isinstance(e, dict) else ""
        if os.path.isfile(db):
            st = os.stat(db)
            out[key] = (st.st_mtime_ns, st.st_size)
    return out


def _inside(path, tmp_dirs):
    """True when `path` (bytes) is one of `tmp_dirs` or lies under one of them."""
    return any(path == d or path.startswith(d + b"/") for d in tmp_dirs)


def _uses_tmp(pid, tmp_dirs):
    """True when process `pid` is tied to the throwaway directory: its command line names
    it, its environment has CLEW_STATE_HOME inside it, or its cwd is inside it. A doxygen
    started by clew names neither in its argv, but inherits the environment and runs from a
    directory under the state home. Unreadable entries (an exited or foreign process) are
    skipped by the caller's OSError guard."""
    with open(f"/proc/{pid}/cmdline", "rb") as f:
        cmdline = f.read()
    if any(d in cmdline for d in tmp_dirs):
        return True
    with open(f"/proc/{pid}/environ", "rb") as f:
        for entry in f.read().split(b"\0"):
            if entry.startswith(b"CLEW_STATE_HOME=") and _inside(
                    entry[len(b"CLEW_STATE_HOME="):], tmp_dirs):
                return True
    return _inside(os.fsencode(os.readlink(f"/proc/{pid}/cwd")), tmp_dirs)


def _processes_using(tmp):
    """PIDs (not ours) left behind in the throwaway directory `tmp`: by command line, by
    CLEW_STATE_HOME in /proc/<pid>/environ, or by /proc/<pid>/cwd. Both the given and the
    resolved spelling of `tmp` are matched, since a cwd link is always resolved."""
    tmp_dirs = {os.fsencode(tmp), os.fsencode(os.path.realpath(tmp))}
    out = []
    for p in glob.glob("/proc/[0-9]*"):
        pid = int(p.split("/")[2])
        if pid == os.getpid():
            continue
        try:
            if _uses_tmp(pid, tmp_dirs):
                out.append(pid)
        except OSError:
            pass
    return out


def it13_sub_index_call_carries_target_and_starts_no_build():
    """IT-13 (bug_clew_explore_sub_index_target): against the REAL clew, the exact arguments
    _explore_args emits for a `sub_index` call are answered from that sub-index — not
    refused for a missing `target` — and start no build. No model is called.

    If the build is cut short (the 300 s cap, Ctrl-C), clew-mcp is ended but a doxygen it
    started may live on; the throwaway directory is then KEPT and the PIDs are printed."""
    if not os.access(server.CLEW_MCP, os.X_OK):
        raise Skipped(f"clew-mcp not found at {server.CLEW_MCP}")
    if not shutil.which("doxygen"):
        raise Skipped("doxygen is not installed (clew cannot build the throwaway index)")
    saved = os.environ.get("CLEW_STATE_HOME")
    tmp = tempfile.mkdtemp(prefix="igorlm-it13-")
    os.environ["CLEW_STATE_HOME"] = os.path.join(tmp, "clew-state")
    try:
        _check(clew_state.state_home().startswith(tmp), "state home is not the throwaway one")
        root = _split_repo(tmp)
        text, is_error = _clew_build_first_party(root)
        _check(not is_error, f"first-party build refused: {text[:400]}")
        try:
            verdict = json.loads(text)
        except ValueError:
            verdict = None
        # clew reports a failed build as JSON ok/built false, not as an MCP error
        _check(isinstance(verdict, dict) and verdict.get("ok") is True
               and verdict.get("built") is True, f"first-party build not ok: {text[:400]}")
        built = clew_state.lookup(root).built_sub_indexes
        _check("first-party" in built, f"first-party not built ({sorted(built)}): {text[:400]}")
        args, err = server._explore_args(
            "search", {"text": "alpha_add", "sub_index": "first-party"}, built, root)
        _check(err is None and args.get("target") == root, f"sanitiser: {args} / {err}")
        before = _built_parts()
        with server._ClewSession(root) as s:
            _tool_name, reply, reply_error = s.call("search", args)
        _check(not reply_error, f"clew error: {reply[:400]}")
        _check("without target" not in reply, reply[:400])
        _check(json.loads(reply).get("sub_index") == "first-party", reply[:400])
        _check("src/a.c" in reply, f"no hit for alpha_add (empty index?): {reply[:400]}")
        after = _built_parts()
        _check(after == before, f"a build or rebuild started: {before} -> {after}")
        time.sleep(0.5)
        _check(_clew_children() == [], f"children after close: {_clew_children()}")
        return f"answered from first-party with target={root}; built parts {sorted(after)}"
    finally:
        if saved is None:
            os.environ.pop("CLEW_STATE_HOME", None)
        else:
            os.environ["CLEW_STATE_HOME"] = saved
        left = _processes_using(tmp)
        if left:
            print(f"IT-13: processes still using {tmp} (kept, not removed): {left}")
        else:
            shutil.rmtree(tmp, ignore_errors=True)


# ---- feature_clew_index_build: real builds of a temp repo into a temp state home -------
BUILD_WAIT = 600                      # s allowed to one small real build
_GIT = shutil.which("git") or "git"


def _make_repo(root, files):
    """A real git repository of `files` small Python modules, committed."""
    os.makedirs(os.path.join(root, "pkg"))
    for i in range(files):
        with open(os.path.join(root, "pkg", f"mod_{i}.py"), "w") as f:
            f.write(f"def live_helper_{i}(x):\n    return x + {i}\n\n\n"
                    f"def live_fn_{i}(x):\n    return live_helper_{i}(x) * 2\n")
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env.update(GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_NOSYSTEM="1")
    ident = ("-c", "user.name=igorlm-live", "-c", "user.email=live@example.invalid",
             "-c", "commit.gpgsign=false")
    for args in (("init", "-q"), ("add", "-A"), ("commit", "-q", "-m", "seed")):
        subprocess.run((_GIT,) + ident + args, cwd=root, env=env, check=True,
                       stdin=subprocess.DEVNULL, capture_output=True)
    return root


@contextlib.contextmanager
def _build_sandbox(files=10):
    """(dir, repo, state home): a temp git repo and a temp CLEW_STATE_HOME for this
    process, with an empty job table. The real clew state home is out of reach inside."""
    with tempfile.TemporaryDirectory(prefix="igorlm-live-build-") as tmp:
        d = os.path.realpath(tmp)
        state = os.path.join(d, "clew-state")
        os.makedirs(state)
        repo = _make_repo(os.path.join(d, "repo"), files)
        saved_env = os.environ.get("CLEW_STATE_HOME")
        saved_jobs = dict(server._clew_jobs)
        os.environ["CLEW_STATE_HOME"] = state
        server._clew_jobs.clear()
        try:
            yield d, repo, state
        finally:
            running = server._build_job()
            if running is not None:
                server._build_cancel(running["root"])
            server._clew_jobs.clear()
            server._clew_jobs.update(saved_jobs)
            if saved_env is None:
                os.environ.pop("CLEW_STATE_HOME", None)
            else:
                os.environ["CLEW_STATE_HOME"] = saved_env


def _build(repo, repair=False):
    """Run one real build job to its end; the job record."""
    facts = {"doxygen": clew_state.doxygen_ready(server.DOXYGEN)._asdict()}
    job, how = server._build_start(repo, repair=repair, facts=facts)
    _check(how == "started", f"build not started: {how}")
    job["thread"].join(BUILD_WAIT)
    _check(not job["thread"].is_alive(), f"build still running after {BUILD_WAIT}s")
    return job


def _repo_snapshot(repo):
    """Every file of the repo (the .git directory aside) with its size and mtime, plus
    `git status --porcelain`."""
    listing = []
    for base, dirs, names in os.walk(repo):
        dirs[:] = sorted(x for x in dirs if x != ".git")
        for name in sorted(names):
            st = os.stat(os.path.join(base, name))
            listing.append((os.path.relpath(os.path.join(base, name), repo), st.st_size,
                            st.st_mtime_ns))
    status = subprocess.run([_GIT, "-C", repo, "status", "--porcelain"], check=True,
                            capture_output=True, text=True).stdout
    return listing, status


def _strays(paths):
    """Processes of this user, other than this one, whose command line or working
    directory names one of `paths` (the temp repo, the temp state home)."""
    found = []
    for proc in glob.glob("/proc/[0-9]*"):
        pid = int(os.path.basename(proc))
        if pid == os.getpid():
            continue
        try:
            with open(f"{proc}/cmdline", "rb") as f:
                cmd = f.read().replace(b"\0", b" ").decode(errors="replace")
            cwd = os.readlink(f"{proc}/cwd")
        except OSError:
            continue
        if any(p in cmd or cwd.startswith(p) for p in paths):
            found.append((pid, cmd[:80]))
    return found


def _state_files(state):
    """Every file under the temp state home with its size (the leftover report)."""
    out = []
    for base, _, names in os.walk(state):
        for name in names:
            path = os.path.join(base, name)
            out.append(f"{os.path.relpath(path, state)}={os.path.getsize(path)}")
    return sorted(out)


def cbit01_build_then_query_and_the_repo_is_untouched():
    """CB-IT-01 + CB-IT-02 (SC-1, NFR-2)."""
    with _build_sandbox() as (d, repo, state):
        before = _repo_snapshot(repo)
        job = _build(repo)
        _check(job["state"] == "done", f"state {job['state']}: {job['detail']}")
        _check(clew_state.lookup(repo).indexed, "lookup says not indexed after the build")
        _check((job["reply"].indexed_files or 0) > 0, f"no indexed file: {job['reply']}")
        with server._ClewSession(repo) as sess:
            tool, text, err = sess.call("dossier", {"subject": "live_fn_3"})
        _check(not err and clew_state.found(tool, text), f"dossier found nothing: {text[:200]}")
        _check(_repo_snapshot(repo) == before, "the build changed the repository")
        time.sleep(1)
        _check(not _clew_children(), "a clew-mcp child is still running")
        _check(not _strays([repo, state]), f"stray processes: {_strays([repo, state])}")
        return job["detail"]


PHASE_WAIT = 120                      # s allowed for a build to reach the phase to cancel in
RELOCK_MAX = 5.0                      # s a rebuild may take to get clew's build lock


def _comm(pid):
    try:
        with open(f"/proc/{pid}/comm") as f:
            return f.read().strip()
    except OSError:
        return ""


def _build_phase(child):
    """(phase, descendants) of the build whose clew-mcp is `child`: "doxygen" while its
    doxygen runs, "parse" while clew's parse workers run (forks of clew-mcp, so they carry
    its process name), "" otherwise. A 3,000-file build showed git at 0.8 s, doxygen from
    2.0 to 4.0 s, nothing, then 8 parse workers from 4.8 to 5.8 s, then clew-mcp alone until
    24 s (probe of 2026-11-17)."""
    kids = server._descendants(child) or []
    names = [_comm(pid) for pid, _ in kids]
    if "doxygen" in names:
        return "doxygen", kids
    if _comm(child) and _comm(child) in names:
        return "parse", kids
    return "", kids


def _child_of(job):
    sess = job.get("session")
    return getattr(sess, "_pid", None) if sess else None


def _await_phase(job, phase):
    """Poll every 20 ms until the build is in `phase` on two polls in a row, with at
    least one same process in both (a child forked but not yet exec'd carries clew-mcp's
    name for a moment); its descendants at that moment."""
    deadline, before = time.monotonic() + PHASE_WAIT, set()
    while time.monotonic() < deadline and job["thread"].is_alive():
        child = _child_of(job)
        now, kids = _build_phase(child) if child else ("", [])
        kids = kids if now == phase else []
        if before & set(kids):
            return kids
        before = set(kids)
        time.sleep(0.02)
    raise AssertionError(f"the build never reached its {phase} phase within {PHASE_WAIT} s "
                         f"(state {job['state']})")


def _relock_s(repo):
    """Start a second build at once; seconds until its clew-mcp holds an flock (clew's
    build lock is its only one), or None when that is not seen within RELOCK_MAX."""
    t0 = time.monotonic()
    again, how = server._build_start(repo)
    _check(how == "started", f"second build: {how}")
    while time.monotonic() - t0 < RELOCK_MAX * 2 and again["thread"].is_alive():
        child = _child_of(again)
        if child and child in server._flock_holders():
            return time.monotonic() - t0, again
        time.sleep(0.05)
    return (time.monotonic() - t0 if again["state"] == "done" else None), again


def _cancel_in(phase):
    """One CB-IT-04 case: cancel a 3,000-file build while it is in `phase`."""
    with _build_sandbox(files=3000) as (d, repo, state):
        job, how = server._build_start(repo)
        _check(how == "started", how)
        kids = _await_phase(job, phase)
        child, names = _child_of(job), sorted({_comm(pid) for pid, _ in kids} - {""})
        t0 = time.monotonic()
        cancelled = server._build_cancel(repo)
        took = time.monotonic() - t0
        _check(cancelled is job and job["state"] == "cancelled",
               f"state {job['state']}: {job['detail']}")
        _check(job["survivors"] == [], f"survivors: {job['survivors']}")
        alive = [pid for pid, start in kids if server._proc_start(pid) == start]
        _check(not alive, f"processes of the {phase} phase survived the cancel: {alive}")
        time.sleep(1)
        _check(not _clew_children(), "a clew-mcp child is still running")
        _check(not _strays([repo, state]), f"stray processes: {_strays([repo, state])}")
        locks = glob.glob(os.path.join(glob.escape(state), "targets", "*", "clew.db.buildlock"))
        held = {lock: server._flock_holders(lock) for lock in locks}
        _check(not any(held.values()), f"clew's build lock is still held: {held}")
        _check(not clew_state.lookup(repo).indexed, "a cancelled build reads as indexed")
        dox = clew_state.doxygen_db_path(repo)
        if os.path.isfile(dox):                   # D-B13: named by its real path
            _check(dox in job["detail"], f"doxygen db not named: {job['detail']}")
        for tmp in glob.glob(os.path.join(glob.escape(state), "targets", "*",
                                          f"clew.db.{child}.tmp")):
            _check(tmp in job["detail"] and "accumulate" in job["detail"], job["detail"])
        left = _state_files(state)
        relock, again = _relock_s(repo)
        server._build_cancel(repo)
        _check(relock is not None and relock < RELOCK_MAX,
               f"the rebuild did not take clew's build lock within {RELOCK_MAX} s")
        _check(again["survivors"] == [], f"second build survivors: {again['survivors']}")
        return (f"{phase}: cancelled with {len(kids)} descendant(s) {names} alive, "
                f"cancel {took:.2f} s, rebuild took the lock after {relock:.2f} s; "
                f"left: {left}")


def cbit04_cancel_leaves_no_process_and_no_held_lock():
    """CB-IT-04 + CB-IT-05 (FR-7, NFR-6, SC-8): cancel a 3,000-file build INSIDE a build
    phase, once while doxygen runs and once while clew's parse workers run (a fixed sleep
    landed in the gap between them on the first live run). Each time: survivors [], none
    of the processes alive at the cancel is left, nothing holds clew's build lock, and an
    immediate rebuild takes that lock in under RELOCK_MAX s instead of waiting 180 s."""
    return " | ".join(_cancel_in(phase) for phase in ("doxygen", "parse"))


def cbit07_an_empty_build_fails_and_force_repairs_it():
    """CB-IT-07 (FR-16, FR-17, SC-7): a doxygen that passes clew's probe and then fails,
    first on the PATH of this one process. UNVERIFIED that this reproduces the spike's
    empty index (ok: true, built: true, indexed_files "0"); if clew answers ok: false
    instead, that reply shape is the finding."""
    with _build_sandbox() as (d, repo, state):
        fake = os.path.join(d, "fakebin")
        os.makedirs(fake)
        with open(os.path.join(fake, "doxygen"), "w") as f:
            f.write('#!/bin/sh\nif [ "$1" = "-g" ]; then echo "GENERATE_SQLITE3 = NO"; '
                    'exit 0; fi\nexit 1\n')
        os.chmod(os.path.join(fake, "doxygen"), 0o755)
        saved = os.environ["PATH"]
        os.environ["PATH"] = fake + os.pathsep + saved
        try:
            empty = _build(repo)
        finally:
            os.environ["PATH"] = saved
        _check(empty["state"] == "failed" and "EMPTY" in empty["detail"],
               f"state {empty['state']}: {empty['detail']}")
        state_now, detail = server._clew_status(repo)
        _check(state_now == "partial", f"status {state_now}: {detail}")
        note = server._clew_ensure_fresh(repo, 0)
        _check("DEGRADED" in note and "force=True" in note, f"freshness note: {note!r}")
        repaired = _build(repo, repair=True)
        _check(repaired["state"] == "done", f"repair {repaired['state']}: {repaired['detail']}")
        _check((repaired["reply"].indexed_files or 0) > 0, f"still empty: {repaired['reply']}")
        return f"{empty['detail'][:120]} … then {repaired['detail']}"


def cbit08_questions_never_build_under_clew_130():
    """CB-IT-08 (FR-10, SC-2): clew_digest and clew_explore on an unindexed temp repo,
    with CLAUDE_PROJECT_DIR naming another unindexed temp repo. Both refuse before any
    spawn (and so before any model call), and neither repo is registered."""
    with _build_sandbox() as (d, repo, state):
        other = _make_repo(os.path.join(d, "other"), 3)
        saved = os.environ.get("CLAUDE_PROJECT_DIR")
        os.environ["CLAUDE_PROJECT_DIR"] = other
        try:
            digest = DIGEST("who calls live_fn_3", repo, subject="live_fn_3")
            explore = EXPLORE("who calls live_fn_3", repo)
        finally:
            if saved is None:
                os.environ.pop("CLAUDE_PROJECT_DIR", None)
            else:
                os.environ["CLAUDE_PROJECT_DIR"] = saved
        for out in (digest, explore):
            _check(out.startswith("IGORLM ERROR") and "not indexed" in out, out[:200])
        _check(not _clew_children(), "a clew-mcp was started")
        _check(not os.path.exists(os.path.join(state, "targets.json")),
               "clew registered something in the temp state home")
        _check(not (clew_state.lookup(repo).indexed or clew_state.lookup(other).indexed),
               "a repo reads as indexed")
        return digest[:100]


def _build_rows(since):
    """The clew_build ledger rows written after the first `since` rows of this run."""
    if not os.path.exists(server.LEDGER):
        return []
    with open(server.LEDGER) as f:
        rows = [json.loads(line) for line in f if line.strip()]
    return [r for r in rows[since:] if r.get("tool") == "clew_build"]


def _ledger_len():
    if not os.path.exists(server.LEDGER):
        return 0
    with open(server.LEDGER) as f:
        return sum(1 for line in f if line.strip())


def cbit03_the_tool_builds_with_no_model_reachable():
    """CB-IT-03 (NFR-1, SC-1, FR-11): `clew_build`, the tool, on the temp repo while the
    balancer address of this process points at a closed port. It still reports built, a
    second call says already indexed, and every row it wrote claims no token."""
    with _build_sandbox() as (d, repo, state):
        before = _ledger_len()
        saved = server.BALANCER
        server.BALANCER = "http://127.0.0.1:9/v1"        # the discard port: nothing listens
        try:
            out = server.clew_build(target=repo, wait_s=BUILD_WAIT)
            again = server.clew_build(target=repo)
        finally:
            server.BALANCER = saved
        _check(out.startswith("built the clew index"), out[:300])
        _check(clew_state.lookup(repo).indexed, "lookup says not indexed after the build")
        _check("already indexed" in again and "IGORLM ERROR" not in again, again[:300])
        rows = _build_rows(before)
        _check(sorted(r["note"] for r in rows) == ["done", "indexed", "job:done"],
               f"rows: {[r['note'] for r in rows]}")
        for r in rows:
            _check(r["prompt_tokens"] == r["completion_tokens"] == 0
                   and r["est_claude_tokens_avoided"] == 0, f"a row claims tokens: {r}")
        time.sleep(1)
        _check(not _clew_children(), "a clew-mcp child is still running")
        return out.splitlines()[0][:200]


def cbit06_without_doxygen_the_tool_refuses_and_registers_nothing():
    """CB-IT-06 (FR-15, SC-6): `server.DOXYGEN` names a missing program. The tool refuses
    in under a second with the instruction, a question's refusal carries the same
    instruction, no clew-mcp is started and the temp registry does not gain the repo."""
    with _build_sandbox() as (d, repo, state):
        saved = server.DOXYGEN
        server.DOXYGEN = os.path.join(d, "no-such-doxygen")
        try:
            t0 = time.monotonic()
            out = server.clew_build(target=repo)
            took = time.monotonic() - t0
            digest = DIGEST("who calls live_fn_3", repo, subject="live_fn_3")
        finally:
            server.DOXYGEN = saved
        _check(out.startswith("IGORLM ERROR") and "sudo apt install doxygen" in out,
               out[:300])
        _check(took < 5.0, f"the refusal took {took:.2f} s")
        _check("clew_build(target=" in digest and "sudo apt install doxygen" in digest,
               digest[:400])
        _check(server._build_job() is None and not _clew_children(), "something was started")
        _check(not os.path.exists(os.path.join(state, "targets.json")),
               "clew registered something in the temp state home")
        return f"refused in {took:.2f} s: {out[:120]}"


BUILD_TESTS = {"CB-IT-01": cbit01_build_then_query_and_the_repo_is_untouched,
               "CB-IT-03": cbit03_the_tool_builds_with_no_model_reachable,
               "CB-IT-04": cbit04_cancel_leaves_no_process_and_no_held_lock,
               "CB-IT-06": cbit06_without_doxygen_the_tool_refuses_and_registers_nothing,
               "CB-IT-07": cbit07_an_empty_build_fails_and_force_repairs_it,
               "CB-IT-08": cbit08_questions_never_build_under_clew_130}

TESTS = {"IT-01": it01_unindexed_dir_refused_registry_unchanged,
         "IT-02": it02_one_session_one_child,
         "IT-03": it03_status_through_reexpressed_clew_call,
         "IT-04": it04_digest_with_file_target,
         "IT-05": it05_explore_who_calls,
         "IT-06": it06_explore_multi_hop,
         "IT-07": it07_explore_absent_symbol,
         "IT-08": it08_search_enrichment,
         "IT-09": it09_explore_smart,
         "IT-11": it11_child_death_is_session_death,
         "IT-12": it12_detach_lets_the_child_finish_on_its_own,
         "IT-12b": it12b_detached_inflight_request_completes_then_child_exits,
         "IT-12c": it12c_detached_child_is_capped_by_its_lifetime,
         "IT-13": it13_sub_index_call_carries_target_and_starts_no_build,
         "IT-B1": itb1_digest_resolves_misspelt_dotted_and_ambiguous_names}

if __name__ == "__main__":
    want = []
    for arg in sys.argv[1:] or list(TESTS):
        want += list(BUILD_TESTS) if arg == "build" else [arg]
    failed = skipped = 0
    for tid in want:
        t0 = time.monotonic()
        try:
            note = {**TESTS, **BUILD_TESTS}[tid]()
            print(f"PASS {tid} ({time.monotonic() - t0:.1f}s): {note}\n")
        except Skipped as e:
            skipped += 1
            print(f"SKIP {tid} (NOT RUN): {e}\n")
        except Exception as e:
            failed += 1
            print(f"FAIL {tid} ({time.monotonic() - t0:.1f}s): {type(e).__name__}: {e}\n")
    print(f"{len(want) - failed - skipped}/{len(want)} passed, {skipped} skipped; "
          f"ledger + transcripts in {_STATE}")
    sys.exit(1 if failed else 0)
