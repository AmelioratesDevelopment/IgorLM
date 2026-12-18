#!/usr/bin/env python3
"""bug_daemon_slow_stop Phase 2 (H2; FR-6, FR-7, NFR-1, NFR-4, EC-8): the http daemon exits
promptly on SIGTERM, whatever is in flight, and cleans up its own children first.

Why it matters (H2): uvicorn's lifespan shutdown waited, with no bound, for every in-flight
synchronous tool call (mcp's run_sync cannot be cancelled), so a digest still waiting on the LLM
kept a stopping daemon alive past the unit's TimeoutStopSec=10 and systemd SIGKILLed it. Measured
before the fix: 17.1 s for a tool call with 17 s left. And uvicorn re-raises SIGTERM under the
default handler, so atexit never ran: the history-scan child of a daemon run outside systemd
leaked (Phase 6 LOW L4).

Pinned:

  * RT-3 (NFR-1, NFR-4): a staged real daemon exits <= 1 s after SIGTERM when idle, and <= 5 s
    after SIGTERM with one `tools/call run_and_digest` (`exec sleep 20`) in flight over a raw
    HTTP POST /mcp, SIGTERM sent about 3 s into the call,
  * RT-3 (EC-8): a second SIGTERM during the grace exits at once (<= 1.5 s after it),
  * RT-4 (FR-6): one real MCP SDK client session (mcp.client.streamable_http, initialized once)
    gets a valid answer from a new daemon on the same port after the old one was SIGTERMed,
    with no re-initialize (stateless http),
  * RT-8 (FR-7, L4): with the history scan on and its child running, SIGTERM to the daemon's
    pid alone (no systemd cgroup kill here) leaves no scan child behind within 5 s,
  * shutdown.BoundedServer (Task 2.1): its handle_exit still reaches uvicorn's and
    sse_starlette's class-level patch (should_exit on both, so open SSE streams end), arms the
    watchdog without starting a thread in the handler, exits (through its exit_now seam, a
    recorder here) about hard_s after one signal, and at once after a second,
  * shutdown.Cleanup (Task 2.2): every step runs once however often it is called, a step that
    raises does not stop the others, and a step that blocks is abandoned at the budget;
    shutdown.hard_seconds() reads IGORLM_SHUTDOWN_HARD_S and ignores a value that is not a
    finite number in (0, MAX_HARD_S].

MOCKING (RULE 5): RTM-2 only, APPROVED by the user 2026-11-19 (bug_daemon_slow_stop "User
decisions"): a fake scan child that sleeps. It is an `sh` script named by
IGORLM_HISTORY_SCAN_PYTHON (the interpreter the daemon runs its scan child with), which
records its pid and `exec`s `sleep 600`, so the daemon's real scheduler starts a child that is
still running when SIGTERM arrives. Nothing else is doubled: every daemon is the real
igorlm/server.py (`--transport http`) in its own process, the MCP client is the real SDK, and
the run_and_digest script is a real bash child.

HERMETIC: balancer_stage.stage() points HOME and the config files into a throwaway directory;
LM Studio, the balancer and the vision port are closed ports; no `lms` exists; the unit names
are staged ones no unit has; each daemon runs on a free non-live port and is signalled by its
own pid only. Every process this test signals is one it started (a daemon, the script child
whose pid the script wrote, the fake scan child whose pid it wrote).

Run: .venv/bin/python tests/test_daemon_sigterm.py (from the repo root)
"""
import http.client
import json
import os
import shutil
import signal
import socket
import stat
import subprocess
import sys
import tempfile
import threading
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))
import balancer_stage as st  # noqa: E402

FILES = st.stage("igorlm-sigterm-")
FILES.write_toml(st.toml_engine("local", st.closed_url(), "test-local-model"))
_NOWHERE = os.path.join(tempfile.gettempdir(), "no-such-dir-igorlm-sigterm")
WORK = tempfile.mkdtemp(prefix="igorlm-sigterm-work-")
START_WAIT_S = 60
IDLE_EXIT_S = 1.0               # NFR-4
BUSY_EXIT_S = 5.0               # NFR-1
SECOND_SIGNAL_EXIT_S = 1.5      # EC-8
SCAN_GONE_S = 5.0               # RT-8
CALL_S = 20                     # the in-flight call's sleep
TERM_AT_S = 3.0                 # SIGTERM this far into the call


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


PORT = _free_port()
HOST = f"127.0.0.1:{PORT}"
os.environ.update({
    "IGORLM_LMS": os.path.join(_NOWHERE, "lms"),
    "IGORLM_NVIDIA_SMI": os.path.join(_NOWHERE, "nvidia-smi"),
    "IGORLM_CLEW_MCP": os.path.join(_NOWHERE, "clew-mcp"),
    "IGORLM_LMSTUDIO": st.closed_url() + "/v1",
    "IGORLM_VISION_PORT": st.closed_url().rsplit(":", 1)[1],
    "IGORLM_DAEMON_PORT": str(PORT),
    "IGORLM_LMSTUDIO_HOME": tempfile.mkdtemp(prefix="igorlm-sigterm-lms-"),
    "IGORLM_DAEMON_UNIT": "igorlm-test-no-such-unit-sigterm.service",
    "IGORLM_BALANCER_UNIT": "igorlm-test-no-such-unit-sigterm-balancer.service",
    "IGORLM_AUTORESOLVE": "0",
    "IGORLM_EVIDENCE_HOLDOUT": "0",
    "IGORLM_HISTORY_SCAN": "0",
})
for _k in ("IGORLM_CHAT_MODEL", "IGORLM_LMS_WAKE_GATE", "IGORLM_BALANCER_PORT",
           "IGORLM_LMSTUDIO_AUTOSTART", "XDG_STATE_HOME", "CLEW_STATE_HOME",
           "IGORLM_HISTORY_SCAN_FIRST_S", "IGORLM_HISTORY_SCAN_PYTHON",
           "IGORLM_SHUTDOWN_HARD_S"):
    os.environ.pop(_k, None)

# RTM-2's fake scan child: records its pid, then sleeps until killed.
RTM2_SOURCE = """#!/bin/sh
echo $$ > "$RTM2_PIDFILE"
exec sleep 600
"""

_procs = []
_strays = []                    # pid files of children this test must reap at the end


# ---- helpers ---------------------------------------------------------------------------------
def start_daemon(env=None):
    """The real igorlm/server.py daemon in its own process, answering; the Popen. Every
    daemon runs on the one PORT, so an earlier one must have exited first."""
    running = [p.pid for p in _procs if p.poll() is None]
    assert not running, f"a staged daemon still holds the port: {running}"
    log = open(os.path.join(WORK, "daemon.log"), "ab")
    p = subprocess.Popen([sys.executable, os.path.join(ROOT, "igorlm", "server.py"),
                          "--transport", "http", "--host", "127.0.0.1", "--port", str(PORT)],
                         stdin=subprocess.DEVNULL, stdout=log, stderr=log,
                         start_new_session=True, cwd=os.environ["HOME"],
                         env=dict(os.environ, **(env or {})))
    log.close()
    _procs.append(p)
    deadline = time.monotonic() + START_WAIT_S
    while time.monotonic() < deadline:
        assert p.poll() is None, f"the staged daemon exited ({p.returncode}): see {WORK}"
        try:
            conn = http.client.HTTPConnection("127.0.0.1", PORT, timeout=5)
            conn.request("GET", "/settings/api/home", headers={"Host": HOST})
            if conn.getresponse().status == 200:
                return p
        except OSError:
            pass
        time.sleep(0.2)
    raise AssertionError(f"the staged daemon did not answer within {START_WAIT_S} s")


def term_and_time(p, limit=CALL_S + 10):
    """SIGTERM `p` (its pid only) and return the seconds until it exited (`limit` + 1 when it
    had not; it is then SIGKILLed so the run goes on)."""
    began = time.monotonic()
    p.send_signal(signal.SIGTERM)
    try:
        p.wait(limit)
    except subprocess.TimeoutExpired:
        p.kill()
        p.wait()
        return limit + 1
    return time.monotonic() - began


def end_all():
    """Only ever processes this test started; then the staged directories."""
    for p in _procs:
        if p.poll() is None:
            p.kill()
            p.wait()
    for pid_file in _strays:
        pid = read_pid(pid_file)
        if pid and alive(pid):
            os.kill(pid, signal.SIGKILL)
    for d in (WORK, os.environ["IGORLM_LMSTUDIO_HOME"]):
        shutil.rmtree(d, ignore_errors=True)


def read_pid(path):
    try:
        with open(path) as f:
            return int(f.read().strip() or 0) or None
    except (OSError, ValueError):
        return None


def alive(pid):
    """True while `pid` runs (a zombie or a reaped pid is gone)."""
    try:
        with open(f"/proc/{pid}/stat") as f:
            return f.read().rsplit(")", 1)[1].split()[0] != "Z"
    except (OSError, IndexError):
        return False


def wait_for(predicate, timeout):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.05)
    return predicate()


def post_tool_call(script, sink):
    """One raw `tools/call run_and_digest` POST /mcp (as a stateless client sends it); the
    status or the error goes to `sink`."""
    body = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                       "params": {"name": "run_and_digest",
                                  "arguments": {"script": script, "question": "done?"}}})
    headers = {"Content-Type": "application/json", "Host": HOST,
               "Accept": "application/json, text/event-stream"}
    try:
        conn = http.client.HTTPConnection("127.0.0.1", PORT, timeout=CALL_S + 20)
        conn.request("POST", "/mcp", body, headers)
        r = conn.getresponse()
        sink.append((r.status, r.read()[:300]))
    except (OSError, http.client.HTTPException) as e:
        sink.append(repr(e))


def busy_daemon(tag):
    """A daemon with one run_and_digest call in flight about TERM_AT_S into it; (Popen, the
    script child's pid file)."""
    pid_file = os.path.join(WORK, f"script-{tag}.pid")
    _strays.append(pid_file)
    p = start_daemon()
    sink = []
    threading.Thread(target=post_tool_call, daemon=True,
                     args=(f"echo $$ > {pid_file}; exec sleep {CALL_S}", sink)).start()
    posted = time.monotonic()
    assert wait_for(lambda: read_pid(pid_file), 10), f"the tool's script never ran: {sink}"
    time.sleep(max(0.0, TERM_AT_S - (time.monotonic() - posted)))
    assert p.poll() is None and not sink, ("the call is still in flight", sink)
    return p, pid_file


# ---- RT-3 ------------------------------------------------------------------------------------
def rt3_an_idle_daemon_exits_within_a_second_of_sigterm():
    p = start_daemon()
    took = term_and_time(p)
    print(f"  exited {took:.2f} s after SIGTERM")
    assert took <= IDLE_EXIT_S, f"RT-3 (NFR-4): idle exit took {took:.1f} s"


def rt3_an_in_flight_tool_call_does_not_hold_the_exit_past_five_seconds():
    p, _pid_file = busy_daemon("rt3")
    took = term_and_time(p)
    print(f"  exited {took:.2f} s after SIGTERM")
    assert took <= BUSY_EXIT_S, f"RT-3 (NFR-1): exit with a call in flight took {took:.1f} s"


def ec8_a_second_sigterm_during_the_grace_exits_at_once():
    p, _pid_file = busy_daemon("ec8")
    p.send_signal(signal.SIGTERM)
    time.sleep(0.5)
    assert p.poll() is None, "still in its grace after the first SIGTERM"
    took = term_and_time(p)
    print(f"  exited {took:.2f} s after SIGTERM")
    assert took <= SECOND_SIGNAL_EXIT_S, f"EC-8: the second SIGTERM's exit took {took:.1f} s"


# ---- RT-4 ------------------------------------------------------------------------------------
def rt4_one_client_session_keeps_working_across_a_daemon_restart():
    import anyio
    from mcp.client.session import ClientSession
    from mcp.client.streamable_http import streamable_http_client

    def text(result):
        assert not result.is_error, result
        return "".join(getattr(c, "text", "") for c in result.content)

    async def scenario():
        p = start_daemon()
        async with streamable_http_client(f"http://{HOST}/mcp") as streams:
            async with ClientSession(streams[0], streams[1]) as session:
                await session.initialize()
                first = text(await session.call_tool("savings_report", {}))
                await anyio.to_thread.run_sync(term_and_time, p)
                fresh = await anyio.to_thread.run_sync(start_daemon)
                second = text(await session.call_tool("savings_report", {}))
        await anyio.to_thread.run_sync(term_and_time, fresh)
        return first, second

    first, second = anyio.run(scenario)
    assert first.strip() and second.strip(), (first[:200], second[:200])


# ---- RT-8 ------------------------------------------------------------------------------------
def rt8_sigterm_leaves_no_history_scan_child_behind():
    fake = os.path.join(WORK, "fake-scan-python")
    with open(fake, "w") as f:
        f.write(RTM2_SOURCE)
    os.chmod(fake, os.stat(fake).st_mode | stat.S_IXUSR)
    pid_file = os.path.join(WORK, "scan-child.pid")
    _strays.append(pid_file)
    p = start_daemon({"IGORLM_HISTORY_SCAN": "1", "IGORLM_HISTORY_SCAN_FIRST_S": "0.2",
                      "IGORLM_HISTORY_SCAN_PYTHON": fake, "RTM2_PIDFILE": pid_file})
    assert wait_for(lambda: read_pid(pid_file) and alive(read_pid(pid_file)), 15), \
        "the daemon's scheduler never started the (fake) scan child"
    child = read_pid(pid_file)
    term_and_time(p)
    assert wait_for(lambda: not alive(child), SCAN_GONE_S), \
        f"RT-8: the scan child {child} outlived the daemon by {SCAN_GONE_S:g} s"


# ---- shutdown.Cleanup and hard_seconds (Task 2.2) --------------------------------------------
def cleanup_runs_each_step_once_and_abandons_a_blocked_one():
    from igorlm import shutdown
    ran, release = [], threading.Event()

    def boom():
        ran.append("boom")
        raise RuntimeError("a step that fails")

    steps = (("first", lambda: ran.append("first")), ("boom", boom),
             ("blocked", release.wait), ("last", lambda: ran.append("last")))
    cleanup = shutdown.Cleanup(steps, budget_s=0.3)
    began = time.monotonic()
    cleanup.run()
    took = time.monotonic() - began
    release.set()
    assert sorted(ran) == ["boom", "first", "last"], ran
    assert took < 1.0, f"a blocked step held the cleanup {took:.1f} s"
    cleanup.run()                                  # idempotent: nothing runs twice
    assert sorted(ran) == ["boom", "first", "last"], ran


def hard_seconds_reads_the_override_and_ignores_nonsense():
    from igorlm import shutdown
    assert shutdown.hard_seconds({}) == shutdown.HARD_S
    assert shutdown.hard_seconds({shutdown.HARD_ENV: "2.5"}) == 2.5
    for bad in ("", "x", "0", "-1", "nan", "inf", str(shutdown.MAX_HARD_S + 1)):
        assert shutdown.hard_seconds({shutdown.HARD_ENV: bad}) == shutdown.HARD_S, bad
    assert shutdown.GRACE_S < shutdown.HARD_S < shutdown.MAX_HARD_S < 10, "below TimeoutStopSec"


def bounded_server_keeps_sse_starlettes_patch_and_bounds_the_exit():
    import uvicorn
    from sse_starlette.sse import AppStatus     # importing it patches uvicorn.Server.handle_exit
    from igorlm import shutdown

    async def app(scope, receive, send):        # never called: nothing is served
        raise AssertionError("not served")

    def server(hard_s, exits):
        srv = shutdown.BoundedServer(uvicorn.Config(app), shutdown.Cleanup(()), hard_s=hard_s,
                                     exit_now=exits.append)
        srv.start_watchdog()
        return srv

    exits = []
    one = server(0.3, exits)
    threads = threading.active_count()
    AppStatus.should_exit = False
    try:
        began = time.monotonic()
        one.handle_exit(signal.SIGTERM, None)
        assert threading.active_count() == threads, "the handler started a thread"
        assert one.should_exit and AppStatus.should_exit, "uvicorn's and sse_starlette's flags"
        assert wait_for(lambda: exits, 3), "the watchdog never exited"
        took = time.monotonic() - began
        assert exits == [0] and 0.25 <= took < 1.5, (exits, took)
        exits2 = []
        twice = server(30.0, exits2)
        began = time.monotonic()
        twice.handle_exit(signal.SIGTERM, None)
        twice.handle_exit(signal.SIGTERM, None)
        assert wait_for(lambda: exits2, 2), "EC-8: a second signal did not exit"
        assert time.monotonic() - began < 0.5 and exits2 == [0], exits2
    finally:
        AppStatus.should_exit = False


TESTS = [cleanup_runs_each_step_once_and_abandons_a_blocked_one,
         bounded_server_keeps_sse_starlettes_patch_and_bounds_the_exit,
         hard_seconds_reads_the_override_and_ignores_nonsense,
         rt3_an_idle_daemon_exits_within_a_second_of_sigterm,
         rt3_an_in_flight_tool_call_does_not_hold_the_exit_past_five_seconds,
         ec8_a_second_sigterm_during_the_grace_exits_at_once,
         rt4_one_client_session_keeps_working_across_a_daemon_restart,
         rt8_sigterm_leaves_no_history_scan_child_behind]

if __name__ == "__main__":
    st.run(TESTS, cleanup=(end_all,))
