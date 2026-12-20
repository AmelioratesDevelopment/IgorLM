#!/usr/bin/env python3
"""bug_daemon_slow_stop Phase 2 (H2; FR-6, FR-7, NFR-1, NFR-4, EC-8): the http daemon exits
promptly when its service is stopped, whatever is in flight, and cleans up its own children
first. On Linux and on Windows alike.

Why it matters (H2): uvicorn's lifespan shutdown waited, with no bound, for every in-flight
synchronous tool call (mcp's run_sync cannot be cancelled), so a digest still waiting on the LLM
kept a stopping daemon alive past the unit's TimeoutStopSec=10 and systemd SIGKILLed it. Measured
before the fix: 17.1 s for a tool call with 17 s left. And uvicorn re-raises SIGTERM under the
default handler, so atexit never ran: the history-scan child of a daemon run outside systemd
leaked (Phase 6 LOW L4).

"A stop" below is what the daemon's service manager sends, through tests/stop_request.py
(read its docstring): SIGTERM to the daemon's pid on Linux (systemd); on Windows CTRL_BREAK to
the daemon's process group, sent with the supervisor's own function (the daemon receives it as
signal.SIGBREAK). Every daemon here is started as its service manager starts it
(stop_request.popen_kwargs()). Not Popen.send_signal(SIGTERM): on Windows that is
TerminateProcess, under which every bound below would hold with none of the daemon's code run.

Pinned:

  * RT-3 (NFR-1, NFR-4): a staged real daemon exits <= 1 s after a stop when idle, and <= 5 s
    after a stop with one `tools/call run_and_digest` (`exec sleep 20`) in flight over a raw
    HTTP POST /mcp, the stop sent about 3 s into the call,
  * RT-3 (EC-8): a second stop during the grace exits at once (<= 1.5 s after it),
  * RT-4 (FR-6): one real MCP SDK client session (mcp.client.streamable_http, initialized once)
    gets a valid answer from a new daemon on the same port after the old one was stopped,
    with no re-initialize (stateless http),
  * RT-8 (FR-7, L4): with the history scan on and its child running, a stop that the scan
    child itself does not die of (Linux: SIGTERM to the daemon's pid alone, no systemd cgroup
    kill here; Windows: the child ignores the group's CTRL_BREAK, and no supervisor's Job ends
    it here) leaves no process of the scan child behind within 5 s,
  * shutdown.BoundedServer (Task 2.1): its handle_exit still reaches uvicorn's and
    sse_starlette's class-level patch (should_exit on both, so open SSE streams end), arms the
    watchdog without starting a thread in the handler, exits (through its exit_now seam, a
    recorder here) about hard_s after one signal, and at once after a second; while it serves,
    handle_exit is the handler of every one of shutdown.stop_signals() even when uvicorn's own
    list lacks some, and afterwards the handlers that were there are back and get the signal,
  * shutdown.Cleanup (Task 2.2): every step runs once however often it is called, a step that
    raises does not stop the others, and a step that blocks is abandoned at the budget;
    shutdown.hard_seconds() reads IGORLM_SHUTDOWN_HARD_S and ignores a value that is not a
    finite number in (0, MAX_HARD_S].

MOCKING (RULE 5): RTM-2 only, APPROVED by the user 2026-11-19 (bug_daemon_slow_stop "User
decisions"): a fake scan child that sleeps. It is an interpreter named by
IGORLM_HISTORY_SCAN_PYTHON (the interpreter the daemon runs its scan child with): a virtual
environment made here whose one site module records the interpreter's pid, ignores the stop
signals and sleeps 600 s before any scan code is reached, so the daemon's real scheduler starts
a child that is still running when the stop arrives and that only the daemon's own cleanup can
end. A virtual environment, because it is started and ended exactly as the real scan child is
on both systems: on Linux its python is the process itself; on Windows its python.exe starts
the real interpreter as its child and takes it along when it is ended, which is also what the
daemon's own interpreter (a venv's) is there. A script stand-in would not do on Windows: it
runs under cmd.exe, and ending cmd.exe leaves the stand-in running (measured), which says
nothing about the real child. Nothing else is doubled: every daemon is the real
igorlm/server.py (`--transport http`) in its own process, the MCP client is the real SDK, and
the run_and_digest script is a real bash child. One unit test narrows
uvicorn.server.HANDLED_SIGNALS for its own length, to stand in for a uvicorn that handles
fewer signals without installing one (its docstring).

HERMETIC: balancer_stage.stage() points HOME and the config files into a throwaway directory;
LM Studio, the balancer and the vision port are closed ports; no `lms` exists; the unit names
are staged ones no unit has; each daemon runs on a free non-live port and is stopped by its
own pid only (on Windows: its own console and process group, which no other program is in).
Every process this test ends is one it started: a daemon, or a process found below a daemon it
started (family()), named by its pid together with its start time so that a number given to
another process later is never mistaken for it.

Run: the venv's python tests/test_daemon_sigterm.py (from the repo root)
"""
import http.client
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import venv

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))
import balancer_stage as st  # noqa: E402
import stop_request  # noqa: E402
from igorlm.hostos import procs as hostprocs  # noqa: E402
from igorlm.hostos import tools as hosttools  # noqa: E402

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
TERM_AT_S = 3.0                 # the stop comes this far into the call
STOP_SIGNAL_NAMES = ("SIGINT", "SIGTERM", "SIGBREAK")   # as igorlm/shutdown.py names them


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

# RTM-2's fake scan child: the one site module of its interpreter. It records its pid, ignores
# every stop signal this system has (so nothing but the daemon's cleanup ends it), then sleeps
# until it is ended. Only where RTM2_PIDFILE is set, which is the scan child's environment.
RTM2_MODULE = "rtm2_scan_child"
RTM2_SOURCE = f"""import os
import signal
import time

if os.environ.get("RTM2_PIDFILE"):
    for _name in {STOP_SIGNAL_NAMES!r}:
        if hasattr(signal, _name):
            signal.signal(getattr(signal, _name), signal.SIG_IGN)
    with open(os.environ["RTM2_PIDFILE"] + ".tmp", "w") as _f:
        _f.write(str(os.getpid()))
    os.replace(os.environ["RTM2_PIDFILE"] + ".tmp", os.environ["RTM2_PIDFILE"])
    time.sleep(600)
"""

_procs = []
_strays = []                    # (pid, start time) of processes this test must end at the end


# ---- helpers ---------------------------------------------------------------------------------
def start_daemon(env=None):
    """The real igorlm/server.py daemon in its own process, started as its service manager
    starts it, answering; the Popen. Every daemon runs on the one PORT, so an earlier one must
    have exited first."""
    running = [p.pid for p in _procs if p.poll() is None]
    assert not running, f"a staged daemon still holds the port: {running}"
    log = open(os.path.join(WORK, "daemon.log"), "ab")
    p = subprocess.Popen([sys.executable, os.path.join(ROOT, "igorlm", "server.py"),
                          "--transport", "http", "--host", "127.0.0.1", "--port", str(PORT)],
                         stdin=subprocess.DEVNULL, stdout=log, stderr=log,
                         cwd=os.environ["HOME"], env=dict(os.environ, **(env or {})),
                         **stop_request.popen_kwargs())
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


def stop(p):
    """Send the daemon `p` what its service manager sends on a stop (tests/stop_request.py)."""
    assert stop_request.request(p), f"the stop request did not reach the daemon {p.pid}"


def stop_and_time(p, limit=CALL_S + 10):
    """Stop `p` and return the seconds from just before the request until it exited (`limit`
    + 1 when it had not; it is then ended with everything it started, so the run goes on)."""
    began = time.monotonic()
    stop(p)
    try:
        p.wait(limit)
    except subprocess.TimeoutExpired:
        end_daemon(p)
        return limit + 1
    return time.monotonic() - began


def end_daemon(p):
    """End a daemon this test started, now, with every process below it."""
    hostprocs.kill_group(p)
    p.kill()
    p.wait()


def end_all():
    """Only ever processes this test started; then the staged directories."""
    for p in _procs:
        if p.poll() is None:
            end_daemon(p)
    for pid, born in reversed(_strays):         # a child before the process that started it
        if runs((pid, born)):
            try:
                hostprocs.kill(pid)
            except OSError:                     # it has just exited
                pass
    wait_for(lambda: not any(runs(m) for m in _strays), 5)      # so the directories can go
    for d in (WORK, os.environ["IGORLM_LMSTUDIO_HOME"]):
        shutil.rmtree(d, ignore_errors=True)


def read_pid(path):
    try:
        with open(path) as f:
            return int(f.read().strip() or 0) or None
    except (OSError, ValueError):
        return None


def member(pid):
    """`pid` as (pid, the moment it started), or None when it does not run (a Linux zombie
    does not run). The pair names one process: a later one with the same number differs."""
    born = hostprocs.running_since(pid)
    return None if born is None else (pid, born)


def runs(who):
    """True while the process `who` (a member() pair) runs."""
    return member(who[0]) == who


def family(pid):
    """Every running process below `pid`, however far down, as member() pairs, each after the
    process that started it."""
    found, todo = [], [pid]
    while todo:
        for child in hostprocs.children(todo.pop(0)):
            who = member(child)
            if who and who not in found:
                found.append(who)
                todo.append(child)
    return found


def lineage(pid, top):
    """`pid` and each process between it and its ancestor `top` (`top` itself left out), as
    member() pairs, `pid` first."""
    line = []
    while pid and pid != top and len(line) < 16:
        who = member(pid)
        if who is None:
            break
        line.append(who)
        pid = hostprocs.parent(pid)
    assert pid == top, f"{line} does not lead up to {top}"
    return line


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
    """A daemon with one run_and_digest call in flight, about TERM_AT_S into it; the Popen.

    The script says it runs by writing a file, and its processes are then found below the
    daemon (family()) for end_all() to end, because the stopped daemon leaves them running:
    a script runs in a group of its own on both systems, so the stop does not reach it. They
    are not found by a pid the script writes: `$$` is the process's pid on Linux only (in Git
    for Windows' bash it is that bash's own numbering, which no Windows call accepts)."""
    ran = os.path.join(WORK, f"script-{tag}.ran")
    p = start_daemon()
    sink = []
    script = f"echo started > '{hosttools.slashed(ran)}'; exec sleep {CALL_S}"
    threading.Thread(target=post_tool_call, daemon=True, args=(script, sink)).start()
    posted = time.monotonic()
    assert wait_for(lambda: os.path.exists(ran), 10), f"the tool's script never ran: {sink}"
    time.sleep(max(0.0, TERM_AT_S - (time.monotonic() - posted)))
    assert p.poll() is None and not sink, ("the call is still in flight", sink)
    below = family(p.pid)
    assert below, "the script's processes run below the daemon"
    _strays.extend(below)
    return p


# ---- RT-3 ------------------------------------------------------------------------------------
def rt3_an_idle_daemon_exits_within_a_second_of_sigterm():
    p = start_daemon()
    took = stop_and_time(p)
    print(f"  exited {took:.2f} s after the stop")
    assert took <= IDLE_EXIT_S, f"RT-3 (NFR-4): idle exit took {took:.1f} s"


def rt3_an_in_flight_tool_call_does_not_hold_the_exit_past_five_seconds():
    p = busy_daemon("rt3")
    took = stop_and_time(p)
    print(f"  exited {took:.2f} s after the stop")
    assert took <= BUSY_EXIT_S, f"RT-3 (NFR-1): exit with a call in flight took {took:.1f} s"


def ec8_a_second_sigterm_during_the_grace_exits_at_once():
    p = busy_daemon("ec8")
    stop(p)
    time.sleep(0.5)
    assert p.poll() is None, "still in its grace after the first stop"
    took = stop_and_time(p)
    print(f"  exited {took:.2f} s after the second stop")
    assert took <= SECOND_SIGNAL_EXIT_S, f"EC-8: the second stop's exit took {took:.1f} s"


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
                await anyio.to_thread.run_sync(stop_and_time, p)
                fresh = await anyio.to_thread.run_sync(start_daemon)
                second = text(await session.call_tool("savings_report", {}))
        await anyio.to_thread.run_sync(stop_and_time, fresh)
        return first, second

    first, second = anyio.run(scenario)
    assert first.strip() and second.strip(), (first[:200], second[:200])


# ---- RT-8 ------------------------------------------------------------------------------------
def sleeping_interpreter():
    """RTM-2 (module docstring): a virtual environment's python that sleeps before it runs
    anything; its path, for IGORLM_HISTORY_SCAN_PYTHON. The environment's one addition is a
    site module, named by a .pth file, which every start of that python imports first."""
    home = os.path.join(WORK, "fake-scan-venv")
    builder = venv.EnvBuilder(with_pip=False)
    builder.create(home)
    sites = [d for d, _dirs, _files in os.walk(home) if os.path.basename(d) == "site-packages"]
    assert len(sites) == 1, sites
    with open(os.path.join(sites[0], RTM2_MODULE + ".py"), "w", encoding="utf-8") as f:
        f.write(RTM2_SOURCE)
    with open(os.path.join(sites[0], RTM2_MODULE + ".pth"), "w", encoding="utf-8") as f:
        f.write(f"import {RTM2_MODULE}\n")
    return builder.ensure_directories(home).env_exe


def rt8_sigterm_leaves_no_history_scan_child_behind():
    fake = sleeping_interpreter()
    pid_file = os.path.join(WORK, "scan-child.pid")
    p = start_daemon({"IGORLM_HISTORY_SCAN": "1", "IGORLM_HISTORY_SCAN_FIRST_S": "0.2",
                      "IGORLM_HISTORY_SCAN_PYTHON": fake, "RTM2_PIDFILE": pid_file})
    assert wait_for(lambda: read_pid(pid_file) and member(read_pid(pid_file)), 15), \
        "the daemon's scheduler never started the (fake) scan child"
    # The scan child, and whatever stands between it and the daemon this test started: on
    # Linux the one process; on Windows the interpreter, the fake environment's python.exe
    # that started it, and the daemon's own interpreter behind its venv's python.exe.
    scan = lineage(read_pid(pid_file), p.pid)
    _strays.extend(scan)
    stop_and_time(p)
    assert wait_for(lambda: not any(runs(who) for who in scan), SCAN_GONE_S), \
        (f"RT-8: of the scan child's processes {scan}, "
         f"{[(who[0], hostprocs.exe(who[0])) for who in scan if runs(who)]} outlived the "
         f"daemon by {SCAN_GONE_S:g} s")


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


def bounded_server_handles_every_stop_signal_whatever_uvicorns_list_holds():
    """While a BoundedServer serves, its handle_exit is the handler of every one of
    shutdown.stop_signals(); afterwards the handlers that were there before are back, the
    cleanup has run, and the signal that came is raised again under them.

    MOCKING: uvicorn.server.HANDLED_SIGNALS is narrowed to SIGINT for the length of this test.
    Reason: which signals uvicorn handles itself is its own to change from version to version
    (and differs by system), and the promise under test is that the daemon's stop path does
    not depend on it; narrowing the list is the one way to run against "a uvicorn that handles
    fewer" without installing another uvicorn. The signal is a real one, raised in this
    process (signal.raise_signal) under real handlers: the last of stop_signals(), which is
    SIGTERM on Linux and SIGBREAK on Windows, each system's service stop."""
    import uvicorn
    import uvicorn.server
    from igorlm import shutdown

    async def app(scope, receive, send):        # never called: nothing is served
        raise AssertionError("not served")

    stops = shutdown.stop_signals()
    assert [s.name for s in stops] == [n for n in STOP_SIGNAL_NAMES if hasattr(signal, n)], stops
    assert {signal.SIGINT, signal.SIGTERM} <= set(stops), stops
    the_stop = stops[-1]
    seen, ran, exits = [], [], []

    def before(sig, frame):
        seen.append(sig)

    kept_handlers = {sig: signal.signal(sig, before) for sig in stops}
    kept_list = uvicorn.server.HANDLED_SIGNALS
    uvicorn.server.HANDLED_SIGNALS = (signal.SIGINT,)
    try:
        srv = shutdown.BoundedServer(uvicorn.Config(app),
                                     shutdown.Cleanup((("step", lambda: ran.append("step")),)),
                                     hard_s=30.0, exit_now=exits.append)
        with srv.capture_signals():
            handlers = {sig.name: signal.getsignal(sig) for sig in stops}
            assert all(h == srv.handle_exit for h in handlers.values()), handlers
            signal.raise_signal(the_stop)
            assert wait_for(lambda: srv.should_exit, 2), \
                f"{the_stop.name} did not reach handle_exit"
            assert not seen and not ran, (seen, ran)
        assert ran == ["step"], "the cleanup runs before the signal is raised again"
        handlers = {sig.name: signal.getsignal(sig) for sig in stops}
        assert all(h == before for h in handlers.values()), handlers
        assert wait_for(lambda: seen, 2) and seen == [the_stop], seen
        assert not exits, "one signal and a clean end: the watchdog had 30 s left"
        srv.handle_exit(the_stop, None)         # ends the watchdog thread now, not 30 s on
        assert wait_for(lambda: exits, 2) and exits == [0], exits
    finally:
        uvicorn.server.HANDLED_SIGNALS = kept_list
        for sig, handler in kept_handlers.items():
            signal.signal(sig, handler)


TESTS = [cleanup_runs_each_step_once_and_abandons_a_blocked_one,
         bounded_server_keeps_sse_starlettes_patch_and_bounds_the_exit,
         bounded_server_handles_every_stop_signal_whatever_uvicorns_list_holds,
         hard_seconds_reads_the_override_and_ignores_nonsense,
         rt3_an_idle_daemon_exits_within_a_second_of_sigterm,
         rt3_an_in_flight_tool_call_does_not_hold_the_exit_past_five_seconds,
         ec8_a_second_sigterm_during_the_grace_exits_at_once,
         rt4_one_client_session_keeps_working_across_a_daemon_restart,
         rt8_sigterm_leaves_no_history_scan_child_behind]

if __name__ == "__main__":
    st.run(TESTS, cleanup=(end_all,))
