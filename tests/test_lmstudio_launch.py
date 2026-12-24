#!/usr/bin/env python3
"""Tests for bug_lmstudio_autostart_vram_order, Bug A: IgorLM starts LM Studio the right way.

Why this exists (2026-10-17 09:36 to 10-18 19:38): LM Studio crashed mid-session and the healer
tried 20 times to bring it back, and its own `lms ps` / `lms ls` probes started it about 40
more times. Every attempt was a bare `lms server start` from the boot-started daemon, whose
environment has no WAYLAND_DISPLAY, XAUTHORITY or XDG_SESSION_TYPE; lms then started the
desktop app (`lm-studio --run-as-service`) with that environment, and the app died with
SIGSEGV a second later. Each failed call took about 120 s and logged only "did not come up".

HERMETIC: before server.py is imported, its documented env knobs point every external
dependency at something absent. IGORLM_LMS and IGORLM_NVIDIA_SMI name missing binaries;
IGORLM_LMSTUDIO, IGORLM_BALANCER and IGORLM_VISION_PORT name closed localhost ports;
IGORLM_LMSTUDIO_HOME is a temp dir that each test fills with the LM Studio files it needs.
An install those files describe points at a plain temp file that is never executed. That is
configuration, not a test double. The only doubles are RTM-A1 and TM-A1, approved by the user
in chat on 2026-10-18; each says so in its docstring. RTM-A2 (the real systemd-run with a
stand-in app) is in tests/live_lmstudio_launch.py.

Fixtures are literal text: the user manager's and the daemon's environments as captured on
2026-10-18 (home directory and the Xauthority suffix aside) and `systemctl show` output.

On both systems. The rules above are one code base; what differs is the service manager.
RTM-A1's approved double is systemd's command runner, so it runs where systemd is (Linux) and
is skipped on Windows, saying why. There the SAME healer functions run for real, with no
double (WL-1, WL-2; on Linux skipped, saying why: tests/live_lmstudio_launch.py is the live
systemd check): `_ensure_lmstudio()` starts a stand-in app through
service_control.run_transient (a supervisor of its own), reads its early death back, backs
off, and starts it again when forced; `_ensure_balancer()` starts a stand-in balancer unit
through service_control.start (a real scheduled task). Everything they make is throwaway
(tests/service_fixture.py): the units are named IgorLM-test-p<pid>-..., the supervisors'
state is in a temp directory, the stand-in app is a temp virtual environment's python
running a temp `__main__.py`, and the suite proves nothing is left. The real LM Studio and
`lms` are never started. WL-3 (the refusal without a desktop session) runs on both systems
with two stated doubles.

Run: .venv/bin/python tests/test_lmstudio_launch.py (from the repo root)
"""
import contextlib
import io
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))


def _closed_port():
    """A localhost port nothing listens on (bound once, then released)."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


_NOWHERE = os.path.join(tempfile.gettempdir(), "no-such-dir-igorlm-launch-test")
_LOCAL_CFG = f"""
[engine.local]
url = "http://127.0.0.1:{_closed_port()}"
model = "test-local-model"
context_budget = 8192
"""
_cfg = tempfile.NamedTemporaryFile("w", suffix=".toml", delete=False)
_cfg.write(_LOCAL_CFG)
_cfg.close()
os.environ["IGORLM_BACKENDS"] = _cfg.name
os.environ["IGORLM_LMS"] = os.path.join(_NOWHERE, "lms")
os.environ["IGORLM_NVIDIA_SMI"] = os.path.join(_NOWHERE, "nvidia-smi")
os.environ["IGORLM_LMSTUDIO"] = f"http://127.0.0.1:{_closed_port()}/v1"
os.environ["IGORLM_BALANCER"] = f"http://127.0.0.1:{_closed_port()}/v1"
os.environ["IGORLM_VISION_PORT"] = str(_closed_port())
os.environ["IGORLM_LMSTUDIO_HOME"] = tempfile.mkdtemp(prefix="igorlm-lms-home-")
for _k in ("IGORLM_CHAT_MODEL", "IGORLM_LMS_WAKE_GATE", "IGORLM_LMSTUDIO_AUTOSTART",
           "IGORLM_LMSTUDIO_CLEAR_STALE_LOCK"):
    os.environ.pop(_k, None)
from igorlm import server  # noqa: E402
try:
    from igorlm import lmstudio  # noqa: E402
except ImportError:                  # red phase: the module does not exist yet
    lmstudio = None
from igorlm import service_control  # noqa: E402
from igorlm.hostos import WINDOWS  # noqa: E402
from igorlm.hostos import procs as hostprocs  # noqa: E402
from igorlm.hostos import session as hostsession  # noqa: E402

# `systemctl --user show-environment` on 2026-10-18, after GNOME imported its session
# (the home directory and the Xauthority suffix replaced; {rt} is the runtime dir).
MANAGER_ENV = """HOME=/home/user
LANG=en_US.UTF-8
PATH=/home/user/.local/bin:/usr/local/bin:/usr/bin:/bin
XDG_RUNTIME_DIR={rt}
DBUS_SESSION_BUS_ADDRESS=unix:path={rt}/bus
DISPLAY=:0
WAYLAND_DISPLAY=wayland-0
XAUTHORITY={rt}/.mutter-Xwaylandauth.ABC123
XDG_CURRENT_DESKTOP=ubuntu:GNOME
XDG_SESSION_TYPE=wayland
"""
# The boot-started daemon's environment (/proc/<pid>/environ): no display variables at all.
DAEMON_ENV = """HOME=/home/user
PATH=/usr/local/bin:/usr/bin:/bin
XDG_RUNTIME_DIR={rt}
DBUS_SESSION_BUS_ADDRESS=unix:path={rt}/bus
"""
SHOW_PROPS = "LoadState,ActiveState,SubState,Result,ExecMainCode,ExecMainStatus"
UNIT_SEGV = ("LoadState=loaded\nActiveState=failed\nSubState=failed\nResult=signal\n"
             "ExecMainCode=2\nExecMainStatus=11\n")
UNIT_CORE = ("LoadState=loaded\nActiveState=failed\nSubState=failed\nResult=core-dump\n"
             "ExecMainCode=3\nExecMainStatus=11\n")
UNIT_CLEAN = ("LoadState=loaded\nActiveState=inactive\nSubState=dead\nResult=success\n"
              "ExecMainCode=1\nExecMainStatus=0\n")
UNIT_EXIT1 = ("LoadState=loaded\nActiveState=failed\nSubState=failed\nResult=exit-code\n"
              "ExecMainCode=1\nExecMainStatus=1\n")
UNIT_ACTIVE = ("LoadState=loaded\nActiveState=active\nSubState=running\nResult=success\n"
               "ExecMainCode=0\nExecMainStatus=0\n")
# A transient unit that exited cleanly is garbage-collected: show then prints defaults.
UNIT_GONE = ("LoadState=not-found\nActiveState=inactive\nSubState=dead\nResult=success\n"
             "ExecMainCode=0\nExecMainStatus=0\n")


@contextlib.contextmanager
def lmstudio_home(files=None):
    """A temp LM Studio home (IGORLM_LMSTUDIO_HOME) holding `.internal/<name>` files: dict
    values are written as JSON, str values verbatim. Yields the home path."""
    saved = os.environ.get("IGORLM_LMSTUDIO_HOME")
    with tempfile.TemporaryDirectory() as home:
        internal = os.path.join(home, ".internal")
        os.makedirs(internal)
        for name, body in (files or {}).items():
            with open(os.path.join(internal, name), "w") as f:
                f.write(body if isinstance(body, str) else json.dumps(body))
        os.environ["IGORLM_LMSTUDIO_HOME"] = home
        try:
            yield home
        finally:
            if saved is None:
                os.environ.pop("IGORLM_LMSTUDIO_HOME", None)
            else:
                os.environ["IGORLM_LMSTUDIO_HOME"] = saved


def _standin_app(d, name="lm-studio"):
    """A plain file standing where an install points. Never executed by these tests."""
    app_dir = os.path.join(d, "LM-Studio")
    os.makedirs(app_dir, exist_ok=True)
    path = os.path.join(app_dir, name)
    with open(path, "w") as f:
        f.write("not an app\n")
    return path, {"path": path, "argv": [path], "cwd": app_dir}


@contextlib.contextmanager
def isolated():
    """State files in a temp dir; stack state reset and restored; the balancer settle wait
    off (a timing knob, not a double); a resolver thread a test started is joined."""
    names = ("LEDGER_DIR", "LEDGER", "STACK_SETTLE_S")
    saved = {k: getattr(server, k) for k in names if hasattr(server, k)}
    saved_stack = dict(server._stack_state)
    with tempfile.TemporaryDirectory() as d:
        server.LEDGER_DIR = d
        server.LEDGER = os.path.join(d, "ledger.jsonl")
        server.STACK_SETTLE_S = 0
        server._stack_state.update(state="unknown", detail="", ts=0.0)
        try:
            yield d
        finally:
            if server._stack_thread is not None:
                server._stack_thread.join(15)
            for k, v in saved.items():
                setattr(server, k, v)
            server._stack_state.clear()
            server._stack_state.update(saved_stack)


@contextlib.contextmanager
def stubbed(**stubs):
    """Replace module attributes of server for the duration, then restore them."""
    saved = {k: getattr(server, k) for k in stubs}
    for k, v in stubs.items():
        setattr(server, k, v)
    try:
        yield
    finally:
        for k, v in saved.items():
            setattr(server, k, v)


@contextlib.contextmanager
def env(**values):
    """Set (or, with None, unset) environment variables for the duration."""
    saved = {k: os.environ.get(k) for k in values}
    for k, v in values.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v
    try:
        yield
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def _launch_state(d):
    path = os.path.join(d, "lmstudio-launch.json")
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        return json.load(f)


# ---- RT-A1: the launch plan ---------------------------------------------------------------
def rt_a1_the_launch_plan_never_starts_the_desktop_app_with_a_bare_server_start():
    """RT-A1 (FR-A1, FR-A4..A6, FR-A10): what to do for each state. A desktop app that is not
    running is launched in the session, or refused without one; it is never a bare
    `lms server start`, which is what started the app outside the session on 10-17/18."""
    F = lmstudio.LaunchFacts
    base = F(kind="desktop-app", applies=True, running=False, api_up=False, session_ok=True,
             autostart=True, due=True, next_at=0.0)
    plan = lmstudio.launch_plan
    assert plan(base) == "launch-app"
    assert plan(base._replace(session_ok=False)) == "refuse:no graphical session"
    assert plan(base._replace(kind="llmster", session_ok=False)) == "daemon-up"
    assert plan(base._replace(running=True)) == "server-start"
    assert plan(base._replace(running=True, api_up=True)) == "none"
    assert plan(base._replace(api_up=True)) == "none"
    assert plan(base._replace(kind=None)) == "not-installed"
    assert plan(base._replace(applies=False)) == "not-applicable"
    assert plan(base._replace(autostart=False)) == "refuse:disabled"
    assert plan(base._replace(due=False, next_at=1234.0)) == "backoff:1234"
    for kind in ("desktop-app", "llmster"):
        for session in (True, False, None):
            facts = base._replace(kind=kind, session_ok=session)
            assert plan(facts) != "server-start", facts


# ---- RT-A2: the session check -------------------------------------------------------------
def rt_a2_the_user_managers_environment_has_a_session_and_the_daemons_has_none():
    """RT-A2 (FR-A4, EC-6): the user manager's environment, with its Wayland socket present,
    shows a graphical session; the daemon's own environment shows none. Real files."""
    with tempfile.TemporaryDirectory() as rt, tempfile.TemporaryDirectory() as x11:
        open(os.path.join(rt, "wayland-0"), "w").close()
        ok, why = lmstudio.session_from_env(MANAGER_ENV.format(rt=rt), x11_dir=x11)
        assert ok is True and "wayland-0" in why, why
        ok, why = lmstudio.session_from_env(DAEMON_ENV.format(rt=rt), x11_dir=x11)
        assert ok is False and "DISPLAY" in why, why
        ok, why = lmstudio.session_from_env(lmstudio.parse_env(DAEMON_ENV.format(rt=rt)),
                                            x11_dir=x11)
        assert ok is False, "a dict works like the text"
        os.unlink(os.path.join(rt, "wayland-0"))
        ok, why = lmstudio.session_from_env(MANAGER_ENV.format(rt=rt), x11_dir=x11)
        assert ok is False and "socket" in why, "a stale WAYLAND_DISPLAY with no socket"
        open(os.path.join(x11, "X0"), "w").close()
        ok, why = lmstudio.session_from_env(MANAGER_ENV.format(rt=rt), x11_dir=x11)
        assert ok is True and ":0" in why, "DISPLAY=:0 with its X socket"
    assert lmstudio.parse_env("A=1\nB=$'x y'\nnot a line\nC=\n") == {"A": "1", "B": "x y", "C": ""}


# ---- RT-A3: no implicit starts --------------------------------------------------------------
def rt_a3_lms_is_not_run_while_lm_studio_is_not_running():
    """RT-A3 (FR-A3, EC-1): with IGORLM_LMS a missing binary and an LM Studio home with no
    install and no pid lock, `_lms("ps")` returns rc 69 at once instead of running lms (rc
    127), so lms can never start the app implicitly. The launcher's own `wake=True` call and
    IGORLM_LMS_WAKE_GATE=0 still run it."""
    with lmstudio_home():
        t0 = time.monotonic()
        rc, out = server._lms("ps")
        assert (rc, "not running" in out) == (69, True), (rc, out)
        assert server._lms_rows("ls") is None, "unknown, never 'nothing there' (FR-8)"
        assert time.monotonic() - t0 < 1.0
        rc, out = server._lms("daemon", "up", "--json", wake=True)
        assert rc == 127, (rc, out)
        with env(IGORLM_LMS_WAKE_GATE="0"):
            rc, out = server._lms("ps")
            assert rc == 127, (rc, out)


# ---- RT-A7 / EC-2: loopback only ------------------------------------------------------------
def rt_a7_only_a_loopback_engine_makes_lm_studio_this_hosts_job():
    """RT-A7 (FR-A2): loopback URLs (IPv4, localhost, IPv6) apply; another host does not."""
    for url in ("http://127.0.0.1:1234", "http://localhost:1234/v1", "http://[::1]:1234",
                "http://127.0.0.2:1234/v1"):
        assert lmstudio.is_loopback_url(url) is True, url
    for url in ("http://lan-box:1234", "http://10.1.0.20:1234/v1", "", None,
                "not a url", "http://[::1"):
        assert lmstudio.is_loopback_url(url) is False, url
    assert lmstudio.applies(["http://lan-box:1234", "http://127.0.0.1:1234"]) is True
    assert lmstudio.applies(["http://lan-box:1234"]) is False
    assert lmstudio.applies([]) is False


def ec2_a_remote_only_host_never_launches_lm_studio():
    """EC-2 (FR-A2, NFR-4): backends.toml with only a remote engine and no IGORLM_LMSTUDIO
    set: the launcher does not apply, so nothing is started even with an install present."""
    with tempfile.TemporaryDirectory() as d:
        cfg = os.path.join(d, "backends.toml")
        with open(cfg, "w") as f:
            f.write('[engine.local]\nurl = "http://lan-box:1234"\nmodel = "m"\n'
                    "context_budget = 8192\n")
        with env(IGORLM_BACKENDS=cfg, IGORLM_LMSTUDIO=None):
            assert server._lmstudio_applies_here() is False
            path, app = _standin_app(d)
            with isolated() as state_dir, lmstudio_home({"app-install-location.json": app}):
                ok, detail = server._ensure_lmstudio()
                assert ok is False and "no engine" in detail, detail
                assert _launch_state(state_dir).get("attempts", 0) == 0
    assert server._lmstudio_applies_here() is True, "this suite's loopback engine"


# ---- T-A3..T-A6: argv, detection, backoff, pid ----------------------------------------------
def t_a3_the_desktop_app_is_launched_as_a_transient_user_unit_with_lms_own_arguments():
    """T-A3 (FR-A4, FR-A8): systemd-run --user gives the app the user manager's environment
    and its own cgroup; the app's arguments mirror lms (argv[1] == "." comes first)."""
    inst = {"kind": "desktop-app", "path": "/opt/LM-Studio/lm-studio",
            "argv": ["/opt/LM-Studio/lm-studio"], "cwd": "/opt/LM-Studio"}
    argv = lmstudio.launch_argv(inst)
    assert argv[:3] == ["systemd-run", "--user", "--unit=igorlm-lmstudio"], argv
    assert argv[3].startswith("--description="), argv
    assert argv[4:] == ["--working-directory=/opt/LM-Studio", "--", "/opt/LM-Studio/lm-studio",
                        "--run-as-service"], argv
    dot = dict(inst, argv=[inst["path"], "."])
    assert lmstudio.launch_argv(dot)[-3:] == ["/opt/LM-Studio/lm-studio", ".",
                                              "--run-as-service"]
    assert lmstudio.launch_argv(inst, unit="x-test")[2] == "--unit=x-test"
    assert lmstudio.direct_argv(inst) == ["/opt/LM-Studio/lm-studio", "--run-as-service"]
    assert lmstudio.UNIT == "igorlm-lmstudio"


def t_a4_install_detection_reads_lm_studios_own_location_files():
    """T-A4 (FR-A1): app only, llmster only, both (llmster wins, as lms prefers it), none,
    corrupt JSON and a path missing on disk, with real temp files."""
    with tempfile.TemporaryDirectory() as d:
        app_path, app = _standin_app(d)
        ll_path, ll = _standin_app(d, "llmster")
        with lmstudio_home({"app-install-location.json": app}) as home:
            assert lmstudio.install(home) == {"kind": "desktop-app", "path": app_path,
                                              "argv": [app_path], "cwd": app["cwd"]}
        with lmstudio_home({"llmster-install-location.json": ll}) as home:
            assert lmstudio.install(home)["kind"] == "llmster"
        with lmstudio_home({"app-install-location.json": app,
                            "llmster-install-location.json": ll}) as home:
            assert lmstudio.install(home)["path"] == ll_path
        with lmstudio_home() as home:
            assert lmstudio.install(home) is None
        with lmstudio_home({"app-install-location.json": "{not json"}) as home:
            assert lmstudio.install(home) is None
        with lmstudio_home({"app-install-location.json": dict(app, path=app_path + ".gone")}) as h:
            assert lmstudio.install(h) is None
        with lmstudio_home({"llmster-install-location.json": "[1, 2]",
                            "app-install-location.json": app}) as home:
            assert lmstudio.install(home)["kind"] == "desktop-app", "a bad llmster file"
        with lmstudio_home({"app-install-location.json": {"path": app_path}}) as home:
            inst = lmstudio.install(home)
            assert inst["argv"] == [app_path] and inst["cwd"] == os.path.dirname(app_path)
        with lmstudio_home({"app-install-location.json": app,
                            "llmster-install-location.json": ll}) as home:
            assert [i["kind"] for i in lmstudio.installs(home)] == ["llmster", "desktop-app"]
            child = subprocess.Popen([sys.executable, "-c", "pass"])
            child.wait()
            with open(os.path.join(home, ".internal", "llmster-pid.lock"), "w") as f:
                f.write(str(child.pid))
            assert lmstudio.process_pid(home, lmstudio.installs(home)) is None
            assert lmstudio.stale_lock(home, lmstudio.installs(home)) == child.pid
        with lmstudio_home() as home:
            assert lmstudio.installs(home) == []
    with env(IGORLM_LMSTUDIO_HOME=None):
        assert lmstudio.home("/x/.lmstudio/bin/lms") == "/x/.lmstudio"
    with env(IGORLM_LMSTUDIO_HOME="/y/lms-home"):
        assert lmstudio.home("/x/.lmstudio/bin/lms") == "/y/lms-home"


def rt_w1_a_programs_output_is_read_whatever_bytes_it_holds():
    """lmstudio.run_cmd (the plain runner of `lms`) returns the program's output as text
    whatever bytes it holds and whatever this process's own encoding is: UTF-8, with a byte
    that is no UTF-8 replaced. Found on the first real Windows install (2026-12-23): the
    daemon decoded `lms load`'s output in the legacy code page, one byte outside it raised in
    the reader, and the call read as failed."""
    code = "import sys; sys.stdout.buffer.write(b'loading \\xe2\\x9c\\x93 \\x8f\\xff done')"
    rc, out = lmstudio.run_cmd([sys.executable, "-c", code], 60)
    assert rc == 0 and out.startswith("loading \u2713 ") and out.endswith(" done"), (rc, out)
    assert "\ufffd" in out, "a byte that is no UTF-8 is replaced, not raised"


def t_a5_backoff_grows_to_thirty_minutes_and_force_overrides_it():
    """T-A5 (FR-A6, EC-19): 0, 30 s, 2 min, 10 min, then 30 min between failed attempts;
    `force` (doctor fix=True) is always due; a success resets the count."""
    assert [lmstudio.backoff(n) for n in range(7)] == [0, 30, 120, 600, 1800, 1800, 1800]
    assert lmstudio.backoff(-1) == 0
    assert lmstudio.next_due({}, 1000.0) == (True, 0.0)
    st = {"attempts": 1, "last_ts": 1000.0}
    assert lmstudio.next_due(st, 1010.0) == (False, 1030.0)
    assert lmstudio.next_due(st, 1030.0) == (True, 1030.0)
    assert lmstudio.next_due(st, 1010.0, force=True) == (True, 1030.0)
    assert lmstudio.next_due({"attempts": 3, "last_ts": 1000.0}, 1100.0) == (False, 1600.0)
    assert lmstudio.next_due({"attempts": "x", "last_ts": "y"}, 5.0) == (True, 0.0)
    # The clock was set back after the attempt: its date is no reason to wait.
    assert lmstudio.next_due({"attempts": 3, "last_ts": 19000.0}, 1000.0) == (True, 19600.0)
    failed = lmstudio.record_attempt(st, False, "signal SEGV after 1.1 s", 2000.0,
                                     method="systemd-run", plan="launch-app")
    assert (failed["attempts"], failed["last_ts"], failed["last_outcome"]) == \
        (2, 2000.0, "signal SEGV after 1.1 s"), failed
    assert failed["last_method"] == "systemd-run" and failed.get("in_progress") is None
    up = lmstudio.record_attempt(failed, True, "up after 4.2 s", 2100.0, method="systemd-run",
                                 plan="launch-app")
    assert up["attempts"] == 0 and up["last_outcome"] == "up after 4.2 s"
    assert st == {"attempts": 1, "last_ts": 1000.0}, "the input is not changed"


def t_a6_a_dead_or_garbage_pid_is_not_lm_studio():
    """T-A6 (FR-A5, EC-12, NFR-2): a reaped child's pid, garbage and non-positive pids are not
    running; the check costs well under 5 ms."""
    child = subprocess.Popen([sys.executable, "-c", "pass"])
    child.wait()
    assert lmstudio.pid_is(child.pid, sys.executable) is False
    for pid in ("garbage", -5, 0, None, 3.5):
        assert lmstudio.pid_is(pid, sys.executable) is False, pid
    t0 = time.perf_counter()
    for _ in range(1000):
        lmstudio.pid_is(child.pid, sys.executable)
    assert (time.perf_counter() - t0) / 1000 < 0.005


# ---- T-A8 / T-A9: outcomes and the doctor line ------------------------------------------------
def t_a8_the_units_outcome_names_an_early_death_and_its_signal():
    """T-A8 (FR-A6, FR-A7, EC-8): `systemctl show` text read into what happened, so a failed
    launch says why instead of "did not come up"."""
    out = lmstudio.unit_outcome
    assert out(UNIT_SEGV, 1.1) == ("dead", "signal SEGV after 1.1 s")
    assert out(UNIT_CORE, 0.9) == ("dead", "signal SEGV after 0.9 s")
    assert out(UNIT_CLEAN, 3.0) == ("dead", "exited cleanly (quit?) after 3.0 s")
    assert out(UNIT_EXIT1, 2.0) == ("dead", "exited with status 1 after 2.0 s")
    assert out(UNIT_ACTIVE, 5.0).state == "running"
    gone = out(UNIT_GONE, 2.0)
    assert gone.state == "dead" and "collected" in gone.text, gone
    assert out("", 1.0).state == "unknown", "no answer from systemctl: keep waiting, not dead"
    po = lmstudio.popen_outcome
    assert po(None, 1.0).state == "running"
    assert po(-11, 1.0) == ("dead", "signal SEGV after 1.0 s")
    assert po(0, 2.0) == ("dead", "exited cleanly (quit?) after 2.0 s")
    assert po(3, 2.0) == ("dead", "exited with status 3 after 2.0 s")
    assert lmstudio.SHOW_PROPS == SHOW_PROPS


def _view(**changes):
    view = {"api_up": False, "n_ids": 0, "url": "http://127.0.0.1:1234/v1", "error": "URLError",
            "plan": "launch-app", "kind": "desktop-app", "pid": None, "state": {},
            "now": 1000.0, "home": "/home/user/.lmstudio", "lms": "/home/user/.lmstudio/bin/lms"}
    view.update(changes)
    return view


def t_a9_doctor_shows_every_launcher_state():
    """T-A9 (FR-A7, EC-1, EC-2, EC-5): the `lm studio` line names the launcher state: up, not
    installed, not applicable, refused (and why), backing off (last result and next attempt),
    launching, running with its API down, and due."""
    line = lmstudio.doctor_line
    assert line(_view(api_up=True, n_ids=3, plan="none")) == \
        "lm studio  : UP — 3 model ids on http://127.0.0.1:1234/v1"
    assert line(_view(plan="not-installed", kind=None)).startswith("lm studio  : NOT INSTALLED")
    na = line(_view(plan="not-applicable"))
    assert na.startswith("lm studio  : DOWN (URLError)") and "no engine" in na, na
    off = line(_view(plan="refuse:disabled"))
    assert "IGORLM_LMSTUDIO_AUTOSTART=0" in off, off
    refused = {"attempts": 1, "last_ts": 990.0, "last_outcome": "refused: no graphical session"}
    b = line(_view(plan="backoff:1030", state=refused))
    assert "refused: no graphical session" in b and "next attempt in 30s" in b, b
    assert "fix=True" in b, b
    segv = {"attempts": 2, "last_ts": 990.0, "last_outcome": "signal SEGV after 1.1 s",
            "last_method": "systemd-run"}
    b = line(_view(plan="backoff:1120", state=segv))
    assert "signal SEGV after 1.1 s (10s ago)" in b and "next attempt in 2m" in b, b
    assert "journalctl --user -u igorlm-lmstudio" in b, b
    busy = {"in_progress": {"since": 988.0, "method": "systemd-run"}}
    b = line(_view(state=busy))
    assert "launching" in b and "12s" in b and "journalctl --user -u igorlm-lmstudio" in b, b
    stale = {"in_progress": {"since": 10.0, "method": "systemd-run"}}
    assert "launching" not in line(_view(state=stale)), "a launch that never finished"
    hung = line(_view(plan="server-start", pid=4242))
    assert "running (pid 4242), API not answering" in hung, hung
    due = line(_view())
    assert "starts it on the next call" in due, due
    assert lmstudio.age_text(5) == "5s" and lmstudio.age_text(180) == "3m"
    assert lmstudio.age_text(7200) == "2h" and lmstudio.age_text(3 * 86400) == "3d"


# ---- EC-1 / EC-12 / EC-20 ---------------------------------------------------------------------
def ec1_no_lm_studio_installed_fails_fast_and_doctor_says_not_installed():
    """EC-1 (FR-A1, FR-A9): no install: no launch, no lms, no attempt recorded, an answer in
    well under 5 s, and doctor says NOT INSTALLED."""
    with isolated() as d, lmstudio_home():
        t0 = time.monotonic()
        ok, detail = server._ensure_lmstudio()
        assert time.monotonic() - t0 < 2.0
        assert ok is False and "not installed" in detail, detail
        assert _launch_state(d).get("attempts", 0) == 0
        assert server._lmstudio_doctor_line(False, 0, "URLError").startswith(
            "lm studio  : NOT INSTALLED")


def ec12_a_stale_pid_lock_is_seen_and_only_moved_aside_when_enabled():
    """EC-12 / Phase 3 (NFR-6): a lock naming a dead pid is stale; one naming a live process
    with another exe is too (a reused pid). Moving it aside renames it, never deletes it, and
    the contingency is OFF unless IGORLM_LMSTUDIO_CLEAR_STALE_LOCK=1."""
    child = subprocess.Popen([sys.executable, "-c", "pass"])
    child.wait()
    with tempfile.TemporaryDirectory() as d:
        _path, app = _standin_app(d)
        with lmstudio_home({"llmster-pid.lock": f"{child.pid}\n"}) as home:
            assert lmstudio.lock_pid(home) == child.pid
            assert lmstudio.stale_lock(home, app) == child.pid
            moved = lmstudio.move_stale_lock(home, 1792366740.0)
            assert moved and os.path.exists(moved) and ".stale-" in moved, moved
            assert not os.path.exists(os.path.join(home, ".internal", "llmster-pid.lock"))
            assert lmstudio.stale_lock(home, app) is None, "no lock, nothing stale"
        for junk in ("garbage", "²", "-5", ""):           # "²".isdigit() is True
            with lmstudio_home({"llmster-pid.lock": junk}) as home:
                assert lmstudio.lock_pid(home) is None, repr(junk)
    with env(IGORLM_LMSTUDIO_CLEAR_STALE_LOCK=None):
        assert server._clear_stale_lock_enabled() is False
    with env(IGORLM_LMSTUDIO_CLEAR_STALE_LOCK="1"):
        assert server._clear_stale_lock_enabled() is True


def ec20_without_a_user_manager_only_the_daemons_own_session_allows_a_direct_start():
    """EC-20 (FR-A4): systemd-run needs the user manager. Without one, a direct start is the
    fallback only when the daemon's own environment shows a session; else refuse, with why."""
    with tempfile.TemporaryDirectory() as rt, tempfile.TemporaryDirectory() as x11:
        open(os.path.join(rt, "wayland-0"), "w").close()
        manager = MANAGER_ENV.format(rt=rt)
        ok, why, method = lmstudio.choose_method(0, manager, {}, x11_dir=x11)
        assert (ok, method) == (True, "systemd-run"), why
        ok, why, method = lmstudio.choose_method(0, DAEMON_ENV.format(rt=rt), {}, x11_dir=x11)
        assert (ok, method) == (False, "systemd-run"), why
        own = lmstudio.parse_env(manager)
        ok, why, method = lmstudio.choose_method(1, "Failed to connect to bus", own, x11_dir=x11)
        assert (ok, method) == (True, "direct"), why
        ok, why, method = lmstudio.choose_method(127, "", lmstudio.parse_env(
            DAEMON_ENV.format(rt=rt)), x11_dir=x11)
        assert (ok, method) == (False, "direct") and "user manager" in why, why


def t_a10_while_a_launch_is_in_progress_only_the_launcher_may_run_lms_before_the_api_answers():
    """T-A10 (FR-A3, gate finding M1): a just-launched app is a live process before it answers
    lms; another `lms` call then could take it for down and start a second app with the
    caller's environment. So while a launch is in progress, a live process is enough only for
    the launcher's own nudge; everyone else needs the API. The in-progress mark of a launcher
    that died does not count."""
    allowed = lmstudio.lms_allowed
    assert allowed(alive=True, api_up=False) is True
    assert allowed(alive=False, api_up=False) is False
    assert allowed(alive=False, api_up=True) is True
    assert allowed(alive=True, api_up=False, launch_in_progress=True) is False
    assert allowed(alive=True, api_up=False, launching=True, launch_in_progress=True) is True
    assert allowed(alive=True, api_up=True, launch_in_progress=True) is True
    assert allowed(alive=False, api_up=False, launching=True) is False
    child = subprocess.Popen([sys.executable, "-c", "pass"])
    child.wait()
    now = 5000.0
    live = {"in_progress": {"since": now - 3, "method": "x", "pid": os.getpid()}}
    assert lmstudio.launch_in_progress(live, now) is True
    dead = {"in_progress": {"since": now - 3, "method": "x", "pid": child.pid}}
    assert lmstudio.launch_in_progress(dead, now) is False, "its launcher died"
    old = {"in_progress": {"since": now - 1000, "method": "x", "pid": os.getpid()}}
    assert lmstudio.launch_in_progress(old, now) is False, "older than any launch wait"
    assert lmstudio.launch_in_progress({}, now) is False
    with isolated() as d:
        assert server._launch_in_progress() is False
        with open(os.path.join(d, "lmstudio-launch.json"), "w") as f:
            json.dump({"schema": 1,
                       "in_progress": dict(live["in_progress"], since=time.time())}, f)
        assert server._launch_in_progress() is True, "the mark another process wrote"


CHILD_HOLDS_LAUNCH_LOCK = """
import os, sys, time
sys.path.insert(0, sys.argv[2])
from igorlm.hostos import locks
fd = os.open(sys.argv[1], os.O_RDWR | os.O_CREAT, 0o600)
locks.acquire(fd)
print("held", flush=True)
time.sleep(1.0)
"""


def ec11_a_concurrent_launcher_is_waited_for_and_everything_is_rechecked_inside_the_lock():
    """EC-11 (FR-A5): while another IgorLM process holds the launch lock, this one waits
    (here 0.3 s) and refuses rather than launching too; once it gets the lock it re-reads
    every fact (here: nothing installed). A real child process holds the real lock (the host
    layer's whole-file lock: flock on Linux)."""
    with isolated() as d, lmstudio_home(), stubbed(LAUNCH_LOCK_WAIT_S=0.3):
        child = subprocess.Popen([sys.executable, "-c", CHILD_HOLDS_LAUNCH_LOCK,
                                  os.path.join(d, "lmstudio-launch.json.lock"), ROOT],
                                 stdout=subprocess.PIPE, text=True)
        try:
            assert child.stdout.readline().strip() == "held"
            ok, detail = server._ensure_lmstudio()
            assert ok is False and "another IgorLM process" in detail, detail
        finally:
            child.stdout.close()
            child.wait(5)
        ok, detail = server._ensure_lmstudio()
        assert ok is False and "not installed" in detail, detail


def ec2b_an_unreadable_backends_path_is_no_engines_not_a_crash():
    """L3 of the gate: backends.load() raises OSError for a path it cannot open (here a
    directory); the launcher reads that as "no engines here", never a resolver crash."""
    with tempfile.TemporaryDirectory() as d, env(IGORLM_BACKENDS=d, IGORLM_LMSTUDIO=None):
        assert server._lmstudio_urls() == []
        assert server._lmstudio_applies_here() is False


# ---- TM-A1 / RTM-A1 ---------------------------------------------------------------------------
def tm_a1_a_live_process_whose_exe_is_the_install_counts_as_running():
    """TM-A1 (FR-A5, NFR-2; APPROVED by user in chat 2026-10-18): the test process stands in
    for LM Studio's own (real /proc, no patching). A pid lock holding this process's pid with
    install path sys.executable is running; with another exe it is not. The happy-path check
    `_lms` makes before every call stays well under 5 ms."""
    me = hostprocs.exe(os.getpid())      # the program this process really runs: under a
    with tempfile.TemporaryDirectory() as d:    # Windows venv sys.executable only starts it
        other, _ = _standin_app(d)
        inst = {"kind": "desktop-app", "path": me, "argv": [me], "cwd": os.path.dirname(me)}
        with lmstudio_home({"llmster-pid.lock": f"{os.getpid()}"}) as home:
            assert lmstudio.process_pid(home, inst) == os.getpid()
            assert lmstudio.process_pid(home, dict(inst, path=other)) is None
            both = [dict(inst, kind="llmster", path=other), inst]   # M2: any installed kind
            assert lmstudio.process_pid(home, both) == os.getpid()
            assert lmstudio.stale_lock(home, inst) is None, "a live, matching lock is not stale"
            t0 = time.perf_counter()
            for _ in range(1000):
                lmstudio.process_pid(home, inst)
            assert (time.perf_counter() - t0) / 1000 < 0.005
        with lmstudio_home() as home:                        # no lock: the /proc scan
            assert os.getpid() in lmstudio.scan_pids(me)
            assert lmstudio.scan_pids(other) == []


def rtm_a1_the_healer_launches_once_backs_off_fails_fast_and_force_launches_again():
    """RTM-A1 (FR-A3..A7, FR-A9, EC-8, EC-19; mock APPROVED by user in chat 2026-10-18).
    Doubles, exactly the approved four: `server._lms` (records; `lms server start` is an
    assertion failure; `ps` lists the chat model), `server._launcher_cmd` (the systemd-run /
    systemctl runner: records argv and runs nothing; the first launched unit dies of SIGSEGV),
    `server._url_ok` (LM Studio answers only after the second launch; the balancer is up) and
    `server._lmstudio_running` (no LM Studio process). The install is a temp file, never run."""
    if service_control.manager() != "systemd":
        raise Skip("RTM-A1's approved double is systemd's command runner (server._launcher_cmd: "
                   "systemctl, systemd-run), which this host's service manager never calls; "
                   "WL-1 runs the same healer here for real")
    cmds, launched = [], {"n": 0}

    def launcher(argv, timeout):
        cmds.append(list(argv))
        assert timeout <= 15, (argv, timeout)
        if argv[:3] == ["systemctl", "--user", "show-environment"]:
            return 0, MANAGER_ENV.format(rt=rt)
        if argv[:1] == ["systemd-run"]:
            launched["n"] += 1
            return 0, "Running as unit: igorlm-lmstudio.service"
        if argv[:3] == ["systemctl", "--user", "show"]:
            return 0, UNIT_SEGV if launched["n"] == 1 else UNIT_ACTIVE
        return 0, ""

    def url_ok(url, timeout=3):
        return launched["n"] >= 2 if url == server.LMSTUDIO + "/models" else True

    lms_calls = []

    def lms(*args, timeout=120, **_kw):
        lms_calls.append(args)
        if args[:2] == ("server", "start"):
            raise AssertionError("a bare `lms server start` while LM Studio is not running")
        if args[:1] == ("ps",):
            chat = server._autoload_engine()["model"]          # Task 3.2: read live
            return 0, json.dumps([{"identifier": chat, "modelKey": chat,
                                   "deviceIdentifier": None, "status": "idle"}])
        return 0, ""

    with tempfile.TemporaryDirectory() as rt, tempfile.TemporaryDirectory() as d:
        open(os.path.join(rt, "wayland-0"), "w").close()
        app_path, app = _standin_app(d)
        with isolated() as state_dir, lmstudio_home({"app-install-location.json": app}), \
                stubbed(_lms=lms, _launcher_cmd=launcher, _url_ok=url_ok,
                        _lmstudio_running=lambda: False):
            journal = io.StringIO()
            with contextlib.redirect_stderr(journal):
                assert server._resolve_stack() == "failed"
            assert "signal SEGV" in server._stack_state["detail"], dict(server._stack_state)
            assert "igorlm: lmstudio launch -> " in journal.getvalue(), journal.getvalue()
            runs = [c for c in cmds if c[:1] == ["systemd-run"]]
            assert len(runs) == 1, cmds
            assert runs[0][:3] == ["systemd-run", "--user", "--unit=igorlm-lmstudio"], runs
            assert runs[0][-2:] == [app_path, "--run-as-service"], runs
            assert not any("/opt/LM-Studio" in " ".join(c) for c in cmds), cmds
            reset = ["systemctl", "--user", "reset-failed", "igorlm-lmstudio.service"]
            assert cmds.index(reset) < cmds.index(runs[0]), cmds
            st = _launch_state(state_dir)
            assert st["attempts"] == 1 and "signal SEGV" in st["last_outcome"], st

            t0 = time.monotonic()
            try:
                server._post_chat({"model": "balanced-fast", "messages": []}, timeout=5)
                raise AssertionError("the call should have failed")
            except server.StackDown as e:
                msg = str(e)
            assert time.monotonic() - t0 < 5.0, "FR-A9: fails within 5 s"
            assert "next attempt" in msg and "signal SEGV" in msg, msg
            assert server._err_text(server.StackDown(msg)).startswith("IGORLM ERROR: StackDown:")
            assert launched["n"] == 1, "nothing is launched inside the backoff"

            assert server._resolve_stack(force_launch=True) == "ready", dict(server._stack_state)
            assert launched["n"] == 2, "doctor fix=True forces one attempt"
            st = _launch_state(state_dir)
            assert st["attempts"] == 0 and st["last_outcome"].startswith("up"), st
    assert not any(a[:2] == ("server", "start") for a in lms_calls), lms_calls


def t26_a_live_hold_makes_the_healer_and_a1_launch_nothing_and_doctor_says_so():
    """feature_lmstudio_management T-25/T-26 (FR-15), the daemon half: _launch_facts reads the
    hold file (a corrupt or expired one is not a hold); while a hold is live, _ensure_lmstudio
    (the healer, and A1 through it) answers the hold's reason without launching, recording no
    attempt, and doctor's lm studio line and its hold line name it."""
    from igorlm import lmstudio_jobs
    with isolated() as d, tempfile.TemporaryDirectory() as apps:
        _app_path, app = _standin_app(apps)
        with lmstudio_home({"app-install-location.json": app}):
            insts = lmstudio.installs(os.environ["IGORLM_LMSTUDIO_HOME"])
            assert server._launch_facts(insts, {}, observed=(False, False)).held is None
            lmstudio_jobs.write_hold(d, "Restart LM Studio", "job1", time.time() + 60)
            facts = server._launch_facts(insts, {}, observed=(False, False))
            assert facts.held == "Restart LM Studio" and lmstudio.launch_plan(facts) == "held"
            t0 = time.monotonic()
            ok, detail = server._ensure_lmstudio()
            assert time.monotonic() - t0 < 2.0
            assert ok is False and "being updated by IgorLM (Restart LM Studio)" in detail, \
                detail
            assert _launch_state(d).get("attempts", 0) == 0, "a hold is not a failed attempt"
            assert server._launch_preview()["plan"] == "held"
            line = server._lmstudio_doctor_line(False, 0, "URLError")
            assert "being updated by IgorLM" in line, line
            assert any("HELD" in x for x in lmstudio_jobs.hold_doctor_lines(d, time.time()))
            with open(os.path.join(d, lmstudio_jobs.HOLD_FILE), "w") as f:
                f.write("{corrupt")
            assert server._launch_facts(insts, {}, observed=(False, False)).held is None
            lmstudio_jobs.write_hold(d, "x", "job1", time.time() - 1)
            assert server._launch_facts(insts, {}, observed=(False, False)).held is None


def t_lmstudio_job_wiring_builds_its_ports_without_running_anything():
    """feature_lmstudio_management Phase 2 wiring: the daemon's one job Runner exists, its
    state dir is the healer's (so the hold it writes is the one _launch_facts reads), and the
    busy snapshot builds with LM Studio and the balancer down (lms is gated: not run)."""
    with isolated() as d:
        ports = server._LMSTUDIO_JOBS.ports
        assert ports.state_dir() == d
        snap = server._lmstudio_busy_snapshot()
        assert snap["ps_rows"] is None and snap["inflight_local"] == 0, snap
        assert snap["lmstudio_running"] is False, snap
        assert snap["catalog_job_running"] is False and snap["vision_busy"] is False, snap
        assert server._LMSTUDIO_JOBS.job() is None


def t_merge_m1_the_vision_reconcile_waits_while_lm_studio_is_held():
    """feature_lmstudio_management FR-15 after the feature_model_profiles merge (gate M1): the
    vision placement's reconcile loads or unloads nothing while a maintenance hold is live; it
    stays pending, so the reaper's tick retries it once the hold is gone. No double: lms is
    gated (LM Studio is down here), and the hold is a real file."""
    from igorlm import lmstudio_jobs
    with isolated() as d:
        saved = dict(server._placement_state)
        try:
            server._placement_state.update(reconciled=None, pending=False)
            lmstudio_jobs.write_hold(d, "Restart LM Studio", "job1", time.time() + 60)
            assert server._reconcile_vision_placement() is True
            assert server._placement_state["pending"] is True
            assert server._placement_state["reconciled"] is None, "nothing was reconciled"
            with stubbed(_placement_in_force=lambda: (server._placement.GPU, "test")):
                assert server._place_vision_on_gpu() == (False, server.LMSTUDIO_HELD)
            assert server._unload_local_vision(["v1"]) == \
                ([], [f"v1 ({server.LMSTUDIO_HELD})"])
            lmstudio_jobs.release_hold(d, "job1")
            assert server._lmstudio_disturbed() is False
        finally:
            server._placement_state.clear()
            server._placement_state.update(saved)


# ---- the same healer on this host's own service manager, for real (WL-1..WL-3) ----------------
class Skip(Exception):
    """A test that cannot run on this host; printed as SKIP with its reason, never a pass."""


# The stand-in app and the stand-in balancer: `python . --run-as-service` in the app's
# directory (as lms's own wake-up starts an install whose argv[1] is "."), or
# `python __main__.py`. A file `mode` beside it says what to do: "exit N" (die at once, as
# the app did on 2026-10-17), or "serve PORT" (answer every GET with 200 and a JSON object
# on 127.0.0.1:PORT, as LM Studio's /v1/models and the balancer's /status do). Each start is
# one line in `starts`.
STANDIN_MAIN = """
import json, os, sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
here = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(here, "starts"), "a", encoding="utf-8") as f:
    f.write(json.dumps({"pid": os.getpid(), "argv": sys.argv[1:], "cwd": os.getcwd()}) + "\\n")
with open(os.path.join(here, "mode"), encoding="utf-8") as f:
    what, value = f.read().split()
if what == "exit":
    print("the stand-in dies, as asked", flush=True)
    sys.exit(int(value))


class Answer(BaseHTTPRequestHandler):
    def do_GET(self):
        body = json.dumps({"data": [], "backends": []}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *_args):
        pass


ThreadingHTTPServer(("127.0.0.1", int(value)), Answer).serve_forever()
"""

_STAGE = None


def _stage():
    """This suite's throwaway services (tests/service_fixture.py), made once; closed, and
    proved gone, at the end of the run."""
    global _STAGE
    import service_fixture as sf
    if not WINDOWS:
        raise Skip(sf.NOT_HERE + "; on Linux the live check is tests/live_lmstudio_launch.py "
                   "(a real systemd-run), and RTM-A1 pins the healer's systemd calls")
    if _STAGE is None:
        _STAGE = sf.Stage()
    return _STAGE


def _close_stage():
    global _STAGE
    stage, _STAGE = _STAGE, None
    if stage is not None:
        stage.close()


def _standin_dir(parent, name, mode):
    """A stand-in's directory under `parent`: its __main__.py and its mode file."""
    d = os.path.join(parent, name)
    os.makedirs(d)
    with open(os.path.join(d, "__main__.py"), "w", encoding="utf-8") as f:
        f.write(STANDIN_MAIN)
    _set_mode(d, mode)
    return d


def _set_mode(d, mode):
    with open(os.path.join(d, "mode"), "w", encoding="utf-8") as f:
        f.write(mode)


def _starts(d):
    try:
        with open(os.path.join(d, "starts"), encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]
    except OSError:
        return []


def _port_of(url):
    return int(url.split("//", 1)[1].split("/", 1)[0].rsplit(":", 1)[1])


def _wait(predicate, seconds=20.0):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.05)
    return bool(predicate())


def wl1_the_healer_starts_the_app_reads_its_death_backs_off_and_starts_it_again():
    """WL-1 (FR-A3..A7, FR-A9, EC-8, EC-19: RTM-A1's story with nothing doubled). The install
    is a temp virtual environment's python with argv[1] ".", so the healer starts
    `<python> . --run-as-service` in the app's directory, in a transient unit of its own:
      1. the app dies at once (exit 3): one start, a failed attempt whose outcome names the
         exit status, within seconds, and a backoff;
      2. inside the backoff nothing is started and the answer comes at once;
      3. forced (doctor fix=True) the app is started again, now answering on LM Studio's
         port: up, attempts reset, the app runs in the unit, outside this process's tree;
      4. with the API answering, and with the app's process alive, nothing more is started.
    The unit is IgorLM-test-..., stopped at the end with everything in it. Where the suite
    itself runs without a desktop session (a service, an ssh login, some CI runners) the
    healer rightly refuses the launch, so this test is skipped, saying so; WL-3 pins the
    refusal."""
    stage = _stage()
    here, why_not = hostsession.desktop()
    if not here:
        raise Skip(f"this process has no desktop session ({why_not}), so the healer refuses "
                   "to start a desktop app from it: see WL-3")
    unit = stage.unit("lmstudio")[:-len(".service")]
    saved_unit, lmstudio.UNIT = lmstudio.UNIT, unit
    apps = tempfile.mkdtemp(prefix="igorlm-launch-app-")
    try:
        app = _standin_dir(apps, "LM-Studio", "exit 3")
        python = stage.venv_python()
        location = {"path": python, "argv": [python, "."], "cwd": app}
        with isolated() as state_dir, lmstudio_home({"app-install-location.json": location}):
            journal = io.StringIO()
            t0 = time.monotonic()
            with contextlib.redirect_stderr(journal):
                ok, detail = server._ensure_lmstudio()
            took = time.monotonic() - t0
            print(f"  1. a start that dies: {took:.1f} s -> {detail}")
            assert ok is False and "exited with status 3" in detail, detail
            assert "next attempt in 30s" in detail, detail
            assert took < 15.0, f"an early death ends the wait at once, not after {took:.1f} s"
            first = _starts(app)
            assert len(first) == 1, first
            assert first[0]["argv"] == ["--run-as-service"], first
            assert os.path.samefile(first[0]["cwd"], app), first
            st = _launch_state(state_dir)
            assert st["attempts"] == 1 and "exited with status 3" in st["last_outcome"], st
            assert unit in st["last_method"], st
            assert "igorlm: lmstudio launch -> failed" in journal.getvalue(), journal.getvalue()
            kept = service_control.kept_properties(unit)
            assert kept.get("ExecMainStatus") == "3" and kept.get("ActiveState") == "failed", \
                f"the ended unit stays readable: {kept}"
            assert "the stand-in dies" in stage.log(unit + ".service"), "its output is kept"

            t0 = time.monotonic()
            ok, detail = server._ensure_lmstudio()
            took = time.monotonic() - t0
            print(f"  2. inside the backoff: {took:.2f} s -> {detail}")
            assert ok is False and "backing off" in detail and took < 2.0, (detail, took)
            assert len(_starts(app)) == 1, "nothing is started inside the backoff"

            _set_mode(app, f"serve {_port_of(server.LMSTUDIO)}")
            t0 = time.monotonic()
            ok, detail = server._ensure_lmstudio(force=True)
            took = time.monotonic() - t0
            print(f"  3. forced, an app that answers: {took:.1f} s -> {detail}")
            assert ok is True and detail.startswith("up after"), detail
            second = _starts(app)
            assert len(second) == 2, second
            st = _launch_state(state_dir)
            assert st["attempts"] == 0 and st["last_outcome"].startswith("up"), st
            status = service_control.transient_status(unit)
            assert status.active, status
            assert hostprocs.parent(second[1]["pid"]) != os.getpid(), "not this process's child"
            assert server._lmstudio_running() is True

            ok, detail = server._ensure_lmstudio(force=True)
            assert ok is True and "answers" in detail, detail
            assert len(_starts(app)) == 2, "never a second app while one answers"

            stopped = service_control.stop_units([unit + ".service"])
            assert stopped.ok, stopped
            assert _wait(lambda: not service_control.transient_status(unit).active), \
                "the unit stops"
            assert _wait(lambda: hostprocs.running_since(second[1]["pid"]) is None), \
                "the app ends with its unit"
            assert _wait(lambda: not server._url_ok(server.LMSTUDIO + "/models"), 10)
    finally:
        lmstudio.UNIT = saved_unit
        service_control.stop_units([unit + ".service"])
        shutil.rmtree(apps, ignore_errors=True)


def wl2_the_healer_starts_the_balancers_unit_when_its_port_is_down():
    """WL-2 (the healer's step 4, with nothing doubled): `_ensure_balancer()` with the
    balancer's port closed starts the balancer's unit through service_control.start (a real
    scheduled task, IgorLM-test-..., running a stand-in that answers /status on the
    balancer's port) and is True once it answers; asked again it starts nothing; with a
    unit that does not exist it is False within seconds and says the balancer did not come
    up. The task is deleted at the end."""
    stage = _stage()
    import service_fixture as sf
    from igorlm.hostos import services as hostservices
    apps = tempfile.mkdtemp(prefix="igorlm-launch-bal-")
    unit = stage.unit("balancer")
    try:
        bal = _standin_dir(apps, "balancer", f"serve {_port_of(server.BALANCER)}")
        made = hostservices.register(hostservices.ServiceSpec(
            unit=sf._test_name(unit), argv=(sys.executable, os.path.join(bal, "__main__.py")),
            description="IgorLM test balancer stand-in (safe to delete)", at_logon=False,
            restart="no"), service_dir=stage.services)
        assert made.ok, made
        with isolated(), stubbed(BALANCER_UNIT=unit):
            assert server._url_ok(server._balancer_status_url()) is False
            journal = io.StringIO()
            t0 = time.monotonic()
            with contextlib.redirect_stderr(journal):
                assert server._ensure_balancer() is True, dict(server._stack_state)
            took = time.monotonic() - t0
            print(f"  the balancer's unit was started and answers after {took:.1f} s "
                  f"({journal.getvalue().strip()})")
            assert len(_starts(bal)) == 1, _starts(bal)
            facts = service_control.unit_facts(unit)
            assert facts.active and facts.main_pid == _starts(bal)[0]["pid"], facts
            assert server._ensure_balancer() is True
            assert len(_starts(bal)) == 1, "a balancer that answers is left alone"
            assert service_control.stop_units([unit]).ok
            assert _wait(lambda: not service_control.unit_facts(unit).active)
            assert _wait(lambda: not server._url_ok(server._balancer_status_url()), 10)
        with isolated(), stubbed(BALANCER_UNIT=stage.unit("no-such-balancer")):
            t0 = time.monotonic()
            with contextlib.redirect_stderr(io.StringIO()):
                assert server._ensure_balancer() is False
            assert time.monotonic() - t0 < 10.0
            assert "balancer did not come up" in server._stack_state["detail"]
    finally:
        service_control.stop_units([unit])
        shutil.rmtree(apps, ignore_errors=True)


def wl3_without_a_desktop_session_the_app_is_refused_and_nothing_is_started():
    """WL-3 (FR-A4, EC-6), on both systems. Doubles, each for a stated reason:
    `hostsession.desktop` answers "no desktop" (a test process cannot be moved into a
    service session or lose its display to show the real refusal), and `server._launcher_cmd`
    records and runs nothing (RTM-A1's approved runner double: on Linux the user manager is
    asked for its environment through it; elsewhere it is never called). The healer refuses
    with the session's reason, counts the refusal as an attempt (so it backs off), and
    starts nothing: no systemd-run, no supervisor."""
    cmds = []

    def launcher(argv, timeout):
        cmds.append(list(argv))
        return 0, ""

    why = "this process runs in session 0 (a service, or a remote shell), which has no desktop"
    saved = hostsession.desktop
    hostsession.desktop = lambda env=None, x11_dir=None: (False, why)
    try:
        with tempfile.TemporaryDirectory() as d, tempfile.TemporaryDirectory() as services:
            _path, app = _standin_app(d)
            with isolated() as state_dir, lmstudio_home({"app-install-location.json": app}), \
                    stubbed(_launcher_cmd=launcher), env(IGORLM_SERVICE_DIR=services):
                with contextlib.redirect_stderr(io.StringIO()):
                    ok, detail = server._ensure_lmstudio()
                assert ok is False and "no graphical session" in detail and why in detail, detail
                st = _launch_state(state_dir)
                assert st["attempts"] == 1 and "refused" in st["last_outcome"], st
                assert not any(c[:1] == ["systemd-run"] for c in cmds), cmds
                assert os.listdir(services) == [], "no supervisor was started"
                ok, detail = server._ensure_lmstudio()
                assert ok is False and "backing off" in detail, detail
    finally:
        hostsession.desktop = saved
    assert hostsession.interactive(1, "WinSta0")[0] is True
    assert hostsession.interactive(0, "Service-0x0-3e7$")[0] is False, "a service session"
    assert hostsession.interactive(2, "Service-0x0-1f$")[0] is False, "not the interactive one"
    assert hostsession.interactive(None, "")[0] is False, "not known is not a desktop"


def t_a11_a_kept_units_end_reads_the_same_from_either_service_manager():
    """T-A8's reader over service_control.kept_properties()'s dict form, which is what the
    healer's probe passes on both systems: systemd's own properties, and the ones the
    Windows supervisor's state is translated into (kept_from_status): an exit code, a crash
    status named, a supervisor that was ended, a unit still running, and no answer."""
    out = lmstudio.unit_outcome
    assert out(lmstudio.parse_env(UNIT_SEGV), 1.1) == ("dead", "signal SEGV after 1.1 s")
    T = service_control.TransientStatus
    kept = service_control.kept_from_status
    ended = kept(T("u", loaded=True, load_state="loaded", state="failed", result="exit-code",
                   exit_status=3))
    assert out(ended, 2.0) == ("dead", "exited with status 3 after 2.0 s"), ended
    clean = kept(T("u", loaded=True, load_state="loaded", state="inactive", result="success",
                   exit_status=0))
    assert out(clean, 3.0) == ("dead", "exited cleanly (quit?) after 3.0 s"), clean
    lost = kept(T("u", loaded=True, load_state="loaded", state="failed", result="signal"))
    assert out(lost, 1.0).state == "dead", lost
    running = kept(T("u", loaded=True, load_state="loaded", active=True, state="active",
                     result="success", exit_status=0))
    assert out(running, 5.0).state == "running", running
    gone = kept(T("u", load_state="not-found", state="inactive", result="success",
                  exit_status=0))
    assert out(gone, 2.0).state == "dead" and "collected" in out(gone, 2.0).text, gone
    assert kept(T("u", error="unsupported")) == {} and out({}, 1.0).state == "unknown"
    crashed = {"LoadState": "loaded", "ActiveState": "failed", "Result": "exit-code",
               "ExecMainCode": "1", "ExecMainStatus": str(0xC0000005)}
    text = out(crashed, 1.0).text
    assert text.startswith(f"exited with status {0xC0000005}"), text
    assert ("STATUS_ACCESS_VIOLATION" in text) == WINDOWS, "named where it is a crash status"


def t_a12_the_systemd_calls_of_a_launch_are_the_ones_they_always_were():
    """The launch's three service_control calls with platform="linux" and a recording runner
    (pure: nothing is run, so this pins systemd's argvs on Windows too): show-environment,
    then reset-failed BEFORE systemd-run (no --collect, no log property, the app's working
    directory), then the read-only show of SHOW_PROPS; each within the launch's bounds. The
    texts a journal line and doctor name are the command on Linux and its equivalent on
    Windows, and doctor's line takes them from its caller."""
    cmds = []

    def run(argv, timeout):
        cmds.append((list(argv), timeout))
        return (0, UNIT_ACTIVE) if argv[:3] == ["systemctl", "--user", "show"] else (0, "")

    sc = service_control
    inst = {"kind": "desktop-app", "path": "/opt/LM-Studio/lm-studio",
            "argv": ["/opt/LM-Studio/lm-studio"], "cwd": "/opt/LM-Studio"}
    assert sc.show_environment(run=run, platform="linux") == (0, "")
    started = sc.run_transient(lmstudio.UNIT, lmstudio.direct_argv(inst), log_path=None,
                               description=lmstudio.DESCRIPTION, cwd=inst["cwd"],
                               collect=False, run=run, platform="linux")
    assert started.ok and list(started.argv) == lmstudio.launch_argv(inst), started
    props = sc.kept_properties(lmstudio.UNIT, run=run, platform="linux")
    assert lmstudio.unit_outcome(props, 1.0).state == "running", props
    assert cmds == [
        (["systemctl", "--user", "show-environment"], 5),
        (["systemctl", "--user", "reset-failed", "igorlm-lmstudio.service"], 5),
        (["systemd-run", "--user", "--unit=igorlm-lmstudio",
          "--description=LM Studio, started by IgorLM", "--working-directory=/opt/LM-Studio",
          "--", "/opt/LM-Studio/lm-studio", "--run-as-service"], 15),
        (["systemctl", "--user", "show", "-p", SHOW_PROPS, "igorlm-lmstudio.service"], 5)], cmds
    failed = sc.run_transient("u", ["x"], log_path=None, description="d", collect=False,
                              run=lambda argv, timeout: (1, "Failed to connect to bus\n"),
                              platform="linux")
    assert (failed.ok, failed.message) == (False, "systemd-run failed (rc=1): Failed to "
                                           "connect to bus"), failed
    assert sc.kept_properties("u", run=lambda a, t: (1, "x"), platform="linux") == {}
    collected = sc.transient_argv("u", ["x"], log_path="/l", description="d")
    assert collected[3] == "--collect" and "--property=StandardOutput=append:/l" in collected
    for nowhere in ("darwin", "sunos5"):
        assert sc.show_environment(run=run, platform=nowhere)[0] != 0
        assert sc.kept_properties("u", run=run, platform=nowhere) == {}
        assert not sc.run_transient("u", ["x"], log_path=None, description="d", run=run,
                                    platform=nowhere).ok
    assert len(cmds) == 4, "nothing was run for a platform with no service manager"

    assert sc.start_text("igorlm-balancer.service", platform="linux") == \
        "systemctl --user start igorlm-balancer.service"
    assert sc.transient_text(lmstudio.UNIT, platform="linux") == \
        "systemd-run --user --unit=igorlm-lmstudio"
    assert sc.log_text(lmstudio.UNIT, platform="linux") == "journalctl --user -u igorlm-lmstudio"
    assert sc.start_text("igorlm-balancer.service", platform="win32") == \
        "schtasks.exe /Run /TN igorlm-balancer"
    assert "igorlm-lmstudio" in sc.transient_text(lmstudio.UNIT, platform="win32")
    assert "systemd" not in sc.transient_text(lmstudio.UNIT, platform="win32")
    log = sc.log_text(lmstudio.UNIT, platform="win32")
    assert log.endswith("igorlm-lmstudio.log") and "journalctl" not in log, log
    line = lmstudio.doctor_line(_view(launch_how="a supervised run named igorlm-lmstudio",
                                      launch_log=log))
    assert "a supervised run named igorlm-lmstudio" in line and log in line, line
    assert "systemd-run" not in line and "journalctl" not in line, line


TESTS = [rt_a1_the_launch_plan_never_starts_the_desktop_app_with_a_bare_server_start,
         rt_w1_a_programs_output_is_read_whatever_bytes_it_holds,
         rt_a2_the_user_managers_environment_has_a_session_and_the_daemons_has_none,
         rt_a3_lms_is_not_run_while_lm_studio_is_not_running,
         rt_a7_only_a_loopback_engine_makes_lm_studio_this_hosts_job,
         ec2_a_remote_only_host_never_launches_lm_studio,
         t_a3_the_desktop_app_is_launched_as_a_transient_user_unit_with_lms_own_arguments,
         t_a4_install_detection_reads_lm_studios_own_location_files,
         t_a5_backoff_grows_to_thirty_minutes_and_force_overrides_it,
         t_a6_a_dead_or_garbage_pid_is_not_lm_studio,
         t_a8_the_units_outcome_names_an_early_death_and_its_signal,
         t_a9_doctor_shows_every_launcher_state,
         ec1_no_lm_studio_installed_fails_fast_and_doctor_says_not_installed,
         ec12_a_stale_pid_lock_is_seen_and_only_moved_aside_when_enabled,
         ec20_without_a_user_manager_only_the_daemons_own_session_allows_a_direct_start,
         t_a10_while_a_launch_is_in_progress_only_the_launcher_may_run_lms_before_the_api_answers,
         ec11_a_concurrent_launcher_is_waited_for_and_everything_is_rechecked_inside_the_lock,
         ec2b_an_unreadable_backends_path_is_no_engines_not_a_crash,
         tm_a1_a_live_process_whose_exe_is_the_install_counts_as_running,
         rtm_a1_the_healer_launches_once_backs_off_fails_fast_and_force_launches_again,
         t26_a_live_hold_makes_the_healer_and_a1_launch_nothing_and_doctor_says_so,
         t_lmstudio_job_wiring_builds_its_ports_without_running_anything,
         t_merge_m1_the_vision_reconcile_waits_while_lm_studio_is_held,
         t_a11_a_kept_units_end_reads_the_same_from_either_service_manager,
         t_a12_the_systemd_calls_of_a_launch_are_the_ones_they_always_were,
         wl3_without_a_desktop_session_the_app_is_refused_and_nothing_is_started,
         wl1_the_healer_starts_the_app_reads_its_death_backs_off_and_starts_it_again,
         wl2_the_healer_starts_the_balancers_unit_when_its_port_is_down]

if __name__ == "__main__":
    failed = skipped = 0
    try:
        for t in TESTS:
            try:
                t()
                print(f"PASS {t.__name__}")
            except Skip as why:
                skipped += 1
                print(f"SKIP {t.__name__}: {why}")
            except Exception as e:                       # report every failure, keep going
                failed += 1
                print(f"FAIL {t.__name__}: {type(e).__name__}: {e}")
    finally:
        try:
            _close_stage()
        except AssertionError as e:
            failed += 1
            print(f"FAIL (cleanup): {e}")
    ran = len(TESTS) - skipped
    print(f"{ran - failed}/{ran} passed" + (f", {skipped} SKIPPED (see above)" if skipped else ""))
    sys.exit(1 if failed else 0)
