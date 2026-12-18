#!/usr/bin/env python3
"""feature_settings_peer_guard Phase 3 (U-1): the daemon refuses a --host other than 127.0.0.1,
localhost or ::1 unless it is given --allow-remote-bind, and stdio and --doctor ignore --host as
before.

Covers IT-05, IT-06, IT-07 and IT-08, and the unit's own arguments (`--transport http --host
127.0.0.1`, systemd/igorlm.service) on an ephemeral port: the live service keeps starting.
Each runs the REAL entry point, `igorlm/server.py`, as a subprocess on a free ephemeral port
(found by binding port 0 and closing that socket), and judges it by its exit status, its stderr
and real connection attempts.

HERMETIC: `balancer_stage.stage()` points HOME, IGORLM_BACKENDS, IGORLM_MODELS_FILE and the
mode file into a throwaway directory before anything runs, and every subprocess inherits that
environment: IGORLM_LMS and IGORLM_NVIDIA_SMI name missing files, IGORLM_LMSTUDIO, the
balancer, the vision port and IGORLM_DAEMON_PORT (doctor's bind probe) name closed ports,
IGORLM_AUTORESOLVE=0 keeps the boot resolver off. No test binds 0.0.0.0 or any LAN address:
IT-05 asks for 0.0.0.0 only to see it refused, and should a regression let that daemon start,
the test kills it the moment its port answers. IT-06 and IT-07 use 127.0.0.2, which FR-6's exact
list refuses but which never leaves this machine (Linux; they skip where 127.0.0.2 cannot be
bound, for example on macOS).

MOCKING (RULE 5): none.

Run: .venv/bin/python tests/test_bind_refusal.py (from the repo root)
"""
import os
import socket
import subprocess
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))
import balancer_stage as st  # noqa: E402

FILES = st.stage("igorlm-bind-refusal-")
FILES.write_toml(st.toml_engine("local", st.closed_url(), "test-local-model"))
_NOWHERE = os.path.join(tempfile.gettempdir(), "no-such-dir-igorlm-bind-refusal")
os.environ.update({
    "IGORLM_LMS": os.path.join(_NOWHERE, "lms"),
    "IGORLM_NVIDIA_SMI": os.path.join(_NOWHERE, "nvidia-smi"),
    "IGORLM_CLEW_MCP": os.path.join(_NOWHERE, "clew-mcp"),
    "IGORLM_LMSTUDIO": st.closed_url() + "/v1",
    "IGORLM_VISION_PORT": st.closed_url().rsplit(":", 1)[1],
    "IGORLM_DAEMON_PORT": st.closed_url().rsplit(":", 1)[1],
    "IGORLM_LMSTUDIO_HOME": tempfile.mkdtemp(prefix="igorlm-bind-refusal-lms-"),
    "IGORLM_BALANCER_UNIT": "igorlm-test-no-such-unit.service",
    "IGORLM_AUTORESOLVE": "0",
    "IGORLM_EVIDENCE_HOLDOUT": "0",
})
for _k in ("IGORLM_CHAT_MODEL", "IGORLM_LMS_WAKE_GATE", "IGORLM_BALANCER_PORT",
           "IGORLM_LMSTUDIO_AUTOSTART", "XDG_STATE_HOME", "CLEW_STATE_HOME"):
    os.environ.pop(_k, None)

SERVER_PY = os.path.join(ROOT, "igorlm", "server.py")
EXIT_WAIT_S = 60                          # importing server.py is the slow part
LISTEN_WAIT_S = 30
REFUSAL = "is not 127.0.0.1, localhost or ::1"   # loopback.bind_problem's text
WARNING = "--allow-remote-bind"           # loopback.remote_bind_warning's text names the flag
ALT_LOOPBACK = "127.0.0.2"


def free_port(host="127.0.0.1"):
    """A port the OS just handed out on `host` and that nothing holds now."""
    with socket.socket() as s:
        s.bind((host, 0))
        return s.getsockname()[1]


def answers(host, port):
    """True when a TCP connect to host:port is accepted (a refused one fails at once)."""
    try:
        with socket.create_connection((host, port), timeout=0.5):
            return True
    except OSError:
        return False


def can_bind(host):
    try:
        free_port(host)
    except OSError:
        return False
    return True


def spawn(*args):
    return subprocess.Popen([sys.executable, SERVER_PY, *args], stdin=subprocess.DEVNULL,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                            cwd=os.environ["HOME"])


def stop(proc):
    """(returncode, stdout, stderr) once `proc` has exited, terminating it if it still runs."""
    if proc.poll() is None:
        proc.terminate()
    try:
        out, err = proc.communicate(timeout=15)
    except subprocess.TimeoutExpired:
        proc.kill()
        out, err = proc.communicate()
    return proc.returncode, out, err


def refused_without_listening(host, port, *args):
    """Run the http daemon on host:port; assert it exits 2 with the refusal on stderr and that
    nothing answered on `probe`:port while it ran or after. A daemon that does start is killed
    as soon as its port answers."""
    probe = "127.0.0.1" if host == "0.0.0.0" else host
    proc = spawn("--transport", "http", "--host", host, "--port", str(port), *args)
    deadline = time.monotonic() + EXIT_WAIT_S
    listened = False
    while proc.poll() is None and time.monotonic() < deadline:
        if answers(probe, port):
            listened = True
            break
        time.sleep(0.05)
    code, _out, err = stop(proc)
    assert not listened, f"--host {host} was served on {probe}:{port}"
    assert code == 2, (host, code, err[-2000:])
    assert REFUSAL in err and WARNING in err and "ssh -L" in err, err[-2000:]
    assert not answers(probe, port), f"{probe}:{port} answers after the refusal"


# ---- IT-05, IT-06: a refused host exits 2 before anything listens (FR-6) -------------------
def it05_a_wildcard_host_exits_2_and_never_listens():
    refused_without_listening("0.0.0.0", free_port())


def it06_another_loopback_address_is_refused_too():
    if not can_bind(ALT_LOOPBACK):
        print(f"  SKIP it06: {ALT_LOOPBACK} cannot be bound here")
        return
    refused_without_listening(ALT_LOOPBACK, free_port(ALT_LOOPBACK))


def served(host, port, *args):
    """Run the http daemon on host:port until its port answers (or it exits, or the wait runs
    out), then stop it: (whether it listened, its stderr)."""
    proc = spawn("--transport", "http", "--host", host, "--port", str(port), *args)
    deadline = time.monotonic() + LISTEN_WAIT_S + EXIT_WAIT_S
    listened = False
    while proc.poll() is None and time.monotonic() < deadline:
        if answers(host, port):
            listened = True
            break
        time.sleep(0.1)
    _code, _out, err = stop(proc)
    return listened, err


# ---- IT-07: --allow-remote-bind lets it listen, with a warning (FR-7) ----------------------
def it07_the_flag_lets_it_listen_and_warns():
    if not can_bind(ALT_LOOPBACK):
        print(f"  SKIP it07: {ALT_LOOPBACK} cannot be bound here")
        return
    listened, err = served(ALT_LOOPBACK, free_port(ALT_LOOPBACK), "--allow-remote-bind")
    assert listened, err[-2000:]
    assert REFUSAL not in err, err[-2000:]
    warned = [ln for ln in err.splitlines() if WARNING in ln and ALT_LOOPBACK in ln]
    assert len(warned) == 1 and "no authentication" in warned[0], err[-2000:]


def the_units_own_host_still_starts_without_a_warning():
    """systemd/igorlm.service passes --transport http --host 127.0.0.1 (T-12 pins that)."""
    listened, err = served("127.0.0.1", free_port())
    assert listened, err[-2000:]
    assert REFUSAL not in err and WARNING not in err, err[-2000:]


# ---- IT-08: stdio and --doctor ignore --host (FR-6) ----------------------------------------
def it08_stdio_and_doctor_are_not_refused():
    proc = spawn("--transport", "stdio", "--host", "0.0.0.0")
    try:
        proc.wait(EXIT_WAIT_S)              # stdin is at EOF, so the stdio server returns
    except subprocess.TimeoutExpired:
        pass
    code, _out, err = stop(proc)
    assert code != 2 and REFUSAL not in err, ("stdio", code, err[-2000:])
    proc = spawn("--doctor", "--no-fix", "--transport", "http", "--host", "0.0.0.0")
    try:
        proc.wait(EXIT_WAIT_S)
    except subprocess.TimeoutExpired:
        pass                                # stop() terminates it; the asserts then fail
    code, out, err = stop(proc)
    assert code == 0 and REFUSAL not in err, ("doctor", code, err[-2000:])
    bind = [ln for ln in out.splitlines() if ln.startswith("bind       :")]
    assert len(bind) == 1 and bind[0].startswith("bind       : OK"), out[-3000:]


TESTS = [it05_a_wildcard_host_exits_2_and_never_listens,
         it06_another_loopback_address_is_refused_too, it07_the_flag_lets_it_listen_and_warns,
         it08_stdio_and_doctor_are_not_refused,
         the_units_own_host_still_starts_without_a_warning]

if __name__ == "__main__":
    st.run(TESTS)
