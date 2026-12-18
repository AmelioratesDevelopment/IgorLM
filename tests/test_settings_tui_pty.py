#!/usr/bin/env python3
"""feature_settings_tui Phase 3: the real TUI under real curses on a stdlib pty, against the
REAL daemon.

Covers IT-3 (`python3 -m igorlm.settings_tui models` with TERM=xterm-256color at 80x24, then
again with TERM=vt100: the credit after every keystroke batch and each tab's own text, exit 0
within 2 s of `q`, the terminal restored), IT-4 (started while the daemon's port is closed: the
down screen with the credit, then the Models panel after the retry backoff with no keystroke),
EC-04 under a real pty (TERM=dumb is refused with the credit), and TM-T1's pty half (`q` exits
within 1 s while a request hangs).

HERMETIC (NFR-6), as tests/test_settings_client.py: HOME, the models file and every LM Studio
address are staged; the daemon is server.py's own app on a port picked for this run, started
by IT-4 after the TUI has seen it down (tests/settings_daemon.Daemon(port=...)); one daemon per
process, since the MCP session manager runs once. The TUI child runs on system python3 (NFR-1)
with only the staged environment.

MOCKING (RULE 5): only TM-T1 (APPROVED 2026-11-15), the blackhole listener that accepts and
never answers.

Run: .venv/bin/python tests/test_settings_tui_pty.py (from the repo root)
"""
import contextlib
import fcntl
import json
import os
import pwd
import re
import select
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import termios
import threading
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIXTURES = os.path.join(ROOT, "tests", "fixtures")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))
import balancer_stage as st  # noqa: E402

REAL_HOME = pwd.getpwuid(os.getuid()).pw_dir
FILES = st.stage("igorlm-tui-pty-")
LOCAL_URL = st.closed_url()
TWO = (st.toml_engine("local", LOCAL_URL, "qwen3.6-35b-a3b", budget=65536)
       + st.toml_engine("remote", LOCAL_URL, "remote-qwen3.6-35b-a3b", budget=32768))
FILES.write_toml(TWO)
_NOWHERE = os.path.join(tempfile.gettempdir(), "no-such-dir-igorlm-tui-pty-test")
os.environ.update({
    "IGORLM_LMS": os.path.join(_NOWHERE, "lms"),
    "IGORLM_NVIDIA_SMI": os.path.join(_NOWHERE, "nvidia-smi"),
    "IGORLM_LMSTUDIO": st.closed_url() + "/v1",
    "IGORLM_VISION_PORT": st.closed_url().rsplit(":", 1)[1],
    "IGORLM_LMSTUDIO_HOME": tempfile.mkdtemp(prefix="igorlm-tui-pty-lms-home-"),
    "IGORLM_BALANCER_UNIT": "igorlm-test-no-such-unit.service",
    "IGORLM_AUTORESOLVE": "0",
    "IGORLM_EVIDENCE_HOLDOUT": "0",
})
for _k in ("IGORLM_CHAT_MODEL", "IGORLM_CHAT_CTX", "IGORLM_CHAT_PARALLEL",
           "IGORLM_LMS_WAKE_GATE", "IGORLM_BALANCER_PORT", "IGORLM_CATALOG_FILE",
           "IGORLM_CATALOG_CANDIDATES", "http_proxy", "HTTP_PROXY", "all_proxy",
           "ALL_PROXY", "no_proxy", "NO_PROXY"):
    os.environ.pop(_k, None)
from igorlm import balancer as bal  # noqa: E402
from igorlm import model_select as ms  # noqa: E402
from igorlm import server  # noqa: E402
import settings_daemon as sd  # noqa: E402

BAL_SRV, BAL_BASE = st.serve(bal.Handler)
os.environ["IGORLM_BALANCER"] = BAL_BASE + "/v1"
server.BALANCER = BAL_BASE + "/v1"
with open(os.path.join(FIXTURES, "lms_ps_idle_remote.json")) as _f:
    PS = json.load(_f)
ms.seed_discovery(LOCAL_URL, ms.merge_discovery(LOCAL_URL, True, ms.Listings(ps=PS, ls=[])),
                  ttl=3600)
PORT = int(st.closed_url().rsplit(":", 1)[1])         # closed now; IT-4 starts the daemon here
CREDIT = "IgorLM, created by Blake Azuela"
PYTHON = shutil.which("python3", path="/usr/bin:/bin") or sys.executable
_DAEMON = []
CTTY_EXEC = ("import fcntl, os, sys, termios; fcntl.ioctl(0, termios.TIOCSCTTY, 0); "
             "os.execv(sys.executable, [sys.executable, '-m', 'igorlm.settings_tui'] "
             "+ sys.argv[1:])")
_CSI = re.compile(rb"\x1b\[[0-?]*[ -/]*[@-~]|\x1b[()][0-9A-Za-z]|\x1b[=>78NOMc]|[\x00-\x1f]")


def daemon():
    """The one daemon of this run, on PORT (started on first use)."""
    if not _DAEMON:
        _DAEMON.append(sd.Daemon(server.server, port=PORT))
    return _DAEMON[0]


def stop_daemon():
    for d in _DAEMON:
        d.stop()


def plain(raw):
    """The pty stream as text: escape sequences become spaces, runs of spaces collapse."""
    return " ".join(_CSI.sub(b" ", raw).decode("utf-8", "replace").split())


class Tui:
    """`python3 -m igorlm.settings_tui <args>` on a fresh pty of rows x cols."""

    def __init__(self, port, *args, term="xterm-256color", rows=24, cols=80, ctty=False):
        """`ctty`: make the pty the child's controlling terminal (CTTY_EXEC, in the child's
        new session), so Ctrl-C is SIGINT and a resize is SIGWINCH."""
        master, slave = os.openpty()
        fcntl.ioctl(slave, termios.TIOCSWINSZ, struct.pack("HHHH", rows, cols, 0, 0))
        self.lflag = termios.tcgetattr(master)[3] & (termios.ECHO | termios.ICANON)
        child_env = {"HOME": os.environ["HOME"], "PATH": "/usr/bin:/bin", "TERM": term,
                     "LANG": "C.UTF-8", "LC_ALL": "C.UTF-8", "COLUMNS": str(cols),
                     "LINES": str(rows), "IGORLM_DAEMON_PORT": str(port),
                     "IGORLM_MODELS_FILE": FILES.models}
        argv = [PYTHON, "-m", "igorlm.settings_tui", *args]
        if ctty:                                  # no preexec_fn: this process has threads
            argv = [PYTHON, "-c", CTTY_EXEC, *args]
        try:
            self.proc = subprocess.Popen(argv, cwd=ROOT, env=child_env, stdin=slave,
                                         stdout=slave, stderr=slave, start_new_session=True,
                                         close_fds=True)
        except OSError:
            os.close(master)
            raise
        finally:
            os.close(slave)
        self.fd, self.buf, self.lock = master, bytearray(), threading.Lock()
        self.reader = threading.Thread(target=self._read, daemon=True)
        self.reader.start()

    def _read(self):
        while True:
            try:
                ready, _, _ = select.select([self.fd], [], [], 0.2)
                if not ready:
                    if self.proc.poll() is not None:
                        return
                    continue
                chunk = os.read(self.fd, 65536)
            except OSError:
                return
            if not chunk:
                return
            with self.lock:
                self.buf += chunk

    def mark(self):
        with self.lock:
            return len(self.buf)

    def since(self, mark):
        with self.lock:
            return bytes(self.buf[mark:])

    def wait_for(self, mark, *texts, timeout=15):
        """Wait until every text is in the plain stream after `mark`; that stream."""
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            seen = plain(self.since(mark))
            if all(t in seen for t in texts):
                return seen
            time.sleep(0.05)
        raise AssertionError(f"not seen within {timeout} s: {texts}; got: {seen[-600:]!r}")

    def send(self, data):
        os.write(self.fd, data)

    def exit_within(self, seconds):
        """The exit code; asserts the exit took at most `seconds`, then lets the reader drain
        the pty (it ends on EIO once the child is gone)."""
        t0 = time.monotonic()
        code = self.proc.wait(timeout=seconds + 5)
        took = time.monotonic() - t0
        assert took <= seconds, f"exit took {took:.2f} s"
        self.reader.join(2)
        return code

    def resize(self, rows, cols):
        fcntl.ioctl(self.fd, termios.TIOCSWINSZ, struct.pack("HHHH", rows, cols, 0, 0))

    def restored(self):
        """True when echo and line mode are back as they were before curses started."""
        return termios.tcgetattr(self.fd)[3] & (termios.ECHO | termios.ICANON) == self.lflag

    def close(self):
        if self.proc.poll() is None:
            self.proc.kill()
            self.proc.wait(5)
        self.reader.join(2)
        with contextlib.suppress(OSError):
            os.close(self.fd)


@contextlib.contextmanager
def tui(port, *args, **kw):
    t = Tui(port, *args, **kw)
    try:
        yield t
    finally:
        t.close()


@contextlib.contextmanager
def blackhole():
    """TM-T1 (APPROVED 2026-11-15): a listener that accepts and never answers. Its port."""
    srv = socket.socket()
    srv.bind(("127.0.0.1", 0))
    srv.listen(8)
    held, stop = [], threading.Event()

    def accept():
        srv.settimeout(0.2)
        while not stop.is_set():
            try:
                held.append(srv.accept()[0])
            except OSError:
                continue

    th = threading.Thread(target=accept, daemon=True)
    th.start()
    try:
        yield srv.getsockname()[1]
    finally:
        stop.set()
        th.join(2)
        for c in held:
            c.close()
        srv.close()


def rmcup(term):
    """The terminal's exit-alternate-screen string, from the system terminfo (or None)."""
    tput = shutil.which("tput")
    if not tput:
        return None
    out = subprocess.run([tput, "-T", term, "rmcup"], capture_output=True, timeout=10)
    return out.stdout or None


# ---- NFR-6 -----------------------------------------------------------------------------------
def nfr6_the_suite_is_isolated():
    assert PORT not in (1234, 1235, 1236), PORT
    assert os.environ["HOME"] != REAL_HOME and not FILES.models.startswith(REAL_HOME)


# ---- IT-4: down at start, then up without a keystroke ---------------------------------------
def it4_the_down_screen_then_models_once_the_daemon_answers():
    assert not _DAEMON, "IT-4 runs before anything starts the daemon"
    with tui(PORT, "models") as t:
        t.wait_for(0, "IgorLM is not answering", "Retrying in", CREDIT, "igorlmctl status")
        mark = t.mark()
        daemon()
        t.wait_for(mark, "Models, in order", CREDIT, timeout=20)
        t.send(b"q")
        assert t.exit_within(2) == 0


# ---- IT-3: every tab, help and Esc on real curses -------------------------------------------
# The About tab's licence line, whole: every row is the rail, "|", then the panel's text, and at
# 80x24 the row below the licence has an empty rail, so the line runs from one "|" to the next.
LICENCE_ROW = "|Licence: MIT |"
STEPS = ((b"2", ("Model catalog", "Model setups tested")),
         (b"3", ("Is LM Studio installed", "Setup")),
         (b"4", (LICENCE_ROW, "Commit:")),
         (b"?", ("Keys (Esc closes",)),
         (b"\x1b", (LICENCE_ROW,)))


def _walk_the_tabs(term):
    daemon()
    with tui(PORT, "models", term=term) as t:
        t.wait_for(0, "Models, in order", "[1 Models]", CREDIT)
        for key, texts in STEPS:
            mark = t.mark()
            t.send(key)
            t.wait_for(mark, CREDIT, *texts)
        mark = t.mark()
        t.send(b"q")
        assert t.exit_within(2) == 0, "q exits 0"
        assert t.restored(), (term, "echo and line mode are restored")
        tail = t.since(mark)
    restore = rmcup(term)
    if restore:
        assert restore in tail, (term, "the terminal is restored", tail[-200:])


def it3_xterm_256color():
    _walk_the_tabs("xterm-256color")


def it3_vt100():
    _walk_the_tabs("vt100")


# ---- a controlling terminal: a resize during the Esc wait, then Ctrl-C ---------------------
BOX_40 = b"+" + b"-" * 36 + b"+"                 # the help box's edge on a 40-column screen


def it3_a_resize_inside_the_esc_wait_and_ctrl_c():
    daemon()
    with tui(PORT, "about", term="vt100", ctty=True) as t:   # vt100: no rep, dashes are literal
        t.wait_for(0, "Commit:", CREDIT)
        t.send(b"\x1b")
        t.resize(12, 40)                          # SIGWINCH within curses' ESCDELAY
        time.sleep(0.3)
        mark = t.mark()
        t.send(b"?")
        t.wait_for(mark, "Keys (Esc", CREDIT)
        deadline = time.monotonic() + 5
        while BOX_40 not in t.since(mark) and time.monotonic() < deadline:
            time.sleep(0.05)
        assert BOX_40 in t.since(mark), "the help is drawn for the new 40-column size"
        t.send(b"\x03")
        assert t.exit_within(2) == 130, "Ctrl-C ends the TUI"
        assert t.restored(), "the terminal is restored after Ctrl-C"


# ---- EC-04 on a real pty -----------------------------------------------------------------------
def ec04_term_dumb_on_a_pty_is_refused():
    with tui(PORT, term="dumb") as t:
        assert t.exit_within(10) == 2
        seen = plain(t.since(0))
        assert CREDIT in seen and "Traceback" not in seen, seen


# ---- TM-T1 (pty half): q while a request hangs -----------------------------------------------
def tm_t1_q_exits_within_1s_while_a_request_hangs():
    with blackhole() as port, tui(port, "about") as t:
        t.wait_for(0, "Commit: ...", CREDIT)
        time.sleep(0.5)                           # the worker is now waiting on the blackhole
        t.send(b"q")
        assert t.exit_within(1) == 0


TESTS = [nfr6_the_suite_is_isolated, it4_the_down_screen_then_models_once_the_daemon_answers,
         it3_xterm_256color, it3_vt100, it3_a_resize_inside_the_esc_wait_and_ctrl_c,
         ec04_term_dumb_on_a_pty_is_refused,
         tm_t1_q_exits_within_1s_while_a_request_hangs]

if __name__ == "__main__":
    st.run(TESTS, cleanup=(stop_daemon, BAL_SRV.shutdown))
