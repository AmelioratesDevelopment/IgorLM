#!/usr/bin/env python3
"""feature_dashboard Task 1.1 (FR-9, NFR-1): the history-scan scheduler inside the real daemon.

  * T-04 (import half): importing `igorlm.server`, as every venv suite does, starts no
    `history-scan` thread and creates no scheduler.
  * IT-1: a staged http daemon (`igorlm/server.py --transport http` on an ephemeral port,
    first check shortened by IGORLM_HISTORY_SCAN_FIRST_S) runs one scheduled scan end to
    end: a child process of the daemon (seen in /proc, its pid not the daemon's) runs the
    scan, `scan_status` is written in the staged state dir, and the journal line is on the
    daemon's stderr.

HERMETIC: `balancer_stage.stage()` points HOME (and the engine and models files) into a
throwaway directory before igorlm is imported, and the daemon inherits that environment;
the LM Studio, balancer, vision and doctor ports are closed ones, and the boot resolver is off.
The transcripts the scan reads are staged under that HOME.

MOCKING (RULE 5): none.

Run: .venv/bin/python tests/test_history_scan_daemon.py (from the repo root)
"""
import datetime as dt
import json
import os
import queue
import socket
import subprocess
import sys
import tempfile
import threading
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))
import balancer_stage as st  # noqa: E402

FILES = st.stage("igorlm-history-scan-daemon-")
FILES.write_toml(st.toml_engine("local", st.closed_url(), "test-local-model"))
_NOWHERE = os.path.join(tempfile.gettempdir(), "no-such-dir-igorlm-history-scan")
os.environ.update({
    "IGORLM_LMS": os.path.join(_NOWHERE, "lms"),
    "IGORLM_NVIDIA_SMI": os.path.join(_NOWHERE, "nvidia-smi"),
    "IGORLM_CLEW_MCP": os.path.join(_NOWHERE, "clew-mcp"),
    "IGORLM_LMSTUDIO": st.closed_url() + "/v1",
    "IGORLM_VISION_PORT": st.closed_url().rsplit(":", 1)[1],
    "IGORLM_DAEMON_PORT": st.closed_url().rsplit(":", 1)[1],
    "IGORLM_LMSTUDIO_HOME": os.path.join(os.environ["HOME"], "lmstudio-home"),
    "IGORLM_BALANCER_UNIT": "igorlm-test-no-such-unit.service",
    "IGORLM_AUTORESOLVE": "0",
    "IGORLM_EVIDENCE_HOLDOUT": "0",
})
for _k in ("IGORLM_CHAT_MODEL", "IGORLM_LMS_WAKE_GATE", "IGORLM_BALANCER_PORT",
           "IGORLM_LMSTUDIO_AUTOSTART", "XDG_STATE_HOME", "CLEW_STATE_HOME",
           "IGORLM_CLAUDE_PROJECTS", "IGORLM_EFF_INDEX", "IGORLM_USAGE_INDEX",
           "IGORLM_LEDGER", "IGORLM_PRICING", "IGORLM_HISTORY_SCAN",
           "IGORLM_HISTORY_SCAN_FIRST_S"):
    os.environ.pop(_k, None)
HOME = os.environ["HOME"]                  # removed at exit by balancer_stage.stage()
os.makedirs(os.environ["IGORLM_LMSTUDIO_HOME"])
STATE = os.path.join(HOME, ".local", "state", "igorlm")
SERVER_PY = os.path.join(ROOT, "igorlm", "server.py")
SCAN_WAIT_S = 120                         # importing server.py, then the scan itself
CHILD_MARK = b"igorlm.history_scan"


def iso(t):
    return dt.datetime.fromtimestamp(t, dt.timezone.utc).isoformat().replace("+00:00", "Z")


def stage_transcripts(files, rows):
    """Settled main transcripts under the staged ~/.claude/projects: enough that the scan
    takes a moment, so the child can be seen while it runs."""
    proj = os.path.join(HOME, ".claude", "projects", "-w")
    os.makedirs(proj, exist_ok=True)
    t0 = time.time() - 3 * 86400
    for k in range(files):
        out = []
        for i in range(rows):
            tid = f"toolu_d{k}_{i:04d}"
            out.append({"type": "assistant", "cwd": "/w", "timestamp": iso(t0 + i),
                        "message": {"id": "msg_" + tid, "model": "claude-opus-5-5",
                                    "content": [{"type": "tool_use", "id": tid, "name": "Read",
                                                 "input": {"file_path": f"/w/f{i}.py"}}],
                                    "usage": {"input_tokens": 10, "output_tokens": 5}}})
            out.append({"type": "user", "timestamp": iso(t0 + i + 0.5),
                        "message": {"content": [{"type": "tool_result", "tool_use_id": tid,
                                                 "content": "output line\n" * 40}]}})
        path = os.path.join(proj, f"s{k:04d}.jsonl")
        with open(path, "w") as f:
            f.write("".join(json.dumps(r) + "\n" for r in out))
        os.utime(path, (t0 + 3600, t0 + 3600))


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def children(pid):
    """The pids of `pid`'s live children (Linux /proc), across all its threads."""
    found = set()
    try:
        tids = os.listdir(f"/proc/{pid}/task")
    except OSError:
        return found
    for tid in tids:
        try:
            with open(f"/proc/{pid}/task/{tid}/children") as f:
                found.update(int(c) for c in f.read().split())
        except OSError:
            continue
    return found


def cmdline(pid):
    try:
        with open(f"/proc/{pid}/cmdline", "rb") as f:
            return f.read()
    except OSError:
        return b""


def stop(proc):
    if proc.poll() is None:
        proc.terminate()
    try:
        proc.wait(timeout=15)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()


# ---- T-04 (import half) ----------------------------------------------------------------------
def t04_importing_the_server_starts_no_scheduler():
    from igorlm import history_scan as hs
    from igorlm import server  # noqa: F401  (the import is the test)
    assert not [t for t in threading.enumerate() if t.name == hs.THREAD_NAME], \
        "importing igorlm.server started the history-scan thread"
    assert hs.current() is None, "importing igorlm.server created a scheduler"


# ---- IT-1 ------------------------------------------------------------------------------------
def _read_lines(stream, sink):
    for raw in iter(stream.readline, b""):
        sink.put(raw.decode("utf-8", "replace").rstrip("\n"))


def it1_the_http_daemon_runs_one_scheduled_scan_in_a_child():
    if not os.path.isdir("/proc/self/task"):
        print("  SKIP it1: needs Linux /proc to see the child")
        return
    stage_transcripts(files=300, rows=60)
    env = dict(os.environ, IGORLM_HISTORY_SCAN_FIRST_S="0.5")
    proc = subprocess.Popen([sys.executable, SERVER_PY, "--transport", "http", "--host",
                             "127.0.0.1", "--port", str(free_port())], cwd=HOME, env=env,
                            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                            stderr=subprocess.PIPE)
    lines = queue.Queue()
    threading.Thread(target=_read_lines, args=(proc.stderr, lines), daemon=True).start()
    seen_child, journal, err = None, None, []
    deadline = time.monotonic() + SCAN_WAIT_S
    try:
        while time.monotonic() < deadline and journal is None and proc.poll() is None:
            if seen_child is None:
                for c in children(proc.pid):
                    if CHILD_MARK in cmdline(c):
                        seen_child = c
            try:
                ln = lines.get(timeout=0.02)
            except queue.Empty:
                continue
            err.append(ln)
            if ln.startswith("igorlm: history scan "):
                journal = ln
    finally:
        stop(proc)
    tail = "\n".join(err[-40:])
    assert journal is not None, f"no journal line within {SCAN_WAIT_S} s:\n{tail}"
    assert journal == "igorlm: history scan ok: cost ok; effectiveness ok", journal
    assert seen_child is not None, "the scan never showed up as a child of the daemon"
    assert seen_child != proc.pid, "the scan ran inside the daemon"
    with open(os.path.join(STATE, "effectiveness-index.json.status")) as f:
        status = json.load(f)
    assert status["last_success"] and not status.get("last_error"), status
    with open(os.path.join(STATE, "effectiveness-index.json")) as f:
        assert json.load(f)["last_scan"], "the scheduled scan did not stamp last_scan"


TESTS = [t04_importing_the_server_starts_no_scheduler,
         it1_the_http_daemon_runs_one_scheduled_scan_in_a_child]

if __name__ == "__main__":
    st.run(TESTS)
