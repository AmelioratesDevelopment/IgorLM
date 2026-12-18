#!/usr/bin/env python3
"""bug_dashboard_followups Defect A: the balancer serves with no reachable engine (RT-A1).

On the laptop (2026-11-20) Stop everything quit LM Studio, and the app-grid relaunch started
the balancer, which then refused to run: every engine's /v1/models probe was refused, so it
printed `refusing to start with no reachable backend`, exited 1, and systemd restarted it every
10 s until doctor started LM Studio. User decision D-A1 (A-1): it starts and listens anyway;
a failed call cools an engine as usual and the daemon's healer starts LM Studio.

  * RT-A1 (FR-A1): the REAL `igorlm/balancer.py --port <free>`, run as a subprocess with one
    engine whose URL is a closed port, answers GET /status with one row within 5 s, keeps
    running, and says on stderr that no engine was reachable at start.

MOCKING (RULE 5): none. HOME, IGORLM_BACKENDS and IGORLM_MODELS_FILE point into a
throwaway directory (tests/balancer_stage.py); the engine URL is a closed 127.0.0.1 port and
the balancer's own port is a free ephemeral one, never :1235.

Run: python3 tests/test_balancer_no_engine.py
"""
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tests"))
import balancer_stage as st  # noqa: E402

BALANCER_PY = os.path.join(ROOT, "igorlm", "balancer.py")
LIVE_PORTS = {1234, 1235, 1236, 1237}
WAIT_S = 5.0


def _free_port():
    """A free ephemeral port that is never one of the live services' ports."""
    while True:
        port = int(st.closed_url().rsplit(":", 1)[1])
        if port not in LIVE_PORTS:
            return port


def _status_within(base, proc, seconds):
    """GET /status until it answers or `proc` exits or `seconds` pass; the payload or None."""
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline and proc.poll() is None:
        try:
            return st.get(base, "/status", timeout=1)
        except OSError:
            time.sleep(0.1)
    return None


def rt_a1_the_balancer_serves_with_no_reachable_engine():
    """RT-A1 / FR-A1: before the fix the process exited 1 and the port was refused."""
    files = st.stage("balancer-no-engine-")
    files.write_toml(st.toml_engine("local", st.closed_url()))
    port = _free_port()
    proc = subprocess.Popen([sys.executable, BALANCER_PY, "--port", str(port)],
                            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True,
                            env=dict(os.environ))
    try:
        payload = _status_within(f"http://127.0.0.1:{port}", proc, WAIT_S)
        alive = proc.poll() is None
    finally:
        proc.terminate()
        try:
            _out, err = proc.communicate(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            _out, err = proc.communicate()
    assert payload is not None, f"no /status within {WAIT_S}s (exit {proc.returncode}): {err}"
    assert alive, f"the balancer exited: {err}"
    assert [r["name"] for r in payload["backends"]] == ["local"], payload
    assert "backends reachable at start: NONE" in err, err
    assert "no reachable backend yet: serving" in err, err
    assert "refusing to start" not in err, err


TESTS = [rt_a1_the_balancer_serves_with_no_reachable_engine]

if __name__ == "__main__":
    st.run(TESTS)
