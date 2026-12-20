#!/usr/bin/env python3
"""feature_igorlm_bench Phase C3: while a bench session holds this machine's LM Studio, the
Settings and Dashboard actions that would disturb it are refused (C2's open MEDIUM, gate M6),
and Home shows the session (FR-C16).

Pinned:

  * settings_page.BENCH_GATED is exactly: selection save, Load now, profile set and reset, setup
    fixes, the LM Studio tab's actions, Unload, Quit LM Studio, Stop everything and the routing
    mode (the snapshot of FR-C13 covers models.json, the overrides file and the routing-mode
    file, so each of these would end the session's restore "not ok"); each is a POST route;
  * on the REAL daemon app (server.server under uvicorn, settings_daemon.Daemon) in a hermetic
    child, with a bench hold written in its throwaway state dir, every gated POST answers 409
    naming the session ("benchmark session: <entry>, ends by HH:MM") and how to end it
    (`igorlmctl bench session end`), before its handler runs; a read (GET state, GET the
    session route) still answers;
  * without a session Home's "bench" is None and a gated POST (the routing mode) answers as
    before; during one, an ungated POST (the footer) still answers past the gate; with one,
    Home's "bench" carries the line from lmstudio_jobs.bench_line(), the one line builder;
  * the Home panel has the line's element and renders it (static check of home.html).

The child cannot reach anything live: a throwaway HOME and XDG dirs, a dead session bus, an
empty runtime dir and an empty PATH (no lms, no systemctl); LM Studio, the balancer, the vision
port and IGORLM_DAEMON_PORT are closed ports; the daemon app listens on its own ephemeral port.

MOCKING (RULE 5): none. The daemon, its routes, the guard and the hold file are real.

Run: .venv/bin/python tests/test_bench_settings_gate.py (from the repo root)
"""
import json
import os
import subprocess
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench_fixture as fx  # noqa: E402

ENTRY = "entry-x"
GATED = {"/settings/api/selection": {"version": 0, "selection": {}},
         "/settings/api/catalog/load": {},
         "/settings/api/profiles/set": {"entry": ENTRY, "setting": "context_length",
                                        "value": 8192},
         "/settings/api/profiles/reset": {"entry": ENTRY},
         "/settings/api/setup/act": {"action": "none", "fingerprint": "x"},
         "/settings/api/lmstudio/act": {"action": "none"},
         "/settings/api/lmstudio/unload": {},
         "/settings/api/lmstudio/quit": {},
         "/settings/api/stop-all": {},
         "/settings/api/mode": {"mode": "local-first"}}

CHILD = r"""
import json, os, sys, time
sys.path.insert(0, sys.argv[1]); sys.path.insert(0, os.path.join(sys.argv[1], "tests"))
import balancer_stage as st
files = st.stage("igorlm-benchgate-")
if "USERPROFILE" in os.environ:        # Windows: `~` reads this; stage() moved HOME
    os.environ["USERPROFILE"] = os.environ["HOME"]
closed = st.closed_url()
files.write_toml(st.toml_engine("local", closed, "box-test-local", budget=65536))
nowhere = os.path.join(os.environ["HOME"], "nowhere")
os.environ.update({"IGORLM_LMS": os.path.join(nowhere, "lms"),
                   "IGORLM_NVIDIA_SMI": os.path.join(nowhere, "nvidia-smi"),
                   "IGORLM_LMSTUDIO": closed + "/v1", "IGORLM_BALANCER": closed + "/v1",
                   "IGORLM_VISION_PORT": closed.rsplit(":", 1)[1],
                   "IGORLM_DAEMON_PORT": closed.rsplit(":", 1)[1],
                   "IGORLM_BALANCER_UNIT": "igorlm-test-no-such-unit.service",
                   "IGORLM_AUTORESOLVE": "0"})
gated = json.loads(sys.argv[2])
from igorlm import lmstudio_jobs, server, settings_client
import settings_daemon as sd
assert server.LEDGER_DIR.startswith(os.environ["HOME"]), server.LEDGER_DIR
daemon = sd.Daemon(server.server)
client = settings_client.Client(daemon.port, timeout=60)
out = {"home_before": client.get("/settings/api/home").data.get("bench", "absent")}
r = client.post("/settings/api/mode", {"mode": "local-first"})   # no session: not gated
out["mode_before"] = [r.status, r.error]
def mode_text():
    try:
        with open(os.environ["IGORLM_MODE_FILE"]) as f:
            return f.read()
    except FileNotFoundError:
        return None
kept = mode_text()
now = time.time()
lmstudio_jobs.write_hold(server.LEDGER_DIR, "benchmarking entry-x", "job1", now + 600,
                         extra={"kind": "bench", "entry": "entry-x", "ends_by": now + 3600})
out["ends_by"] = now + 3600
out["gated"] = {path: [r.status, r.error] for path, r in
                ((p, client.post(p, body)) for p, body in gated.items())}
out["home"] = client.get("/settings/api/home").data.get("bench", "absent")
r = client.post("/settings/api/footer", {"mode": "off"})        # an ungated POST answers
out["footer"] = [r.status, r.error]
out["state_ok"] = client.get("/settings/api/state").ok
out["session_get"] = client.get("/settings/api/bench/session").status
out["mode_kept"] = mode_text() == kept
daemon.stop()
print(json.dumps(out))
"""


def _hermetic_env(home):
    """A child environment that cannot reach anything live: a throwaway HOME and XDG dirs, a
    dead session bus, an empty 0700 runtime dir and an empty PATH (no lms, no systemctl)."""
    runtime = os.path.join(home, "run")
    empty_bin = os.path.join(home, "bin")
    os.makedirs(runtime, mode=0o700)
    os.makedirs(empty_bin)
    keep = {k: v for k, v in os.environ.items() if k in ("LANG", "LC_ALL", "TZ")}
    keep.update(fx.system_env(home, temp=home))      # what a Windows process needs to start
    return dict(keep, HOME=home, PATH=empty_bin, XDG_RUNTIME_DIR=runtime, TMPDIR=home,
                XDG_CONFIG_HOME=os.path.join(home, ".config"),
                XDG_STATE_HOME=os.path.join(home, ".local", "state"),
                XDG_DATA_HOME=os.path.join(home, ".local", "share"),
                XDG_CACHE_HOME=os.path.join(home, ".cache"),
                DBUS_SESSION_BUS_ADDRESS="unix:path=" + os.path.join(home, "no-bus"),
                IGORLM_MODELS_FILE=os.path.join(home, "no-models.json"),
                PYTHONDONTWRITEBYTECODE="1")


def t_the_gated_routes_are_exactly_the_disturbing_posts():
    from igorlm import settings_page as sp
    assert set(sp.BENCH_GATED) == set(GATED), sorted(set(sp.BENCH_GATED) ^ set(GATED))
    for path in sp.BENCH_GATED:
        assert sp.ROUTES.get(path) == "POST", (path, sp.ROUTES.get(path))
    for path in ("/settings/api/bench/session", "/settings/api/restart", "/settings/api/stop",
                 "/settings/api/update"):
        assert path not in sp.BENCH_GATED, f"{path} must stay usable during a session"


def t_a_session_refuses_every_gated_action_on_the_real_daemon():
    with tempfile.TemporaryDirectory(prefix="igorlm-benchgate-") as home:
        p = subprocess.run([sys.executable, "-c", CHILD, ROOT, json.dumps(GATED)],
                           env=_hermetic_env(home), capture_output=True, text=True,
                           timeout=300)
        assert p.returncode == 0, p.stderr[-3000:]
        doc = json.loads(p.stdout.strip().splitlines()[-1])
    hhmm = time.strftime("%H:%M", time.localtime(doc["ends_by"]))
    line = f"benchmark session: {ENTRY}, ends by {hhmm}"
    assert doc["home_before"] is None, doc["home_before"]
    for path, (status, error) in doc["gated"].items():
        assert status == 409, (path, status, error)
        assert line in error and "igorlmctl bench session end" in error, (path, error)
    assert doc["mode_before"][0] == 200, f"no session, no gate: {doc['mode_before']}"
    assert doc["mode_kept"], "the gated mode change wrote nothing"
    assert "benchmark session" not in (doc["footer"][1] or ""), doc["footer"]
    assert doc["home"] and doc["home"]["line"] == line, doc["home"]
    assert doc["home"]["entry"] == ENTRY, doc["home"]
    assert doc["state_ok"] and doc["session_get"] == 200, doc


def t_the_home_panel_shows_the_session_line():
    with open(os.path.join(ROOT, "igorlm", "settings_panels", "home.html"),
              encoding="utf-8") as f:
        text = f.read()
    assert 'id="home-bench-line"' in text, "the line's element"
    assert "function renderBench(" in text and "renderBench(d.bench" in text, "it is rendered"


TESTS = [t_the_gated_routes_are_exactly_the_disturbing_posts,
         t_a_session_refuses_every_gated_action_on_the_real_daemon,
         t_the_home_panel_shows_the_session_line]

if __name__ == "__main__":
    failed = 0
    for t in TESTS:
        try:
            t()
            print(f"PASS {t.__name__}")
        except Exception as e:                           # report every failure, keep going
            failed += 1
            print(f"FAIL {t.__name__}: {type(e).__name__}: {e}")
    print(f"{len(TESTS) - failed}/{len(TESTS)} passed")
    sys.exit(1 if failed else 0)
