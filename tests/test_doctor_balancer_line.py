#!/usr/bin/env python3
"""bug_dashboard_followups FR-A3: doctor's balancer line names the unreachable engines (RT-A3).

With LM Studio quit the balancer now serves (Defect A), so doctor reads its /status and says
UP. Its rows used to say every engine was healthy (no failed call in 30 s, Defect C); the
`healthy backends:` list now leaves out a row with `reachable: false`, and the line adds
`unreachable: <names>`. Both heads are checked: the migrated one (no models.json) and the
saved one.

  * RT-A3: an in-process REAL balancer Handler on an ephemeral port, whose one engine URL is
    a closed port. After a GET /status (the probe), doctor's balancer line says UP, does not
    list the engine as healthy, and names it unreachable.

MOCKING (RULE 5): none. tests/balancer_stage.py stages HOME and the config files and
tests/doctor_stage.py points server.py's other dependencies at absent binaries and closed
ports; server.BALANCER is the real balancer above.

Run: .venv/bin/python tests/test_doctor_balancer_line.py (from the repo root)
"""
import os
import sys
import threading

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))
import balancer_stage as st  # noqa: E402
import doctor_stage  # noqa: E402

FILES = st.stage("doctor-balancer-line-")
ENGINE_URL = st.closed_url()
FILES.write_toml(st.toml_engine("local", ENGINE_URL))
from igorlm import balancer as bal  # noqa: E402

SRV, BASE = st.serve(bal.Handler)
doctor_stage.stage_server(BASE)
from igorlm import server  # noqa: E402


def _probe():
    """One /status (it starts the budget probe), then wait for a saved-view probe thread."""
    with bal._lock:
        bal._budget_checked_at = 0.0
    st.get(BASE, "/status")
    for t in [t for t in threading.enumerate() if t.name == "budget-probe"]:
        t.join(5)


def _balancer_line(lines):
    found = [ln for ln in lines if ln.startswith("balancer   :")]
    assert len(found) == 1, lines
    return found[0]


def _check(line):
    assert line.startswith("balancer   : UP"), line
    healthy = line.split("healthy backends:", 1)[1].split(";", 1)[0]
    assert "local" not in healthy and "NONE" in healthy, line
    assert "unreachable: local" in line, line


def rt_a3_the_migrated_head_names_the_unreachable_engine():
    """RT-A3, migrated view: before the fix the line read `healthy backends: local`."""
    FILES.remove_models()
    bal.reload()
    _probe()
    lines, up = server._doctor_migrated_head()
    assert up, lines
    _check(_balancer_line(lines))


def rt_a3_the_saved_head_names_the_unreachable_engine():
    """RT-A3, saved view (Task 3.5's head)."""
    FILES.write_models(st.selection(st.ref("local")))
    bal.reload()
    _probe()
    lines, up = server._doctor_saved_head()
    assert up, lines
    _check(_balancer_line(lines))


TESTS = [rt_a3_the_migrated_head_names_the_unreachable_engine,
         rt_a3_the_saved_head_names_the_unreachable_engine]

if __name__ == "__main__":
    st.run(TESTS, cleanup=(SRV.shutdown,))
