#!/usr/bin/env python3
"""feature_dashboard Phase 10, FR-60 and NFR-60: the performance report's data route on the REAL
daemon app.

GET /settings/api/performance/data answers the JSON file the report build writes beside the
report (performance-report.json, performance.data_path_for(the report)), with "built_at" (the
file's mtime) and "boot_id" added at the top level, or a guarded 404 before any build.

  * T-102: the route is in settings_page.ROUTES (GET) and settings_client.API_ROUTES; the guard
    refuses a non-loopback peer, a forwarding header, a foreign Host and a cross-site request
    with 403; before any build it answers 404 {"error": "no report data yet: press Refresh"},
    and the client takes that 404 for IgorLM's answer, not another service; a file that is not
    a JSON object is no data; the query string names no file.
  * T-105 (NFR-60, U-5): opening it never starts a build: the job file, the report and the data
    file are unchanged by any number of GETs, and the handler names no build entry point.

HERMETIC: the staging of tests/test_dashboard_api.py (imported for its fixtures, as
tests/test_perf_job.py imports tests/test_performance_refresh.py) points HOME and every
IGORLM_* path into a throwaway directory before anything is imported, and serves the daemon
app on an ephemeral port. No report is built here: the data file is written by the test.

MOCKING (RULE 5): none. Real daemon app, real sockets, real files.

Run: .venv/bin/python tests/test_performance_data.py (from the repo root)
"""
import ast
import contextlib
import inspect
import json
import os
import sys
import textwrap

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))
import test_dashboard_api as dapi  # noqa: E402  (stages HOME and IGORLM_*, starts the daemon)

from igorlm import dashboard_api  # noqa: E402
from igorlm import dashboard_state as ds  # noqa: E402
from igorlm import perf_job  # noqa: E402
from igorlm import performance as perf  # noqa: E402
from igorlm import settings_client as sc  # noqa: E402
from igorlm import settings_page as sp  # noqa: E402
import balancer_stage as st  # noqa: E402

PATH = "/settings/api/performance/data"
NO_DATA = {"error": "no report data yet: press Refresh"}
DATA = {"generated_at": "2026-11-19T10:00:00", "window_days": 30, "run": {},
        "headline": {"savings_daily": [{"day": "2026-11-19", "calls": 2, "tokens": 140}]},
        "igorlm": {"per_tool_daily": {"digest": [
            {"day": "2026-11-19", "calls": 2, "failed": 1, "claim": 100}]}},
        "errors": []}
BUILT_AT = 1_763_550_000.25


def data_file():
    return perf.data_path_for(ds.report_path())


def clear():
    for path in (data_file(), ds.report_path()):
        with contextlib.suppress(FileNotFoundError):
            os.unlink(path)


def stage(text, mtime=BUILT_AT):
    dapi.write(data_file(), text)
    os.utime(data_file(), (mtime, mtime))


# ---- T-102: the route, the guard, the 404 ----------------------------------------------------
def t102_the_route_is_a_guarded_get_in_both_route_tables():
    assert sp.PERFORMANCE_DATA_PATH == PATH and sp.ROUTES.get(PATH) == "GET", sp.ROUTES.get(PATH)
    assert PATH in sc.API_ROUTES and sc.PERFORMANCE_DATA == PATH
    good = ("127.0.0.1:1236", None, None, None)
    assert sp.guard("GET", PATH, *good, **dapi.LOCAL_PEER) is None
    assert sp.guard("GET", PATH, *good, peer="10.0.0.7", forwarded=False) == (
        403, sp.PEER_REFUSAL)
    assert sp.guard("GET", PATH, *good, peer="127.0.0.1", forwarded=True) == (
        403, sp.FORWARDED_REFUSAL)
    assert sp.guard("GET", PATH, "evil.example:1236", None, None, None,
                    **dapi.LOCAL_PEER)[0] == 403


def t102_the_daemon_refuses_a_foreign_host_forwarded_and_cross_site():
    stage(json.dumps(DATA))
    for label, kw in (("foreign Host", {"host": "evil.example:1236"}),
                      ("forwarded", {"headers": {"X-Forwarded-For": "127.0.0.1"}}),
                      ("cross-site", {"headers": {"Sec-Fetch-Site": "cross-site"}})):
        status, h, body = dapi.request("GET", PATH, **kw)
        assert status == 403 and h.get("x-frame-options") == "DENY", (label, status, h)
        assert "error" in json.loads(body) and b"per_tool_daily" not in body, (label, body)


def t102_no_data_yet_is_a_guarded_404_the_client_reads_as_igorlm():
    clear()
    status, h, body = dapi.request("GET", PATH)
    assert status == 404 and json.loads(body) == NO_DATA, (status, body[:300])
    assert h.get("x-frame-options") == "DENY", h
    assert h.get("content-type", "").startswith("application/json"), h
    result = sc.Client(dapi.DAEMON.port).get(PATH)
    assert (result.ok, result.status, result.down) == (False, 404, False), result
    assert result.error == NO_DATA["error"], result
    assert sc._is_foreign(PATH, 404, None), "a 404 without IgorLM's JSON is still foreign"
    assert sc._is_foreign("/settings/api/home", 404, NO_DATA), "only this route's 404 is ours"


def t102_the_data_file_is_answered_with_built_at_and_boot_id():
    stage(json.dumps(DATA))
    doc = dapi.get_json(PATH)
    assert doc == dict(DATA, built_at=BUILT_AT, boot_id=sp.BOOT_ID), doc
    status, _h, body = dapi.request("GET", PATH + "?path=/etc/passwd")
    assert status == 200 and json.loads(body) == doc, "the query names no file"
    status, _h, _b = dapi.request("GET", PATH + "/../../x")
    assert status == 404, status
    for junk in ("{not json", "[1, 2]", ""):
        stage(junk)
        status, _h, body = dapi.request("GET", PATH)
        assert status == 404 and json.loads(body) == NO_DATA, (junk, status, body[:200])
    with open(data_file(), "wb") as f:
        f.write(b'{"a": "\xff\xfe"}')                 # not UTF-8
    status, _h, body = dapi.request("GET", PATH)
    assert status == 404 and json.loads(body) == NO_DATA, (status, body[:200])
    clear()


# ---- T-105 (NFR-60): opening it never builds -------------------------------------------------
def _snapshot():
    return {p: dapi.read(p) for p in (perf_job.job_path(), ds.report_path(), data_file())}


def t105_getting_the_data_never_starts_a_build():
    clear()
    before = _snapshot()
    job_before = dapi.get_json("/settings/api/performance")["job"]
    for _ in range(5):
        assert dapi.request("GET", PATH)[0] == 404
    assert _snapshot() == before, "a 404 GET wrote nothing: no job, no report, no data"
    stage(json.dumps(DATA))
    before = _snapshot()
    for _ in range(5):
        assert dapi.request("GET", PATH)[0] == 200
    assert _snapshot() == before, "a 200 GET wrote nothing either"
    job = dapi.get_json("/settings/api/performance")["job"]
    assert job["state"] != perf_job.RUNNING and job["id"] == job_before["id"], (job, job_before)
    clear()


def t105_the_handler_names_no_build_entry_point():
    src = textwrap.dedent(inspect.getsource(dashboard_api.Dashboard.performance_data))
    calls = {getattr(n.func, "attr", getattr(n.func, "id", None))
             for n in ast.walk(ast.parse(src)) if isinstance(n, ast.Call)}
    assert not calls & {"runner", "start", "refresh", "Popen", "run", "gather"}, calls


TESTS = [t102_the_route_is_a_guarded_get_in_both_route_tables,
         t102_the_daemon_refuses_a_foreign_host_forwarded_and_cross_site,
         t102_no_data_yet_is_a_guarded_404_the_client_reads_as_igorlm,
         t102_the_data_file_is_answered_with_built_at_and_boot_id,
         t105_getting_the_data_never_starts_a_build,
         t105_the_handler_names_no_build_entry_point]

if __name__ == "__main__":
    st.run(TESTS, cleanup=(dapi.DAEMON.stop, dapi.BAL_SRV.shutdown))
