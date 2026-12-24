#!/usr/bin/env python3
"""bug_dashboard_followups Defect C: /status rows say whether each engine is reachable.

During an LM Studio outage the answer footer said `2 of 2 engines idle` and doctor said both
engines were healthy: `healthy` means "no failed proxied call in the last 30 s", and the budget
probe, which sees the refusal every 2 s, threw it away. User decision D-C1 (C-1 only): the
probe the balancer already runs records reachability per URL, and every /status row carries
`reachable` (true: any HTTP answer; false: refused or unreachable; null: no reading, a timeout,
or a reading older than REACH_MAX_AGE_S = 30 s) and `reach_age_s`. `healthy`, admission and
cooldowns are unchanged.

  * RT-C1 (FR-C1, NFR-C1): in the saved view a GET /status starts the probe without waiting
    for it (< 50 ms); after the probe thread ends, the closed-port engine reads
    `reachable: false` with a fresh age, an engine that answers HTTP (here the real balancer
    itself, whose /api/v0/models is a 404: EC-C1) reads `reachable: true`, and both stay
    `healthy: true`
  * RTM-C1 (EC-C2): an engine that accepts the connection and never answers reads
    `reachable: null`, never false
  * RT-C5: the classifier: HTTPError -> True, refused / host or network unreachable -> False,
    a timeout -> None, bad JSON or text from an engine that answered -> True, and a URL error
    raised before any connect (InvalidURL, "unknown url type") -> None
  * RT-C6 (NFR-C2): a reading older than 30 s is `reachable: null` with its age; a fresh one
    is the stored value
  * EC-C3: the migrated view probes only BACKENDS[0]; a row on another URL reads null

MOCKING (RULE 5): RTM-C1's never-answering listener (a bound, listening socket that is never
accepted from) stands in for a hung engine: APPROVED by the user on 2026-11-20
(bug_dashboard_followups, "User decisions"). Nothing else is doubled: the balancer is the
real module, the "answering" engine is the real balancer Handler, and the closed URLs are
closed 127.0.0.1 ports (tests/balancer_stage.py stages HOME and the config files).

Run: python3 tests/test_balancer_reach.py
"""
import errno
import http.client
import json
import os
import socket
import sys
import threading
import time
import urllib.error

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))
import balancer_stage as st  # noqa: E402

FILES = st.stage("balancer-reach-")
CLOSED = st.closed_url()
OTHER_CLOSED = st.closed_url()
FILES.write_toml(st.toml_engine("closed", CLOSED))
from igorlm import balancer as bal  # noqa: E402

SRV, BASE = st.serve(bal.Handler)
PROBE_JOIN_S = 5.0


def _saved(*engines):
    """backends.toml and models.json with (name, url) `engines`, reloaded for real, with no
    reachability reading left from the reload's own probe."""
    FILES.write_toml("".join(st.toml_engine(n, u) for n, u in engines))
    FILES.write_models(st.selection(*(st.ref(n) for n, _u in engines)))
    bal.reload()
    _forget()


def _forget():
    with bal._lock:
        getattr(bal, "_reach", {}).clear()
        bal._budget_checked_at = 0.0


def _join_probe():
    for t in [t for t in threading.enumerate() if t.name == "budget-probe"]:
        t.join(PROBE_JOIN_S)
    assert not bal._probe_running, "the probe thread ended"


def _rows():
    with bal._lock:
        return {r["name"]: r for r in bal._rows(bal._clock())}


def rt_c1_status_rows_carry_reachability_from_the_existing_probe():
    """RT-C1: before the fix there was no `reachable` key and the closed engine read healthy."""
    _saved(("closed", CLOSED), ("answers", BASE))
    t0 = time.monotonic()
    st.get(BASE, "/status")
    took = time.monotonic() - t0
    assert took < 0.05, f"/status waited {took * 1000:.0f} ms for the probe"
    _join_probe()
    rows = _rows()
    closed, answers = rows["closed"], rows["answers"]
    assert closed.get("reachable") is False, closed
    assert closed["reach_age_s"] is not None and 0 <= closed["reach_age_s"] < 5, closed
    assert answers.get("reachable") is True, answers
    assert closed["healthy"] is True and answers["healthy"] is True, "admission is unchanged"
    status = st.get(BASE, "/status")
    assert all("reachable" in r and "reach_age_s" in r for r in status["backends"]), status


def rtm_c1_a_silent_engine_is_unknown_not_unreachable():
    """RTM-C1 (APPROVED 2026-11-20): a listener that never answers is a timeout, so null."""
    hung = socket.socket()
    hung.bind(("127.0.0.1", 0))
    hung.listen(8)                                  # accepts (backlog), never answers
    try:
        _saved(("closed", CLOSED), ("hung", f"http://127.0.0.1:{hung.getsockname()[1]}"))
        st.get(BASE, "/status")
        _join_probe()
        rows = _rows()
        assert rows["hung"].get("reachable") is None, rows["hung"]
        assert rows["hung"].get("reach_age_s") is not None, "a reading was taken: it timed out"
        assert rows["closed"].get("reachable") is False, rows["closed"]
    finally:
        hung.close()


def rt_c5_the_classifier():
    """RT-C5: only refused or unreachable is False; any HTTP answer is True; else None."""
    reach = bal._reach_of
    assert reach(urllib.error.HTTPError("u", 404, "Not Found", {}, None)) is True
    assert reach(urllib.error.HTTPError("u", 502, "Bad Gateway", {}, None)) is True
    assert reach(urllib.error.URLError(ConnectionRefusedError(errno.ECONNREFUSED, "r"))) is False
    assert reach(ConnectionRefusedError(errno.ECONNREFUSED, "refused")) is False
    assert reach(urllib.error.URLError(OSError(errno.EHOSTUNREACH, "no route"))) is False
    assert reach(urllib.error.URLError(OSError(errno.ENETUNREACH, "no net"))) is False
    assert reach(TimeoutError()) is None
    assert reach(socket.timeout("timed out")) is None
    assert reach(urllib.error.URLError(socket.timeout("timed out"))) is None
    assert reach(urllib.error.URLError("unknown")) is None
    assert reach(json.JSONDecodeError("Expecting value", "<html>", 0)) is True
    assert reach(UnicodeDecodeError("utf-8", b"\xff", 0, 1, "invalid start byte")) is True
    assert reach(http.client.InvalidURL("nonnumeric port")) is None, "it never connected"
    assert reach(ValueError("unknown url type: 'x'")) is None, "it never connected"


def rt_c6_an_old_reading_is_unknown_with_its_age():
    """RT-C6: REACH_MAX_AGE_S = 30; the age is always reported."""
    _saved(("closed", CLOSED))
    assert bal.REACH_MAX_AGE_S == 30
    now = bal._clock()
    with bal._lock:
        bal._reach[CLOSED] = (False, now - 31)
        old = bal._rows(now)[0]
        bal._reach[CLOSED] = (False, now - 3)
        fresh = bal._rows(now)[0]
        bal._reach.clear()
        none = bal._rows(now)[0]
    assert old["reachable"] is None and old["reach_age_s"] == 31, old
    assert fresh["reachable"] is False and fresh["reach_age_s"] == 3, fresh
    assert none["reachable"] is None and none["reach_age_s"] is None, none


def ec_c3_the_migrated_view_reads_only_the_first_url():
    """EC-C3: d665c05's BACKENDS[0]-only probe; another URL has no reading."""
    FILES.write_toml(st.toml_engine("first", CLOSED) + st.toml_engine("second", OTHER_CLOSED))
    FILES.remove_models()
    bal.reload()
    _forget()
    bal._refresh_budgets(force=True)               # the migrated probe runs on this thread
    rows = _rows()
    assert rows["first"]["reachable"] is False, rows["first"]
    assert rows["second"]["reachable"] is None, rows["second"]


TESTS = [rt_c1_status_rows_carry_reachability_from_the_existing_probe,
         rtm_c1_a_silent_engine_is_unknown_not_unreachable,
         rt_c5_the_classifier, rt_c6_an_old_reading_is_unknown_with_its_age,
         ec_c3_the_migrated_view_reads_only_the_first_url]

if __name__ == "__main__":
    st.run(TESTS, cleanup=(SRV.shutdown,))
