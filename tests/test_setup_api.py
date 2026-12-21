#!/usr/bin/env python3
"""feature_lmstudio_setup_assistant Phases 1-2: the setup checklist on the REAL daemon.

Covers T-S19's payload half (GET /settings/api/catalog carries the `setup` checklist, under
the same guard and headers, and its summary file lands in the state directory), TM-S2 /
EC-S13 (an LM Studio older than 0.4, end to end through Panel.facts(): /v1/models answers,
/api/v1/models is 404, so S6 is ok and S7 fails with the update guidance), S9 on a host
where no `lms` exists (unknown, with the reason and no fix), and Task 2.4 (the doctor's setup
line, read from the summary file).

Phase 3, Task 3.4 (FR-S4, FR-S5): T-S18 (POST /settings/api/setup/act without the token, with a
foreign Origin, a non-loopback Host, a cross-site Sec-Fetch-Site or a non-JSON body is refused
by the one guard before anything is evaluated), malformed bodies (400), the route's refusals
through the one runner (unknown action, A4 not built, already ok, not offered), each journaled
with `confirmed_by` "settings"; EC-S7 end to end (IGORLM_LMSTUDIO_AUTOSTART=0: the start
action is shown with what it would run, disabled with plan_detail's text, and a POST is refused
with that text); and the handler over the TM-S3 launcher stub (a stale fingerprint is refused,
the right one runs the launcher port once and answers the fresh checklist). The daemon's own
launcher port is never confirmed here: every POST to the real daemon is refused before
anything could run.

Phase 2b, "every enabled engine gates ready" (FR-S11, NFR-S5): T-S30 (two engines at closed
ports: two rows, both named, not ready; nothing stands in for LM Studio there), EC-S18
(IGORLM_LMSTUDIO names an address no engine uses: it gets no row) and TM-S5's six cases (a)
to (f), each through a real Panel.checklist() and through GET /settings/api/catalog on the
real daemon, over temp backends.toml and models.json files.

HERMETIC: `balancer_stage.stage()` points HOME (so the state directory), IGORLM_BACKENDS,
IGORLM_MODELS_FILE and the mode file into a throwaway directory before anything is imported.
IGORLM_LMS and IGORLM_NVIDIA_SMI name missing files, IGORLM_LMSTUDIO and
IGORLM_VISION_PORT name closed loopback ports (so the daemon's `lms` wake gate stays shut),
IGORLM_LMSTUDIO_HOME is an empty temp dir, and the one engine URL is the stand-in below on an
ephemeral 127.0.0.1 port. The daemon is igorlm/server.py's own app (tests/settings_daemon.py);
the balancer is the REAL igorlm/balancer.py in-process.

MOCKING (RULE 5): one stand-in class, `StandInLMStudio`, a stdlib http.server on an ephemeral
127.0.0.1 port that records the paths it was asked. It has three scripted behaviours:
  PRE_04   TM-S2, APPROVED by the user on 2026-11-16 (the plan's "User Decisions": "TM-S1,
           TM-S2, TM-S3 and TM-S4 are approved"): an LM Studio older than 0.4. GET /v1/models
           answers 200 with a model list and GET /api/v1/models answers 404. Unchanged.
  V04      TM-S5, APPROVED by the user on 2026-11-16 (the plan's "User Decisions, fourth set:
           Phase 2b": "TM-S5: approved (RULE 5)"): 0.4 or later. GET /api/v1/models answers
           200 with {"models": []}, and GET /v1/models answers 200.
  SILENT   TM-S5 as well: it accepts the connection and never replies.
TM-S5 also approves two or three instances at once. An engine that is "down" is a closed port,
which is not a stand-in. Phase 3 adds one more, `LauncherStub`:
  TM-S3    APPROVED by the user on 2026-11-16 (the same "User Decisions"): a recording stand-in
           for the `ensure_lmstudio` port, given to a Settings handler built in this process;
           it returns a scripted (ok, detail) and starts nothing.
Nothing else is doubled. TM-S1 is used by test_setup_actions.py; TM-S4 is not used (A4, the
runtime select, is not built).

Run: .venv/bin/python tests/test_setup_api.py (from the repo root)
"""
import http.server
import json
import os
import sys
import tempfile
import threading
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))
import balancer_stage as st  # noqa: E402
import setup_tables  # noqa: E402


PRE_04, V04, SILENT = "older than 0.4", "0.4 or later", "silent"
SILENT_HOLD_S = 30                       # a silent stand-in holds a request at most this long


class StandInLMStudio:
    """TM-S2 and TM-S5 (both APPROVED 2026-11-16): an LM Studio on an ephemeral port, scripted
    as PRE_04, V04 or SILENT (see the module docstring)."""

    MODELS = {"object": "list", "data": [{"id": "old-studio-model", "object": "model"}]}
    ANSWERS = {PRE_04: {"/v1/models": MODELS},
               V04: {"/v1/models": MODELS, "/api/v1/models": {"models": []}},
               SILENT: {}}

    def __init__(self, behaviour=PRE_04):
        self.behaviour = behaviour
        self.lock = threading.Lock()
        self.paths = []
        self.released = threading.Event()
        self.httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), self._handler())
        self.httpd.daemon_threads = True
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    @property
    def base(self):
        return f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def seen(self):
        with self.lock:
            return list(self.paths)

    def stop(self):
        self.released.set()
        self.httpd.shutdown()
        self.httpd.server_close()

    def _handler(self):
        fake = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *_args):
                pass

            def do_GET(self):
                with fake.lock:
                    fake.paths.append(self.path)
                if fake.behaviour == SILENT:
                    fake.released.wait(SILENT_HOLD_S)       # accepted, never answered
                    self.close_connection = True
                    return
                answer = fake.ANSWERS[fake.behaviour].get(self.path)
                body = json.dumps(answer or {"error": "Unexpected endpoint"})
                self.send_response(200 if answer else 404)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body.encode())

        return Handler


FILES = st.stage("igorlm-setup-api-")
if "USERPROFILE" in os.environ:        # Windows: `~` reads this; stage() moved HOME
    os.environ["USERPROFILE"] = os.environ["HOME"]
OLD = StandInLMStudio(PRE_04)
ONE_OLD_ENGINE = st.toml_engine("local", OLD.base, "old-studio-model", budget=65536)
FILES.write_toml(ONE_OLD_ENGINE)
_NOWHERE = os.path.join(tempfile.gettempdir(), "no-such-dir-igorlm-setup-api-test")
_LMS_HOME = tempfile.mkdtemp(prefix="igorlm-setup-api-lms-home-")
os.environ.update({
    "IGORLM_LMS": os.path.join(_NOWHERE, "lms"),
    "IGORLM_NVIDIA_SMI": os.path.join(_NOWHERE, "nvidia-smi"),
    "IGORLM_LMSTUDIO": st.closed_url() + "/v1",
    "IGORLM_VISION_PORT": st.closed_url().rsplit(":", 1)[1],
    "IGORLM_LMSTUDIO_HOME": _LMS_HOME,
    "IGORLM_BALANCER_UNIT": "igorlm-test-no-such-unit.service",
    "IGORLM_AUTORESOLVE": "0",
    "IGORLM_EVIDENCE_HOLDOUT": "0",
    # Evaluator M4: the daemon here is wired to the real launcher; the opt-out makes any
    # regression that reached it a refusal. Only the TM-S3 handler test lifts it, and that
    # handler's launcher port is the stub.
    "IGORLM_LMSTUDIO_AUTOSTART": "0",
})
for _k in ("IGORLM_CHAT_MODEL", "IGORLM_CHAT_CTX", "IGORLM_CHAT_PARALLEL",
           "IGORLM_LMS_WAKE_GATE", "IGORLM_BALANCER_PORT", "IGORLM_CATALOG_FILE",
           "IGORLM_CATALOG_CANDIDATES"):
    os.environ.pop(_k, None)
from igorlm import balancer as bal  # noqa: E402
from igorlm import briefing_log  # noqa: E402
from igorlm import catalog_panel as cp  # noqa: E402
from igorlm import model_select as ms  # noqa: E402
from igorlm import server  # noqa: E402
from igorlm import service_control  # noqa: E402
from igorlm import settings_page as sp  # noqa: E402
import settings_daemon as sd  # noqa: E402
from igorlm import lmstudio  # noqa: E402
from igorlm import setup_facts as sf  # noqa: E402
try:
    from igorlm import setup_check as sc  # noqa: E402
except ImportError as _exc:                    # the red phase: every test fails on its own
    print(f"Phase 1 modules not importable: {_exc}")
    sc = None
try:
    from igorlm import setup_actions as sa  # noqa: E402
except ImportError as _exc:                    # the red phase: every test fails on its own
    print(f"Phase 3 module not importable: {_exc}")
    sa = None

BAL_SRV, BAL_BASE = st.serve(bal.Handler)
os.environ["IGORLM_BALANCER"] = BAL_BASE + "/v1"
server.BALANCER = BAL_BASE + "/v1"
DAEMON = sd.Daemon(server.server)
HOST = DAEMON.host
os.environ["IGORLM_DAEMON_PORT"] = str(DAEMON.port)   # doctor's bind probe: never :1236
CATALOG = "/settings/api/catalog"
WANT_IDS = ["S0", "S1a", "S1b"] + [f"S{n}" for n in range(2, 19)]   # S17, S18: the keeper plan


def request(method, path, host=HOST, **kw):
    return sd.request(DAEMON.port, method, path, host, **kw)


def setup_payload():
    status, _h, body = request("GET", CATALOG)
    assert status == 200, (status, body[:300])
    payload = json.loads(body)
    assert "setup" in payload, sorted(payload)
    return payload


def by_id(payload):
    return {c["id"]: c for c in payload["setup"]["checks"]}


def every_fix(payload):
    """The checks, by id, of the real daemon's checklist in `payload` (read just now), judged
    again from the daemon Panel's own facts with every fix row shown (tests/setup_tables.py:
    this system's own table may still hold drafts, which are never shown). What a case says
    about a fix it says about these; statuses and details are the daemon's own, which
    every_fix() asserts."""
    result = setup_tables.every_fix(server._SETTINGS.panel, payload["setup"])
    return {c["id"]: c for c in result["checks"]}


# ---- T-S19 (payload half) -------------------------------------------------------------------
def t_s19_the_catalog_payload_carries_the_setup_checklist():
    payload = setup_payload()
    for key in ("catalog", "entries", "lmstudio", "actions", "job", "about"):
        assert key in payload, f"the existing key {key!r} is unchanged"
    setup = payload["setup"]
    assert [c["id"] for c in setup["checks"]] == WANT_IDS, setup["checks"]
    assert set(setup) >= {"system", "checks", "counts", "ready", "fingerprint"}, sorted(setup)
    assert sum(setup["counts"].values()) == len(WANT_IDS), setup["counts"]
    assert setup["ready"] is False, "no LM Studio is installed in the temp home"
    checks = by_id(payload)
    assert checks["S1a"]["status"] == "ok" and checks["S1b"]["status"] == "ok", checks["S1b"]
    assert checks["S2"]["status"] == "fail" and checks["S2"]["fix"]["kind"] == "guide"
    assert "https://lmstudio.ai/download" in checks["S2"]["fix"]["text"], checks["S2"]["fix"]


def t_s19_the_setup_payload_is_behind_the_one_guard():
    status, _h, _b = request("GET", CATALOG, host="evil.example:1236")
    assert status == 403, status
    status, _h, _b = request("GET", CATALOG, headers={"Sec-Fetch-Site": "cross-site"})
    assert status == 403, status


def fr_s8_each_evaluation_writes_the_summary_into_the_state_dir():
    path = os.path.join(briefing_log.state_dir(), sc.SUMMARY_FILE)
    assert path.startswith(os.environ["HOME"]), "the staged state dir, never the real one"
    if os.path.exists(path):
        os.unlink(path)
    payload = setup_payload()
    with open(path) as f:
        doc = json.load(f)
    assert doc["fingerprint"] == payload["setup"]["fingerprint"], doc
    assert doc["ready"] is False and "S2" in doc["failing"], doc
    assert doc["counts"] == payload["setup"]["counts"], doc


# ---- TM-S2 / EC-S13: an LM Studio older than 0.4 --------------------------------------------
def tm_s2_ec_s13_a_pre_04_lm_studio_fails_s7_with_the_update_guidance():
    payload = setup_payload()
    asked = OLD.seen()
    assert "/api/v1/models" in asked and "/v1/models" in asked, asked
    lm = payload["lmstudio"]
    assert lm["api"] == OLD.base and lm["api_up"] is False, lm
    checks = by_id(payload)
    assert checks["S6"]["status"] == "ok", checks["S6"]
    assert OLD.base in checks["S6"]["detail"], checks["S6"]
    assert checks["S6"]["fix"] is None, "a server that answers is never offered a start"
    s7 = checks["S7"]
    assert s7["status"] == "fail" and "older than 0.4" in s7["detail"], s7
    fix = every_fix(payload)["S7"]["fix"]
    assert fix["kind"] == "guide" and "Update LM Studio" in fix["text"], fix
    assert s7["fix"] == (fix if setup_tables.shows(payload["setup"], "S7") else None), \
        "this system's own S7 row, or nothing where that row is still a draft"
    assert s7["blocking"] is True and payload["setup"]["ready"] is False


# ---- S9 without lms, and Phase 2: nothing runs ----------------------------------------------
def s9_with_no_lms_is_unknown_and_says_why():
    assert not os.path.exists(os.environ["IGORLM_LMS"]), "there is no lms to run"
    checks = by_id(setup_payload())
    assert checks["S9"]["status"] == "unknown", checks["S9"]
    assert "not known" in checks["S9"]["detail"], checks["S9"]
    assert checks["S9"]["fix"] is None, "no fix is offered for a state nobody read"


# ---- Task 2.4: the doctor line --------------------------------------------------------------
def task24_doctor_reads_the_setup_line_from_the_summary_file():
    payload = setup_payload()
    counts = payload["setup"]["counts"]
    want = f"setup      : {counts['ok']} of {len(WANT_IDS) - counts['n/a']} checks ok, not"
    assert sc.doctor_line().startswith(want), (sc.doctor_line(), want)
    report = server.doctor.__wrapped__(fix=False)
    lines = [ln for ln in report.splitlines() if ln.startswith("setup      :")]
    assert lines == [sc.doctor_line()], report
    assert "igorlmctl setup" in lines[0] and "S2" in lines[0], lines
    os.unlink(os.path.join(briefing_log.state_dir(), sc.SUMMARY_FILE))
    report = server.doctor.__wrapped__(fix=False)
    assert "setup      : setup summary not written" in report, report


# ---- Phase 2b: every enabled engine is asked (T-S30, EC-S18, TM-S5) -------------------------
ANSWER_BOUND_S = 1.5                     # TM-S5 (f): NFR-S5's "about 1 s", with headroom


class Engines:
    """A temp engine list for one case: backends.toml tables (and, given `saved`, a
    models.json), restored to the suite's one engine afterwards. Stand-ins it started are
    stopped on exit."""

    def __init__(self, *tables, saved=None):
        self.tables, self.saved, self.stand_ins = tables, saved, []

    def stand_in(self, behaviour):
        fake = StandInLMStudio(behaviour)
        self.stand_ins.append(fake)
        return fake

    def __enter__(self):
        return self

    def apply(self, *tables, saved=None):
        FILES.write_toml("".join(tables))
        if saved is not None:
            FILES.write_models(saved)
        ms.clear_discovery()

    def __exit__(self, *_exc):
        FILES.remove_models()
        FILES.write_toml(ONE_OLD_ENGINE)
        ms.clear_discovery()
        for fake in self.stand_ins:
            fake.stop()


def view_only_checklist():
    """(result, checks by id, facts) from a fresh Panel given `applies` False, whose runner is
    the real FR-S9 refusal (it never calls the None it wraps). Nothing is written. The
    result is the Panel's own checklist judged with every fix row shown
    (tests/setup_tables.py), so what a case says about a fix holds on either system."""
    panel = cp.Panel(sf.gated_runner(None, lambda: False), lambda: False)
    facts = panel.facts()
    result = setup_tables.every_fix(panel, panel.checklist(write=False))
    return result, {c["id"]: c for c in result["checks"]}, facts


def daemon_checks():
    """S6 and S7 as GET /settings/api/catalog shows them. Every stand-in is on 127.0.0.1, so
    to the real daemon this host is a managed one: no note, and "ready" also needs an
    installed LM Studio, which the temp home lacks. S6, S7 and their engine lines are the
    same judgement."""
    payload = setup_payload()
    return payload, by_id(payload)


def two(first_url, second_url, labels=True):
    return (st.toml_engine("local", first_url, "model-a",
                           extra='label = "First box"\n' if labels else st.EFFORT)
            + st.toml_engine("remote", second_url, "model-b",
                             extra='label = "Second box"\n' if labels else st.EFFORT))


def t_s30_two_engines_at_closed_ports_are_two_rows_and_not_ready():
    first, second = st.closed_url(), st.closed_url()
    with Engines() as engines:
        engines.apply(two(first, second, labels=False))
        result, by, facts = view_only_checklist()
        rows = facts["setup"]["engines"]
        assert [r["url"] for r in rows] == [first, second], rows
        assert [r["label"] for r in rows] == ["local engine", "remote engine"], rows
        assert all(r["api_up"] is False and r["compat_api_up"] is False for r in rows), rows
        assert all(r["loopback"] is True for r in rows), rows
        s6 = by["S6"]
        assert s6["status"] == "fail" and "2 of 2" in s6["detail"], s6
        assert first in s6["detail"] and second in s6["detail"], s6
        assert [e["status"] for e in s6["engines"]] == ["fail", "fail"], s6["engines"]
        assert result["ready"] is False and sc.exit_code(result) == 1
        assert s6["fix"]["kind"] == "link", "a view-only host: never the start action"
        _payload, shown = daemon_checks()
        assert shown["S6"]["status"] == "fail" and second in shown["S6"]["detail"], shown["S6"]
        assert len(shown["S6"]["engines"]) == 2, shown["S6"]


def ec_s18_igorlm_lmstudio_gets_no_engine_row():
    explicit = os.environ["IGORLM_LMSTUDIO"].rsplit("/v1", 1)[0]
    first, second = st.closed_url(), st.closed_url()
    assert explicit not in (first, second, OLD.base)
    assert explicit + "/v1" in server._lmstudio_urls(), "the daemon does count it as managed"
    with Engines() as engines:
        engines.apply(two(first, second))
        _result, by, facts = view_only_checklist()
        assert [r["url"] for r in facts["setup"]["engines"]] == [first, second]
        assert explicit not in json.dumps([by["S6"], by["S7"], facts["setup"]["engines"]])
        assert facts["applies"] is False, "what the Panel was told, unchanged"
        _payload, shown = daemon_checks()
        assert explicit not in json.dumps([shown["S6"], shown["S7"]]), shown["S6"]


def tm_s5_a_two_engines_that_answer_are_ready_and_both_named():
    with Engines() as engines:
        a, b = engines.stand_in(V04), engines.stand_in(V04)
        engines.apply(two(a.base, b.base))
        result, by, _facts = view_only_checklist()
        assert by["S6"]["status"] == "ok" and by["S7"]["status"] == "ok", (by["S6"], by["S7"])
        assert result["ready"] is True and sc.exit_code(result) == 0, sc.render_text(result)
        for needle in ("First box", a.base, "Second box", b.base):
            assert needle in result["note"], (needle, result["note"])
        assert "/api/v1/models" in a.seen() and "/api/v1/models" in b.seen(), (a.seen(),
                                                                              b.seen())
        _payload, shown = daemon_checks()
        assert shown["S6"]["status"] == "ok" and shown["S7"]["status"] == "ok", shown["S6"]
        assert [e["label"] for e in shown["S6"]["engines"]] == ["First box", "Second box"]


def tm_s5_b_one_engine_up_and_one_down_is_not_ready():
    """The quality gate's HIGH, case (a), end to end."""
    with Engines() as engines:
        a, closed = engines.stand_in(V04), st.closed_url()
        engines.apply(two(a.base, closed))
        result, by, _facts = view_only_checklist()
        s6 = by["S6"]
        assert s6["status"] == "fail" and result["ready"] is False, s6
        assert sc.exit_code(result) == 1, sc.render_text(result)
        assert "Second box" in s6["detail"] and closed in s6["detail"], s6
        assert "First box" not in s6["detail"] and a.base not in s6["detail"], s6
        assert "Second box" in s6["fix"]["text"] and s6["fix"]["kind"] == "link", s6["fix"]
        _payload, shown = daemon_checks()
        assert shown["S6"]["status"] == "fail" and closed in shown["S6"]["detail"], shown["S6"]
        assert [e["status"] for e in shown["S6"]["engines"]] == ["ok", "fail"], shown["S6"]


def tm_s5_c_a_connection_url_that_answers_does_not_make_two_down_engines_ready():
    """The HIGH's case (b), end to end."""
    with Engines() as engines:
        up_here, first, second = engines.stand_in(V04), st.closed_url(), st.closed_url()
        saved = dict(st.selection(st.ref("local"), st.ref("remote")),
                     connection={"url": up_here.base})
        engines.apply(two(first, second), saved=saved)
        result, by, facts = view_only_checklist()
        assert facts["lmstudio"]["api"] == up_here.base, facts["lmstudio"]["api"]
        assert facts["lmstudio"]["api_up"] is True, "the discovery address does answer"
        s6 = by["S6"]
        assert s6["status"] == "fail" and result["ready"] is False, s6
        assert first in s6["detail"] and second in s6["detail"], s6
        assert up_here.base not in s6["detail"], s6
        payload, shown = daemon_checks()
        assert payload["lmstudio"]["api_up"] is True, payload["lmstudio"]
        assert shown["S6"]["status"] == "fail" and "2 of 2" in shown["S6"]["detail"]


def tm_s5_d_one_engine_older_than_04_fails_s7_and_is_named():
    with Engines() as engines:
        new, old = engines.stand_in(V04), engines.stand_in(PRE_04)
        engines.apply(two(new.base, old.base))
        result, by, facts = view_only_checklist()
        rows = facts["setup"]["engines"]
        assert [(r["api_up"], r["compat_api_up"]) for r in rows] == [(True, None),
                                                                     (False, True)], rows
        assert "/api/v1/models" in old.seen() and "/v1/models" in old.seen(), old.seen()
        assert by["S6"]["status"] == "ok", by["S6"]
        s7 = by["S7"]
        assert s7["status"] == "fail" and "older than 0.4" in s7["detail"], s7
        assert "Second box" in s7["detail"] and old.base in s7["detail"], s7
        assert "First box" not in s7["detail"] and result["ready"] is False, s7
        _payload, shown = daemon_checks()
        assert shown["S7"]["status"] == "fail" and old.base in shown["S7"]["detail"]
        assert [e["status"] for e in shown["S7"]["engines"]] == ["ok", "fail"], shown["S7"]


def tm_s5_e_two_entries_at_one_address_share_one_read():
    with Engines() as engines:
        shared = engines.stand_in(V04)
        engines.apply(two(shared.base, shared.base))
        panel = cp.Panel(sf.gated_runner(None, lambda: False), lambda: False)
        facts = panel.facts()
        again = panel.facts()                       # inside the 5 s cache window
        rows = facts["setup"]["engines"]
        assert [r["url"] for r in rows] == [shared.base, shared.base], rows
        assert all(r["api_up"] is True and r["compat_api_up"] is None for r in rows), rows
        assert again["setup"]["engines"] == rows
        assert shared.seen().count("/api/v1/models") == 1, shared.seen()
        result = panel.checklist(write=False)
        assert shared.seen().count("/api/v1/models") == 1, shared.seen()
        s6 = {c["id"]: c for c in result["checks"]}["S6"]
        assert s6["status"] == "ok" and len(s6["engines"]) == 2, s6


def tm_s5_f_silent_engines_are_asked_at_the_same_time():
    """NFR-S5: the wait is the slowest single address, never the sum. The saved connection URL
    is a closed port, so the catalog's discovery listing (its own, older bound) is not what is
    timed here."""
    with Engines() as engines:
        a, b = engines.stand_in(SILENT), engines.stand_in(SILENT)
        saved = dict(st.selection(st.ref("local"), st.ref("remote")),
                     connection={"url": st.closed_url()})
        engines.apply(two(a.base, b.base), saved=saved)
        one_address = sf.API_TIMEOUT_S + sf.COMPAT_TIMEOUT_S
        assert one_address < ANSWER_BOUND_S < 2 * one_address, "the bound tells them apart"
        began = time.monotonic()
        result, by, facts = view_only_checklist()
        took = time.monotonic() - began
        assert took < ANSWER_BOUND_S, f"{took:.2f} s"
        rows = facts["setup"]["engines"]
        assert all(r["api_up"] is False and r["compat_api_up"] is False for r in rows), rows
        assert "2 of 2" in by["S6"]["detail"] and result["ready"] is False, by["S6"]
        assert all("does not answer" in e["detail"] for e in by["S6"]["engines"]), by["S6"]
        assert a.seen() and b.seen(), "both were asked"
        time.sleep(cp.FACTS_TTL_S + 0.2)             # the daemon's own cache: a fresh read
        began = time.monotonic()
        _payload, shown = daemon_checks()
        took = time.monotonic() - began
        assert took < ANSWER_BOUND_S, f"{took:.2f} s through the daemon"
        assert shown["S6"]["status"] == "fail" and "2 of 2" in shown["S6"]["detail"]


# ---- Phase 3, Task 3.4: POST /settings/api/setup/act -----------------------------------------
ACT = "/settings/api/setup/act"
ZERO_FP = "0" * 64


class LauncherStub:
    """TM-S3 (APPROVED 2026-11-16): the `ensure_lmstudio` port. Returns `answer` and records
    every call; it starts nothing."""

    def __init__(self, answer=(True, "up after 2.0 s")):
        self.answer, self.calls = answer, 0

    def __call__(self):
        self.calls += 1
        return self.answer


def post_act(body, **kw):
    args = dict(origin=f"http://{HOST}", ctype="application/json", token=sp.TOKEN,
                body=body if isinstance(body, (str, bytes)) else json.dumps(body))
    args.update(kw)
    status, _h, raw = request("POST", ACT, **args)
    try:
        return status, json.loads(raw)
    except ValueError:
        return status, {"raw": raw[:200]}


def actions_journal():
    path = os.path.join(briefing_log.state_dir(), sa.JOURNAL_FILE)
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def launch_state_absent():
    return not os.path.exists(server._launch_state_path())


class Installed:
    """LM Studio "installed" in the suite's temp LM Studio home: an install-location file
    naming a dummy program that nothing runs. Removed on exit."""

    def __enter__(self):
        internal = os.path.join(_LMS_HOME, ".internal")
        os.makedirs(internal, exist_ok=True)
        self.program = os.path.join(_LMS_HOME, "LM-Studio.AppImage")
        with open(self.program, "w") as f:
            f.write("#!/bin/sh\nexit 1\n")
        self.loc = os.path.join(internal, "app-install-location.json")
        with open(self.loc, "w") as f:
            json.dump({"path": self.program}, f)
        return self

    def __exit__(self, *_exc):
        for path in (self.loc, self.program):
            if os.path.exists(path):
                os.unlink(path)


def t_s18_the_act_route_is_behind_the_one_guard():
    assert sp.ROUTES.get(ACT) == "POST", sp.ROUTES
    before = len(actions_journal())
    body = {"action": "A1", "fingerprint": ZERO_FP}
    assert post_act(body, token=None)[0] == 403, "no token"
    assert post_act(body, token="wrong")[0] == 403, "a wrong token"
    assert post_act(body, origin="http://evil.example")[0] == 403, "a foreign Origin"
    assert post_act(body, origin=None)[0] == 403, "no Origin"
    assert post_act(body, host="evil.example:1236",
                    origin="http://evil.example:1236")[0] == 403, "a non-loopback Host"
    assert post_act(body, headers={"Sec-Fetch-Site": "cross-site"})[0] == 403, "cross-site"
    assert post_act(body, ctype="text/plain")[0] == 415, "not JSON"
    status, _h, _b = request("GET", ACT)
    assert status == 405, f"POST only: {status}"
    assert len(actions_journal()) == before, "the guard refuses before anything is evaluated"
    assert launch_state_absent()


def t_s18_malformed_bodies_are_400():
    for body in ([], "not json", {"action": 5, "fingerprint": ZERO_FP}, {"action": "A1"},
                 {"action": "A1", "fingerprint": 7}, {"fingerprint": ZERO_FP}):
        status, payload = post_act(body)
        assert status == 400 and payload.get("error"), (body, status, payload)


def fr_s4_the_route_refuses_through_the_runner_and_journals_each():
    status, payload = post_act({"action": "A9", "fingerprint": ZERO_FP})
    assert status == 400 and payload["outcome"]["why"] == "unknown-action", payload
    status, payload = post_act({"action": "A4", "fingerprint": ZERO_FP})
    assert status == 400 and payload["outcome"]["why"] == "unknown-action", "A4 is not built"
    # The suite's one engine answers (TM-S2's older LM Studio), so S6 is ok: A1 is a no-op.
    status, payload = post_act({"action": "A1", "fingerprint": ZERO_FP})
    assert status == 409 and payload["outcome"]["why"] == "already-ok", payload
    assert [c["id"] for c in payload["setup"]["checks"]] == WANT_IDS, "the fresh checklist"
    # No lms exists, so LM Link was never read: nothing offers A2.
    status, payload = post_act({"action": "A2", "fingerprint": ZERO_FP})
    assert status == 409 and payload["outcome"]["why"] == "not-offered", payload
    tail = actions_journal()[-4:]
    assert [ln["outcome"] for ln in tail] == ["refused:unknown-action", "refused:unknown-action",
                                              "refused:already-ok", "refused:not-offered"], tail
    assert all(ln["confirmed_by"] == "settings" for ln in tail), tail
    assert launch_state_absent()


def ec_s7_the_route_refuses_start_with_the_opt_out_text():
    with Engines() as eng, Installed():
        eng.apply(st.toml_engine("local", st.closed_url(), "m", budget=65536))
        assert os.environ["IGORLM_LMSTUDIO_AUTOSTART"] == "0", "the suite's opt-out"
        status, payload = post_act({"action": "A1", "fingerprint": ZERO_FP})
        want = lmstudio.plan_detail("refuse:disabled", {}, 0, _LMS_HOME)
        s6 = by_id(payload)["S6"]
        assert status == 409 and s6["status"] == "fail", (status, s6)
        # The start action as the checklist shows it: disabled, with the opt-out's text.
        fix = every_fix(payload)["S6"]["fix"]
        assert fix["action"] == "A1", fix
        assert fix["enabled"] is False and fix["reason"] == want, fix
        assert fix["will_run"] and fix["undo"] and len(fix["fingerprint"]) == 64, fix
        if setup_tables.shows(payload["setup"], "S6"):
            assert s6["fix"] == fix, "the daemon's own checklist shows it so"
            assert payload["outcome"]["why"] == "disabled", payload
            assert payload["outcome"]["detail"] == want, payload["outcome"]
        else:
            # This system's S6 row is still a draft (setup_fixes): the daemon shows no start
            # action at all, so the POST is refused one step earlier, and nothing can run.
            assert s6["fix"] is None, s6
            assert payload["outcome"]["why"] == "not-offered", payload
        assert actions_journal()[-1]["outcome"] == f"refused:{payload['outcome']['why']}"
        assert launch_state_absent(), "the opt-out holds: nothing was launched"


def tm_s3_the_handler_runs_start_through_the_launcher_port_once():
    with Engines() as eng, Installed():
        eng.apply(st.toml_engine("local", st.closed_url(), "m", budget=65536))
        runner = lambda *a: server._lms(*a, timeout=30)          # noqa: E731
        panel = cp.Panel(runner, server._lmstudio_applies_here,
                         launch_preview=server._launch_preview)
        stub = LauncherStub()
        ports = sa.Ports(ensure_lmstudio=stub, lms=None, applies=server._lmstudio_applies_here,
                         state_dir=briefing_log.state_dir)
        # The handler asks its Panel for the fresh checklist: with every fix row shown
        # (tests/setup_tables.py), so the start action is confirmed through the real runner
        # on a system whose own S6 row is still a draft.
        panel = setup_tables.EveryFix(panel)
        settings = sp.Settings(runner, panel, actions=ports)
        os.environ.pop("IGORLM_LMSTUDIO_AUTOSTART")    # this handler's launcher is the stub
        try:
            _tm_s3_handler_cases(panel, settings, stub, runner)
        finally:
            os.environ["IGORLM_LMSTUDIO_AUTOSTART"] = "0"
    assert launch_state_absent()


def _tm_s3_handler_cases(panel, settings, stub, runner):
    """The TM-S3 handler test's body, with the opt-out lifted and the stub as launcher."""
    fix = {c["id"]: c for c in panel.fresh_checklist(write=False)["checks"]}["S6"]["fix"]
    assert fix["action"] == "A1" and fix["enabled"] is True, fix
    assert service_control.transient_text(lmstudio.UNIT) in fix["will_run"], \
        f"the service manager's words for the run: {fix}"
    status, payload = settings.act({"action": "A1", "fingerprint": ZERO_FP})
    assert status == 409 and payload["outcome"]["why"] == "stale" and stub.calls == 0
    status, payload = settings.act({"action": "A1", "fingerprint": fix["fingerprint"]})
    assert status == 200 and payload["outcome"]["outcome"] == "ran", payload["outcome"]
    assert stub.calls == 1 and payload["outcome"]["detail"] == "up after 2.0 s"
    assert [c["id"] for c in payload["setup"]["checks"]] == WANT_IDS
    line = actions_journal()[-1]
    assert line["outcome"] == "ran" and line["plan"] == "launch-app", line
    assert line["confirmed_by"] == "settings", line
    unwired = sp.Settings(runner, panel)
    status, payload = unwired.act({"action": "A1", "fingerprint": fix["fingerprint"]})
    assert status == 503 and stub.calls == 1, (status, payload)


TESTS = [t_s19_the_catalog_payload_carries_the_setup_checklist,
         t_s19_the_setup_payload_is_behind_the_one_guard,
         fr_s8_each_evaluation_writes_the_summary_into_the_state_dir,
         tm_s2_ec_s13_a_pre_04_lm_studio_fails_s7_with_the_update_guidance,
         s9_with_no_lms_is_unknown_and_says_why,
         t_s30_two_engines_at_closed_ports_are_two_rows_and_not_ready,
         ec_s18_igorlm_lmstudio_gets_no_engine_row,
         tm_s5_a_two_engines_that_answer_are_ready_and_both_named,
         tm_s5_b_one_engine_up_and_one_down_is_not_ready,
         tm_s5_c_a_connection_url_that_answers_does_not_make_two_down_engines_ready,
         tm_s5_d_one_engine_older_than_04_fails_s7_and_is_named,
         tm_s5_e_two_entries_at_one_address_share_one_read,
         tm_s5_f_silent_engines_are_asked_at_the_same_time,
         task24_doctor_reads_the_setup_line_from_the_summary_file,
         # Phase 3 last: these install LM Studio in the temp home for a moment.
         t_s18_the_act_route_is_behind_the_one_guard, t_s18_malformed_bodies_are_400,
         fr_s4_the_route_refuses_through_the_runner_and_journals_each,
         ec_s7_the_route_refuses_start_with_the_opt_out_text,
         tm_s3_the_handler_runs_start_through_the_launcher_port_once]

if __name__ == "__main__":
    failed = 0
    try:
        for t in TESTS:
            try:
                t()
                print(f"PASS {t.__name__}")
            except Exception as e:
                failed += 1
                print(f"FAIL {t.__name__}: {type(e).__name__}: {e}")
    finally:
        DAEMON.stop()
        BAL_SRV.shutdown()
        OLD.stop()
    print(f"{len(TESTS) - failed}/{len(TESTS)} passed")
    sys.exit(1 if failed else 0)
