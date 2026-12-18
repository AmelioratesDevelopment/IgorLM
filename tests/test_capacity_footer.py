#!/usr/bin/env python3
"""Tests for the capacity footer on a real call path (feature_offset_gaps_phase5, TM-5B).

`server.digest` runs through the real _tracked wrapper, the real ledger writer and the real
capacity fetch, and its answer ends with `[ms:<id>]` or `[ms:<id> · k of n engines idle · w
waiting]`. Pinned:

  * mode auto or on, an idle engine: the footer carries the counts, the row says arm `on`,
    footer_shown, footer_idle/total/waiting, and the answer above the footer is the plain one,
  * mode auto with nothing spare and a queue stays quiet (arm `off`, counts recorded); mode on
    still speaks,
  * mode off is today's exact answer bytes, arm `off`, and never asks the balancer,
  * the balancer unreachable is the plain tag whatever the mode, quickly, arm `off`,
  * the holdout arm gets the plain tag and its own row (arm `holdout`, counts recorded),
  * a balancer without `waiting` omits it (an older balancer),
  * the capacity reading is cached 2 s, separately from the 60 s budget cache,
  * the doctor, savings and cost reports (not IgorLM calls) keep the plain tag.

MOCKING (RULE 5): TM-5B APPROVED by the user 2026-11-06 (the plan's "User decisions"), with
TM-5A (tests/gate_stubs.py's balancer stub, whose payload has `inflight` and `waiting`). Only
these doubles: the scripted model reply in place of server._chat, the pattern TM-01 uses in
test_evidence_wiring.py (copied, not extended), and the balancer /status stub on an ephemeral
port. The file, the ledger, the mode file and the A/B stamp are real, in a temp dir. IT-02 runs
the same path live, once.

Run: .venv/bin/python tests/test_capacity_footer.py
"""
import contextlib
import json
import os
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))

LOCAL_ONLY_CONFIG = """
[engine.local]
url = "http://127.0.0.1:1234"
model = "test-local-model"
context_budget = 8192
"""


def _write_config(text):
    f = tempfile.NamedTemporaryFile("w", suffix=".toml", delete=False)
    f.write(text)
    f.close()
    return f.name


# Hermetic before import, as every server suite: no host backends.toml, a fixed input window.
os.environ["IGORLM_BACKENDS"] = _write_config(LOCAL_ONLY_CONFIG)
os.environ["IGORLM_MAX_INPUT_TOKENS"] = "100000"
from igorlm import server  # noqa: E402
from igorlm import answer_signals as sig  # noqa: E402
from igorlm import capacity  # noqa: E402
import gate_stubs  # noqa: E402  (TM-5A)

KNOBS = ("IGORLM_FOOTER", "IGORLM_FOOTER_HOLDOUT", "IGORLM_FOOTER_HOLDOUT_DAYS",
         "IGORLM_FOOTER_HOLDOUT_END", "IGORLM_EVIDENCE_HOLDOUT")
BALANCER_HTTPD, BALANCER_PORT = gate_stubs.start_stub_balancer(
    backends=[gate_stubs.stub_backend("local"), gate_stubs.stub_backend("remote")], waiting=0)
DEAD_PORT = gate_stubs.free_port()
REPLY = "The answer is at a.c:2."
IDLE_NOTE = "2 of 2 engines idle · 0 waiting"


class ScriptedModel:
    """TM-5B (APPROVED by the user 2026-11-06; the pattern of TM-01, 2026-10-12): a scripted
    model reply in place of server._chat."""

    def __init__(self, reply):
        self.reply = reply

    def __call__(self, model_key, messages, max_tokens, **kw):
        return self.reply, {"prompt_tokens": 7, "completion_tokens": 3}, 11, "stop"


@contextlib.contextmanager
def isolated(mode=None, port=BALANCER_PORT, **env):
    """A temp ledger/state dir (holding the footer mode file when `mode` is given), the
    footer knobs cleared (the footer holdout 0 unless `env` says otherwise), the capacity cache
    empty, the daemon pointed at the stub balancer (or `port`), and server._chat scripted."""
    saved_env = {k: os.environ.get(k) for k in KNOBS}
    saved = (server.LEDGER_DIR, server.LEDGER, server.BALANCER, server._chat,
             server._FOOTER_ENABLED)
    with tempfile.TemporaryDirectory() as d:
        for k in KNOBS:
            os.environ.pop(k, None)
        os.environ["IGORLM_FOOTER_HOLDOUT"] = "0"
        os.environ["IGORLM_EVIDENCE_HOLDOUT"] = "0"
        os.environ.update(env)
        server.LEDGER_DIR, server.LEDGER = d, os.path.join(d, "ledger.jsonl")
        server.BALANCER = f"http://127.0.0.1:{port}/v1"
        server._chat = ScriptedModel(REPLY)
        server._FOOTER_ENABLED = True              # as the __main__ block does for a serving process
        server._capacity_cache.update(t=0.0, cap=None)
        BALANCER_HTTPD.payload["waiting"] = 0
        BALANCER_HTTPD.payload["backends"] = [gate_stubs.stub_backend("local"),
                                              gate_stubs.stub_backend("remote")]
        if mode is not None:
            capacity.mode_setting(d).write(mode)
        try:
            yield d
        finally:
            (server.LEDGER_DIR, server.LEDGER, server.BALANCER, server._chat,
             server._FOOTER_ENABLED) = saved
            for k, v in saved_env.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v


def rows(d):
    path = os.path.join(d, "ledger.jsonl")
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def call_digest(tree):
    src = os.path.join(tree, "a.c")
    with open(src, "w") as f:
        f.write("one\ntwo\n")
    return server.digest(paths=[src], question="where is two?", evidence=False)


def status_requests():
    return len(BALANCER_HTTPD.requests)


def run(mode=None, port=BALANCER_PORT, **env):
    """(answer, ledger row, /status requests during the call) for one digest."""
    with isolated(mode, port, **env) as d, tempfile.TemporaryDirectory() as tree:
        before = status_requests()
        out = call_digest(tree)
        (row,) = rows(d)
        return out, row, status_requests() - before


def tm_5b_auto_with_an_idle_engine_shows_the_counts_and_the_row_says_so():
    """TM-5B (FR-4, FR-6): the default mode, two idle engines, an empty queue. The footer is
    the last line with the note; it parses to the row's call_id; the answer above it is the
    plain answer; the row carries the arm and the counts."""
    out, row, asked = run()
    assert out.endswith(f"\n[ms:{row['call_id']} · {IDLE_NOTE}]"), out[-90:]
    assert sig.parse_footer(out) == row["call_id"] and sig.parse_footer_note(out) == IDLE_NOTE
    assert sig.strip_footer(out) == REPLY, "the note changes nothing above the footer"
    assert (row["footer_arm"], row["footer_shown"], row["footer_idle"], row["footer_total"],
            row["footer_waiting"]) == ("on", True, 2, 2, 0), row
    assert asked == 1, "one /status read for the footer (the budget is the daemon's fixed one)"
    assert len(out.split("\n")[-1]) - 2 <= 80


def tm_5b_mode_on_speaks_when_nothing_is_spare_and_auto_stays_quiet():
    """TM-5B (FR-4): both engines busy with 3 waiting. `on` still says so; `auto` does not
    (arm `off`, shown false) but the row still records what the balancer reported."""
    busy = [gate_stubs.stub_backend("local", inflight=1),
            gate_stubs.stub_backend("remote", inflight=1)]
    with isolated("on") as d, tempfile.TemporaryDirectory() as tree:
        BALANCER_HTTPD.payload.update(backends=busy, waiting=3)
        out = call_digest(tree)
        (row,) = rows(d)
    assert sig.parse_footer_note(out) == "0 of 2 engines idle · 3 waiting", out[-80:]
    assert (row["footer_arm"], row["footer_shown"], row["footer_idle"], row["footer_waiting"]) \
        == ("on", True, 0, 3), row
    with isolated("auto") as d, tempfile.TemporaryDirectory() as tree:
        BALANCER_HTTPD.payload.update(backends=busy, waiting=3)
        out = call_digest(tree)
        (row,) = rows(d)
    assert out.endswith(f"\n[ms:{row['call_id']}]") and sig.parse_footer_note(out) is None, out
    assert (row["footer_arm"], row["footer_shown"]) == ("off", False), row
    assert (row["footer_idle"], row["footer_total"], row["footer_waiting"]) == (0, 2, 3), row


def tm_5b_mode_off_is_todays_exact_answer_and_never_asks_the_balancer():
    """TM-5B / acceptance (2.3): `off` yields today's exact bytes: the answer and the plain
    tag, the row records arm `off` and no counts, and /status is not asked."""
    out, row, asked = run("off")
    assert out == f"{REPLY}\n[ms:{row['call_id']}]", out
    assert (row["footer_arm"], row["footer_shown"]) == ("off", False), row
    assert not any(k in row for k in ("footer_idle", "footer_total", "footer_waiting")), row
    assert asked == 0, "mode off must not cost a balancer read"
    out, row, asked = run(None, IGORLM_FOOTER="off")
    assert out == f"{REPLY}\n[ms:{row['call_id']}]" and asked == 0, "the env fallback works too"


def tm_5b_an_unreachable_balancer_is_the_plain_tag_in_every_mode_and_quick():
    """TM-5B / NFR-2: nothing listening on the balancer port (a failed fetch of any kind is
    the same): the plain tag whatever the mode, no counts in the row, and no wait."""
    for mode in ("on", "auto"):
        started = time.monotonic()
        out, row, _ = run(mode, port=DEAD_PORT)
        assert time.monotonic() - started < 2.0, mode
        assert out == f"{REPLY}\n[ms:{row['call_id']}]", (mode, out)
        assert (row["footer_arm"], row["footer_shown"]) == ("off", False), row
        assert "footer_idle" not in row and "footer_total" not in row, row


def tm_5b_the_holdout_arm_gets_the_plain_tag_and_its_own_row():
    """TM-5B (FR-6): in a held-out slot the answer is the plain tag, whatever the mode would
    have said; the row says arm `holdout`, not shown, with the counts."""
    out, row, _ = run("auto", IGORLM_FOOTER_HOLDOUT="1")
    assert out == f"{REPLY}\n[ms:{row['call_id']}]", out
    assert (row["footer_arm"], row["footer_shown"], row["footer_idle"], row["footer_total"],
            row["footer_waiting"]) == ("holdout", False, 2, 2, 0), row


def tm_5b_a_balancer_without_waiting_omits_it():
    """TM-5B (FR-4): an older balancer has no `waiting`: the note is `k of n engines idle`
    and the row has no footer_waiting."""
    with isolated("on") as d, tempfile.TemporaryDirectory() as tree:
        BALANCER_HTTPD.payload["waiting"] = None
        out = call_digest(tree)
        (row,) = rows(d)
    assert sig.parse_footer_note(out) == "2 of 2 engines idle", out[-60:]
    assert "footer_waiting" not in row and row["footer_idle"] == 2, row


def tm_5b_the_capacity_reading_is_cached_two_seconds_apart_from_the_budget_cache():
    """TM-5B / D-5: two calls inside 2 s make one /status read; an aged cache reads again;
    the cache is its own object, with a 0.5 s fetch timeout and a 2 s life."""
    assert server._capacity_cache is not server._budget_cache
    assert (server.CAPACITY_TIMEOUT_S, server.CAPACITY_TTL_S) == (0.5, 2.0)
    with isolated("on") as d, tempfile.TemporaryDirectory() as tree:
        before = status_requests()
        call_digest(tree)
        call_digest(tree)
        assert status_requests() - before == 1, "the second call used the 2 s cache"
        server._capacity_cache["t"] -= 5.0
        call_digest(tree)
        assert status_requests() - before == 2, "an aged reading is fetched again"
        assert [r["footer_arm"] for r in rows(d)] == ["on", "on", "on"]


def tm_5b_reports_that_are_not_igorlm_calls_keep_the_plain_tag():
    """TM-5B: savings_report is tracked without a ledger row (it is not an IgorLM call), so
    it carries no arm to record: the plain tag, and the balancer is not asked."""
    with isolated("on") as d:
        before = status_requests()
        out = server.savings_report()
        assert status_requests() == before, "no row, so no capacity read"
        assert out.endswith("]") and sig.parse_footer(out) and sig.parse_footer_note(out) is None
        assert not rows(d), "a report adds no ledger row"


def tm_5b_a_process_that_does_not_serve_leaves_the_plain_tag_and_never_reads_the_balancer():
    """NFR-2: the footer is composed only by a process that serves (the __main__ block turns
    server._FOOTER_ENABLED on). A library import, a test or the doctor CLI keeps the plain tag
    and a row without footer fields (read as arm `off`), and asks no balancer anything."""
    assert server._FOOTER_ENABLED is False, "the import default"
    with isolated("on") as d, tempfile.TemporaryDirectory() as tree:
        server._FOOTER_ENABLED = False
        before = status_requests()
        out = call_digest(tree)
        (row,) = rows(d)
    assert out == f"{REPLY}\n[ms:{row['call_id']}]", out
    assert not any(k.startswith("footer_") for k in row), row
    assert status_requests() == before


TESTS = [tm_5b_auto_with_an_idle_engine_shows_the_counts_and_the_row_says_so,
         tm_5b_a_process_that_does_not_serve_leaves_the_plain_tag_and_never_reads_the_balancer,
         tm_5b_mode_on_speaks_when_nothing_is_spare_and_auto_stays_quiet,
         tm_5b_mode_off_is_todays_exact_answer_and_never_asks_the_balancer,
         tm_5b_an_unreachable_balancer_is_the_plain_tag_in_every_mode_and_quick,
         tm_5b_the_holdout_arm_gets_the_plain_tag_and_its_own_row,
         tm_5b_a_balancer_without_waiting_omits_it,
         tm_5b_the_capacity_reading_is_cached_two_seconds_apart_from_the_budget_cache,
         tm_5b_reports_that_are_not_igorlm_calls_keep_the_plain_tag]

if __name__ == "__main__":
    failed = 0
    for t in TESTS:
        try:
            t()
            print(f"PASS {t.__name__}")
        except Exception as e:
            failed += 1
            print(f"FAIL {t.__name__}: {type(e).__name__}: {e}")
    print(f"{len(TESTS) - failed}/{len(TESTS)} passed")
    BALANCER_HTTPD.shutdown()
    sys.exit(1 if failed else 0)
