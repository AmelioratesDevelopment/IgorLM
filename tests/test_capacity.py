#!/usr/bin/env python3
"""Tests for igorlm/capacity.py — the capacity footer's pure policy.

feature_offset_gaps_phase5. Every IgorLM answer may end with `[ms:<id> · k of n engines
idle · w waiting]`: counts only, no instruction, never an engine name. This module is the
policy, with no network: snapshot() reads the balancer's /status dict, note() writes the
counts, should_show() applies the mode (off, on, auto), decide() adds the A/B arm (a
30-minute time bucket, 30% holdout) and returns the note and the ledger row's footer_*
fields, and the mode itself is a Setting (state file, IGORLM_FOOTER, default auto) with a
small command line for `igorlmctl footer`. Pinned (T-06, EC-02, EC-04, T-07's footer half):

  * snapshot on 0, 1 and 2 engines, a missing `waiting`, an unhealthy and a busy engine,
  * unusable payloads are unknown: `auto` never shows, `on` says `0 of 0 engines idle`,
  * the note names no engine and fits 80 characters inside the bracket at any engine count,
  * the mode's precedence, its refusal of garbage, its CLI,
  * decide(): off and a failed fetch give a plain tag and arm `off`; a mode that says "show"
    is arm `on` (shown) or `holdout` (withheld), a mode that says "stay quiet" is arm `off`.

Real temp dirs; the balancer's payload is a literal dict. Nothing is mocked. Stdlib only.

Run: python3 tests/test_capacity.py
"""
import contextlib
import io
import os
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from igorlm import answer_signals as sig  # noqa: E402
from igorlm import capacity as cap  # noqa: E402

T0 = 1_800_000_000.0


def engine(name="local", limit=1, inflight=0, healthy=True, **kw):
    return dict({"name": name, "limit": limit, "inflight": inflight, "healthy": healthy,
                 "context_budget": 172032}, **kw)


def status(*engines, waiting=0):
    out = {"backends": list(engines)}
    if waiting is not None:
        out["waiting"] = waiting
    return out


def t_06a_snapshot_counts_idle_engines_of_n_and_the_queue():
    two = cap.snapshot(status(engine("local"), engine("remote"), waiting=0))
    assert tuple(two) == (2, 2, 0) and two.known, two
    busy = cap.snapshot(status(engine("local", inflight=1), engine("remote"), waiting=2))
    assert tuple(busy) == (1, 2, 2), busy
    full = cap.snapshot(status(engine("local", inflight=1), engine("remote", inflight=1),
                               waiting=4))
    assert tuple(full) == (0, 2, 4), full
    one = cap.snapshot(status(engine("local"), waiting=0))
    assert tuple(one) == (1, 1, 0), one
    assert cap.snapshot(status(engine("local"), engine("remote"), waiting=None)).waiting is None


def t_06b_an_unhealthy_engine_is_counted_but_not_idle_and_spare_slots_are_idle():
    c = cap.snapshot(status(engine("local"), engine("remote", healthy=False), waiting=0))
    assert tuple(c) == (1, 2, 0), c
    wide = cap.snapshot(status(engine("local", limit=2, inflight=1)))
    assert (wide.idle, wide.total) == (1, 1), "a slot is free: spare capacity counts as idle"
    full = cap.snapshot(status(engine("local", limit=2, inflight=2)))
    assert (full.idle, full.total) == (0, 1), full
    bare = cap.snapshot({"backends": [{"limit": 1}]})
    assert (bare.idle, bare.total) == (1, 1), "a missing inflight/healthy reads as idle/healthy"
    off = cap.snapshot(status(engine("local"), engine("ghost", limit=0)))
    assert (off.idle, off.total) == (1, 1), "an engine with no slots is not an engine"


def rt_c2_an_unreachable_engine_is_not_idle():
    """RT-C2 (bug_dashboard_followups FR-C2): during an LM Studio outage both rows read
    healthy (no failed call in 30 s); the balancer's `reachable: false` now keeps an engine
    out of the idle count, so the footer says the true k."""
    c = cap.snapshot({"backends": [
        {"name": "a", "limit": 1, "inflight": 0, "healthy": True, "reachable": False},
        {"name": "b", "limit": 1, "inflight": 0, "healthy": True, "reachable": True}]})
    assert c == cap.Capacity(idle=1, total=2), c
    assert cap.note(c) == "1 of 2 engines idle", cap.note(c)


def rt_c4_no_reachable_key_or_null_counts_as_before():
    """RT-C4 (FR-C4): an older balancer (no `reachable`) and an unknown reading (null) read
    exactly as before."""
    for extra in ({}, {"reachable": None}):
        c = cap.snapshot(status(engine("local", **extra), engine("remote", **extra), waiting=0))
        assert tuple(c) == (2, 2, 0), (extra, c)
        down = cap.snapshot(status(engine("local", healthy=False, **extra), engine("r", **extra)))
        assert (down.idle, down.total) == (1, 2), (extra, down)


def t_06c_note_is_counts_only_and_omits_waiting_when_unknown():
    assert cap.note(cap.Capacity(1, 2, 0)) == "1 of 2 engines idle · 0 waiting"
    assert cap.note(cap.Capacity(0, 2, 3)) == "0 of 2 engines idle · 3 waiting"
    assert cap.note(cap.Capacity(1, 1, None)) == "1 of 1 engines idle"
    assert cap.note(cap.Capacity(0, 0, None)) == "0 of 0 engines idle"
    c = cap.snapshot(status(engine("local-secret-name"), engine("remote-secret-name")))
    assert "secret" not in cap.note(c) and "local" not in cap.note(c), "never an engine name"


def t_06d_should_show_by_mode():
    idle, busy_q, busy_empty = (cap.Capacity(1, 2, 0), cap.Capacity(0, 2, 3),
                                cap.Capacity(0, 2, 0))
    no_q = cap.Capacity(0, 2, None)
    assert [cap.should_show("off", c) for c in (idle, busy_q, busy_empty, no_q)] == [False] * 4
    assert [cap.should_show("on", c) for c in (idle, busy_q, busy_empty, no_q)] == [True] * 4
    assert [cap.should_show("auto", c) for c in (idle, busy_q, busy_empty, no_q)] == [
        True, False, True, False], "auto: an idle engine, or an empty queue"
    assert cap.should_show("auto", cap.Capacity(1, 2, None)) is True


def ec_02_unusable_payloads_are_unknown_auto_is_quiet_and_on_says_zero_of_zero():
    for payload in (None, {}, [], "junk", 7, {"backends": []}, {"backends": "x"},
                    {"backends": [None, 3, "x"]}, {"backends": [engine(limit=0)], "waiting": 2},
                    {"backends": [{"limit": "many"}]}, {"backends": [{"limit": True}]}):
        c = cap.snapshot(payload)
        assert (tuple(c), c.known) == ((0, 0, None), False), (payload, c)
        assert cap.should_show("auto", c) is False and cap.should_show("off", c) is False
        assert cap.should_show("on", c) is True and cap.note(c) == "0 of 0 engines idle"
    c = cap.snapshot(status(engine(), waiting=-1))
    assert c.waiting is None, "a negative or non-integer queue is unknown"
    assert cap.snapshot(status(engine(), waiting="3")).waiting is None
    assert cap.snapshot(status(engine(), waiting=True)).waiting is None


def ec_04_the_note_fits_80_characters_at_any_engine_count():
    for n in (1, 2, 3, 12, 500):
        engines = [engine(f"e{k}", inflight=k % 2) for k in range(n)]
        c = cap.snapshot(status(*engines, waiting=10 ** 6))
        text = sig.format_footer("0123456789ab", cap.note(c))
        inside = text[1:-1]
        assert len(inside) <= 80 and text.startswith("[ms:0123456789ab"), (n, len(inside), text)
        assert sig.parse_footer("x\n" + text) == "0123456789ab"
    worst = cap.Capacity(10 ** 9, 10 ** 9, 10 ** 9)
    assert len(cap.note(worst)) <= cap.NOTE_MAX, cap.note(worst)
    assert len(sig.format_footer("0123456789ab", cap.note(worst))) - 2 <= 80
    clipped = cap.note(cap.Capacity(10 ** 40, 10 ** 40, 10 ** 40))
    assert len(clipped) <= cap.NOTE_MAX and "engines idle" in clipped, clipped


def t_07a_the_footer_mode_is_a_setting_file_then_env_then_auto():
    assert cap.MODES == ("off", "on", "auto") and cap.DEFAULT_MODE == "auto"
    with tempfile.TemporaryDirectory() as state:
        s = cap.mode_setting(state)
        assert s.read(env={}) == ("auto", "")
        assert s.read(env={"IGORLM_FOOTER": "on"}) == ("on", "")
        s.write("off")
        assert open(os.path.join(state, "footer")).read() == "off\n"
        assert cap.footer_mode(state, env={"IGORLM_FOOTER": "on"}) == "off"
        with open(os.path.join(state, "footer"), "w") as f:
            f.write("loud\n")
        value, note = s.read(env={})
        assert value == "auto" and "loud" in note and "using auto" in note, (value, note)
        assert cap.footer_mode(state, env={}) == "auto", "garbage never raises"
        try:
            s.write("loud")
            raise AssertionError("an unknown mode must be refused")
        except ValueError:
            pass


def _cli(*argv, state):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = cap.main(list(argv), state=state)
    return code, out.getvalue(), err.getvalue()


def t_07b_the_footer_cli_shows_lists_and_sets_the_mode():
    """`igorlmctl footer [MODE]`: no argument lists the modes with the current one marked;
    a mode name sets it (no restart: the daemon reads the file per answer); `get` prints just
    the mode; an unknown mode is refused (exit 2) and writes nothing."""
    with tempfile.TemporaryDirectory() as state:
        code, out, _ = _cli(state=state)
        assert code == 0 and "* auto" in out and "  on" in out and "  off" in out, out
        assert "counts only" in out, out
        assert _cli("get", state=state)[1].strip() == "auto"
        code, out, _ = _cli("on", state=state)
        assert code == 0 and cap.footer_mode(state, env={}) == "on" and "on" in out, out
        assert _cli("get", state=state)[1].strip() == "on"
        assert "* on" in _cli("list", state=state)[1]
        code, _, err = _cli("loud", state=state)
        assert code == 2 and "loud" in err and cap.footer_mode(state, env={}) == "on", err
        assert _cli("on", "off", state=state)[0] == 2


def t_06e_decide_off_and_a_failed_fetch_are_a_plain_tag_and_arm_off():
    with tempfile.TemporaryDirectory() as d:
        env = {"IGORLM_FOOTER_HOLDOUT": "0"}
        good = cap.Capacity(1, 2, 0)
        note, fields = cap.decide("off", good, d, now=T0, env=env)
        assert (note, fields) == (None, {"footer_arm": "off", "footer_shown": False})
        note, fields = cap.decide("on", None, d, now=T0, env=env)
        assert (note, fields) == (None, {"footer_arm": "off", "footer_shown": False}), \
            "the balancer did not answer: the plain tag, whatever the mode"
        assert not os.listdir(d), "no window is stamped by a call the A/B does not cover"


def t_06f_decide_a_mode_that_says_show_is_on_or_holdout_and_records_the_counts():
    with tempfile.TemporaryDirectory() as d:
        env = {"IGORLM_FOOTER_HOLDOUT": "0"}
        c = cap.Capacity(1, 2, 0)
        note, fields = cap.decide("auto", c, d, now=T0, env=env)
        assert note == "1 of 2 engines idle · 0 waiting", note
        assert fields == {"footer_arm": "on", "footer_shown": True, "footer_idle": 1,
                          "footer_total": 2, "footer_waiting": 0}, fields
        env = {"IGORLM_FOOTER_HOLDOUT": "1"}
        note, fields = cap.decide("on", c, d, now=T0 + 5, env=env)
        assert note is None and fields["footer_arm"] == "holdout", (note, fields)
        assert fields["footer_shown"] is False and fields["footer_idle"] == 1, fields
        note, fields = cap.decide("auto", cap.Capacity(0, 2, 3), d, now=T0 + 6, env=env)
        assert note is None and fields["footer_arm"] == "off" and fields["footer_shown"] is False
        assert (fields["footer_idle"], fields["footer_total"], fields["footer_waiting"]) == (
            0, 2, 3), "auto stayed quiet, and the row still says what the balancer reported"
        note, fields = cap.decide("on", cap.Capacity(1, 1, None), d, now=T0 + 7,
                                  env={"IGORLM_FOOTER_HOLDOUT": "0"})
        assert note == "1 of 1 engines idle" and "footer_waiting" not in fields, (note, fields)


def t_06g_decide_arms_by_time_bucket_and_closes_with_the_window():
    """Arms are the 30-minute bucket's, not the call's: every call in one bucket gets one arm,
    about 30% of buckets are held out by default, and after the 14 days every call is `on`."""
    with tempfile.TemporaryDirectory() as d:
        c = cap.Capacity(1, 2, 0)
        arms = []
        for k in range(600):
            start = T0 + k * cap.BUCKET_S
            first = cap.decide("on", c, d, now=start, env={})[1]["footer_arm"]
            assert {cap.decide("on", c, d, now=start + dt, env={})[1]["footer_arm"]
                    for dt in (1, 900, cap.BUCKET_S - 1)} == {first}, k
            arms.append(first)
        assert set(arms) == {"on", "holdout"} and 0.2 <= arms.count("holdout") / 600 <= 0.4
        after = T0 + 14 * 86400 + 1
        assert {cap.decide("on", c, d, now=after + k * cap.BUCKET_S, env={})[1]["footer_arm"]
                for k in range(50)} == {"on"}, "the window closed by itself"


TESTS = [t_06a_snapshot_counts_idle_engines_of_n_and_the_queue,
         t_06b_an_unhealthy_engine_is_counted_but_not_idle_and_spare_slots_are_idle,
         t_06c_note_is_counts_only_and_omits_waiting_when_unknown, t_06d_should_show_by_mode,
         ec_02_unusable_payloads_are_unknown_auto_is_quiet_and_on_says_zero_of_zero,
         ec_04_the_note_fits_80_characters_at_any_engine_count,
         t_07a_the_footer_mode_is_a_setting_file_then_env_then_auto,
         t_07b_the_footer_cli_shows_lists_and_sets_the_mode,
         t_06e_decide_off_and_a_failed_fetch_are_a_plain_tag_and_arm_off,
         t_06f_decide_a_mode_that_says_show_is_on_or_holdout_and_records_the_counts,
         t_06g_decide_arms_by_time_bucket_and_closes_with_the_window,
         rt_c2_an_unreachable_engine_is_not_idle,
         rt_c4_no_reachable_key_or_null_counts_as_before]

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
    sys.exit(1 if failed else 0)
