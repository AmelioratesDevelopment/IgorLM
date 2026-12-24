#!/usr/bin/env python3
"""Tests for igorlm/ledger_stats.py (feature_performance_report Phase 3, Task 3.1, D-7).

The ledger aggregations the performance report needs live in ONE module, so the savings
windows stop disagreeing between the MCP tool, `igorlmctl savings` and the performance
report (D-7):

  * savings_windows (T-11, RT-05): today from local midnight, a rolling 7 days, all time;
    failed rows excluded; signed sums; `igorlmctl savings` prints the same windows,
  * per_tool (T-12): calls, failures, p50/p90 latency of ok calls only, the claim,
  * outages (T-13): runs of connection-class failures, inferred,
  * quality_signals (T-14), field_since (T-15),
  * the 30-day series the Performance tab's cards draw (feature_dashboard FR-60, T-100):
    per_tool_daily ({tool: [{day, calls, failed, claim}]}) and savings_daily ([{day, calls,
    tokens}]), oldest first, zero-filled, from the same rows.

Every fixture is a list of real ledger-shaped rows or a real temp ledger file. Nothing is
mocked. Hermetic: `igorlmctl savings` runs with HOME pointed at a temp tree.

Run: python3 tests/test_ledger_stats.py
"""
import datetime as dt
import json
import os
import subprocess
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from igorlm import ledger_stats as ls  # noqa: E402
sys.path.insert(0, os.path.join(ROOT, "tests"))
import ctl_fixture  # noqa: E402

TODAY = dt.date.today()


def at(days_ago, hh=12, mm=0):
    """Epoch seconds of a LOCAL time `days_ago` days before today."""
    return dt.datetime.combine(TODAY - dt.timedelta(days=days_ago), dt.time(hh, mm)).timestamp()


def row(ts, tool="digest", ok=True, avoided=0, ms=100, **extra):
    r = {"ts": ts, "tool": tool, "source_bytes": 1000, "prompt_tokens": 1,
         "completion_tokens": 1, "returned_chars": 10, "est_claude_tokens_avoided": avoided,
         "ms": ms, "note": "", "ok": ok}
    r.update(extra)
    return r


# ---- T-11: savings windows ----------------------------------------------------------------
def savings_rows():
    return [row(at(0, 0, 30), avoided=5), row(at(0, 11), avoided=100),
            row(at(0, 11, 30), ok=False, avoided=50),          # failed: saved nothing
            row(at(3), avoided=200), row(at(3, 13), avoided=-30),  # negative subtracts
            row(at(10), avoided=1000),
            {"ts": at(20), "tool": "digest", "est_claude_tokens_avoided": 7}]  # legacy, no ok


def t11_savings_windows_today_week_all_time_failures_excluded():
    today, week, alltime = ls.savings_windows(savings_rows(), at(0, 12))
    assert today == [2, 105], today
    assert week == [4, 275], week
    assert alltime == [6, 1282], alltime
    assert ls.savings_windows([], at(0, 12)) == ([0, 0], [0, 0], [0, 0])


# ---- T-12: per tool -------------------------------------------------------------------------
def t12_per_tool_latency_is_over_ok_calls_only():
    rows = [row(at(1), ms=m, avoided=10) for m in (500, 100, 400, 200, 300)]
    rows += [row(at(1), ok=False, ms=1, kind="HTTPError")]           # a fast failure
    rows += [row(at(1), tool="search", ms=50, avoided=-5)]
    out = ls.per_tool(rows)
    d = out["digest"]
    assert (d["calls"], d["failed"], d["fail_pct"]) == (6, 1, 16.7), d
    assert (d["p50_ms"], d["p90_ms"], d["claim"]) == (300, 500, 50), d
    s = out["search"]
    assert (s["calls"], s["failed"], s["p50_ms"], s["claim"]) == (1, 0, 50, -5), s
    assert ls.percentile([], 0.5) is None and ls.percentile([7], 0.9) == 7


# ---- T-13: outages ----------------------------------------------------------------------------
REFUSED = "HTTP 502: {\"error\": {\"message\": \"backend local failed: <urlopen error " \
          "[Errno 111] Connection refused>\"}}"


def oct17_rows():
    """Shaped like 2026-10-17: one RemoteDisconnected at 09:36, 17 refused connections on
    local 09:38-10:58, ok on local at 11:05."""
    rows = [row(at(2, 9, 36), ok=False, kind="RemoteDisconnected",
                detail="Remote end closed connection without response")]
    for i in range(17):
        mins = 9 * 60 + 38 + i * 5
        rows.append(row(at(2, mins // 60, mins % 60), ok=False, kind="HTTPError",
                        detail=REFUSED, engine="local"))
    rows.append(row(at(2, 11, 5), engine="local"))
    return rows


def t13_outage_windows_are_runs_of_connection_failures():
    w = ls.outages(oct17_rows())
    assert len(w) == 1, w
    w = w[0]
    assert (w["start"], w["end"], w["calls"]) == (at(2, 9, 36), at(2, 10, 58), 18), w
    assert (w["engines"], w["recovered_by"]) == (["local"], at(2, 11, 5)), w
    assert "refused" in w["signature"].lower() or "closed" in w["signature"].lower(), w
    lone = [row(at(1, 8), ok=False, kind="NotIndexed", detail="/x is not indexed by clew"),
            row(at(1, 8, 1), ok=False, kind="early_return", detail="IGORLM ERROR: no files")]
    assert ls.outages(lone) == [], "not connection failures"
    late = [dict(r, ts=r["ts"] + 6 * 3600) for r in oct17_rows()[:5]]
    assert len(ls.outages(oct17_rows()[:5] + late)) == 2, "two clusters 6 h apart"
    split = oct17_rows()[:4] + [row(at(2, 9, 50), engine="local")] + oct17_rows()[5:9]
    assert len(ls.outages(split)) == 2, "an ok row on the same engine splits the run"
    other = oct17_rows()[:4] + [row(at(2, 9, 50), engine="remote")] + oct17_rows()[5:9]
    assert len(ls.outages(other)) == 1, "an ok row on ANOTHER engine does not"


# ---- T-14: answer-quality signals ---------------------------------------------------------------
def t14_quality_signals_count_only_rows_that_carry_the_field():
    rows = [row(at(3), flags=["PARTIAL"], ev_cited=10, ev_unverified=1, finish_reason="length"),
            row(at(3), flags=[], ev_cited=5, ev_unverified=0, finish_reason="stop"),
            row(at(2), flags=["CUT_OFF", "PARTIAL"], finish_reason="stop"),
            row(at(2)),                                          # no field at all: excluded
            row(at(1), ok=False, kind="UngroundedAnswer", detail="answer cited files absent"),
            row(at(1), tool="search", flags=["TRUNCATED"])]
    q = ls.quality_signals(rows)
    assert q["flags"]["digest"] == {"n": 3, "shares": {"PARTIAL": 66.7, "CUT_OFF": 33.3}}, q
    assert q["flags"]["search"] == {"n": 1, "shares": {"TRUNCATED": 100.0}}, q
    assert (q["unverified"]["cited"], q["unverified"]["unverified"],
            q["unverified"]["pct"]) == (15, 1, 6.7), q["unverified"]
    assert (q["cut_off"]["n"], q["cut_off"]["length"], q["cut_off"]["pct"]) == (3, 1, 33.3), q
    assert q["ungrounded"] == 1, q
    assert ls.quality_signals([row(at(1))])["unverified"]["pct"] is None, "never a 0 from absence"


# ---- T-15: since-dates ------------------------------------------------------------------------------
def t15_field_since_is_the_first_local_day_carrying_the_field():
    rows = [row(at(9)), row(at(5, 23, 59), engine="local"), row(at(4, 0, 1), engine=None),
            row(at(2), engine="remote")]
    assert ls.field_since(rows, "engine") == (TODAY - dt.timedelta(days=5)).isoformat()
    assert ls.field_since(rows, "mode") is None
    assert ls.field_since([], "ok") is None


def comparable_days_count_from_coverage_through_today():
    assert ls.comparable_days("2026-09-12", dt.date(2026, 10, 19)) == 38
    assert ls.comparable_days(None, dt.date(2026, 10, 19)) is None
    assert ls.comparable_days("2026-10-20", dt.date(2026, 10, 19)) == 1, "never below one day"


def read_rows_skips_garbage_and_raises_on_a_directory():
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "ledger.jsonl")
        assert ls.read_rows(p) == [], "no ledger yet"
        with open(p, "w") as f:
            f.write(json.dumps(row(1.0)) + "\n\nnot json\n[1]\n" + json.dumps(row(2.0)) + "\n")
        assert [r["ts"] for r in ls.read_rows(p)] == [1.0, 2.0]
        try:
            ls.read_rows(d)
        except IsADirectoryError:
            pass
        else:
            raise AssertionError("a directory is an error the report must show")


# ---- RT-05: one implementation, the same windows in `igorlmctl savings` -------------------------
def rt05_igorlmctl_savings_prints_the_shared_windows():
    now = time.time()
    rows = [row(now - 60, avoided=100), row(now - 50, ok=False, avoided=999, kind="HTTPError"),
            row(now - 3 * 86400, tool="search", avoided=40), row(now - 30 * 86400, avoided=7)]
    today, week, alltime = ls.savings_windows(rows, now)
    assert (today, week, alltime) == ([1, 100], [2, 140], [3, 147]), "failed calls excluded"
    with tempfile.TemporaryDirectory() as home:
        state = os.path.join(home, ".local", "state", "igorlm")
        os.makedirs(state)
        with open(os.path.join(state, "ledger.jsonl"), "w") as f:
            f.write("".join(json.dumps(r) + "\n" for r in rows))
        env = {k: v for k, v in os.environ.items() if not k.startswith("IGORLM_")}
        r = subprocess.run(ctl_fixture.argv(ROOT, "savings"), capture_output=True, text=True,
                           encoding="utf-8", timeout=60,
                           env=dict(env, HOME=home, USERPROFILE=home))
    assert r.returncode == 0, r.stderr
    out = r.stdout
    assert "IgorLM ledger — 4 calls" in out, out
    assert f"  {'today':16} {1:>5} calls  {'':>19} ~{100:>10,} tokens avoided" in out, out
    assert f"  {'last 7 days':16} {2:>5} calls  {'':>19} ~{140:>10,} tokens avoided" in out, out
    assert f"  {'ALL-TIME':16} {3:>5} calls  {'':>19} ~{147:>10,} tokens avoided" in out, out
    assert f"  {'digest':16} {3:>5} calls" in out, "per-tool lines keep today's format"


# ---- T-100 (feature_dashboard FR-60): the 30-day series ---------------------------------------
def series_rows():
    """Staged rows: today, 3 and 29 days ago (inside 30 local days), 30 days ago (outside),
    a failure, a negative claim, a legacy row without "ok" and one without a usable ts."""
    return [row(at(0, 9), avoided=100), row(at(0, 10), tool="search", avoided=40),
            row(at(0, 11), ok=False, avoided=999, kind="HTTPError"),   # failed: no claim
            row(at(3), avoided=200), row(at(3, 13), avoided=-30),      # signed sums
            row(at(29, 1), tool="search", avoided=7),                  # the oldest slot
            row(at(30, 23), avoided=5000),                             # one day too old
            {"ts": at(3, 14), "tool": "digest", "est_claude_tokens_avoided": 11},  # legacy
            {"ts": "junk", "tool": "digest", "est_claude_tokens_avoided": 13}]


def days_back(n):
    return [(TODAY - dt.timedelta(days=n - 1 - i)).isoformat() for i in range(n)]


def t100_per_tool_daily_is_30_zero_filled_days_per_tool_oldest_first():
    out = ls.per_tool_daily(series_rows(), 30, TODAY)
    assert set(out) == {"digest", "search"}, sorted(out)
    for tool, series in out.items():
        assert [d["day"] for d in series] == days_back(30), (tool, series[:2])
        assert all(set(d) == {"day", "calls", "failed", "claim"} for d in series), series[0]
    digest = {d["day"]: d for d in out["digest"]}
    assert digest[TODAY.isoformat()] == {"day": TODAY.isoformat(), "calls": 2, "failed": 1,
                                         "claim": 100}, digest[TODAY.isoformat()]
    three = (TODAY - dt.timedelta(days=3)).isoformat()
    assert (digest[three]["calls"], digest[three]["failed"], digest[three]["claim"]) == \
        (3, 0, 181), digest[three]
    assert sum(d["calls"] for d in out["digest"]) == 5, "day 30 and the junk ts are outside"
    search = out["search"]
    assert search[0] == {"day": days_back(30)[0], "calls": 1, "failed": 0, "claim": 7}
    assert search[-1]["calls"] == 1 and search[-1]["claim"] == 40, search[-1]
    assert sum(d["calls"] for d in search) == 2, search
    zero = [d for d in out["digest"] if d["day"] not in (TODAY.isoformat(), three)]
    assert all((d["calls"], d["failed"], d["claim"]) == (0, 0, 0) for d in zero), zero[:3]
    assert ls.per_tool_daily([], 30, TODAY) == {}, "no rows: no tools"
    assert ls.per_tool_daily([row(at(31))], 30, TODAY) == {}, "a tool seen only before"


def t100_savings_daily_is_30_zero_filled_days_of_ok_calls():
    out = ls.savings_daily(series_rows(), 30, TODAY)
    assert len(out) == 30 and [d["day"] for d in out] == days_back(30), out[:2]
    assert all(set(d) == {"day", "calls", "tokens"} for d in out), out[0]
    by = {d["day"]: d for d in out}
    assert by[TODAY.isoformat()] == {"day": TODAY.isoformat(), "calls": 2, "tokens": 140}
    three = (TODAY - dt.timedelta(days=3)).isoformat()
    assert by[three] == {"day": three, "calls": 3, "tokens": 181}, by[three]
    assert out[0] == {"day": days_back(30)[0], "calls": 1, "tokens": 7}, out[0]
    assert sum(d["calls"] for d in out) == 6 and sum(d["tokens"] for d in out) == 328
    empty = ls.savings_daily([], 30, TODAY)
    assert len(empty) == 30 and all(d["calls"] == d["tokens"] == 0 for d in empty)
    assert ls.PERF_SERIES_DAYS == 30, "the cards' series cover 30 days"


def t100_the_daily_series_agree_with_the_failure_rate_days():
    """One rule for "the last N local days": the daily failure rate's days are the same."""
    rows = series_rows()
    rate = ls.daily_failure_rate(rows, 30, TODAY)
    assert [d["day"] for d in rate] == days_back(30)
    calls = [sum(s[i]["calls"] for s in ls.per_tool_daily(rows, 30, TODAY).values())
             for i in range(30)]
    assert calls == [d["calls"] for d in rate], (calls, rate)


TESTS = [t11_savings_windows_today_week_all_time_failures_excluded,
         t12_per_tool_latency_is_over_ok_calls_only,
         t13_outage_windows_are_runs_of_connection_failures,
         t14_quality_signals_count_only_rows_that_carry_the_field,
         t15_field_since_is_the_first_local_day_carrying_the_field,
         comparable_days_count_from_coverage_through_today,
         read_rows_skips_garbage_and_raises_on_a_directory,
         rt05_igorlmctl_savings_prints_the_shared_windows,
         t100_per_tool_daily_is_30_zero_filled_days_per_tool_oldest_first,
         t100_savings_daily_is_30_zero_filled_days_of_ok_calls,
         t100_the_daily_series_agree_with_the_failure_rate_days]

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
