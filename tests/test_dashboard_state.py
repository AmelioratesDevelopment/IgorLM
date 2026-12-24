#!/usr/bin/env python3
"""Tests for igorlm/dashboard_state.py: the Home and Performance payloads (feature_dashboard
Task 1.3; FR-1, FR-2, FR-3, FR-6, FR-14, FR-15, NFR-2).

The builders are pure functions over plain fact dicts (`home(facts)`, `performance(report,
job)`), so most rules are checked on fixture facts. The fact gatherers are checked against
staged real state: a staged backends.toml and models.json, a staged footer file, a staged
ledger, a staged stamped report and a staged pair of git repositories (an "origin" and a
clone tracking it; no network is touched).

  * T-08 report facts: built_at and age_s; code_current follows code_fingerprint(); an
    unstamped file (a progress page) or a missing one is "no report"
  * T-11 home(): every card's fields; the balancer down is engines.balancer == "down"
  * T-12 the routing block: a saved list shows its summary and no modes, else the mode and
    each unavailable mode's reason
  * T-13 the footer block lists capacity.MODES and the staged footer mode
  * T-14 savings equal ledger_stats.savings_windows; a missing ledger is [0, 0] twice
  * T-15 a view-only host's setup block carries its note, is not ready, has no action field
  * T-16 freshness: boot commit != HEAD is stale, a dirty tree is flagged, ahead/behind come
    from a staged upstream, and "N updates available: run `igorlmctl update`" (U-1)
  * T-83 (Phase 8 FR-43) savings carry "series": the last 14 local days, oldest first, gaps
    zero-filled, from the same cached read (a missing or unreadable ledger: 14 zero days)
  * T-17 the savings cache re-reads only when the ledger's size or mtime changes (on a staged
    200k-row ledger), and a warm gather + home() takes at most 300 ms
  * Phase 2 M1: before this process built a checklist, Home's setup is the summary file's
    (setup_check.read_summary(), the file every checklist build writes), marked cached with its
    time; gather_home() reads it only then, and never runs the checklist or discovery
  * T-65 (FR-23) the start-at-login block: available only for a unit-managed daemon whose units
    could be read, with the reason otherwise (a system with no service manager IgorLM
    drives: "unsupported"); an unmanaged daemon's reason names the host's service manager
    (systemd, or Task Scheduler on Windows)

bug_update_fetch_failure (RT-8, RT-9): a failed fetch's reason is git's first meaningful stderr
line, by ONE rule (igorlm/checkout.py failure_reason) that the dashboard
(dashboard_state.git_failure_reason()) and `igorlmctl update` / `version --fetch` both print by:
the same real failures (a missing origin, ssh refused on loopback port 1, a partial fetch) are
put to the dashboard's fetch and to the real command, and the two reasons are compared; a failed fetch (FETCH_HEAD truncated to 0 bytes) is not reported as a fetch
by fetched_at(), and last_fetch_failed() says it failed.

MOCKING (RULE 5): none. Every gatherer reads real staged files or a real closed port.
Hermetic: importing tests/test_setup_check.py (for its setup fixtures) stages HOME, the
backends, models and mode files, and closed engine and balancer URLs before any igorlm
import; nothing here reads ~/.local/state, ~/.config/igorlm or ~/.claude, or runs `lms`.

The same on Linux and on Windows. What the fixtures do for that:
  * the staged HOME is the home on both (Windows reads USERPROFILE, so both name it);
  * git looks for a repository no higher than this suite's directory (GIT_CEILING_DIRECTORIES):
    "a directory that is no repository" is then true wherever the temp directory lies, also
    under a home directory that is itself a checkout;
  * a staged repository is removed with its read-only object files (remove_tree);
  * the fetch that hangs runs a stand-in transport written in Python, started by git's own
    ext:: transport, and what is left running is read through igorlm.hostos.procs;
  * `igorlmctl` runs through this system's launcher (tests/ctl_fixture.py).

Run: python3 tests/test_dashboard_state.py
"""
import datetime
import json
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))
import test_setup_check as fx  # noqa: E402  (stages the hermetic world first)
import ctl_fixture  # noqa: E402

os.environ["USERPROFILE"] = os.environ["HOME"]     # the staged home is the home on Windows too

from igorlm import backends  # noqa: E402
from igorlm import capacity  # noqa: E402
from igorlm import checkout  # noqa: E402
from igorlm import ledger_stats  # noqa: E402
from igorlm import model_select  # noqa: E402
from igorlm import perf_render  # noqa: E402
from igorlm import performance as perf  # noqa: E402
from igorlm import routing_mode  # noqa: E402
from igorlm import service_control  # noqa: E402
from igorlm.hostos import procs as hostprocs  # noqa: E402
try:
    from igorlm import dashboard_state as ds  # noqa: E402
except ImportError as _exc:                    # the red phase: every test fails on its own
    print(f"dashboard_state not importable: {_exc}")
    ds = None

st = fx.st
SAFE = tempfile.mkdtemp(prefix="igorlm-dash-state-test-")
# git stops looking for a repository at SAFE: a directory in it with no .git is no repository,
# whatever lies above the temp directory (a home directory that is a checkout, for one).
os.environ["GIT_CEILING_DIRECTORIES"] = SAFE
HOME = os.environ["HOME"]
STATE = os.path.join(HOME, ".local", "state", "igorlm")
GIT = ["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid",
       "-c", "commit.gpgsign=false", "-c", "init.defaultBranch=main"]
HOME_KEYS = {"boot_id", "daemon", "freshness", "engines", "setup", "routing", "footer",
             "savings", "job"}


def write(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    return path


def remove_tree(path):
    """Remove the directory `path` with everything in it; nothing when it is not there. git
    writes its object files read-only, and Windows does not delete a read-only file: each is
    made writable first (shutil.rmtree alone leaves a staged repository half removed there)."""
    def writable_then(function, target, _error):
        os.chmod(target, stat.S_IWRITE)
        function(target)
    handler = {"onexc": writable_then} if sys.version_info >= (3, 12) else \
        {"onerror": writable_then}
    if os.path.lexists(path):
        shutil.rmtree(path, **handler)


def status(*rows, waiting=None):
    """A balancer /status payload with `rows` as its backends."""
    return {"waiting": waiting, "backends": list(rows), "policies": {}}


def row(name, inflight=0, limit=1, healthy=True, location="local", **extra):
    return dict({"name": name, "model": name + "-model", "limit": limit, "inflight": inflight,
                 "healthy": healthy, "location": location, "context_budget": 8192}, **extra)


# dashboard_api.install_advice()'s shape (bug_release_install_fresh_findings FR-15): a real value,
# so T-11 proves _daemon() passes it through rather than None comparing equal to None.
ADVICE = {"release_root": "/a/current", "release_versions": "/a/versions",
          "release": "/a/current/install.sh --refresh --force", "noun": "install"}


def facts(**over):
    """A full fact dict for home(), as gather_home() returns it; `over` replaces keys."""
    base = {
        "now": 1_000_100.0, "boot_id": "b-1",
        "daemon": {"pid": 4242, "repo": "/r", "commit": "abc1234", "started": 1_000_000.0,
                   "managed": True, "managed_reason": None, "advice": ADVICE},
        "freshness": {"boot_commit": "abc1234", "head": "abc1234", "dirty": False,
                      "ahead": 0, "behind": 0, "upstream": "origin/main"},
        "status": status(row("local", inflight=1), row("remote", location="link:9f"),
                         waiting=0),
        "setup": None,
        "routing": {"source": "migrated", "mode": "local-first", "note": None,
                    "available": {m: m in ("local-first", "local-only")
                                  for m in routing_mode.MODES},
                    "reasons": {m: "needs [engine.remote]" for m in routing_mode.MODES
                                if m not in ("local-first", "local-only")},
                    "summary": None},
        "footer": {"mode": "auto"},
        "savings": {"today": [2, 300], "alltime": [9, 5000]},
        "job": {"id": "j", "state": "idle"},
    }
    base.update(over)
    return base


def ledger_row(ts, saved=1000, ok=True):
    return {"ts": ts, "tool": "digest", "source_bytes": 4000, "prompt_tokens": 10,
            "completion_tokens": 5, "returned_chars": 40, "est_claude_tokens_avoided": saved,
            "ms": 2000, "note": "", "ok": ok, "engine": "local", "flags": []}


def git(repo, *args):
    r = subprocess.run(GIT + ["-C", repo, *args], capture_output=True, text=True,
                       encoding="utf-8", timeout=30)
    assert r.returncode == 0, (args, r.stderr)
    return r.stdout.strip()


def commit(repo, name, text="x\n", subject=None):
    write(os.path.join(repo, name), text)
    git(repo, "add", name)
    git(repo, "commit", "-q", "-m", subject or name)
    return git(repo, "rev-parse", "--short", "HEAD")


# ---- T-08: the report facts -----------------------------------------------------------------
def t08_a_stamped_report_gives_built_at_age_and_code_current():
    path = os.path.join(SAFE, "r1", "performance-report.html")
    write(path, "<html><body>r\n" + perf.stamp_for(30, perf.code_fingerprint())
          + "\n</body></html>\n")
    then = time.time() - 600
    os.utime(path, (then, then))
    got = ds.performance(ds.report_facts(path), None)
    rep = got["report"]
    assert rep["exists"] is True and rep["days"] == 30 and rep["code_current"] is True, rep
    assert abs(rep["built_at"] - then) < 1 and 595 < rep["age_s"] < 700, rep
    assert rep["text"].startswith("built ") and "(10 min ago)" in rep["text"], rep
    assert "window 30 days" in rep["text"], rep
    assert got["job"] is None


def t08_code_current_follows_the_fingerprint():
    path = os.path.join(SAFE, "r2", "performance-report.html")
    write(path, "<html><body>r\n" + perf.stamp_for(None, "0" * 40) + "\n</body></html>\n")
    rep = ds.performance(ds.report_facts(path), None)["report"]
    assert rep["exists"] is True and rep["days"] == "all" and rep["code_current"] is False, rep
    assert "window all time" in rep["text"], rep
    assert "the code changed since this build" in rep["text"], rep


def t08_a_progress_page_or_no_file_is_no_report():
    path = os.path.join(SAFE, "r3", "performance-report.html")
    write(path, perf_render.progress_page([("check the indexes", "running")], 1.0, None, None))
    for p in (path, os.path.join(SAFE, "r3", "missing.html")):
        rep = ds.performance(ds.report_facts(p), None)["report"]
        assert rep["exists"] is False and rep["built_at"] is None, (p, rep)
        assert rep["text"] == ds.NO_REPORT_TEXT == "No report yet. Press Refresh", rep
        assert ds.report_facts(p)["fingerprint"] is None, \
            "no stamp: the code fingerprint is not computed (evaluator M4)"


def t08_the_default_report_is_the_one_igorlmctl_performance_writes():
    assert ds.report_path() == os.path.join(STATE, "performance-report.html")


def t08_the_job_is_carried_with_a_line_for_each_state():
    rep = ds.report_facts(os.path.join(SAFE, "none.html"))
    lines = {}
    for state, extra in (("idle", {}), ("running", {"step": 2, "steps": 6, "label": "x y"}),
                         ("done", {}), ("failed", {"message": "boom"}),
                         ("timed_out", {"message": "The report was still running"}),
                         ("busy", {"message": "another performance run is in progress"}),
                         ("interrupted", {"message": "m"})):
        job = dict({"id": "j", "state": state}, **extra)
        got = ds.performance(rep, job)["job"]
        assert {k: got[k] for k in job} == job, got
        lines[state] = got["text"]
    assert lines["idle"] is None and lines["running"] == "building: step 2 of 6, x y", lines
    assert lines["failed"] == "the build failed: boom", lines
    assert lines["timed_out"] == "The report was still running", lines
    assert lines["busy"] == ("another build is running: this tab shows its report when it "
                             "is done"), lines
    assert lines["interrupted"] == "m" and lines["done"] is None, lines


# ---- T-11: home() ---------------------------------------------------------------------------
def t11_home_has_every_card():
    got = ds.home(facts())
    assert set(got) == HOME_KEYS, sorted(got)
    assert got["boot_id"] == "b-1"
    assert got["daemon"] == {"pid": 4242, "repo": "/r", "commit": "abc1234",
                             "started": 1_000_000.0, "uptime_s": 100.0, "managed": True,
                             "managed_reason": None, "advice": ADVICE}, got["daemon"]
    eng = got["engines"]
    assert (eng["balancer"], eng["total"], eng["idle"], eng["waiting"], eng["answering"]) == \
        ("up", 2, 1, 0, 2), eng
    assert eng["line"] == "2 of 2 engines answering, 1 idle · 0 waiting", eng
    assert [r["name"] for r in eng["rows"]] == ["local", "remote"], eng
    assert set(eng["rows"][0]) == {"name", "model", "healthy", "inflight", "limit",
                                   "location", "reachable", "reach_age_s"}, eng["rows"][0]
    assert got["savings"] == {"today": [2, 300], "alltime": [9, 5000]}
    assert got["job"] == {"id": "j", "state": "idle"}
    assert got["setup"] is None
    json.dumps(got)                                     # plain JSON data


def t11_an_unhealthy_engine_is_not_answering():
    got = ds.home(facts(status=status(row("local", healthy=False), row("r"), waiting=3)))
    eng = got["engines"]
    assert (eng["answering"], eng["idle"], eng["waiting"]) == (1, 1, 3), eng
    assert eng["line"] == "1 of 2 engines answering, 1 idle · 3 waiting", eng


def rt_c3_an_unreachable_engine_is_not_answering_and_an_old_check_says_its_age():
    """RT-C3 (bug_dashboard_followups FR-C3, D-C2): `reachable: false` is not answering (and
    not idle); when the oldest reading is over 10 s old the line says how old."""
    both = status(row("a", reachable=False, reach_age_s=2.0),
                  row("b", reachable=True, reach_age_s=1.5))
    eng = ds.home(facts(status=both))["engines"]
    assert (eng["answering"], eng["idle"], eng["total"]) == (1, 1, 2), eng
    assert eng["line"] == "1 of 2 engines answering, 1 idle", eng
    assert eng["rows"][0]["reachable"] is False and eng["rows"][0]["reach_age_s"] == 2.0, eng
    old = status(row("a", reachable=False, reach_age_s=25), row("b", reachable=True,
                                                                 reach_age_s=3), waiting=0)
    eng = ds.home(facts(status=old))["engines"]
    assert eng["line"].startswith("1 of 2 engines answering"), eng
    assert eng["line"].endswith(" (checked 25s ago)"), eng
    at_ten = status(row("a", reachable=True, reach_age_s=10.0))
    assert "checked" not in ds.home(facts(status=at_ten))["engines"]["line"], "over 10 s only"


def rt_c4_no_reachable_key_or_null_reads_as_before():
    """RT-C4 (FR-C4): an older balancer (no `reachable`) or an unknown reading (null, with
    no age) gives today's counts and line; the rows carry null for the new fields."""
    for extra in ({}, {"reachable": None, "reach_age_s": None}):
        eng = ds.home(facts(status=status(row("local", inflight=1, **extra),
                                          row("remote", **extra), waiting=0)))["engines"]
        assert eng["line"] == "2 of 2 engines answering, 1 idle · 0 waiting", (extra, eng)
        assert eng["rows"][0]["reachable"] is None, eng


def t11_the_balancer_down_is_a_card_not_an_exception():
    for down in (None, "junk"):
        eng = ds.home(facts(status=down))["engines"]
        assert eng == {"balancer": "down", "total": 0, "idle": 0, "waiting": None,
                       "answering": 0, "rows": [], "line": "balancer not answering"}, eng
    eng = ds.home(facts(status={"backends": "junk"}))["engines"]
    assert eng["balancer"] == "up" and eng["total"] == 0 and eng["rows"] == [], eng
    assert eng["line"] == "the balancer reports no engine", eng
    # The staging pointed IGORLM_BALANCER at a closed port (T-39 of test_model_selection):
    # the gatherer reads that, never the live balancer on :1235.
    assert not os.environ["IGORLM_BALANCER"].startswith("http://127.0.0.1:1235")
    assert ds.balancer_status() is None, "the staged balancer URL is a closed port"


def t11_no_job_and_no_start_time_are_none():
    got = ds.home(facts(job=None, daemon={"pid": 1, "repo": "/r", "commit": "c"}))
    assert got["job"] is None and got["daemon"]["uptime_s"] is None, got
    assert got["daemon"]["managed"] is False, got


# ---- T-12: the routing block ----------------------------------------------------------------
def t12_a_saved_list_shows_its_summary_and_no_modes():
    rf = {"source": "saved", "summary": "Qwen 35B · 2 enabled"}
    got = ds.home(facts(routing=rf))["routing"]
    assert got == {"source": "saved", "mode": None, "available": {}, "labels": {},
                   "summary": "Qwen 35B · 2 enabled", "note": None}, got
    got = ds.home(facts(routing={"source": "saved", "summary": None}))["routing"]
    assert got["summary"] == "models.json", got


def t12_otherwise_the_mode_and_each_unavailable_reason():
    got = ds.home(facts())["routing"]
    assert got["source"] == "migrated" and got["mode"] == "local-first", got
    assert got["available"] == {"local-first": None, "remote-first": "needs [engine.remote]",
                                "balanced": "needs [engine.remote]", "local-only": None,
                                "remote-only": "needs [engine.remote]"}, got
    assert got["labels"] == {m: routing_mode.label(m) for m in routing_mode.MODES}, got
    assert got["summary"] == routing_mode.label("local-first"), got


def t12_the_routing_facts_follow_the_staged_files():
    fx.FILES.remove_models()
    fx.FILES.write_toml(st.toml_engine("local", "http://127.0.0.1:9"))
    routing_mode._setting().write("local-only")
    rf = ds.routing_facts()
    assert rf["source"] == "migrated" and rf["mode"] == "local-only", rf
    avail = routing_mode.available()
    assert rf["available"] == avail, rf
    assert rf["reasons"] == {m: routing_mode.unavailable_reason(m)[0]
                             for m, ok in avail.items() if not ok}, rf
    assert rf["reasons"]["remote-first"].startswith("needs [engine.remote]"), rf
    fx.FILES.write_models(st.selection(st.ref("local")))
    try:
        rf = ds.routing_facts()
        assert rf["source"] == "saved" == backends.selection_source(), rf
        assert rf["summary"] == model_select.summary() and rf["summary"], rf
        assert ds.home(facts(routing=rf))["routing"]["available"] == {}
    finally:
        fx.FILES.remove_models()


# ---- T-13: the footer block -----------------------------------------------------------------
def t13_the_footer_block_lists_the_modes_and_the_staged_mode():
    capacity.mode_setting().write("on")
    ff = ds.footer_facts()
    assert ff == {"mode": "on"}, ff
    got = ds.home(facts(footer=ff))["footer"]
    assert got == {"mode": "on", "modes": list(capacity.MODES),
                   "labels": dict(capacity.MODE_LABELS)}, got
    write(os.path.join(STATE, "footer"), "junk\n")
    assert ds.footer_facts() == {"mode": capacity.DEFAULT_MODE}


# ---- T-14: savings ----------------------------------------------------------------------------
def t14_savings_equal_savings_windows():
    path = os.path.join(SAFE, "ledger-14.jsonl")
    now = time.time()
    rows = [ledger_row(now - 60, 100), ledger_row(now - 120, 50, ok=False),
            ledger_row(now - 3 * 86400, 2000), ledger_row(now - 40 * 86400, 7)]
    write(path, "".join(json.dumps(r) + "\n" for r in rows) + "not json\n")
    today, _week, alltime = ledger_stats.savings_windows(ledger_stats.read_rows(path), now)
    got = ds.SavingsCache(path).get(now)
    assert got == {"today": list(today), "alltime": list(alltime),
                   "series": ledger_stats.savings_series(ledger_stats.read_rows(path), now)}, got
    assert got["today"][0] >= 1 and got["alltime"] == [3, 2107], got


def t14_a_missing_ledger_is_zeros():
    cache = ds.SavingsCache(os.path.join(SAFE, "no-ledger.jsonl"))
    now = time.time()
    assert cache.get(now) == {"today": [0, 0], "alltime": [0, 0],
                              "series": ledger_stats.savings_series([], now)}
    assert cache.reads == 0


def t14_an_unreadable_ledger_is_zeros_with_the_error():
    d = os.path.join(SAFE, "ledger-dir.jsonl")
    os.makedirs(d, exist_ok=True)
    got = ds.SavingsCache(d).get()
    assert got["today"] == [0, 0] and got["alltime"] == [0, 0] and got["error"], got


# ---- T-83 (Phase 8 FR-43): the savings series ------------------------------------------------
def _noon(days_ago, base=None):
    """Local noon `days_ago` days before `base`'s local day (a time away from midnight, so the
    day a row lands on never depends on DST)."""
    day = datetime.date.fromtimestamp(time.time() if base is None else base)
    day -= datetime.timedelta(days=days_ago)
    return datetime.datetime(day.year, day.month, day.day, 12, 0, 0).timestamp()


def t83_the_series_is_14_local_days_oldest_first_with_gaps_filled():
    now = _noon(0)
    rows = [ledger_row(now - 60, 100), ledger_row(now - 120, 50),       # today: 2 calls
            ledger_row(now - 30, 9999, ok=False),                        # failed: left out
            ledger_row(_noon(2, now), 2000),                             # two days ago
            ledger_row(_noon(13, now), 7), ledger_row(_noon(13, now), 3),  # the oldest day
            ledger_row(_noon(14, now), 123456),                          # outside the window
            {"ts": "junk", "ok": True, "est_claude_tokens_avoided": 5}]  # no usable day
    got = ledger_stats.savings_series(rows, now)
    assert len(got) == 14, got
    days = [(datetime.date.fromtimestamp(now) - datetime.timedelta(days=13 - i)).isoformat()
            for i in range(14)]
    assert [d["day"] for d in got] == days, got
    by_day = {d["day"]: (d["calls"], d["tokens"]) for d in got}
    assert by_day[days[-1]] == (2, 150), by_day
    assert by_day[days[-3]] == (1, 2000), by_day
    assert by_day[days[0]] == (2, 10), by_day
    filled = [d for d in got if d["day"] not in (days[0], days[-3], days[-1])]
    assert len(filled) == 11 and all((d["calls"], d["tokens"]) == (0, 0) for d in filled), got
    assert all(set(d) == {"day", "calls", "tokens"} for d in got), got
    assert all(isinstance(d["calls"], int) and isinstance(d["tokens"], int) for d in got), got
    assert ledger_stats.savings_series([], now) == [dict(d, calls=0, tokens=0) for d in got]


def t83_the_cache_carries_the_series_from_the_same_one_read():
    path = os.path.join(SAFE, "ledger-83.jsonl")
    now = _noon(0)
    rows = [ledger_row(now - 60, 100), ledger_row(_noon(5, now), 40)]
    write(path, "".join(json.dumps(r) + "\n" for r in rows))
    cache = ds.SavingsCache(path)
    got = cache.get(now)
    assert got["series"] == ledger_stats.savings_series(ledger_stats.read_rows(path), now), got
    assert got["series"][-1]["calls"] == 1 and got["series"][-6]["tokens"] == 40, got
    assert cache.reads == 1
    again = cache.get(now + 1)
    assert again["series"] == got["series"] and cache.reads == 1, "a Home poll reads nothing new"
    again["series"][-1]["calls"] = 99                          # a caller's copy is its own
    assert cache.get(now)["series"][-1]["calls"] == 1
    tomorrow = _noon(-1, now)
    moved = cache.get(tomorrow)
    assert cache.reads == 2 and moved["series"][-2]["calls"] == 1, "a new day is read again"
    assert moved["series"][-1]["day"] == datetime.date.fromtimestamp(tomorrow).isoformat()


def t83_a_missing_or_unreadable_ledger_has_a_zero_series():
    now = _noon(0)
    for path in (os.path.join(SAFE, "no-ledger-83.jsonl"), os.path.join(SAFE, "ledger-dir.jsonl")):
        os.makedirs(os.path.join(SAFE, "ledger-dir.jsonl"), exist_ok=True)
        got = ds.SavingsCache(path).get(now)
        assert got["series"] == ledger_stats.savings_series([], now), got
        assert len(got["series"]) == 14, got


# ---- T-15: the setup block --------------------------------------------------------------------
def t15_a_view_only_setup_block_carries_the_note_and_no_action():
    result = fx.sc.evaluate(fx._nothing_local(compat=False, api_up=False), "Linux")
    got = ds.home(facts(setup=result))["setup"]
    assert got == fx.sc.summary(result), got
    assert got["note"] == result["note"] and got["note"], got
    assert got["ready"] is False, got
    assert set(got) == {"ok", "applicable", "ready", "note", "text"}, got


# ---- T-16: freshness ------------------------------------------------------------------------
def staged_repos():
    """An "origin" repository and a clone of it that tracks origin/main, both in SAFE."""
    origin, clone = os.path.join(SAFE, "origin"), os.path.join(SAFE, "clone")
    remove_tree(origin)
    remove_tree(clone)
    os.makedirs(origin)
    git(origin, "init", "-q")
    commit(origin, "a.txt")
    r = subprocess.run(GIT + ["clone", "-q", origin, clone], capture_output=True, text=True,
                       timeout=30)
    assert r.returncode == 0, r.stderr
    return origin, clone


def t16_freshness_from_a_staged_upstream():
    origin, clone = staged_repos()
    boot = git(clone, "rev-parse", "--short", "HEAD")
    ff = ds.freshness_facts(boot, repo=clone)
    assert ff == {"boot_commit": boot, "head": boot, "dirty": False, "ahead": 0, "behind": 0,
                  "upstream": "origin/main"}, ff
    got = ds.home(facts(freshness=ff))["freshness"]
    assert got["stale"] is False and got["notes"] == [], got
    commit(clone, "local.txt")                          # the checkout moved on: ahead 1
    commit(origin, "b.txt")
    commit(origin, "c.txt")
    git(clone, "fetch", "-q", "origin")                 # a local path: no network
    write(os.path.join(clone, "a.txt"), "edited\n")     # a dirty tree
    ff = ds.freshness_facts(boot, repo=clone)
    assert ff["head"] != boot and ff["dirty"] is True, ff
    assert (ff["ahead"], ff["behind"]) == (1, 2), ff
    got = ds.home(facts(freshness=ff))["freshness"]
    assert got["stale"] is True, got
    assert got["notes"] == ["IgorLM runs older code than this checkout. Restart to update",
                            "2 updates available: run `igorlmctl update`"], got
    assert set(got) == {"head", "dirty", "ahead", "behind", "upstream", "stale", "notes"}, got


def t16_one_update_and_no_git_are_handled():
    got = ds.home(facts(freshness=dict(facts()["freshness"], behind=1)))["freshness"]
    assert got["notes"] == ["1 update available: run `igorlmctl update`"], got
    plain = os.path.join(SAFE, "not-a-repo")
    os.makedirs(plain, exist_ok=True)
    ff = ds.freshness_facts("abc1234", repo=plain)
    assert ff["head"] == "unknown" and ff["upstream"] is None, ff
    assert (ff["ahead"], ff["behind"], ff["dirty"]) == (0, 0, False), ff
    assert ds.home(facts(freshness=ff))["freshness"]["stale"] is False, \
        "an unknown HEAD is not called stale"


def t16_a_clone_without_upstream_has_none():
    _origin, clone = staged_repos()
    git(clone, "checkout", "-q", "-b", "solo")
    ff = ds.freshness_facts(git(clone, "rev-parse", "--short", "HEAD"), repo=clone)
    assert ff["upstream"] is None and (ff["ahead"], ff["behind"]) == (0, 0), ff


# ---- Phase 9 FR-52: the commits an update would pull ------------------------------------------
ACCENTED = "fix(café): größer — 日本語"       # a subject no legacy code page holds whole


def fr52_pending_lists_what_head_lacks_from_a_staged_upstream():
    origin, clone = staged_repos()
    assert ds.pending_commits(clone) == [], "current: nothing pending"
    commit(origin, "b.txt")
    commit(origin, "c.txt", subject=ACCENTED)
    git(clone, "fetch", "-q", "origin")                 # a local path: no network
    want = git(clone, "log", "--format=%h%x09%s", "HEAD..@{u}").splitlines()
    got = ds.pending_commits(clone)
    assert [f"{c['sha']}\t{c['subject']}" for c in got] == want and len(got) == 2, (got, want)
    assert got[0]["subject"] == ACCENTED, "git writes UTF-8, whatever the system's locale"
    assert len(ds.pending_commits(clone, limit=1)) == 1, "bounded"
    assert ds.PENDING_MAX == 50
    git(clone, "checkout", "-q", "-b", "solo")
    assert ds.pending_commits(clone) == [], "no upstream: none"
    plain = os.path.join(SAFE, "not-a-repo-pending")
    os.makedirs(plain, exist_ok=True)
    assert ds.pending_commits(plain) == []


def check_fetch_origin_brings_new_commits_and_stamps_fetched_at():
    origin, clone = staged_repos()
    git(clone, "fetch", "-q", "origin")
    stamp = ds.fetched_at(clone)
    assert isinstance(stamp, float) and abs(stamp - time.time()) < 60, stamp
    old = stamp - 3600
    fetch_head = git(clone, "rev-parse", "--git-path", "FETCH_HEAD")
    os.utime(os.path.join(clone, fetch_head), (old, old))
    assert abs(ds.fetched_at(clone) - old) < 1
    commit(origin, "b.txt")
    assert ds.pending_commits(clone) == [], "nothing is known before a fetch"
    env = ds.fetch_env({"SSH_AUTH_SOCK": "/nonexistent/agent"}, os.environ)
    assert ds.fetch_origin(clone, env) is None
    assert len(ds.pending_commits(clone)) == 1, "the fetch brought the new commit"
    assert ds.fetched_at(clone) > old + 1800, "FETCH_HEAD is new"
    git(clone, "remote", "set-url", "origin", os.path.join(SAFE, "no-such-origin.git"))
    why = ds.fetch_origin(clone, env)
    # RT-8: git's reason, its first meaningful line, never its boilerplate last line.
    assert why and "\n" not in why and "does not appear to be a git repository" in why, why
    plain = os.path.join(SAFE, "not-a-repo-fetch")
    os.makedirs(plain, exist_ok=True)
    assert ds.fetched_at(plain) is None and ds.fetch_origin(plain, env)


def check_a_worktree_finds_its_fetch_head():
    origin, clone = staged_repos()
    wt = os.path.join(SAFE, "wt-fetch")
    remove_tree(wt)
    git(clone, "worktree", "add", "-q", "-b", "wt-branch", wt)
    git(clone, "fetch", "-q", "origin")
    assert ds.fetched_at(wt) == ds.fetched_at(clone) and ds.fetched_at(wt), "one FETCH_HEAD"


def check_fetch_env_adds_the_agent_and_never_prompts():
    from igorlm import update_job
    base = {"PATH": "/usr/bin", "SSH_AUTH_SOCK": "/old", "SSH_ASKPASS": "/usr/bin/ksshaskpass"}
    env = ds.fetch_env({"SSH_AUTH_SOCK": "/a"}, base)
    assert env == {**base, "SSH_AUTH_SOCK": "/a", **update_job.no_prompt()}, env
    assert env["GIT_ASKPASS"] == "" and env["GIT_TERMINAL_PROMPT"] == "0", \
        "an empty GIT_ASKPASS skips every askpass, a desktop's SSH_ASKPASS included"
    assert "GIT_SSH_COMMAND" not in env, "core.sshCommand still decides (gate H1)"
    assert ds.fetch_env({}, {"GIT_SSH_COMMAND": "ssh -p 2"})["GIT_SSH_COMMAND"] == "ssh -p 2"


# The transport of the fetch that hangs: a stand-in for a stalled server and for what an ssh
# starts in turn. Started with one argument (the marker) it starts a helper of its own, then
# both sleep; each first writes its pid to <marker>.pids beside the script. They end by
# themselves after HANG_S, should a failed test leave them.
HANG_S = 120
HANG_SOURCE = f"""import os, subprocess, sys, time
with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), sys.argv[-1] + ".pids"),
          "a", encoding="utf-8") as f:
    f.write(str(os.getpid()) + "\\n")
if len(sys.argv) == 2:
    subprocess.Popen([sys.executable, os.path.abspath(__file__), "helper", sys.argv[1]])
time.sleep({HANG_S})
"""


def ext_command(argv):
    """`argv` as the command of git's ext:: transport, which splits it at spaces: a space in
    an argument is written "% " and a percent sign "%%" (git-remote-ext(1))."""
    return " ".join(a.replace("%", "%%").replace(" ", "% ") for a in argv)


def _alive(marker):
    """Pids whose command line names `marker`: the stand-in transport, its helper, and the
    `git remote-ext` that started them (igorlm.hostos.procs reads the command lines)."""
    return [pid for pid in hostprocs.pids() if pid != os.getpid()
            and any(marker in arg for arg in hostprocs.cmdline(pid) or [])]


def check_a_fetch_that_hangs_is_killed_with_everything_it_started():
    """The gate's M1: a timed-out fetch left its transport (ssh) running. Here git's own
    ext:: transport starts a real program that never answers and that starts another.

    A stand-in, and why: a server that stalls cannot be staged without a network, and `sleep`
    (the stand-in until now) is no program on Windows. HANG_SOURCE is a real process tree
    under a real `git fetch`: git, its remote-ext helper, the transport, the transport's own
    helper. Nothing of dashboard_state is replaced."""
    _origin, clone = staged_repos()
    marker = f"igorlm-hang-{os.getpid()}-37.25"
    script = write(os.path.join(SAFE, "hang", "transport.py"), HANG_SOURCE)
    pids_file = os.path.join(SAFE, "hang", marker + ".pids")
    git(clone, "config", "protocol.ext.allow", "always")
    git(clone, "remote", "set-url", "origin",
        "ext::" + ext_command([sys.executable, script, marker]))
    t0 = time.monotonic()
    why = ds.fetch_origin(clone, ds.fetch_env({}, os.environ), timeout=1.5)
    took = time.monotonic() - t0
    try:
        assert why == "git fetch did not finish within 1.5 s", why
        assert took < 10, "the timeout holds"
        with open(pids_file, encoding="utf-8") as f:
            started = [int(line) for line in f.read().split()]
        assert len(started) == 2, f"the transport and its helper both ran: {started}"
        deadline = time.monotonic() + 3
        while _alive(marker) and time.monotonic() < deadline:
            time.sleep(0.1)
        left = _alive(marker)
        assert not left, f"the transport outlived the fetch: {left}"
        assert not [pid for pid in started if hostprocs.alive(pid)], started
    finally:
        for pid in _alive(marker):                          # never leave a stray behind
            try:
                hostprocs.kill(pid)
            except OSError:
                pass
    assert ds.FETCH_TIMEOUT_S == 30
    assert ds.origin_url(ROOT) is None or isinstance(ds.origin_url(ROOT), str)
    plain = os.path.join(SAFE, "not-a-repo-url")
    os.makedirs(plain, exist_ok=True)
    assert ds.origin_url(plain) is None


def fr52_parse_pending_reads_sha_tab_subject():
    got = ds.parse_pending("9f1c2d0\tfeat(x) - a\tb\n\nabc1234\n")
    assert got == [{"sha": "9f1c2d0", "subject": "feat(x) - a\tb"},
                   {"sha": "abc1234", "subject": ""}], got


# ---- T-17: the cache and the warm time --------------------------------------------------------
def t17_the_savings_cache_rereads_only_on_change_and_home_is_fast():
    path = os.path.join(SAFE, "ledger-200k.jsonl")
    now = time.time()
    line = json.dumps(ledger_row(now - 3600)) + "\n"
    with open(path, "w", encoding="utf-8") as f:
        f.write(line * 200_000)
    cache = ds.SavingsCache(path)
    first = cache.get(now)
    assert first["alltime"] == [200_000, 200_000_000] and cache.reads == 1, (first, cache.reads)
    cache.get(now)
    assert cache.reads == 1, "an unchanged ledger is not read again"
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(ledger_row(now - 10)) + "\n")
    assert cache.get(now)["alltime"][0] == 200_001 and cache.reads == 2
    later = now + 5
    os.utime(path, (later, later))
    cache.get(now)
    assert cache.reads == 3, "a changed mtime is read again"
    times = []
    for _ in range(3):
        t0 = time.perf_counter()
        ds.home(ds.gather_home(boot_id="b", daemon={"pid": os.getpid(), "repo": ROOT,
                                                    "commit": "abc1234", "started": now},
                               savings=cache, repo=ROOT))
        times.append(time.perf_counter() - t0)
    assert cache.reads == 3, "the warm calls read nothing"
    print(f"  warm gather + home: {', '.join(f'{t * 1000:.0f} ms' for t in times)}")
    assert max(times) <= 0.3, times


def t17_gather_home_builds_a_full_payload_from_real_state():
    got = ds.home(ds.gather_home(boot_id="b", daemon={"pid": os.getpid(), "repo": ROOT,
                                                      "commit": "abc1234", "started": 1.0},
                                 savings=ds.SavingsCache(os.path.join(SAFE, "none.jsonl")),
                                 job={"id": None, "state": "idle"}, repo=ROOT))
    assert set(got) == HOME_KEYS, sorted(got)
    assert got["engines"]["balancer"] == "down", got["engines"]
    assert {k: got["savings"][k] for k in ("today", "alltime")} == {"today": [0, 0],
                                                                    "alltime": [0, 0]}
    assert len(got["savings"]["series"]) == 14 and \
        not any(d["calls"] or d["tokens"] for d in got["savings"]["series"]), got["savings"]
    assert got["routing"]["source"] in ("saved", "migrated") and got["footer"]["mode"]
    json.dumps(got)


# ---- Phase 2 M1: Home's setup before this process built a checklist -------------------------
def _view_only_result():
    return fx.sc.evaluate(fx._nothing_local(compat=False, api_up=False), "Linux")


def m1_with_no_checklist_built_home_shows_the_summary_file_marked_cached():
    result = _view_only_result()
    when = datetime.datetime(2026, 11, 18, 9, 0, 0, tzinfo=datetime.timezone.utc)
    doc = fx.sc.summary_document(result, now=when)
    live = fx.sc.summary(result)
    got = ds.home(facts(setup=None, setup_file=doc))["setup"]
    assert {k: got[k] for k in live} == live, (got, live)     # the same numbers and sentence
    assert got["cached"] is True and got["time"] == "2026-11-18T09:00:00Z", got
    assert ds.home(facts(setup=result, setup_file=doc))["setup"] == live, \
        "a checklist this process built wins over the file"
    assert ds.home(facts(setup=None, setup_file=None))["setup"] is None
    assert ds.home(facts(setup=None))["setup"] is None


def m1_gather_home_reads_the_summary_file_only_when_no_checklist_was_built():
    result = _view_only_result()
    path = os.path.join(STATE, fx.sc.SUMMARY_FILE)
    kw = {"boot_id": "b", "daemon": {"pid": os.getpid(), "repo": ROOT, "commit": "abc1234",
                                     "started": 1.0},
          "savings": ds.SavingsCache(os.path.join(SAFE, "none.jsonl")), "repo": ROOT}
    try:
        assert fx.sc.write_summary(result, STATE), "the staged summary file is written"
        got = ds.gather_home(setup=None, **kw)
        assert got["setup_file"] == fx.sc.read_summary() and got["setup_file"], got
        assert ds.home(got)["setup"]["cached"] is True
        assert ds.gather_home(setup=result, **kw)["setup_file"] is None, "no read then"
        os.remove(path)
        assert ds.gather_home(setup=None, **kw)["setup_file"] is None, "no file, no setup"
    finally:
        if os.path.exists(path):
            os.remove(path)
    import ast
    src = open(os.path.join(ROOT, "igorlm", "dashboard_state.py"), encoding="utf-8").read()
    called = {n.func.attr if isinstance(n.func, ast.Attribute) else getattr(n.func, "id", "")
              for n in ast.walk(ast.parse(src)) if isinstance(n, ast.Call)}
    assert "read_summary" in called, "the summary file is the fallback"
    assert not {c for c in called if c == "evaluate" or c == "gather" or "discover" in c}, \
        "a Home poll never runs the checklist or discovery"


# ---- FR-23: the start-at-login block (pure) ---------------------------------------------------
def _at_login(*states, error=None):
    from igorlm import service_control as sc
    units = tuple(sc.Enabled(f"u{i}.service", s, s == "enabled", error if i == 0 else None)
                  for i, s in enumerate(states))
    return sc.at_login_of(units)


def t65_the_autostart_block_follows_the_units_and_the_daemon():
    got = ds.autostart(True, _at_login("enabled", "enabled"))
    assert got == {"available": True, "reason": None, "enabled": True,
                   "units": [{"unit": "u0.service", "state": "enabled"},
                             {"unit": "u1.service", "state": "enabled"}]}, got
    got = ds.autostart(True, _at_login("enabled", "disabled"))
    assert got["available"] is True and got["enabled"] is False, got
    got = ds.autostart(False, _at_login("enabled", "enabled"))
    assert got["available"] is False and got["reason"] == ds.AUTOSTART_UNMANAGED, got
    assert got["enabled"] is True, "the units' state is still shown"
    got = ds.autostart(True, _at_login("", "enabled", error="Failed to connect to bus"))
    assert got["available"] is False and "Failed to connect to bus" in got["reason"], got
    assert got["enabled"] is None, "unknown, not off"
    from igorlm import service_control as sc
    # A system whose service manager IgorLM drives from no host (Windows named from Linux
    # is one such, but on a Windows host Task Scheduler is driven for real).
    unsupported = sc.start_at_login(platform="darwin")
    got = ds.autostart(False, unsupported)
    assert got["available"] is False and got["reason"].startswith("unsupported"), got
    assert ds.autostart(True, unsupported)["reason"].startswith("unsupported"), "also managed"
    json.dumps(got)


LINUX_UNMANAGED = ("this IgorLM was not started by its systemd service, so whether the "
                   "service starts at login does not apply to it")


def t65_the_unmanaged_reason_names_this_hosts_service_manager():
    """An unmanaged daemon's reason says which service manager did not start it: systemd's
    wording is the one Linux has always shown, and a Windows host, whose services are Task
    Scheduler tasks, is not told about a systemd service. Which one a host shows follows
    service_control.manager()."""
    from igorlm.hostos import services as hostservices
    assert ds.autostart_unmanaged(hostservices.SYSTEMD) == LINUX_UNMANAGED
    assert ds.autostart_unmanaged(None) == LINUX_UNMANAGED, "no manager: the wording as it was"
    tasks = ds.autostart_unmanaged(hostservices.TASK_SCHEDULER)
    assert tasks == ("this IgorLM was not started by its Task Scheduler task, so whether the "
                     "task starts at login does not apply to it"), tasks
    here = service_control.manager()
    assert ds.AUTOSTART_UNMANAGED == ds.autostart_unmanaged(here), (here, ds.AUTOSTART_UNMANAGED)
    assert here in (hostservices.SYSTEMD, hostservices.TASK_SCHEDULER, None), here
    assert ("systemd" in ds.AUTOSTART_UNMANAGED) == (here != hostservices.TASK_SCHEDULER)
    got = ds.autostart(False, _at_login("enabled", "enabled"))
    assert got["reason"] == ds.autostart_unmanaged(here), got


# ---- bug_update_fetch_failure: the reason and the failed fetch (RT-8, RT-9) --------------------
SSH_UNREACHABLE = "ssh://git@127.0.0.1:1/x.git"       # loopback port 1: refused at once
SSH_COMMAND = "ssh -F /dev/null -o BatchMode=yes -o ConnectTimeout=5"
CTL_FETCH_FAILED = "fetch failed: "
CTL_FETCH_TAIL = " — ahead/behind are as of the last successful fetch"


def ctl_fetch_reason(clone, env):
    """The reason the real `igorlmctl version --fetch` prints for the failing fetch of
    `clone` (the command is deployed into the clone and run through this system's launcher,
    with the fetch's own environment; a failed fetch changes nothing)."""
    ctl_fixture.deploy(clone)
    r = subprocess.run(ctl_fixture.argv(clone, "version", "--fetch"),
                       env={**env, "IGORLM_SKIP_SERVICES": "1", "IGORLM_NO_OPEN": "1"},
                       stdin=subprocess.DEVNULL, capture_output=True, text=True,
                       encoding="utf-8", timeout=120)
    lines = [ln for ln in r.stderr.splitlines() if ln.startswith(CTL_FETCH_FAILED)]
    assert r.returncode == 1 and len(lines) == 1 and lines[0].endswith(CTL_FETCH_TAIL), \
        (r.returncode, r.stdout, r.stderr)
    return lines[0][len(CTL_FETCH_FAILED):-len(CTL_FETCH_TAIL)]


def _raw_fetch_stderr(clone, env):
    r = subprocess.run(["git", "-C", clone, "fetch", "--quiet", "origin"], env=env,
                       stdin=subprocess.DEVNULL, capture_output=True, text=True,
                       encoding="utf-8", timeout=60)
    assert r.returncode != 0, ("the staged fetch must fail", r.stderr)
    return r.stderr


PARTIAL_FETCH_REASONS = ("error: cannot lock ref",
                         "error: some local refs could not be updated")


def _failing_clones():
    """(label, clone, env, what git's reason must contain) for the three failures RT-8 names:
    a missing origin, ssh refused, and a partial fetch (a stale-ref conflict, exit 1)."""
    assert shutil.which("ssh"), "the ssh case needs an ssh client: install openssh-client"
    env = ds.fetch_env({}, os.environ)
    out = []
    _origin, staged = staged_repos()
    clone = os.path.join(SAFE, "clone-path")         # staged_repos() reuses its own paths
    remove_tree(clone)
    os.rename(staged, clone)
    git(clone, "remote", "set-url", "origin", os.path.join(SAFE, "no-such-origin.git"))
    out.append(("path", clone, env, "does not appear to be a git repository"))
    ssh_clone = os.path.join(SAFE, "clone-ssh")
    remove_tree(ssh_clone)
    shutil.copytree(clone, ssh_clone, symlinks=True)
    git(ssh_clone, "remote", "set-url", "origin", SSH_UNREACHABLE)
    out.append(("ssh", ssh_clone, {**env, "GIT_SSH_COMMAND": SSH_COMMAND},
                "ssh: connect to host 127.0.0.1 port 1: Connection refused"))
    origin, part = staged_repos()
    part_clone = os.path.join(SAFE, "clone-partial")
    remove_tree(part_clone)
    os.rename(part, part_clone)
    git(part_clone, "update-ref", "refs/remotes/origin/a", "HEAD")
    git(origin, "branch", "a/b")
    commit(origin, "c.txt")
    # Older gits name the ref first; git 2.5x prints only its summary (then the prune hint).
    out.append(("partial", part_clone, env, PARTIAL_FETCH_REASONS))
    return out


def rt8_one_reason_rule_in_python_and_bash():
    """The dashboard and the control command give the same reason for the same failed fetch,
    because there is one rule (it was a Python function here and an awk program in the bash
    igorlmctl, held equal by this test; the name of the case is kept for the plan's sake)."""
    assert ds.git_failure_reason("fatal: x\n") == checkout.failure_reason("fatal: x\n")
    for label, clone, env, want in _failing_clones():
        sample = _raw_fetch_stderr(clone, env)
        py = ds.git_failure_reason(sample)
        wants = (want,) if isinstance(want, str) else want
        assert py and any(w in py for w in wants), (label, py, sample)
        assert not py.endswith("try running"), (label, py)       # never cut mid-sentence
        said = ctl_fetch_reason(clone, env)
        assert py == said, (label, py, said)
        why = ds.fetch_origin(clone, env)
        assert why == py, (label, why, py)
        for boiler in ("and the repository exists.", "git remote prune origin",
                       "Could not read from remote repository"):
            assert boiler not in why, (label, why)
    # warnings and hints are never the reason; a line is trimmed; none left: no reason.
    noisy = ("\n  warning: redirecting to https://x/\nhint: try this\n"
             "Warning: Permanently added '[h]:22' (ED25519) to the list of known hosts.\n"
             "   fatal: the real reason  \nfatal: a later line\n")
    assert ds.git_failure_reason(noisy) == "fatal: the real reason" == checkout.fetch_reason(noisy)
    quiet = "warning: only a warning\n\nhint: and a hint\n"
    assert ds.git_failure_reason(quiet) is None and ds.git_failure_reason("") is None
    # git 2.5x's whole report of a partial fetch: the reason is the sentence, not its lead-in
    new_git = ("error: some local refs could not be updated; try running\n"
               " 'git remote prune origin' to remove any old, conflicting branches\n")
    assert ds.git_failure_reason(new_git) == "error: some local refs could not be updated" \
        == checkout.fetch_reason(new_git)
    assert checkout.fetch_reason(quiet) == "git fetch failed" == checkout.fetch_reason("")
    # ... and those two functions are what the command prints by: no rule of its own
    for name in ("version_line", "do_update"):
        assert "checkout.fetch_reason(" in ctl_fixture.function_source(name), name


def rt9_a_failed_fetch_is_not_a_fetch_and_is_said_to_have_failed():
    origin, clone = staged_repos()
    env = ds.fetch_env({}, os.environ)
    assert ds.fetch_origin(clone, env) is None
    assert ds.last_fetch_failed(clone) is False
    old = time.time() - 3600
    os.utime(os.path.join(clone, git(clone, "rev-parse", "--git-path", "FETCH_HEAD")),
             (old, old))
    git(clone, "remote", "set-url", "origin", os.path.join(SAFE, "no-such-origin.git"))
    assert ds.fetch_origin(clone, env), "the fetch must fail"
    stamp = ds.fetched_at(clone)
    assert stamp is None or abs(stamp - time.time()) > 600, \
        f"the failed attempt is not a fetch: fetched_at {stamp}"
    assert ds.last_fetch_failed(clone) is True
    git(clone, "remote", "set-url", "origin", origin)
    assert ds.fetch_origin(clone, env) is None
    stamp = ds.fetched_at(clone)
    assert isinstance(stamp, float) and abs(stamp - time.time()) < 60, stamp
    assert ds.last_fetch_failed(clone) is False
    plain = os.path.join(SAFE, "not-a-repo-failed")
    os.makedirs(plain, exist_ok=True)
    assert ds.last_fetch_failed(plain) is False, "never fetched is not a failed fetch"


TESTS = [t08_a_stamped_report_gives_built_at_age_and_code_current,
         t08_code_current_follows_the_fingerprint,
         t08_a_progress_page_or_no_file_is_no_report,
         t08_the_default_report_is_the_one_igorlmctl_performance_writes,
         t08_the_job_is_carried_with_a_line_for_each_state,
         t11_home_has_every_card, t11_an_unhealthy_engine_is_not_answering,
         rt_c3_an_unreachable_engine_is_not_answering_and_an_old_check_says_its_age,
         rt_c4_no_reachable_key_or_null_reads_as_before,
         t11_the_balancer_down_is_a_card_not_an_exception,
         t11_no_job_and_no_start_time_are_none,
         t12_a_saved_list_shows_its_summary_and_no_modes,
         t12_otherwise_the_mode_and_each_unavailable_reason,
         t12_the_routing_facts_follow_the_staged_files,
         t13_the_footer_block_lists_the_modes_and_the_staged_mode,
         t14_savings_equal_savings_windows, t14_a_missing_ledger_is_zeros,
         t14_an_unreadable_ledger_is_zeros_with_the_error,
         t83_the_series_is_14_local_days_oldest_first_with_gaps_filled,
         t83_the_cache_carries_the_series_from_the_same_one_read,
         t83_a_missing_or_unreadable_ledger_has_a_zero_series,
         t15_a_view_only_setup_block_carries_the_note_and_no_action,
         t16_freshness_from_a_staged_upstream, t16_one_update_and_no_git_are_handled,
         t16_a_clone_without_upstream_has_none,
         fr52_pending_lists_what_head_lacks_from_a_staged_upstream,
         fr52_parse_pending_reads_sha_tab_subject,
         check_fetch_origin_brings_new_commits_and_stamps_fetched_at,
         check_a_worktree_finds_its_fetch_head,
         check_fetch_env_adds_the_agent_and_never_prompts,
         check_a_fetch_that_hangs_is_killed_with_everything_it_started,
         rt8_one_reason_rule_in_python_and_bash,
         rt9_a_failed_fetch_is_not_a_fetch_and_is_said_to_have_failed,
         t17_the_savings_cache_rereads_only_on_change_and_home_is_fast,
         t17_gather_home_builds_a_full_payload_from_real_state,
         m1_with_no_checklist_built_home_shows_the_summary_file_marked_cached,
         m1_gather_home_reads_the_summary_file_only_when_no_checklist_was_built,
         t65_the_autostart_block_follows_the_units_and_the_daemon,
         t65_the_unmanaged_reason_names_this_hosts_service_manager]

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
        try:
            remove_tree(SAFE)
        except OSError as e:
            print(f"note: {SAFE} was not removed: {e}")
    print(f"{len(TESTS) - failed}/{len(TESTS)} passed")
    sys.exit(1 if failed else 0)
