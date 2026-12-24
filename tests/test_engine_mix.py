#!/usr/bin/env python3
"""Tests for igorlm/engine_mix.py: section (d) of the performance report, the overflow to
the second engine (feature_performance_report Phase 4; salvaged from the parked
feature_overflow_reporting, whose cost-report integration cases are dropped: the section
renders on the performance page, and cost.py is untouched).

Since #19 every ledger row names the engine(s) that served it (`engine`), and since D-4 the
routing `mode` it ran in. engine_mix counts, for the window, by day and by month, how many
of the calls that reached an engine the remote engine served, and says "overflow" only
where it is true (local-first). Pinned here:

  * which rows count (T-01, T-02, EC-01, EC-02, EC-09): only rows naming `local`/`remote`,
    a both-engine call once, a failure in the counts, an untagged failure nowhere,
  * which mode a row ran in (T-03, T-04, T-05, T-21, EC-05, EC-06): the row's own valid
    mode, else the mode file's mode from its mtime on, else "mode not recorded",
  * the by-day strip and columns, the peak, the month rows (T-06..T-08, EC-03, EC-07, EC-08,
    EC-10), and when the section exists at all (T-09, EC-04, T-34: the one-engine note, D-6),
  * the views (T-10, T-11, T-13, T-15, T-24, IT-01): HTML colour by engine, notes, widths,
    the engine's display name from backends.toml's optional `label` (D-5),
  * portability (T-16, T-17): Python 3.11 syntax, stdlib + igorlm imports only.

No test double: every test writes real ledgers, mode files and backends.toml files to temp
paths (the parked plan's TM-01 is not used; section isolation is the page's, NFR-11).

Hermetic (NFR-9): the Claude settings, the mode file and backends.toml are temp paths set
BEFORE any igorlm import, and IGORLM_MODE is popped. Nothing here reads
~/.config/igorlm or ~/.local/state/igorlm.

Run: python3 tests/test_engine_mix.py
"""
import ast
import atexit
import contextlib
import datetime as dt
import glob
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
SAFE = tempfile.mkdtemp(prefix="igorlm-engine-mix-test-")
atexit.register(shutil.rmtree, SAFE, True)
SETTINGS = os.path.join(SAFE, "settings.json")
MODE_FILE = os.path.join(SAFE, "mode")
BACKENDS = os.path.join(SAFE, "backends.toml")
MODELS = os.path.join(SAFE, "models.json")   # absent unless a test writes it (T-30)
with open(SETTINGS, "w") as _f:
    json.dump({"cleanupPeriodDays": 30}, _f)
os.environ.update({"IGORLM_CLAUDE_SETTINGS": SETTINGS, "IGORLM_MODE_FILE": MODE_FILE,
                   "IGORLM_BACKENDS": BACKENDS, "IGORLM_MODELS_FILE": MODELS})
os.environ.pop("IGORLM_MODE", None)
from igorlm import backends  # noqa: E402
from igorlm import cost  # noqa: E402
from igorlm import engine_mix as em  # noqa: E402
from igorlm import routing_mode  # noqa: E402

EM_PATH = os.path.join(ROOT, "igorlm", "engine_mix.py")
TODAY = dt.date.today()
ESC = "\x1b["
LOCAL = ('[engine.local]\nurl = "http://127.0.0.1:1234"\nmodel = "m"\n'
         'context_budget = 8192\n')
REMOTE = LOCAL + ('\n[engine.remote]\nurl = "http://127.0.0.1:1234"\nmodel = "r"\n'
                  'context_budget = 8192\n')
LABELLED = REMOTE + 'label = "PeerBox"\n'
EVERY_KEY = {"status", "error", "label", "coverage_from", "partial", "calls", "remote", "both",
             "failed", "share_pct", "by_mode", "mode_now", "mode_since", "mode_note", "days",
             "days_capped", "peak", "months"}


# ---- fixtures ----------------------------------------------------------------------------
def at(days_ago, hh=12, mm=0):
    """Epoch seconds of a LOCAL time `days_ago` days before today."""
    return dt.datetime.combine(TODAY - dt.timedelta(days=days_ago), dt.time(hh, mm)).timestamp()


def day(days_ago):
    return (TODAY - dt.timedelta(days=days_ago)).isoformat()


def row(days_ago, engine=None, ok=True, mode=None, hh=12, mm=0, tool="digest"):
    """One ledger row as the server writes it; `engine`/`mode` only when given."""
    r = {"ts": at(days_ago, hh, mm), "tool": tool, "source_bytes": 0, "prompt_tokens": 0,
         "completion_tokens": 0, "returned_chars": 0, "est_claude_tokens_avoided": 0,
         "ms": 1000, "note": "", "ok": ok}
    if engine is not None:
        r["engine"] = engine
    if mode is not None:
        r["mode"] = mode
    return r


def many(n, days_ago, engine, **kw):
    return [row(days_ago, engine, **kw) for _ in range(n)]


def _clear():
    for p in (MODE_FILE, BACKENDS, MODELS):
        if os.path.isdir(p):
            shutil.rmtree(p)
        elif os.path.lexists(p):
            os.remove(p)


@contextlib.contextmanager
def setup(mode=None, mode_mtime=None, backends=REMOTE, models=None, models_mtime=None):
    """The suite's mode file (with its mtime), backends.toml and models.json (a saved model
    list, with its mtime) for one test. None leaves a file absent; all are removed
    afterwards."""
    _clear()
    if models is not None:
        with open(MODELS, "w") as f:
            json.dump(models, f)
        if models_mtime is not None:
            os.utime(MODELS, (models_mtime, models_mtime))
    if mode is not None:
        with open(MODE_FILE, "w") as f:
            f.write(mode + "\n")
        if mode_mtime is not None:
            os.utime(MODE_FILE, (mode_mtime, mode_mtime))
    if backends is not None:
        with open(BACKENDS, "w") as f:
            f.write(backends)
    try:
        yield
    finally:
        _clear()


def build(rows, days=30, **kw):
    """engine_mix.build over `rows` for a `days` window, under setup(**kw)."""
    with setup(**kw):
        return em.build(iter(rows), cost._cutoff(days), TODAY.isoformat())


def plain(text):
    return text


def lines_of(mix, width=100):
    return em.terminal_lines(mix, width, plain, plain)


def cost_kw(d, rows):
    """Paths for cost.report / render_html / report_data over a ledger of `rows`."""
    os.makedirs(os.path.join(d, "projects"), exist_ok=True)
    led = os.path.join(d, "ledger.jsonl")
    with open(led, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    return {"roots": [os.path.join(d, "projects")], "index_path": os.path.join(d, "idx.json"),
            "ledger_path": led, "pricing_path": os.path.join(d, "absent.toml")}


def flat(text):
    """Text with every whitespace run as one space: a wrapped note reads as one line."""
    return " ".join(text.split())


def columns(html):
    """{day: {attribute: value}} of the per-day chart's columns."""
    out = {}
    for tag in re.findall(r"<g [^>]*data-day=[^>]*>", html):
        attrs = dict(re.findall(r'([\w-]+)="([^"]*)"', tag))
        out[attrs["data-day"]] = attrs
    return out


def by_day_line(lines):
    hits = [ln for ln in lines if ln.startswith("    by day")]
    assert len(hits) == 1, lines
    return hits[0]


# ---- T-01, EC-01, EC-09: which rows count ------------------------------------------------
def t01_counts_calls_remote_both_and_failed():
    """T-01 (FR-1, FR-9): a both-engine call counts once in M and N and in `both`; a failed
    remote call counts in M, N and `failed`; a failed local call in M only."""
    rows = (many(5, 1, "local") + many(2, 1, "remote") + [row(1, "local+remote"),
            row(1, "remote+local"), row(1, "remote", ok=False), row(1, "local", ok=False)])
    m = build(rows, mode="local-first", mode_mtime=at(40))
    assert m["status"] == "ok" and m["error"] is None, m
    assert (m["calls"], m["remote"], m["both"], m["failed"], m["share_pct"]) == \
        (11, 5, 2, 1, 45.5), m
    assert EVERY_KEY <= set(m), sorted(EVERY_KEY - set(m))


def ec01_both_orders_and_a_capped_string_count_once_as_both():
    """EC-01: `remote+local` and the 4-name capped `local+remote+xxxx+w` are both-engine."""
    m = build([row(1, "remote+local"), row(1, "local+remote+xxxx+w"), row(1, "remote+xxxx")])
    assert (m["calls"], m["remote"], m["both"]) == (3, 3, 2), m


def ec09_a_failed_row_with_no_engine_counts_nowhere():
    """EC-09: a balancer 503 or a balancer that is down writes a failure row with no engine."""
    m = build([row(1, "remote"), row(1, ok=False), row(1, ok=False, tool="search")])
    assert (m["calls"], m["remote"], m["failed"]) == (1, 1, 0), m


# ---- T-02, EC-02: untagged rows and bad timestamps ---------------------------------------
def t02_untagged_rows_are_excluded_and_coverage_is_the_first_tagged_day():
    """T-02 (FR-5): no engine, "", None, 7, "gpu" and "x+y" never count; pre-#19 rows are
    older; coverage_from is the first tagged local day, shown as "since" in the terminal."""
    rows = many(5, 20, None) + [row(5, "local"), row(4, "remote")]
    for bad in ("", None, 7, "gpu", "x+y", ["remote"]):
        rows.append(dict(row(3), engine=bad))
    m = build(rows)
    assert (m["calls"], m["remote"]) == (2, 1), m
    assert m["coverage_from"] == day(5) and m["partial"] is True, m
    assert f"since {day(5)}" in "\n".join(lines_of(m)), lines_of(m)


def ec02_a_bad_timestamp_skips_the_row_and_a_future_row_is_not_drawn():
    """EC-02: a string, bool, negative, huge, NaN or missing ts skips the row, never raises.
    A future row counts in the window (as ledger_totals does) but no day past today is drawn."""
    rows = [row(1, "remote")]
    for ts in ("yesterday", True, False, -5, 0, 1e20, float("nan"), float("inf"), None, [1]):
        rows.append(dict(row(1, "remote"), ts=ts))
    rows.append({k: v for k, v in row(1, "remote").items() if k != "ts"})
    m = build(rows)
    assert (m["calls"], m["remote"]) == (1, 1), m
    future = build([row(1, "local"), row(-2, "remote")])
    assert (future["calls"], future["remote"]) == (2, 1), future
    assert future["days"][-1]["day"] == TODAY.isoformat(), future["days"]


# ---- T-03..T-05, T-21: the mode a row ran in ---------------------------------------------
def t03_every_row_after_the_mode_file_is_overflow_in_local_first():
    m = build(many(3, 2, "remote") + many(5, 2, "local"), mode="local-first", mode_mtime=at(30))
    assert m["by_mode"] == {"local-first": 3}, m["by_mode"]
    assert (m["mode_now"], m["mode_since"]) == ("local-first", day(30)), m
    assert "3 of 8 calls  37.5%  all overflow (local-first)" in lines_of(m)[0], lines_of(m)


def t04_rows_before_the_mode_file_changed_are_mode_not_recorded():
    """T-04 (FR-2): without a row mode, a row before the mode file's mtime is unrecorded;
    "overflow" attaches only to the local-first count."""
    rows = [row(10, "remote"), row(8, "remote"), row(4, "remote"), row(2, "remote")]
    m = build(rows, mode="local-first", mode_mtime=at(6))
    assert m["by_mode"] == {"unrecorded": 2, "local-first": 2}, m["by_mode"]
    head = lines_of(m)[0]
    assert "2 overflow (local-first)" in head and "2 mode not recorded" in head, head
    assert head.count("overflow") == 1, head


def t05_another_mode_is_never_called_overflow():
    m = build(many(4, 2, "remote") + many(4, 2, "local"), mode="balanced", mode_mtime=at(30))
    assert m["by_mode"] == {"balanced": 4}, m["by_mode"]
    head = lines_of(m)[0]
    assert "by mode (balanced)" in head and "overflow" not in head, head
    rf = build(many(4, 2, "remote"), mode="remote-first", mode_mtime=at(30))
    assert "by mode (remote-first), not overflow" in lines_of(rf)[0], lines_of(rf)
    mixed = build([row(3, "remote", mode="local-first"), row(3, "remote", mode="balanced"),
                   row(3, "remote", mode="balanced")], mode="local-first", mode_mtime=at(1))
    head = lines_of(mixed)[0]
    assert "1 overflow (local-first) · 2 by mode (balanced)" in head, head


def t21_a_valid_row_mode_wins_and_an_invalid_one_falls_back():
    """T-21 (FR-2, FR-12, D-1): a row's own mode beats a contradicting mode file; a mode
    not in routing_mode.MODES falls back to the mtime rule."""
    good = build([row(2, "remote", mode="local-first"), row(2, "remote", mode="remote-only")],
                 mode="balanced", mode_mtime=at(30))
    assert good["by_mode"] == {"local-first": 1, "remote-only": 1}, good["by_mode"]
    bad = [row(2, "remote", mode=m) for m in ("Local-First", "x" * 500, 7, ["local-first"],
                                               {"a": 1}, "")]
    m = build(bad, mode="balanced", mode_mtime=at(30))
    assert m["by_mode"] == {"balanced": 6}, m["by_mode"]
    early = build(bad, mode="balanced", mode_mtime=at(1))
    assert early["by_mode"] == {"unrecorded": 6}, early["by_mode"]


def ec05_an_unreadable_mode_file_makes_every_unmoded_row_unrecorded():
    """EC-05: garbage, or a directory, gives read_mode a note: the report never guesses."""
    for kind in ("garbage", "dir"):
        with setup(backends=REMOTE):
            if kind == "garbage":
                with open(MODE_FILE, "w") as f:
                    f.write("warp-speed\n")
            else:
                os.mkdir(MODE_FILE)
            m = em.build(iter([row(2, "remote"), row(2, "remote", mode="balanced"),
                               row(2, "local")]), cost._cutoff(30), TODAY.isoformat())
        assert m["by_mode"] == {"unrecorded": 1, "balanced": 1}, (kind, m["by_mode"])
        assert m["mode_now"] is None and m["mode_note"], (kind, m)
        assert "1 mode not recorded" in lines_of(m)[0], lines_of(m)
        assert "mode not recorded" in em.html_section(m), kind


def no_mode_file_means_the_current_mode_for_every_row():
    """The mode file is written only by an explicit switch; with none, the mode is the
    default (or IGORLM_MODE) and has been for every row."""
    m = build([row(40, "remote"), row(1, "remote")], days=None)
    assert m["by_mode"] == {"local-first": 2} and m["mode_since"] is None, m


# ---- T-06..T-08, EC-03, EC-07, EC-08, EC-10: days and months ------------------------------
def t06_the_strip_has_three_states_and_an_absolute_scale():
    """T-06 (FR-3): the day range starts at coverage when the window starts earlier; a day
    with no calls is ·, with calls but none remote _, else ▁..█ on an ABSOLUTE scale rounded
    up. The peak is the day the remote engine served the most calls; a tie goes to the
    latest day."""
    rows = (many(2, 20, "local") + many(1, 18, "remote") + many(99, 18, "local")
            + many(13, 17, "remote") + many(87, 17, "local") + many(41, 16, "remote")
            + many(59, 16, "local") + many(1, 15, "remote") + many(41, 14, "remote")
            + many(59, 14, "local"))
    m = build(rows, mode="local-first", mode_mtime=at(60))
    assert m["days"][0]["day"] == day(20) and len(m["days"]) == 21, m["days"][:2]
    assert m["days"][1] == {"day": day(19), "calls": 0, "remote": 0, "both": 0, "failed": 0,
                            "share_pct": None}, m["days"][1]
    assert m["peak"] == {"day": day(14), "calls": 100, "remote": 41, "share_pct": 41.0}, m["peak"]
    line = by_day_line(lines_of(m))
    assert f"by day since {day(20)}" in line, line
    assert "_·▁▂▄█▄" + "·" * 14 in line, line
    assert f"busiest {day(14)}: 41 of 100 (41%)" in "\n".join(lines_of(m)), lines_of(m)


def t07_all_time_caps_the_days_and_not_the_months():
    """T-07 (FR-3): --all over 100 days of history draws the last DAY_CAP days only."""
    rows = [row(n, "local" if n % 3 else "remote") for n in range(100)]
    m = build(rows, days=None)
    assert em.DAY_CAP == 60 and len(m["days"]) == 60 and m["days_capped"] is True, len(m["days"])
    assert m["days"][0]["day"] == day(59) and m["days"][-1]["day"] == day(0)
    assert sum(x["calls"] for x in m["months"]) == 100, m["months"]
    assert m["months"][0]["month"] == day(99)[:7], m["months"][0]
    assert "last 60 days" in "\n".join(lines_of(m)), lines_of(m)
    assert any("last 60 days" in n for n in em.notes(m)), em.notes(m)


def t08_months_start_at_tracking_and_the_first_is_partial():
    """T-08 (FR-4): month rows are all-time and chronological from the month tracking began;
    that month is partial (†) unless tracking began on its 1st."""
    def ts(iso):
        return dt.datetime.fromisoformat(iso).timestamp()

    rows = [{"ts": ts("2026-09-20T12:00"), "ok": True}]                       # pre-#19
    rows += [{"ts": ts("2026-10-15T09:30"), "engine": "remote"},
             {"ts": ts("2026-10-20T12:00"), "engine": "local"},
             {"ts": ts("2026-10-20T13:00"), "engine": "local"},
             {"ts": ts("2026-11-02T12:00"), "engine": "remote"},
             {"ts": ts("2026-11-02T12:30"), "engine": "local"}]
    with setup():
        m = em.build(iter(rows), None, "2026-11-03")
    got = [(x["month"], x["calls"], x["remote"], x["share_pct"], x["partial"]) for x in m["months"]]
    assert got == [("2026-10", 3, 1, 33.3, True), ("2026-11", 2, 1, 50.0, False)], got
    text = "\n".join(lines_of(m))
    assert "2026-10†" in text and "2026-11†" not in text and "† tracking began 2026-10-15" in text
    with setup():
        first = em.build(iter([{"ts": ts("2026-10-01T08:00"), "engine": "local"}]), None,
                         "2026-10-02")
    assert first["months"][0]["partial"] is False, first["months"]


def ec03_tracked_history_but_none_in_the_window():
    """EC-03: `--days 1` on an idle day: a dash line naming tracking, never a 0.0%."""
    m = build([row(10, "remote"), row(9, "local")], days=1)
    assert m["calls"] == 0 and m["share_pct"] is None, m
    head = lines_of(m)[0]
    assert f"— no calls reached an engine in this window (tracked since {day(10)})" in head, head
    assert "0.0%" not in head and "%" not in head, head
    assert "no calls reached an engine in this window" in em.html_section(m)


def ec07_rows_either_side_of_midnight_fall_on_their_local_days():
    """EC-07: 23:59 and 00:01 local are two days, as cost.ledger_totals places them."""
    rows = [row(2, "local", hh=23, mm=59), row(1, "remote", hh=0, mm=1)]
    m = build(rows)
    by = {x["day"]: x["calls"] for x in m["days"]}
    assert (by[day(2)], by[day(1)]) == (1, 1), by
    with tempfile.TemporaryDirectory() as d:
        k = cost_kw(d, rows)
        assert cost.ledger_totals(path=k["ledger_path"], days=2)["calls"] == 1
    assert build(rows, days=2)["calls"] == 1


def ec08_configured_but_unused_has_no_peak():
    """EC-08: no remote calls in the window: no peak text, no busiest tile, strip all _/·."""
    m = build([row(3, "local"), row(1, "local")], backends=REMOTE)
    assert m["remote"] == 0 and m["peak"] is None, m
    text = "\n".join(lines_of(m))
    assert "busiest" not in text and "Busiest" not in em.html_section(m), text
    strip = by_day_line(lines_of(m)).split()[-1]
    assert set(strip) <= {"_", "·"}, strip


def ec10_one_day_and_all_time_windows():
    """EC-10: days=1 is today only; days=None (cost_report days=0) respects DAY_CAP."""
    rows = [row(n, "remote" if n % 2 else "local") for n in range(0, 90, 3)]
    one = build(rows, days=1)
    assert [x["day"] for x in one["days"]] == [TODAY.isoformat()], one["days"]
    assert one["calls"] == 1, one
    everything = build(rows, days=None)
    assert len(everything["days"]) == em.DAY_CAP and everything["calls"] == len(rows)


# ---- T-09, EC-04: when the section exists -------------------------------------------------
def t09_the_section_needs_a_tagged_row_and_a_remote():
    """T-09 (FR-6, NFR-2): (a) no tagged row → None, whatever the files say; (b) local rows,
    no [engine.remote] → None; (c) local rows, remote configured → shown at 0.0%; (d) remote
    rows, no backends.toml → shown."""
    for backends in (REMOTE, LOCAL, "not = [valid", None):
        for mode in ("balanced", "garbage", None):
            got = build(many(3, 1, None), backends=backends, mode=mode)
            assert got is None, (backends, mode, got)
    assert build(many(3, 1, "local"), backends=LOCAL) is None
    c = build(many(3, 1, "local"), backends=REMOTE)
    assert "0 of 3 calls  0.0%  no overflow (local-first)" in lines_of(c)[0], lines_of(c)
    d = build([row(1, "remote")], backends=None)
    assert d is not None and d["remote"] == 1, d


def ec04_an_unusable_backends_file_is_not_configured():
    """EC-04: invalid TOML, a directory, an absent file, or a bad label: not configured."""
    for backends in ("not = [valid", "dir", None, REMOTE + "label = 7\n",
                     REMOTE.replace('url = "http://127.0.0.1:1234"\nmodel = "r"', 'model = "r"')):
        with setup(backends=None if backends == "dir" else backends):
            if backends == "dir":
                os.mkdir(BACKENDS)
            local = em.build(iter(many(2, 1, "local")), cost._cutoff(30), TODAY.isoformat())
            remote = em.build(iter([row(1, "remote")]), cost._cutoff(30), TODAY.isoformat())
        assert local is None, (backends, local)
        assert remote is not None and remote["label"] is None, (backends, remote)


# ---- T-10, T-11, EC-06: HTML ----------------------------------------------------------------
def t10_the_html_section_has_tiles_columns_legend_and_tables():
    rows = (many(3, 3, "remote") + many(7, 3, "local") + many(1, 2, "remote")
            + many(1, 2, "local+remote") + many(2, 1, "local") + [row(1, "remote", ok=False)])
    m = build(rows, mode="local-first", mode_mtime=at(30))
    h = em.html_section(m)
    assert "<h2>Remote engine &mdash; overflow</h2>" in h, h[:200]
    for part in ('class="kpis"', "<svg", 'role="img"', 'class="legend"', "<table>",
                 "<details><summary>Per day</summary>", "Served by the remote engine",
                 "Busiest day", "Routing mode"):
        assert part in h, part
    cols = columns(h)
    assert set(cols) == {day(3), day(2), day(1)}, sorted(cols)
    k = [(float(c["data-remote-h"]) / int(c["data-remote"]), "r") for c in cols.values()
         if int(c["data-remote"])]
    k += [(float(c["data-local-h"]) / (int(c["data-calls"]) - int(c["data-remote"])), "l")
          for c in cols.values() if int(c["data-calls"]) > int(c["data-remote"])]
    assert max(v for v, _ in k) - min(v for v, _ in k) < 0.02, k
    assert "remote 3 of 10 calls (30%)" in cols[day(3)]["data-tip"], cols[day(3)]
    assert "1 also on local" in cols[day(2)]["data-tip"], cols[day(2)]
    assert "1 failed" in cols[day(1)]["data-tip"], cols[day(1)]
    assert not re.search(r'(src|href)\s*=\s*"https?:', h), "no network"


def remote_fill(h, engine):
    return set(re.findall(r'data-engine="%s"[^>]*fill="([^"]+)"' % engine, h))


def t11_colour_follows_the_engine_not_its_share():
    """T-11 (FR-7): remote is --series-1 and local --deemph whether either dominates."""
    local_heavy = build(many(1, 1, "remote") + many(20, 1, "local"), mode="local-first")
    remote_heavy = build(many(20, 1, "remote") + many(1, 1, "local"), mode="remote-first")
    for m in (local_heavy, remote_heavy):
        h = em.html_section(m)
        assert remote_fill(h, "remote") == {"var(--series-%d)" % (em.REMOTE_SLOT + 1)}, h
        assert remote_fill(h, "local") == {"var(--deemph)"}, h
        assert "--series-2" not in h, "the section uses one hue only"


def ec06_hostile_modes_and_labels_never_reach_the_page_unescaped():
    """EC-06 (NFR-8): a row mode of <script> falls back (not in MODES); a hostile label is
    escaped in HTML and stripped of control characters in the terminal."""
    rows = [row(1, "remote", mode="<script>alert(1)</script>"), row(1, "remote", mode="y" * 500)]
    m = build(rows, backends=REMOTE + 'label = "<b>Peer\\u001b[31m</b>"\n')
    assert m["by_mode"] == {"local-first": 2}, m["by_mode"]
    h = em.html_section(m)
    assert "<script>" not in h and "<b>" not in h and "&lt;b&gt;Peer" in h, h[:400]
    assert "\x1b" not in "\n".join(lines_of(m)), lines_of(m)


def t24_the_label_names_the_engine_everywhere():
    """D-3: backends.toml's optional [engine.remote] `label` names the engine in both views
    and the notes; without one the report says "remote engine". No machine name in code."""
    m = build([row(1, "remote"), row(1, "local")], backends=LABELLED)
    assert m["label"] == "PeerBox" and em.display_name(m) == "PeerBox", m
    assert lines_of(m)[0].startswith("  PeerBox"), lines_of(m)
    h = em.html_section(m)
    assert "<h2>PeerBox &mdash; overflow</h2>" in h and "Served by PeerBox" in h, h[:300]
    assert any("PeerBox" in n for n in em.notes(m)), em.notes(m)
    plain_m = build([row(1, "remote")], backends=REMOTE)
    assert plain_m["label"] is None and em.display_name(plain_m) == "remote engine"
    long = build([row(1, "remote")], backends=REMOTE + 'label = "%s"\n' % ("Z" * 80))
    assert all(len(ln) <= 100 for ln in lines_of(long)), lines_of(long)
    with open(EM_PATH) as f:
        assert "HomeServer" not in f.read(), "the code names no machine"


# ---- T-13, T-15: notes and widths, in engine_mix's own views ---------------------------------
TAGGED = (many(30, 30, None) + many(4, 3, "remote") + many(6, 3, "local")
          + many(2, 2, "local+remote") + many(8, 2, "local") + [row(1, "remote", ok=False)])
NOTE_PHRASES = ("only when local is busy or down", "mode file", "calls that reached an engine",
                "also ran on local")


def t13_the_notes_say_what_overflow_the_mode_and_the_share_mean():
    """T-13 (FR-10): the overflow definition, the mode source, the denominator and what
    "also ran on local" means; the section's notes name each."""
    m = build(TAGGED, mode="local-first", mode_mtime=at(40))
    text = flat(" ".join(em.notes(m)))
    for p in NOTE_PHRASES:
        assert p in text, p
    assert (m["calls"], m["remote"], m["share_pct"]) == (21, 7, 33.3), m
    assert "  remote engine   7 of 21 calls  33.3%  all overflow (local-first)" in lines_of(m)


def big_mix():
    """A real mix with every count pushed to 7 digits and a four-way mode split."""
    m = build([row(n, "remote" if n % 2 else "local") for n in range(70)], days=None,
              backends=REMOTE + 'label = "%s"\n' % ("W" * 40))
    m.update(calls=9_999_999, remote=9_999_998, both=9_999_997, failed=9_999_996,
             share_pct=100.0, by_mode={"local-first": 3_333_333, "balanced": 3_333_333,
                                       "remote-first": 3_333_331, "unrecorded": 1})
    for x in m["days"] + m["months"]:
        x.update(calls=9_999_999, remote=9_999_998, share_pct=100.0)
    m["peak"] = dict(m["days"][-1])
    return m


def t15_every_line_fits_and_paint_never_widens_it():
    """T-15 (NFR-10): <= 100 columns with 7-digit counts and the longest qualifier, painted
    or not; the paint function paints the strip."""
    hue = "\x1b[38;2;57;135;229m"
    m = big_mix()
    for ln in lines_of(m):
        assert len(ln) <= 100, (len(ln), ln)
    painted = em.terminal_lines(m, 100, lambda t: hue + t + "\x1b[0m", lambda t: t)
    for ln in painted:
        assert len(re.sub(r"\x1b\[[0-9;]*m", "", ln)) <= 100, ln
    assert hue in by_day_line(painted), "the strip wears the remote hue"
    assert ESC not in "\n".join(lines_of(m))


# ---- T-34 (D-6): one engine -------------------------------------------------------------------
def t34_one_engine_and_no_remote_rows_is_one_line():
    """T-34 (FR-8, D-6): only [engine.local] and no remote rows: no section, one note."""
    with setup(backends=LOCAL):
        assert em.build(iter(many(3, 1, "local")), cost._cutoff(30), TODAY.isoformat()) is None
        assert em.absent_note() == "One engine configured — nothing overflows"
    with setup(backends=REMOTE):
        assert "nothing overflows" not in em.absent_note(), "a second engine is configured"


# ---- T-16, T-17: portability and imports --------------------------------------------------
COMPAT = [EM_PATH, os.path.join(ROOT, "igorlm", "backends.py"),
          os.path.join(ROOT, "igorlm", "server.py"), os.path.abspath(__file__)]


def older_pythons():
    """Interpreters of 3.11 or 3.12 found on this host (PATH, then uv's managed ones) that
    really start. A name on PATH is not always one: a package manager's launcher for a
    Python that has since been removed is found by name and runs nothing (seen on a Windows
    machine, 2026-12-20: "Cannot find file at ...python.exe")."""
    found = [shutil.which(n) for n in ("python3.11", "python3.12")]
    uv = os.path.expanduser("~/.local/share/uv/python")
    found += glob.glob(os.path.join(uv, "cpython-3.1[12]*", "bin", "python3.1[12]"))
    return sorted(p for p in {os.path.realpath(p) for p in found if p} if _starts(p))


def _starts(python):
    """Whether `python` runs a program at all."""
    try:
        return subprocess.run([python, "-c", "pass"], capture_output=True,
                              timeout=60).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def t16_sources_parse_and_compile_as_python_3_11():
    """T-16 (NFR-1): ast with feature_version=(3, 11), then a real byte-compile on each
    3.11/3.12 found (ast alone misses a same-quote nested f-string, PEP 701)."""
    for path in COMPAT:
        with open(path) as f:
            ast.parse(f.read(), filename=path, feature_version=(3, 11))
    pythons = older_pythons()
    if not pythons:
        print("  SKIP byte-compile: no python3.11/3.12 here; the ast check above still ran")
        return
    with tempfile.TemporaryDirectory() as tmp:
        for py in pythons:
            for path in COMPAT:
                r = subprocess.run([py, "-c", "import py_compile, sys; py_compile.compile("
                                    "sys.argv[1], cfile=sys.argv[2], doraise=True)", path,
                                    os.path.join(tmp, "x.pyc")], capture_output=True,
                                   text=True, timeout=60)
                assert r.returncode == 0, f"{py} cannot compile {path}:\n{r.stderr}"
    print(f"  (also compiled on: {', '.join(pythons)})")


def t17_engine_mix_is_stdlib_only_and_never_imports_cost():
    """T-17 (NFR-1): engine_mix imports the stdlib, routing_mode, backends and ledger_stats
    only, never cost or GTK."""
    with open(EM_PATH) as f:
        tree = ast.parse(f.read())
    mods = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            mods |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            mods |= ({f"igorlm.{a.name}" for a in node.names} if node.module == "igorlm"
                     else {node.module})
    outside = {m for m in mods if m.split(".")[0] not in sys.stdlib_module_names}
    assert outside == {"igorlm.routing_mode", "igorlm.backends", "igorlm.ledger_stats"}, \
        outside


# ---- IT-01: a realistic ledger, end to end ---------------------------------------------------
def realistic_rows():
    """200 pre-#19 rows, then tagged rows from 10 days before this month began to today,
    with failures, both-engine calls, untagged post-#19 rows (vision, cost_report), rows
    that carry a mode (D-4) and a mode switch the mode file dates."""
    span = (TODAY - TODAY.replace(day=1)).days + 10
    rows = [row(span + 1 + n % 40) for n in range(200)]
    for n in range(span + 1):
        rows += many(6, n, "local") + many(n % 4, n, "remote")
        rows += [row(n, "local+remote"), row(n, None, tool="describe_image"),
                 row(n, None, tool="cost_report")]
        if n % 5 == 0:
            rows += [row(n, "remote", ok=False), row(n, "local", ok=False)]
        if n % 7 == 0:
            rows.append(row(n, "remote", mode="balanced"))
    return rows, span


def it01_one_ledger_the_same_figures_in_every_view():
    rows, span = realistic_rows()
    m = build(rows, days=60, mode="local-first", mode_mtime=at(span // 2))
    n, calls, share = m["remote"], m["calls"], m["share_pct"]
    assert m["coverage_from"] == day(span) and not m["days_capped"], m["coverage_from"]
    assert sum(x["calls"] for x in m["months"]) == calls, "the window covers all of it"
    assert sum(x["remote"] for x in m["months"]) == n
    assert sum(x["calls"] for x in m["days"]) == calls and len(m["days"]) == span + 1
    assert len(m["months"]) >= 2 and m["months"][0]["partial"] is not None
    assert sum(m["by_mode"].values()) == n and set(m["by_mode"]) == \
        {"local-first", "balanced", "unrecorded"}, m["by_mode"]
    assert f"{n:,} of {calls:,} calls  {share:.1f}%" in lines_of(m)[0], lines_of(m)
    page = em.html_section(m)
    assert f"{n:,} of {calls:,} calls" in page and f"{share:.1f}%" in page
    assert calls < len(rows), "untagged rows are in the ledger, not the mix"


# ---- T-30 (FR-17, Task 5.1): N engines, `rank` and the saved model list ---------------------
THREE = REMOTE.replace("[engine.remote]", "[engine.box2]") + (
    '\n[engine.box3]\nurl = "http://127.0.0.1:1238"\nmodel = "b3"\ncontext_budget = 8192\n')
REMOTE_AND_BOX2 = REMOTE + ('\n[engine.box2]\nurl = "http://127.0.0.1:1239"\nmodel = "b2"\n'
                            'context_budget = 8192\n')


def saved_list(spread="fill-first", order=("local", "box2", "box3")):
    """A schema-1 models.json naming THREE's engines (TOML references) in `order`."""
    doc = {"schema": 1, "version": 3, "connection": {}, "spread": spread, "vision": "auto",
           "entries": [{"name": n, "enabled": True, "autoload": n == "local",
                        "location": "local" if n == "local" else "unknown"} for n in order]}
    assert backends.selection_problem(doc) == "", backends.selection_problem(doc)
    return doc


def ranked(days_ago, engine, rank, mode="ordered:fill-first", **kw):
    """A ledger row as Phase 3's daemon writes it: `mode` and the call's highest `rank`."""
    return dict(row(days_ago, engine, mode=mode, **kw), rank=rank)


def t30_fill_first_rank_above_zero_is_overflow_with_per_engine_counts():
    """T-30: ordered:fill-first rows at rank 0/1/2 across three engines are overflow twice;
    every engine but local is remote in the two-colour count; each engine has its count."""
    rows = [ranked(2, "local", 0), ranked(2, "box2", 1), ranked(2, "box3", 2, ok=False)]
    m = build(rows, backends=THREE, models=saved_list(), models_mtime=at(10))
    assert (m["calls"], m["remote"], m["overflow"]) == (3, 2, 2), m
    per = {e["name"]: (e["calls"], e["overflow"], e["failed"]) for e in m["engines"]}
    assert per == {"local": (1, 0, 0), "box2": (1, 1, 0), "box3": (1, 1, 1)}, per
    assert m["remotes"] == 2 and em.display_name(m) == "remote engines", m
    assert m["by_mode"] == {"ordered:fill-first": 2}, m["by_mode"]
    h = em.html_section(m)
    for part in ('Overflow</div><div class="value">2 of 3 calls', "<h3>By engine</h3>",
                 ">box3<"):
        assert part in h, part
    text = "\n".join(lines_of(m))
    assert "overflow" in text and "box3" in text, text


def t30_rank_on_a_list_first_remote_engine_is_not_overflow():
    """T-30: the list's first model is not overflow even when it is not `local`."""
    rows = [ranked(2, "box2", 0), ranked(2, "box2", 0), ranked(2, "local", 1)]
    m = build(rows, backends=THREE, models=saved_list(order=("box2", "local", "box3")),
              models_mtime=at(10))
    assert (m["calls"], m["remote"], m["overflow"]) == (3, 2, 1), m


def t30_round_robin_rank_is_by_spread_never_overflow():
    """T-30: under ordered:round-robin a rank-1 row serves by spread: zero overflow."""
    rows = [ranked(2, "box2", 1, mode="ordered:round-robin"),
            ranked(2, "local", 0, mode="ordered:round-robin")]
    m = build(rows, backends=THREE, models=saved_list("round-robin"), models_mtime=at(10))
    assert (m["calls"], m["remote"], m["overflow"]) == (2, 1, 0), m
    assert "by spread" in em.qualifier(m), em.qualifier(m)


def t30_rows_without_rank_and_legacy_rows_keep_todays_reading():
    """T-30: an ordered row without `rank` (an older daemon) reads by mode, never overflow; a
    legacy-mode row is classified exactly as before (local-first remote = overflow, a
    remote-first row and a local-first rank are not read by rank)."""
    rows = [row(2, "box2", mode="ordered:fill-first"),
            ranked(2, "remote", 0, mode="local-first"),      # legacy: rank is ignored
            row(2, "remote", mode="remote-first"), row(2, "local", mode="local-first")]
    m = build(rows, backends=REMOTE_AND_BOX2, mode="local-first", mode_mtime=at(30))
    assert (m["calls"], m["remote"], m["overflow"]) == (4, 3, 1), m
    assert m["by_mode"] == {"ordered:fill-first": 1, "local-first": 1, "remote-first": 1}, \
        m["by_mode"]
    per = {e["name"]: (e["calls"], e["overflow"]) for e in m["engines"]}
    assert per == {"local": (1, 0), "remote": (2, 1), "box2": (1, 0)}, per


def t30_a_save_never_reclassifies_mode_less_history():
    """T-30, H2-16: with models.json present, a mode-less row older than its mtime keeps the
    mode file's attribution (local-first, overflow as today); a newer one is
    ordered:<spread> (no rank: by list order, not overflow). The Routing mode tile reads the
    saved list: its spread, first model and save day."""
    rows = [row(12, "box2"), row(12, "local"), row(3, "box2"), row(3, "local")]
    m = build(rows, backends=THREE, mode="local-first", mode_mtime=at(30),
              models=saved_list(order=("box3", "local", "box2")), models_mtime=at(5))
    assert m["by_mode"] == {"local-first": 1, "ordered:fill-first": 1}, m["by_mode"]
    assert m["overflow"] == 1, m
    assert (m["mode_now"], m["mode_since"], m["list_first"]) == \
        ("ordered:fill-first", day(5), "box3"), m
    tile = em.html_section(m)
    assert "box3" in tile and "fill-first" in tile, tile
    before = build(rows, backends=THREE, mode="local-first", mode_mtime=at(30))
    assert before["by_mode"] == {"local-first": 2} and before["overflow"] == 2, before
    assert (before["mode_now"], before["list_first"]) == ("local-first", None), before


def t30_a_broken_backends_toml_hides_neither_the_save_nor_its_engines():
    """T-30 (round 1 M3): with backends.toml unusable and a list saved, the tile and the
    attribution still read models.json (stored_selection, no TOML), and rows naming the
    list's engines still count."""
    rows = [ranked(2, "box2", 1), row(2, "box3"), row(2, "local")]
    m = build(rows, backends="[engine.local\nbroken", models=saved_list(),
              models_mtime=at(10))
    assert (m["calls"], m["remote"], m["overflow"]) == (3, 2, 1), m
    assert (m["mode_now"], m["list_first"]) == ("ordered:fill-first", "local"), m
    assert m["by_mode"] == {"ordered:fill-first": 2}, m["by_mode"]


def t30_a_corrupt_models_json_reads_as_its_fail_closed_list():
    """T-30: an unusable models.json is the fail-closed list ([engine.local], fill-first):
    the tile names it, and newer mode-less rows are ordered:fill-first, never overflow."""
    with setup(backends=THREE, mode="local-first", mode_mtime=at(30)):
        with open(MODELS, "w") as f:
            f.write("{not json")
        os.utime(MODELS, (at(5), at(5)))
        m = em.build(iter([row(3, "box2"), row(12, "box2")]), cost._cutoff(30),
                     TODAY.isoformat())
    assert (m["mode_now"], m["list_first"]) == ("ordered:fill-first", "local"), m
    assert m["by_mode"] == {"ordered:fill-first": 1, "local-first": 1}, m["by_mode"]
    assert m["overflow"] == 1, m


def t30_a_garbage_mode_file_keeps_its_note_after_a_save():
    """Round 1 L3: after a save the tile reads the list, but a garbage mode file's note,
    which explains why older mode-less rows are "unrecorded", is kept."""
    rows = [row(12, "box2"), row(3, "box2")]
    m = build(rows, backends=THREE, mode="garbage!", mode_mtime=at(30),
              models=saved_list(), models_mtime=at(5))
    assert m["by_mode"] == {"unrecorded": 1, "ordered:fill-first": 1}, m["by_mode"]
    assert m["mode_note"], m


def t30_an_unknown_engine_name_still_counts_nowhere():
    """T-30 with T-02: a name no config declares ("gpu") stays out; a configured third
    engine counts."""
    m = build([row(2, "gpu"), row(2, "box3"), row(2, "local+box3")], backends=THREE,
              mode="local-first", mode_mtime=at(30))
    assert (m["calls"], m["remote"], m["both"]) == (2, 2, 1), m


TESTS = [t01_counts_calls_remote_both_and_failed,
         ec01_both_orders_and_a_capped_string_count_once_as_both,
         ec09_a_failed_row_with_no_engine_counts_nowhere,
         t02_untagged_rows_are_excluded_and_coverage_is_the_first_tagged_day,
         ec02_a_bad_timestamp_skips_the_row_and_a_future_row_is_not_drawn,
         t03_every_row_after_the_mode_file_is_overflow_in_local_first,
         t04_rows_before_the_mode_file_changed_are_mode_not_recorded,
         t05_another_mode_is_never_called_overflow,
         t21_a_valid_row_mode_wins_and_an_invalid_one_falls_back,
         ec05_an_unreadable_mode_file_makes_every_unmoded_row_unrecorded,
         no_mode_file_means_the_current_mode_for_every_row,
         t06_the_strip_has_three_states_and_an_absolute_scale,
         t07_all_time_caps_the_days_and_not_the_months,
         t08_months_start_at_tracking_and_the_first_is_partial,
         ec03_tracked_history_but_none_in_the_window,
         ec07_rows_either_side_of_midnight_fall_on_their_local_days,
         ec08_configured_but_unused_has_no_peak,
         ec10_one_day_and_all_time_windows,
         t09_the_section_needs_a_tagged_row_and_a_remote,
         ec04_an_unusable_backends_file_is_not_configured,
         t10_the_html_section_has_tiles_columns_legend_and_tables,
         t11_colour_follows_the_engine_not_its_share,
         ec06_hostile_modes_and_labels_never_reach_the_page_unescaped,
         t24_the_label_names_the_engine_everywhere,
         t13_the_notes_say_what_overflow_the_mode_and_the_share_mean,
         t15_every_line_fits_and_paint_never_widens_it,
         t34_one_engine_and_no_remote_rows_is_one_line,
         t16_sources_parse_and_compile_as_python_3_11,
         t17_engine_mix_is_stdlib_only_and_never_imports_cost,
         it01_one_ledger_the_same_figures_in_every_view,
         t30_fill_first_rank_above_zero_is_overflow_with_per_engine_counts,
         t30_rank_on_a_list_first_remote_engine_is_not_overflow,
         t30_round_robin_rank_is_by_spread_never_overflow,
         t30_rows_without_rank_and_legacy_rows_keep_todays_reading,
         t30_a_save_never_reclassifies_mode_less_history,
         t30_an_unknown_engine_name_still_counts_nowhere,
         t30_a_broken_backends_toml_hides_neither_the_save_nor_its_engines,
         t30_a_corrupt_models_json_reads_as_its_fail_closed_list,
         t30_a_garbage_mode_file_keeps_its_note_after_a_save]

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
