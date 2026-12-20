#!/usr/bin/env python3
"""Tests for the performance report (feature_performance_report Phases 3 and 5).

`igorlmctl performance` recalculates everything (both indexes caught up, or rebuilt from
scratch when damaged, when their code changed, or with --full) and reports sections a-e:
the headline, Claude's use of IgorLM, IgorLM's own performance, the overflow to the
second engine and the data coverage. Pinned here:

  * the "since coverage" column uses the same days for spend and offset (T-16),
  * every figure carries its provenance (T-17), gather() is JSON with the section keys
    (T-18), the coverage section's contents (T-19), the CLI's flags (T-24),
  * section isolation with real failing inputs: a ledger that is a directory, no ledger,
    a malformed pricing.toml (T-26, EC-06, EC-07),
  * end to end through the real CLI: a forced rebuild, a second run that only refreshes, a
    changed fingerprint, a held lock (IT-01, IT-02, IT-04, IT-05),
  * the page, the progress page, the progress protocol and the terminal (Phase 5),
  * the 30-day series in gather() (feature_dashboard FR-60, T-100): igorlm.per_tool_daily
    and headline.savings_daily, from the one ledger read the report already makes.

Every input is a real file in a temp tree (transcripts, ledger, mode file, backends.toml,
settings), and the CLI runs as a real child process. Nothing is mocked. Hermetic (NFR-9):
every IGORLM_* path and HOME point into the temp tree BEFORE any igorlm import, so
nothing here reads ~/.claude, ~/.config/igorlm or ~/.local/state/igorlm.

Run: python3 tests/test_performance.py
"""
import ast
import atexit
import datetime as dt
import getpass
import glob
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))
import desktop_stage  # noqa: E402
from igorlm.hostos import locks  # noqa: E402
from igorlm.hostos import tools as hosttools  # noqa: E402

SAFE = tempfile.mkdtemp(prefix="igorlm-performance-test-")
atexit.register(shutil.rmtree, SAFE, True)
STATE = os.path.join(SAFE, "home", ".local", "state", "igorlm")
PROJECTS = os.path.join(SAFE, "projects")
ENV = {"HOME": os.path.join(SAFE, "home"),
       "IGORLM_USAGE_INDEX": os.path.join(STATE, "usage-index.json"),
       "IGORLM_EFF_INDEX": os.path.join(STATE, "effectiveness-index.json"),
       "IGORLM_LEDGER": os.path.join(STATE, "ledger.jsonl"),
       "IGORLM_CLAUDE_PROJECTS": PROJECTS,
       "IGORLM_CLAUDE_SETTINGS": os.path.join(SAFE, "settings.json"),
       "IGORLM_PRICING": os.path.join(SAFE, "pricing.toml"),
       "IGORLM_BACKENDS": os.path.join(SAFE, "backends.toml"),
       "IGORLM_MODE_FILE": os.path.join(STATE, "mode"),
       "IGORLM_EFF_SETTLE_S": "0",
       "IGORLM_NO_OPEN": "1"}          # nothing this suite starts may open a real browser
os.environ.update(ENV)
os.environ.pop("IGORLM_MODE", None)
from igorlm import cost  # noqa: E402
from igorlm import effectiveness as eff  # noqa: E402
from igorlm import ledger_stats as ls  # noqa: E402
from igorlm import performance as perf  # noqa: E402
from igorlm import statefile as sf  # noqa: E402

PERF = os.path.join(ROOT, "igorlm", "performance.py")
CTL = os.path.join(ROOT, "bin", "igorlmctl")
TODAY = dt.date.today()
SECTIONS = ["run", "headline", "claude_use", "igorlm", "overflow", "coverage"]
LABELLED = ('[engine.local]\nurl = "http://127.0.0.1:1234"\nmodel = "m"\ncontext_budget = 8192\n'
            '\n[engine.remote]\nurl = "http://127.0.0.1:1235"\nmodel = "r"\n'
            'context_budget = 8192\nlabel = "PeerBox"\n')
REFUSED = ("HTTP 502: {\"error\": {\"message\": \"backend local failed: <urlopen error "
           "[Errno 111] Connection refused>\"}}")


# ---- fixtures ------------------------------------------------------------------------------
def at(days_ago, hh=12, mm=0):
    return dt.datetime.combine(TODAY - dt.timedelta(days=days_ago), dt.time(hh, mm)).timestamp()


def day(days_ago):
    return (TODAY - dt.timedelta(days=days_ago)).isoformat()


def iso(t):
    return dt.datetime.fromtimestamp(t, dt.timezone.utc).isoformat().replace("+00:00", "Z")


def write(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(text)
    return path


def transcript(n, tag):
    """One main transcript `n` days ago: a digest, a Read and a grep, each with usage."""
    rows, t = [], at(n)
    for i, (name, inp, res) in enumerate((
            ("mcp__igorlm__digest", {"paths": ["/w/a.c"], "question": "q"}, "a.c:3 does x"),
            ("Read", {"file_path": "/w/a.c"}, "x" * 50),
            ("Bash", {"command": "grep -rn foo /w"}, "a.c:1:foo"))):
        tid = f"toolu_{tag}_{i}"
        rows.append({"type": "assistant", "cwd": "/w", "timestamp": iso(t + i),
                     "requestId": "req_" + tid,
                     "message": {"id": "msg_" + tid, "model": "claude-opus-5", "content": [
                         {"type": "tool_use", "id": tid, "name": name, "input": inp}],
                         "usage": {"input_tokens": 10, "output_tokens": 2000,
                                   "cache_read_input_tokens": 100_000}}})
        rows.append({"type": "user", "timestamp": iso(t + i + 0.5), "message": {"content": [
            {"type": "tool_result", "tool_use_id": tid, "content": res}]}})
    return write(os.path.join(PROJECTS, "p", f"{tag}.jsonl"),
                 "".join(json.dumps(r) + "\n" for r in rows))


def lrow(ts, tool="digest", ok=True, avoided=500_000, ms=2000, **extra):
    r = {"ts": ts, "tool": tool, "source_bytes": 4000, "prompt_tokens": 10,
         "completion_tokens": 5, "returned_chars": 40, "est_claude_tokens_avoided": avoided,
         "ms": ms, "note": "", "ok": ok}
    r.update(extra)
    return r


def ledger_rows():
    rows = [lrow(at(40), avoided=1000)]                                 # before coverage
    for n in range(1, 6):
        rows += [lrow(at(n, 10), engine="local", flags=[], finish_reason="stop"),
                 lrow(at(n, 11), tool="search", engine="local", flags=["PARTIAL"]),
                 lrow(at(n, 12), engine="remote", ev_cited=4, ev_unverified=1)]
    for i in range(6):                                                  # an outage, day 2
        rows.append(lrow(at(2, 14, i * 5), ok=False, avoided=0, ms=5, kind="HTTPError",
                         detail=REFUSED, engine="local"))
    rows.append(lrow(at(2, 15), engine="local"))
    return rows


def reset(ledger=True, backends=LABELLED, pricing=None):
    """A fresh temp world: settings (30-day retention), backends, a local-first mode file
    dated 40 days ago, transcripts for days 1-5, the ledger above (or none)."""
    for p in (STATE, PROJECTS):
        shutil.rmtree(p, ignore_errors=True)
        os.makedirs(p)
    write(ENV["IGORLM_CLAUDE_SETTINGS"], json.dumps({"cleanupPeriodDays": 30}))
    for path, text in ((ENV["IGORLM_BACKENDS"], backends), (ENV["IGORLM_PRICING"], pricing)):
        if os.path.lexists(path):
            os.remove(path)
        if text is not None:
            write(path, text)
    write(ENV["IGORLM_MODE_FILE"], "local-first\n")
    os.utime(ENV["IGORLM_MODE_FILE"], (at(40), at(40)))
    for n in range(1, 6):
        transcript(n, f"d{n}")
    rows = ledger_rows() if ledger else []
    if ledger:
        write(ENV["IGORLM_LEDGER"], "".join(json.dumps(r) + "\n" for r in rows))
    return rows


def cli(*args, env=None, timeout=300):
    r = subprocess.run([sys.executable, PERF, *args], capture_output=True, text=True,
                       timeout=timeout, env=dict(os.environ, **(env or {})))
    return r


def run_json(*args):
    r = cli("--json", *args)
    assert r.returncode == 0, r.stderr[-3000:]
    return json.loads(r.stdout), r


def figs(obj):
    """Every figure dict (a dict with a `prov` key) inside obj."""
    if isinstance(obj, dict):
        if "prov" in obj and "value" in obj:
            yield obj
        for v in obj.values():
            yield from figs(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from figs(v)


# ---- T-16: the since-coverage column ---------------------------------------------------------
def t16_since_coverage_uses_the_same_days_for_spend_and_offset():
    rows = reset()
    run, scan, idx = perf.refresh(full=True)
    data = perf.gather(days=30, run=run, scan=scan, eff_idx=idx)
    cov = scan["idx"]["coverage_from"]
    assert cov == day(30), cov
    since = data["headline"]["since"]
    assert since["days"] == ls.comparable_days(cov, TODAY) == 31, since["days"]
    assert since["label"] == f"since {cov}", since["label"]
    same = cost.report_data(days=since["days"], _scan=scan)
    assert since["spend"]["value"] == same["claude_usd"] > 0, (since["spend"], same["claude_usd"])
    assert since["offset"]["value"] == same["offset_usd"] > 0
    assert abs(since["share"]["value"] - same["offset_usd"] / same["claude_usd"] * 100) < 1e-9
    pre = data["headline"]["pre_coverage"]
    assert (pre["calls"], pre["tokens"], pre["first_day"]) == (1, 1000, day(40)), pre
    in_since = [r for r in rows if r["ts"] >= at(30, 0, 0)]
    assert since["calls"]["value"] + since["failed"]["value"] == len(in_since)


# ---- T-17: provenance ------------------------------------------------------------------------
def t17_every_figure_names_how_it_was_obtained():
    reset()
    run, scan, idx = perf.refresh()
    data = perf.gather(days=30, run=run, scan=scan, eff_idx=idx)
    w = data["headline"]["window"]
    for key in ("offset", "igorlm_usd", "net", "avoided", "net_kept_pct", "share"):
        assert w[key]["prov"] == "estimate" and w[key]["basis"], (key, w[key])
    for key in ("spend", "calls", "failed"):
        assert w[key]["prov"] == "measured", (key, w[key])
    for tool in data["igorlm"]["per_tool"].values():
        for key in ("calls", "fail_pct", "p50_ms", "p90_ms"):
            assert tool[key]["prov"] == "measured", (key, tool[key])
        assert tool["claim"]["prov"] == "estimate"
    outs = data["igorlm"]["outages"]
    assert outs and all(o["prov"] == "inferred" for o in outs), outs
    assert {f["prov"] for f in figs(data)} <= {"measured", "estimate", "inferred"}
    for bad in ("guess", None):
        try:
            perf.fig(1, "x", bad)
        except ValueError:
            continue
        raise AssertionError(f"fig accepted prov {bad!r}")


# ---- T-18: JSON and the section keys ---------------------------------------------------------
def t18_gather_is_json_with_every_section_and_json_prints_it():
    reset()
    data = perf.gather(days=30)
    assert set(SECTIONS) <= set(data), list(data)
    assert json.loads(json.dumps(data)).keys() == data.keys(), "JSON-serializable as is"
    printed, _ = run_json()
    assert [k for k in SECTIONS if k not in printed] == [], list(printed)
    assert printed["window_days"] == 30 and printed["errors"] == [], printed["errors"]


# ---- T-19: coverage --------------------------------------------------------------------------
def t19_the_coverage_section_names_every_source_and_this_run():
    rows = reset()
    write(eff.status_path(), json.dumps({"last_attempt": at(1), "last_success": at(2),
                                         "last_error": "TypeError: boom"}))
    data, _ = run_json("--full")
    c = data["coverage"]
    t = c["transcripts"]
    assert (t["files"], t["coverage_from"], t["retention_days"]) == (5, day(30), 30), t
    assert t["bytes"] == sum(os.path.getsize(os.path.join(PROJECTS, "p", f"d{n}.jsonl"))
                             for n in range(1, 6)), t
    assert (c["ledger"]["rows"], c["ledger"]["first_day"]) == (len(rows), day(40)), c["ledger"]
    assert c["fields"]["engine"] == day(5) and c["fields"]["mode"] is None, c["fields"]
    assert c["fields"]["ev_cited"] == day(5) and c["fields"]["ok"] == day(40), c["fields"]
    e = c["eff_index"]
    assert (e["first_day"], e["last_day"]) == (day(5), day(1)), e
    assert e["background"]["last_error"] == "TypeError: boom", e["background"]
    assert c["usage_index"]["rebuilt"]["reason"] == "forced", c["usage_index"]
    run = data["run"]
    for kind in ("usage", "effectiveness"):
        r = run[kind]
        assert (r["mode"], r["reason"]) == ("full", "forced"), r
        assert r["files"] == 5 and r["bytes"] > 0 and r["secs"] >= 0, r
    assert run["peak_rss_mb"] > 0 and run["secs"] >= 0, run
    assert any("90" in x or "30 days" in x for x in c["caveats"]), "retention from the setting"


# ---- T-24 (flags), T-26, EC-06, EC-07: the CLI and section isolation -------------------------
def t24_cli_flags():
    reset()
    bad = cli("--bogus")
    assert bad.returncode == 2 and "usage: " in bad.stderr, (bad.returncode, bad.stderr)
    bad = cli("--days", "x")
    assert bad.returncode == 2, bad.stderr
    data, _ = run_json("--days", "0")
    assert data["window_days"] is None, "--days 0 is all time"
    data, _ = run_json("--all")
    assert data["window_days"] is None
    data, _ = run_json("--days", "7")
    assert data["window_days"] == 7 and data["headline"]["window"]["label"] == "last 7 days"


def t26_a_ledger_that_is_a_directory_fails_only_the_ledger_sections():
    reset(ledger=False)
    os.makedirs(ENV["IGORLM_LEDGER"])
    try:                                    # what this system says when a directory is opened
        open(ENV["IGORLM_LEDGER"]).close()  # as a file: IsADirectoryError on Linux,
        raise AssertionError("a directory opened as a file")
    except OSError as e:                    # PermissionError on Windows
        refusal = type(e).__name__
    data, r = run_json()
    for part in (data["igorlm"], data["overflow"], data["headline"]["savings"],
                 data["coverage"]["ledger"]):
        assert refusal in part.get("error", ""), part
    assert data["headline"]["window"]["spend"]["value"] > 0, "the headline spend renders"
    assert data["coverage"]["transcripts"]["files"] == 5, "the coverage renders"
    assert "warning" in r.stderr and refusal in r.stderr, r.stderr


def ec06_no_ledger_yet_is_said_and_everything_renders():
    reset(ledger=False)
    data, _ = run_json()
    assert data["igorlm"].get("note") == "no ledger yet", data["igorlm"]
    assert data["errors"] == [], data["errors"]
    assert data["headline"]["window"]["spend"]["value"] > 0


def ec07_a_malformed_pricing_file_fails_the_headline_only():
    reset(pricing="[rates\nnot toml")
    data, r = run_json()
    err = data["headline"]["window"].get("error", "")
    assert "PricingError" in err, data["headline"]["window"]
    assert "error" not in data["igorlm"] and "error" not in data["coverage"]["transcripts"]
    assert r.returncode == 0


# ---- IT-01, IT-02, IT-04, IT-05: the real CLI, end to end ------------------------------------
def engine_rows(rows, first_day):
    return [r for r in rows if r.get("engine") in ("local", "remote")
            and dt.date.fromtimestamp(r["ts"]).isoformat() >= first_day]


def it01_a_forced_run_rebuilds_both_and_the_figures_agree():
    rows = reset()
    data, _ = run_json("--full")
    assert (data["run"]["usage"]["reason"], data["run"]["effectiveness"]["reason"]) == \
        ("forced", "forced"), data["run"]
    for path, spec in ((ENV["IGORLM_USAGE_INDEX"], cost._INDEX_SPEC),
                       (ENV["IGORLM_EFF_INDEX"], eff._SPEC)):
        assert sf.read_state(path, spec)["rebuilt"]["reason"] == "forced", path
    first = cost._cutoff(30)
    win = ls.in_window(rows, first)
    w = data["headline"]["window"]
    per = data["igorlm"]["per_tool"]
    assert w["calls"]["value"] + w["failed"]["value"] == \
        sum(t["calls"]["value"] for t in per.values()) == len(win), (w["calls"], per)
    mix = data["overflow"]["mix"]
    assert mix["calls"] == len(engine_rows(rows, first)), mix
    assert mix["label"] == "PeerBox", mix["label"]
    sv = data["headline"]["savings"]
    today, week, alltime = ls.savings_windows(rows, time.time())
    assert (sv["week"]["calls"]["value"], sv["all"]["tokens"]["value"]) == \
        (week[0], alltime[1]), sv
    assert data["claude_use"]["report"]["index"]["status"] == "ok", data["claude_use"]
    return data


def it02_a_second_run_only_refreshes_and_agrees():
    first = it01_a_forced_run_rebuilds_both_and_the_figures_agree()
    data, _ = run_json()
    assert (data["run"]["usage"]["mode"], data["run"]["effectiveness"]["mode"]) == \
        ("refresh", "refresh"), data["run"]
    assert data["run"]["usage"]["reason"] is None, data["run"]["usage"]
    for key in ("headline", "igorlm", "overflow"):
        assert data[key] == first[key], key


def it04_a_changed_fingerprint_rebuilds_that_index_only():
    reset()
    run_json()
    path = ENV["IGORLM_USAGE_INDEX"]
    with open(path) as f:
        idx = json.load(f)
    idx["rebuilt"]["fingerprint"] = "0" * 40
    with open(path, "w") as f:
        json.dump(idx, f)
    data, _ = run_json()
    assert (data["run"]["usage"]["mode"], data["run"]["usage"]["reason"]) == \
        ("full", "code changed"), data["run"]["usage"]
    assert data["run"]["effectiveness"]["mode"] == "refresh", data["run"]["effectiveness"]


def it05_a_held_effectiveness_lock_shows_busy_and_rebuilds_nothing():
    reset()
    run_json()
    path = ENV["IGORLM_EFF_INDEX"]
    with open(path, "rb") as f:
        before = f.read()
    with open(path + ".lock", "a") as held:
        locks.acquire(held.fileno())
        data, _ = run_json()
    assert data["run"]["effectiveness"]["status"] == "busy", data["run"]["effectiveness"]
    assert data["run"]["effectiveness"]["mode"] == "refresh"
    with open(path, "rb") as f:
        assert f.read() == before, "nothing rebuilt or saved over the held lock"
    assert "error" not in data["claude_use"], data["claude_use"]



# ---- Phase 5: the page, the progress page, the protocol, the terminal, the surfaces ---------
SECTION_IDS = ("headline", "claude-use", "igorlm", "overflow", "coverage")
LOCAL_ONLY = '[engine.local]\nurl = "http://127.0.0.1:1234"\nmodel = "m"\ncontext_budget = 8192\n'
ANSI = re.compile(r"\x1b\[[0-9;]*m")


def page_html(*args, env=None):
    path = os.path.join(SAFE, "out", "report.html")
    if os.path.exists(path):
        os.remove(path)
    r = cli("--html", path, "--no-open", *args, env=env)
    assert r.returncode == 0, r.stderr[-3000:]
    assert path in r.stdout, r.stdout
    with open(path) as f:
        return f.read()


def sections(page):
    """{id: the HTML of that section}."""
    marks = [(page.index(f'<section id="{i}"'), i) for i in SECTION_IDS]
    marks.sort()
    ends = [m for m, _ in marks[1:]] + [page.index("</body>")]
    return {i: page[m:e] for (m, i), e in zip(marks, ends)}


def t20_the_page_has_five_sections_in_order_and_is_self_contained():
    reset()
    page = page_html()
    at_ = [page.index(f'<section id="{i}"') for i in SECTION_IDS]
    assert at_ == sorted(at_), at_
    # feature_rename_project T-16 (FR-17): the tab icon is a data: URI inside one <link>,
    # before <title>; the page has no other <link>
    from igorlm import favicon
    icon = favicon.link_tag()
    assert icon and page.count(icon) == 1 and icon + "<title>" in page, "the tab icon"
    bare = page.replace(icon, "")
    for bad in ("http://", "https://", "//cdn", "<script src", "<iframe", "<link"):
        assert bad not in bare, bad
    assert "@media (prefers-color-scheme: dark)" in page and '[data-theme="dark"]' in page
    for name, html in sections(page).items():
        if "<svg" in html:
            assert 'class="legend"' in html and "<table" in html, name
    assert "Recalculated on this run" in page and "PeerBox" in page


def t21_every_tile_names_its_provenance_and_hostile_text_is_escaped():
    rows = reset(backends=LABELLED.replace('"PeerBox"', '"<script>x</script>"'))
    rows.append(lrow(at(1, 16), ok=False, kind="<b>Weird</b>", detail="a < b refused"))
    write(ENV["IGORLM_LEDGER"], "".join(json.dumps(r) + "\n" for r in rows))
    page = page_html()
    tiles = page.split('<div class="kpi"')[1:]
    assert len(tiles) >= 10, len(tiles)
    for t in tiles:
        assert t.startswith(" data-prov="), t[:120]
        if t.startswith(' data-prov="estimate"'):
            body = t.split('<div class="kpi"')[0]
            assert "≈" in body and "est." in body and "data-tip=" in t[:400], body[:300]
    assert "<script>x</script>" not in page and "&lt;script&gt;x&lt;/script&gt;" in page
    assert "a &lt; b refused" in page and "a < b" not in page
    assert "&lt;b&gt;Weird&lt;/b&gt;" in page and "<b>Weird" not in page


def t22_the_progress_page_reloads_and_the_report_does_not():
    from igorlm import perf_render as pr
    steps = [("check the indexes", "done"), ("effectiveness index: rebuild", "running"),
             ("the page", "pending")]
    prog = pr.progress_page(steps, elapsed_s=3.2, eta_s=40, note="first full rebuild")
    assert '<meta http-equiv="refresh"' in prog and "location.reload" in prog, prog[:400]
    assert "F5" in prog and "effectiveness index: rebuild" in prog and "40" in prog
    reset()
    page = page_html()
    assert 'http-equiv="refresh"' not in page and "location.reload" not in page
    d = tempfile.mkdtemp(dir=SAFE)
    p = os.path.join(d, "x.html")
    sf.save_text(p, "old")
    sf.save_text(p, "new" * 1000)
    with open(p) as f:
        assert f.read() == "new" * 1000
    assert os.listdir(d) == ["x.html"], "no .tmp and no .bak left"
    err = pr.error_page("RuntimeError: <boom>", "igorlmctl performance --html")
    assert "&lt;boom&gt;" in err and "igorlmctl performance --html" in err
    assert 'http-equiv="refresh"' not in err


def t23_the_progress_protocol_round_trips():
    from igorlm import perf_progress as pp
    assert pp.parse(pp.line(2, 6, "effectiveness index")) == \
        ("progress", 2, 6, "effectiveness index")
    assert pp.parse(pp.done("/x/y z.html")) == ("done", "/x/y z.html")
    assert pp.parse(pp.error("boom: <x>")) == ("error", "boom: <x>")
    for junk in ("", "hello", "progress x/y z", "done", "done ", "warning: x", "progress 1/2"):
        assert pp.parse(junk) is None, junk
    assert pp.parse(pp.line(1, 2, "a") + "\n") == ("progress", 1, 2, "a")


def t24_the_terminal_fits_and_obeys_the_colour_switches():
    reset()
    run_json("--full")
    on = cli("--color")
    assert on.returncode == 0 and "\x1b[" in on.stdout, on.stderr[-2000:]
    for args, env in ((("--no-color",), None), ((), {"NO_COLOR": "1"}), ((), None)):
        r = cli(*args, env=env)
        assert r.returncode == 0 and "\x1b[" not in r.stdout, (args, env)
    lines = ANSI.sub("", on.stdout).splitlines()
    assert all(len(ln) <= 100 for ln in lines), max(lines, key=len)
    text = "\n".join(lines)
    for part in ("Claude spend", "IgorLM offset", "today", "Outage", "PeerBox", "coverage",
                 "full detail: igorlmctl performance --html"):
        assert part in text, part


def t25_new_modules_are_311_stdlib_only_and_none_imports_gtk():
    new = ["performance.py", "perf_render.py", "perf_progress.py", "ledger_stats.py",
           "engine_mix.py"]
    changed = ["statefile.py", "cost.py", "effectiveness.py", "backends.py", "server.py"]
    pkg = os.path.join(ROOT, "igorlm")
    for name in new + changed:
        with open(os.path.join(pkg, name)) as f:
            tree = ast.parse(f.read(), filename=name, feature_version=(3, 11))
        mods = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                mods |= {a.name.split(".")[0] for a in node.names}
            elif isinstance(node, ast.ImportFrom):
                mods.add((node.module or "").split(".")[0])
        assert "gi" not in mods, f"{name} imports GTK"
        if name in new:
            outside = {m for m in mods if m not in sys.stdlib_module_names and m != "igorlm"}
            assert not outside, (name, outside)
    # HOME is a temp dir here: the real one has uv's interpreters (read-only use). "~name"
    # is the account's own home whatever HOME says; where uv keeps none, nothing is found.
    real_home = os.path.expanduser("~" + getpass.getuser())
    olds = glob.glob(os.path.join(real_home, ".local/share/uv/python/cpython-3.1[12]*/bin/"
                                  "python3.1[12]"))
    for py in olds:
        for name in new:
            r = subprocess.run([py, "-c", "import py_compile, sys; py_compile.compile(sys.argv[1], "
                                "cfile=sys.argv[2], doraise=True)", os.path.join(pkg, name),
                                os.path.join(SAFE, "x.pyc")], capture_output=True, text=True,
                               timeout=60)
            assert r.returncode == 0, (py, name, r.stderr)


def t28_igorlmctl_lists_and_runs_performance():
    reset()
    bash = hosttools.bash()                 # igorlmctl is a bash script: started as one
    h = subprocess.run([bash, CTL, "--help"], capture_output=True, text=True, encoding="utf-8",
                       timeout=60)
    assert "igorlmctl performance" in h.stdout, h.stdout
    r = subprocess.run([bash, CTL, "performance", "--json"], capture_output=True, text=True,
                       encoding="utf-8", timeout=300, env=dict(os.environ))
    assert r.returncode == 0, r.stderr[-2000:]
    assert set(SECTIONS) <= set(json.loads(r.stdout)), r.stdout[:200]


def it01b_the_forced_page_shows_the_same_figures():
    reset()
    data, _ = run_json("--full")
    page = page_html()
    mix = data["overflow"]["mix"]
    assert f"{mix['remote']:,} of {mix['calls']:,} calls" in page
    assert f"${data['headline']['window']['spend']['value']:,.2f}" in page


def it03_headless_with_one_engine():
    rows = [dict(r, engine="local") if r.get("engine") == "remote" else r
            for r in reset(backends=LOCAL_ONLY)]
    write(ENV["IGORLM_LEDGER"], "".join(json.dumps(r) + "\n" for r in rows))
    empty_bin = os.path.join(SAFE, "empty-bin")
    os.makedirs(empty_bin, exist_ok=True)
    # No variable of the desktop rule, no opener program on PATH, and IGORLM_NO_OPEN=1: on
    # Windows this test process is on the desktop, and nothing here may reach a real browser.
    env = desktop_stage.closed(extra={"PATH": empty_bin})
    r = subprocess.run([sys.executable, PERF], capture_output=True, text=True,
                       encoding="utf-8", timeout=300, env=env)
    assert r.returncode == 0 and "One engine configured — nothing overflows" in r.stdout, \
        (r.returncode, r.stderr[-2000:])
    path = os.path.join(SAFE, "out", "headless.html")
    r = subprocess.run([sys.executable, PERF, "--html", path], capture_output=True, text=True,
                       encoding="utf-8", timeout=300, env=env)
    assert "not opened: IGORLM_NO_OPEN is set" in r.stderr, r.stderr[-2000:]
    assert r.returncode == 0 and os.path.isfile(path), r.stderr[-2000:]
    with open(path, encoding="utf-8") as f:
        assert "One engine configured — nothing overflows" in f.read()


def t_c18_the_claude_use_section_shows_the_direct_reasons_table():
    """T-C18 (feature_igorlm_share_boost FR-26): the Performance page's Claude-use section
    shows the `# direct` reasons table from the effectiveness JSON alone, escaped; a report
    without it (an index built before Phase C) renders as before."""
    from igorlm import perf_render as pr
    with open(os.path.join(ROOT, "tests", "fixtures", "perf_golden",
                           "eff_section_data.json")) as f:
        report = json.load(f)
    before = pr._claude_use({"claude_use": {"report": report}},
                            pr._eff_parts({"claude_use": {"report": report}}))
    assert "# direct reasons" not in before
    report["bash"]["direct_reasons"] = {
        "n": 3, "rows": [{"category": "verbatim", "count": 2, "share": 66.7, "pre_emptive": 1,
                          "after_redirect": 1},
                         {"category": "small", "count": 1, "share": 33.3, "pre_emptive": 1,
                          "after_redirect": 0}],
        "examples": [{"text": "need <exact> lines", "category": "verbatim", "count": 2}]}
    data = {"claude_use": {"report": report}}
    html = pr._claude_use(data, pr._eff_parts(data))
    assert "# direct reasons" in html and "need &lt;exact&gt; lines" in html, html[-800:]
    assert "<exact>" not in html
    for cell in ("verbatim", "66.7%", "After a redirect"):
        assert cell in html, cell


# ---- T-100 (feature_dashboard FR-60): the 30-day series in gather() ---------------------------
def t100_gather_carries_the_30_day_series_from_the_one_ledger_read():
    rows = reset()
    data = perf.gather(days=30)
    assert data["errors"] == [], data["errors"]
    daily = data["igorlm"]["per_tool_daily"]
    assert daily == ls.per_tool_daily(rows, 30, TODAY), "the ledger_stats series, as is"
    assert set(daily) == {"digest", "search"} and all(len(v) == 30 for v in daily.values())
    totals = {t: sum(d["calls"] for d in v) for t, v in daily.items()}
    per_tool = data["igorlm"]["per_tool"]
    assert totals == {t: v["calls"]["value"] for t, v in per_tool.items()}, (totals, per_tool)
    savings = data["headline"]["savings_daily"]
    assert savings == ls.savings_daily(rows, 30, TODAY) and len(savings) == 30
    assert savings[-1]["day"] == TODAY.isoformat(), savings[-1]
    assert json.loads(json.dumps(data, default=str))["headline"]["savings_daily"] == savings
    tree = ast.parse(open(PERF, encoding="utf-8").read())
    reads = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
             and getattr(n.func, "attr", None) == "read_rows"]
    assert len(reads) == 1, "the ledger is read once per report (NFR-12), in _Ctx.rows only"


def fr61_every_scorecard_metric_in_the_report_has_a_label():
    """FR-61 (the coordinator's addition, 2026-11-19): the Performance cards name the scorecard
    metrics. The report JSON carries claude_use.labels (effectiveness.LABELS: {id: name}) and
    claude_use.units beside the effectiveness report, and every metric the scorecard grades in
    a staged gather has a non-empty name there (A5 too, which the scorecard grades per tool)."""
    reset()
    data = json.loads(json.dumps(perf.gather(days=30)))
    use = data["claude_use"]
    # This staged world is too small to grade (its scorecard is {}), so the ids come from
    # effectiveness.GRADED (what scorecard() grades), plus any the gather did grade.
    graded = set(eff.GRADED)
    assert graded >= {"A1", "A2", "A3", "A4", "R1", "R2", "R3"}, sorted(graded)
    graded |= set((use["report"].get("scorecard") or {}).get("metrics") or {})
    labels = use["labels"]
    missing = [m for m in sorted(graded) + ["A5"] if not (isinstance(labels.get(m), str)
                                                          and labels[m].strip())]
    assert not missing, (missing, labels)
    assert labels == eff.LABELS and use["units"] == eff.UNITS, "the names effectiveness uses"
    assert set(use) == {"report", "labels", "units"}, sorted(use)


TESTS = [t16_since_coverage_uses_the_same_days_for_spend_and_offset,
         t_c18_the_claude_use_section_shows_the_direct_reasons_table,
         t17_every_figure_names_how_it_was_obtained,
         t18_gather_is_json_with_every_section_and_json_prints_it,
         t19_the_coverage_section_names_every_source_and_this_run,
         t24_cli_flags,
         t26_a_ledger_that_is_a_directory_fails_only_the_ledger_sections,
         ec06_no_ledger_yet_is_said_and_everything_renders,
         ec07_a_malformed_pricing_file_fails_the_headline_only,
         it01_a_forced_run_rebuilds_both_and_the_figures_agree,
         it02_a_second_run_only_refreshes_and_agrees,
         it04_a_changed_fingerprint_rebuilds_that_index_only,
         it05_a_held_effectiveness_lock_shows_busy_and_rebuilds_nothing,
         t20_the_page_has_five_sections_in_order_and_is_self_contained,
         t21_every_tile_names_its_provenance_and_hostile_text_is_escaped,
         t22_the_progress_page_reloads_and_the_report_does_not,
         t23_the_progress_protocol_round_trips,
         t24_the_terminal_fits_and_obeys_the_colour_switches,
         t25_new_modules_are_311_stdlib_only_and_none_imports_gtk,
         t28_igorlmctl_lists_and_runs_performance,
         it01b_the_forced_page_shows_the_same_figures,
         it03_headless_with_one_engine,
         t100_gather_carries_the_30_day_series_from_the_one_ledger_read,
         fr61_every_scorecard_metric_in_the_report_has_a_label]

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
