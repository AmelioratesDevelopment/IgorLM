#!/usr/bin/env python3
"""Tests for feature_performance_report Phase 2: the full-rebuild engine for both indexes.

The performance report recalculates everything when it runs (D-1 Option A): every run
catches both indexes up, and an index is rebuilt from scratch when it is damaged, when the
code that computes it changed (a source fingerprint recorded in the index), or when the user
forces it. A naive cold rebuild would lose history and misstate coverage, because Claude Code
deletes old transcripts, so the rebuild keeps the old index's days from before the retention
horizon and never moves `coverage_from` earlier. Pinned here:

  * a rebuild equals the incremental index on the same tree (T-02 usage, T-03 effectiveness),
  * deleted history survives a rebuild, by day, around the horizon (T-04, EC-04),
  * coverage_from is the old index's whenever there is one, never moved later (T-05, H1),
  * one `.pre-rebuild.bak`, the `rebuilt` record, an index that reopens cleanly (T-06),
  * the rebuild policy's reasons (T-07), the shrink guard (T-08), the fingerprint (T-09),
  * a held lock, a kill -9 mid-rebuild, a read-only state dir, empty transcript roots
    (EC-01, EC-02, EC-03, EC-05).

Every fixture is a real JSONL transcript tree, a real temp index and, for EC-01/EC-02, a real
held flock and a real child process. Nothing is mocked. Hermetic (NFR-9): the Claude
settings are a temp file set before import, every index path is a temp path passed in, and
the subagent-briefing log is the empty one, so nothing reads ~/.claude or
~/.local/state/igorlm.

Run: python3 tests/test_index_rebuild.py
"""
import atexit
import datetime as dt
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
import bench_fixture  # noqa: E402  home_vars: every variable that names the home here
import file_trouble  # noqa: E402  a directory that refuses new files, on both systems
SAFE = tempfile.mkdtemp(prefix="igorlm-rebuild-test-")
atexit.register(shutil.rmtree, SAFE, True)
SETTINGS = os.path.join(SAFE, "settings.json")
os.environ["IGORLM_CLAUDE_SETTINGS"] = SETTINGS
for _var in ("IGORLM_EFF_INDEX", "IGORLM_USAGE_INDEX", "IGORLM_LEDGER",
             "IGORLM_CLAUDE_PROJECTS"):
    os.environ.pop(_var, None)
from igorlm import briefing_log as bl  # noqa: E402
from igorlm import cost  # noqa: E402
from igorlm import effectiveness as eff  # noqa: E402
from igorlm import performance as perf  # noqa: E402
from igorlm import statefile as sf  # noqa: E402
from igorlm.hostos import files as hostfiles  # noqa: E402
from igorlm.hostos import locks as hostlocks  # noqa: E402
from igorlm.hostos import procs as hostprocs  # noqa: E402

TODAY = dt.date.today()
PERF = os.path.join(ROOT, "igorlm", "performance.py")


def retention(days):
    """Claude Code's cleanupPeriodDays for the next call (cost reads the file each time)."""
    with open(SETTINGS, "w", encoding="utf-8") as f:
        json.dump({"cleanupPeriodDays": days}, f)


def day(n):
    return (TODAY - dt.timedelta(days=n)).isoformat()


def noon(n):
    return dt.datetime.combine(TODAY - dt.timedelta(days=n), dt.time(12)).timestamp()


def iso(t):
    return dt.datetime.fromtimestamp(t, dt.timezone.utc).isoformat().replace("+00:00", "Z")


class Tx:
    """The rows of one transcript: an assistant row per tool_use, carrying a usage block for
    the cost scanner, and a user row with its tool_result half a second later."""

    def __init__(self, tag, t0):
        self.tag, self.t, self.rows, self.n = tag, t0, [], 0

    def use(self, name, inp, result="ok", out=5, mid=None):
        tid = f"toolu_{self.tag}_{self.n:03d}"
        self.n += 1
        block = {"type": "tool_use", "id": tid, "name": name, "input": inp}
        self.rows.append({"type": "assistant", "cwd": "/w", "timestamp": iso(self.t),
                          "requestId": "req_" + (mid or tid),
                          "message": {"id": mid or "msg_" + tid, "model": "claude-opus-5-5",
                                      "content": [block],
                                      "usage": {"input_tokens": 10, "output_tokens": out,
                                                "cache_read_input_tokens": 100}}})
        self.rows.append({"type": "user", "timestamp": iso(self.t + 0.5), "message": {
            "content": [{"type": "tool_result", "tool_use_id": tid, "content": result}]}})
        self.t += 1.0
        return tid

    def digest(self):
        return self.use("mcp__igorlm__digest", {"paths": ["/w/a.c"], "question": "q"},
                        "a.c:3 does x")

    def read(self):
        return self.use("Read", {"file_path": "/w/a.c"}, "x" * 50)


def write_rows(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a", encoding="utf-8", newline="\n") as f:      # Claude Code's own bytes
        f.write("".join(json.dumps(r) + "\n" for r in rows))
    return path


def day_file(root, n, tag=None):
    """One main transcript holding one day's work, `n` days ago."""
    t = Tx(tag or f"d{n}", noon(n))
    t.digest()
    t.read()
    t.use("Bash", {"command": "grep -rn foo /w"}, "a.c:1:foo")
    return write_rows(os.path.join(root, "p", f"day{n}.jsonl"), t.rows)


def rich_tree(root):
    """Main, subagent and workflow transcripts; a multi-line response; a resumed session
    replaying the main file's responses into a subagent file (cross-file duplicates)."""
    main = Tx("m", noon(3))
    main.digest()
    main.read()
    mid = "msg_multi"
    for out in (3, 9, 27):                       # one response, three lines, output grows
        main.rows.append({"type": "assistant", "cwd": "/w", "timestamp": iso(main.t),
                          "requestId": "req_multi",
                          "message": {"id": mid, "model": "claude-sonnet-5",
                                      "content": [{"type": "text", "text": "x"}],
                                      "usage": {"input_tokens": 7, "output_tokens": out}}})
    write_rows(os.path.join(root, "p", "s1.jsonl"), main.rows)
    sub = Tx("s", noon(2))
    sub.digest()
    sub.use("Grep", {"pattern": "foo", "path": "/w"}, "a.c:9:foo")
    write_rows(os.path.join(root, "p", "s1", "subagents", "agent-a.jsonl"),
               main.rows[:2] + sub.rows)                  # the replay, then its own work
    wf = Tx("w", noon(1))
    wf.use("mcp__igorlm__run_and_digest", {"script": "make", "question": "q"}, "exit code: 0")
    write_rows(os.path.join(root, "p", "s1", "subagents", "workflows", "wf_1", "agent-b.jsonl"),
               wf.rows)


def load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def raw(path):
    with open(path, "rb") as f:
        return f.read()


def usage_rebuild(root, idx, **kw):
    kw.setdefault("reason", "forced")
    return cost.rebuild_usage_index([root], idx, **kw)


def eff_rebuild(root, idx, **kw):
    kw.setdefault("reason", "forced")
    return eff.rebuild_index([root], idx, ledger=[], briefing=bl.EMPTY, settle_s=0, **kw)


def eff_update(root, idx):
    return eff.update_index([root], idx, ledger=[], briefing=bl.EMPTY, settle_s=0)


# ---- T-02, T-03: a rebuild equals the incremental index ---------------------------------
def t02_a_usage_rebuild_equals_the_incremental_index():
    retention(30)
    with tempfile.TemporaryDirectory() as d:
        root = os.path.join(d, "projects")
        rich_tree(root)
        inc, full = os.path.join(d, "inc.json"), os.path.join(d, "full.json")
        cost._scan_index([root], inc)
        write_rows(os.path.join(root, "p", "s2.jsonl"), Tx("late", noon(0)).rows)
        late = Tx("late2", noon(0))
        late.digest()
        write_rows(os.path.join(root, "p", "s2.jsonl"), late.rows)
        cost._scan_index([root], inc)                           # a second, incremental pass
        out = usage_rebuild(root, full)
        assert out["status"] == "ok", out
        a, b = load(inc), load(full)
        assert a["buckets"] == b["buckets"], (a["buckets"], b["buckets"])
        assert a["buckets"], "the fixture credits responses"
        assert a["coverage_from"] == b["coverage_from"]
        assert out["scan"]["idx"]["buckets"] == b["buckets"], "the scan handed back is the saved one"


def t03_an_effectiveness_rebuild_equals_the_incremental_index():
    retention(30)
    with tempfile.TemporaryDirectory() as d:
        root = os.path.join(d, "projects")
        rich_tree(root)
        inc, full = os.path.join(d, "inc.json"), os.path.join(d, "full.json")
        eff_update(root, inc)
        idx, info = eff_rebuild(root, full)
        assert info["rebuild"] == "ok" and info["status"] == "ok", info
        a, b = load(inc), load(full)
        assert a["days"] == b["days"] and a["days"], (a["days"], b["days"])
        assert idx["days"] == b["days"], "the index handed back is the saved one"


# ---- T-04, EC-04: deleted history survives, by day ---------------------------------------
def deleted_history(d, n_days=(12, 11, 9, 8, 7)):
    """An index of five days of transcripts; the two oldest files then deleted."""
    root = os.path.join(d, "projects")
    files = [day_file(root, n) for n in n_days]
    return root, files


def t04_a_rebuild_keeps_days_before_the_horizon_and_recomputes_the_rest():
    retention(7)                       # horizon = today - 7 - 2 = day(9): D1, D2 before it
    assert sf.retention_horizon(cost._retention_days()) == day(9)
    with tempfile.TemporaryDirectory() as d:
        root, files = deleted_history(d)
        u_idx, e_idx = os.path.join(d, "u.json"), os.path.join(d, "e.json")
        cost._scan_index([root], u_idx)
        eff_update(root, e_idx)
        for f in files[:2]:
            os.remove(f)
        old_u, old_e = load(u_idx), load(e_idx)
        old_u["buckets"][day(8)] = {k: dict(c, output=1) for k, c in old_u["buckets"][day(8)].items()}
        with open(u_idx, "w") as f:
            json.dump(old_u, f)
        out = usage_rebuild(root, u_idx)
        _, info = eff_rebuild(root, e_idx)
        new_u, new_e = load(u_idx), load(e_idx)
        for dd in (day(12), day(11)):
            assert json.dumps(new_u["buckets"][dd]) == json.dumps(old_u["buckets"][dd]), dd
            assert json.dumps(new_e["days"][dd]) == json.dumps(old_e["days"][dd]), dd
        assert out["notes"]["kept_old"] == [day(12), day(11)], out["notes"]
        assert info["rebuilt"]["kept_old"] == [day(12), day(11)], info["rebuilt"]
        cold_u, cold_e = os.path.join(d, "cold_u.json"), os.path.join(d, "cold_e.json")
        cost._scan_index([root], cold_u)
        eff_update(root, cold_e)
        for dd in (day(9), day(8), day(7)):
            assert new_u["buckets"][dd] == load(cold_u)["buckets"][dd], dd
            assert new_e["days"][dd] == load(cold_e)["days"][dd], dd
        assert new_u["buckets"][day(8)] != old_u["buckets"][day(8)], "D4 was recomputed"


def ec04_no_horizon_means_no_before_days_and_old_only_days_flagged():
    retention(999999)
    assert sf.retention_horizon(cost._retention_days()) is None
    with tempfile.TemporaryDirectory() as d:
        root, files = deleted_history(d)
        u_idx = os.path.join(d, "u.json")
        cost._scan_index([root], u_idx)
        old = load(u_idx)
        os.remove(files[0])
        out = usage_rebuild(root, u_idx)
        assert out["notes"]["kept_old"] == [], out["notes"]
        assert out["notes"]["old_only_in_window"] == [day(12)], out["notes"]
        assert load(u_idx)["buckets"][day(12)] == old["buckets"][day(12)], "kept, flagged"
        assert any(day(12) in w for w in out["warnings"]), out["warnings"]


def splice_rules():
    """The splice rule itself, on plain dicts (Task 2.1)."""
    old = {"2026-01-01": {"a": 1}, "2026-01-05": {"a": 2}, "2026-01-09": {"a": 100}}
    fresh = {"2026-01-01": {"a": 7}, "2026-01-05": {"a": 3}, "2026-01-07": {"a": 4},
             "2026-01-09": {"a": 50}}
    days, notes = sf.splice_days(old, fresh, "2026-01-05")
    assert days == {"2026-01-01": {"a": 1}, "2026-01-05": {"a": 3}, "2026-01-07": {"a": 4},
                    "2026-01-09": {"a": 50}}, days
    assert notes == {"kept_old": ["2026-01-01"], "old_only_in_window": [],
                     "shrunk": ["2026-01-09"]}, notes
    days, notes = sf.splice_days({"2026-01-02": {"a": 1}}, {}, None)
    assert days == {"2026-01-02": {"a": 1}}
    assert notes == {"kept_old": [], "old_only_in_window": ["2026-01-02"], "shrunk": []}
    days, notes = sf.splice_days({}, {"2026-01-02": {"a": 1}}, "2026-01-05")
    assert days == {"2026-01-02": {"a": 1}} and notes["kept_old"] == [], (days, notes)


# ---- T-05: coverage ----------------------------------------------------------------------
def t05_coverage_from_is_the_old_index_s_whenever_there_is_one():
    retention(90)
    with tempfile.TemporaryDirectory() as d:
        root = os.path.join(d, "projects")
        day_file(root, 3)
        idx = os.path.join(d, "u.json")
        out = usage_rebuild(root, idx)
        assert load(idx)["coverage_from"] == day(90), "no old index: the fresh value"
        old = load(idx)
        old["coverage_from"] = "2026-09-12" if day(90) < "2026-09-12" else day(1)
        later = old["coverage_from"]
        with open(idx, "w") as f:
            json.dump(old, f)
        usage_rebuild(root, idx)
        assert load(idx)["coverage_from"] == later, load(idx)["coverage_from"]
        assert out["status"] == "ok"
    # Gate finding H1: an index that outlived its retention holds days older than today -
    # retention. Its rebuild keeps those days, so coverage must stay the old value; the
    # fresh one (today - retention) would hide their shares and call them uncovered.
    retention(30)
    with tempfile.TemporaryDirectory() as d:
        root = os.path.join(d, "projects")
        gone = day_file(root, 45)
        day_file(root, 3)
        idx = os.path.join(d, "u.json")
        cost._scan_index([root], idx)
        old = load(idx)
        old["coverage_from"] = day(60)              # first built 30 days before today's scan
        with open(idx, "w") as f:
            json.dump(old, f)
        os.remove(gone)                            # Claude Code's cleanup since then
        out = usage_rebuild(root, idx)
        assert out["notes"]["kept_old"] == [day(45)], out["notes"]
        assert load(idx)["coverage_from"] == day(60), "a rebuild never moves coverage later"


# ---- T-06: the backup and the record ------------------------------------------------------
REBUILT_KEYS = {"kind", "reason", "at", "fingerprint", "files", "bytes", "secs", "horizon"}


def t06_one_pre_rebuild_backup_a_rebuilt_record_and_a_clean_reopen():
    retention(30)
    with tempfile.TemporaryDirectory() as d:
        root = os.path.join(d, "projects")
        rich_tree(root)
        u_idx, e_idx = os.path.join(d, "u.json"), os.path.join(d, "e.json")
        cost._scan_index([root], u_idx)
        eff_update(root, e_idx)
        old_u, old_e = raw(u_idx), raw(e_idx)
        usage_rebuild(root, u_idx, reason="code changed")
        eff_rebuild(root, e_idx, reason="code changed")
        assert raw(u_idx + ".pre-rebuild.bak") == old_u
        assert raw(e_idx + ".pre-rebuild.bak") == old_e
        if hostfiles.MODES_ENFORCED:        # where a mode is what keeps a file private
            assert stat.S_IMODE(os.stat(e_idx + ".pre-rebuild.bak").st_mode) == eff.STATE_MODE
        for path, spec, fp in ((u_idx, cost._INDEX_SPEC, cost.usage_fingerprint()),
                               (e_idx, eff._SPEC, eff.code_fingerprint())):
            rec = load(path)["rebuilt"]
            assert REBUILT_KEYS <= set(rec), sorted(REBUILT_KEYS - set(rec))
            assert (rec["kind"], rec["reason"], rec["fingerprint"]) == \
                ("full", "code changed", fp), rec
            assert rec["files"] >= 1 and rec["bytes"] > 0 and rec["secs"] >= 0, rec
            state, warning, writable = sf.open_state(path, spec, [root])
            assert warning is None and writable and state["rebuilt"] == rec, warning
        usage_rebuild(root, u_idx)
        assert raw(u_idx + ".pre-rebuild.bak") != old_u, "ONE backup: the next rebuild's"
        assert len([n for n in os.listdir(d) if "pre-rebuild" in n]) == 2


# ---- T-07: the rebuild policy -------------------------------------------------------------
def reason(path, spec, roots, fingerprint="fp", forced=False):
    return perf.full_rebuild_reason(sf.probe_state(path, spec, roots), fingerprint, forced)


def t07_every_reason_for_a_full_rebuild():
    retention(30)
    spec = cost._INDEX_SPEC
    with tempfile.TemporaryDirectory() as d:
        root = os.path.join(d, "projects")
        day_file(root, 1)
        idx = os.path.join(d, "u.json")
        assert reason(idx, spec, [root]) == "missing"
        assert reason(idx, spec, [root], forced=True) == "forced"
        cost._scan_index([root], idx)
        assert reason(idx, spec, [root]) == "code changed", "no fingerprint recorded yet"
        good = load(idx)
        good["rebuilt"] = {"kind": "full", "fingerprint": "fp"}
        with open(idx, "w") as f:
            json.dump(good, f)
        assert reason(idx, spec, [root]) is None, "healthy, fingerprint matches"
        assert reason(idx, spec, [root], fingerprint="other") == "code changed"
        assert reason(idx, spec, [root], forced=True) == "forced"
        assert reason(idx, spec, [os.path.join(d, "elsewhere")]) == "other roots"
        with open(idx, "w") as f:
            json.dump(dict(good, schema=1), f)
        assert reason(idx, spec, [root]) == "older schema"
        with open(idx, "w") as f:
            json.dump(dict(good, schema=99), f)
        assert reason(idx, spec, [root]) == "newer schema"
        with open(idx, "w") as f:
            f.write("{not json")
        assert reason(idx, spec, [root]) == "corrupt"
        os.remove(idx)
        os.mkdir(idx)
        assert reason(idx, spec, [root]) == "unreadable"
        assert os.path.isdir(idx), "probing moves nothing aside"


# ---- T-08: the shrink guard ---------------------------------------------------------------
def t08_a_shrunk_in_window_day_is_named_and_the_fresh_value_used():
    retention(30)
    with tempfile.TemporaryDirectory() as d:
        root = os.path.join(d, "projects")
        day_file(root, 2)
        idx = os.path.join(d, "u.json")
        cost._scan_index([root], idx)
        fresh = load(idx)["buckets"][day(2)]
        old = load(idx)
        old["buckets"][day(2)] = {k: dict(c, cache_read=c["cache_read"] * 3)
                                  for k, c in fresh.items()}
        with open(idx, "w") as f:
            json.dump(old, f)
        out = usage_rebuild(root, idx)
        assert out["notes"]["shrunk"] == [day(2)], out["notes"]
        assert any(day(2) in w and "shrank" in w for w in out["warnings"]), out["warnings"]
        assert load(idx)["buckets"][day(2)] == fresh, "the fresh value is used"


# ---- T-09: the fingerprint ----------------------------------------------------------------
def t09_the_fingerprint_is_stable_and_follows_every_byte():
    with tempfile.TemporaryDirectory() as d:
        paths = [os.path.join(d, n) for n in ("a.py", "b.py")]
        for p in paths:
            with open(p, "w") as f:
                f.write("x = 1\n")
        one = sf.code_fingerprint(paths)
        assert one == sf.code_fingerprint(paths) and len(one) == 40, one
        with open(paths[1], "w") as f:
            f.write("x = 2\n")
        assert sf.code_fingerprint(paths) != one, "one byte of the second file"
    names = {os.path.basename(p) for p in cost.USAGE_CODE}
    assert names == {"transcripts.py", "cost.py"}, names
    names = {os.path.basename(p) for p in eff.CODE_FILES}
    # gate_kinds.py since feature_igorlm_share_boost T-A44: the denial kinds the analyzer
    # classifies come from it, so a change there must rebuild the index.
    # pwsh_grammar.py: eff_events reads a PowerShell tool call with the gate's parser, so a
    # change to what that parser recognises changes what the index holds.
    # spelling.py and shell.py (igorlm/hostos): the one text a summary keeps for a path, and
    # the shell's spelling it is read from, decide which reads are the same file.
    assert names == {"transcripts.py", "effectiveness.py", "eff_classify.py", "eff_events.py",
                     "answer_signals.py", "briefing_log.py", "evidence.py", "gate_kinds.py",
                     "pwsh_grammar.py", "spelling.py", "shell.py"}, names
    assert all(os.path.isfile(p) for p in cost.USAGE_CODE + eff.CODE_FILES)


# ---- EC-01: a held lock ---------------------------------------------------------------------
def ec01_a_held_lock_aborts_the_rebuild_and_touches_nothing():
    retention(30)
    with tempfile.TemporaryDirectory() as d:
        root = os.path.join(d, "projects")
        day_file(root, 1)
        u_idx, e_idx = os.path.join(d, "u.json"), os.path.join(d, "e.json")
        cost._scan_index([root], u_idx)
        eff_update(root, e_idx)
        before = raw(u_idx), raw(e_idx)
        for path in (u_idx, e_idx):
            with open(path + ".lock", "a", encoding="utf-8") as held:
                hostlocks.acquire(held.fileno())          # the lock a running scan holds
                t0 = time.monotonic()
                if path == u_idx:
                    out = usage_rebuild(root, path, lock_timeout=0.3)
                    status = out["status"]
                else:
                    _, info = eff_rebuild(root, path, lock_timeout=0.3)
                    status = info["rebuild"]
                assert status == "busy", status
                assert time.monotonic() - t0 < 5
        assert (raw(u_idx), raw(e_idx)) == before
        assert not [n for n in os.listdir(d) if "pre-rebuild" in n], os.listdir(d)


# ---- EC-02: kill -9 mid-rebuild ------------------------------------------------------------
def ec02_a_killed_rebuild_leaves_the_old_or_the_new_index_never_a_partial_one():
    retention(30)
    with tempfile.TemporaryDirectory() as d:
        root = os.path.join(d, "projects")
        for n in range(1, 25):
            day_file(root, n)
        state = os.path.join(d, "state")
        os.makedirs(state)
        u_idx, e_idx = os.path.join(state, "u.json"), os.path.join(state, "e.json")
        env = dict(os.environ, IGORLM_USAGE_INDEX=u_idx, IGORLM_EFF_INDEX=e_idx,
                   IGORLM_CLAUDE_PROJECTS=root, IGORLM_LEDGER=os.path.join(state, "l.jsonl"),
                   IGORLM_PRICING=os.path.join(d, "absent.toml"),
                   **bench_fixture.home_vars(d))
        cost._scan_index([root], u_idx)
        eff_update(root, e_idx)
        old = {u_idx: raw(u_idx), e_idx: raw(e_idx)}
        for delay in (0.05, 0.15, 0.3, 0.5, 0.8, 1.2):
            child = subprocess.Popen([sys.executable, PERF, "--full", "--json"], env=env,
                                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            time.sleep(delay)
            try:
                if child.poll() is None:
                    hostprocs.kill(child.pid)             # SIGKILL | TerminateProcess
            except OSError:                               # it ended on its own just now
                pass
            child.wait(timeout=30)
            for path, spec in ((u_idx, cost._INDEX_SPEC), (e_idx, eff._SPEC)):
                state_ = sf.read_state(path, spec)
                assert state_ is not None, f"{path} missing or partial after kill at {delay}s"
                new = (state_.get("rebuilt") or {}).get("reason") == "forced"
                assert raw(path) == old[path] or new, f"neither old nor new at {delay}s"
                old[path] = raw(path)
        done = subprocess.run([sys.executable, PERF, "--full", "--json"], env=env,
                              capture_output=True, text=True, timeout=300)
        assert done.returncode == 0, done.stderr[-2000:]
        for path, spec in ((u_idx, cost._INDEX_SPEC), (e_idx, eff._SPEC)):
            rec = sf.read_state(path, spec).get("rebuilt") or {}
            assert rec.get("reason") == "forced", ("an unkilled run rebuilds", path, rec)


# ---- EC-03: a read-only state dir ------------------------------------------------------------
def ec03_a_read_only_state_dir_is_not_saved_and_the_old_index_stays():
    retention(30)
    with tempfile.TemporaryDirectory() as d:
        root = os.path.join(d, "projects")
        day_file(root, 1)
        state = os.path.join(d, "state")
        os.makedirs(state)
        u_idx, e_idx = os.path.join(state, "u.json"), os.path.join(state, "e.json")
        cost._scan_index([root], u_idx)
        eff_update(root, e_idx)
        before = raw(u_idx), raw(e_idx)
        with file_trouble.refusing(state) as refused:
            if not refused:
                print("  SKIP ec03: this user (root) writes into a directory that refuses "
                      "files; the case runs for every other user")
                return
            out = usage_rebuild(root, u_idx)
            _, info = eff_rebuild(root, e_idx)
        assert out["status"] == "not saved", out
        assert any("not saved" in w for w in out["warnings"]), out["warnings"]
        assert info["rebuild"] == "not saved" and info["status"] == "ok", info
        assert any("not saved" in w for w in info["warnings"]), info["warnings"]
        assert (raw(u_idx), raw(e_idx)) == before
        assert out["scan"]["idx"]["buckets"], "the figures still come from this run"


# ---- EC-05: empty transcript roots ---------------------------------------------------------
def ec05_empty_roots_never_rebuild_over_a_non_empty_index():
    retention(30)
    with tempfile.TemporaryDirectory() as d:
        root = os.path.join(d, "projects")
        f = day_file(root, 2)
        u_idx, e_idx = os.path.join(d, "u.json"), os.path.join(d, "e.json")
        cost._scan_index([root], u_idx)
        eff_update(root, e_idx)
        before = raw(u_idx), raw(e_idx)
        os.remove(f)
        out = usage_rebuild(root, u_idx)
        _, info = eff_rebuild(root, e_idx)
        assert out["status"] == "refused" and info["rebuild"] == "refused", (out, info)
        assert day(2) in out["warnings"][0] and day(2) in info["warnings"][0], out["warnings"]
        assert (raw(u_idx), raw(e_idx)) == before
        assert not [n for n in os.listdir(d) if "pre-rebuild" in n]


TESTS = [t02_a_usage_rebuild_equals_the_incremental_index,
         t03_an_effectiveness_rebuild_equals_the_incremental_index,
         t04_a_rebuild_keeps_days_before_the_horizon_and_recomputes_the_rest,
         ec04_no_horizon_means_no_before_days_and_old_only_days_flagged,
         splice_rules,
         t05_coverage_from_is_the_old_index_s_whenever_there_is_one,
         t06_one_pre_rebuild_backup_a_rebuilt_record_and_a_clean_reopen,
         t07_every_reason_for_a_full_rebuild,
         t08_a_shrunk_in_window_day_is_named_and_the_fresh_value_used,
         t09_the_fingerprint_is_stable_and_follows_every_byte,
         ec01_a_held_lock_aborts_the_rebuild_and_touches_nothing,
         ec02_a_killed_rebuild_leaves_the_old_or_the_new_index_never_a_partial_one,
         ec03_a_read_only_state_dir_is_not_saved_and_the_old_index_stays,
         ec05_empty_roots_never_rebuild_over_a_non_empty_index]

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
