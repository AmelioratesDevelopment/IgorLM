#!/usr/bin/env python3
"""Tests for igorlm/effectiveness.py — the durable, incremental effectiveness index.

Claude Code deletes transcripts after 30 days, so what Claude did after each IgorLM call
is measured continuously: a second consumer of the shared transcript walker keeps each
file's tool calls as a compact log until the file has been idle for `settle_s` (or is
deleted or truncated), then classifies it once (eff_classify), drops tool_use ids already
counted, joins the ledger, and folds the records into additive day buckets that are never
pruned. The properties pinned (the plan's T-34..T-48):

  * only the three transcript kinds are read, and the cost index is independent (T-34),
  * scanning in chunks equals one pass, across a split tool_use/result and a partial line
    (T-35); an active file is reported as provisional, never persisted, and settles to the
    same numbers (T-36),
  * history survives deletion; unsettled deletions, truncations and roots changes settle
    (T-37); replayed ids count once and the seen-set prunes to the live horizon (T-38),
  * the index survives corruption, schema changes, concurrent scanners and a read-only
    state dir (T-39); other metric versions are a labelled series break (T-40); the saved
    index holds no question, answer, command or path text and is mode 0600 (T-41),
  * report_data's shape and windows (T-42); the JSON CLI as a real subprocess (T-43),
  * the scorecard, its grades and verdicts, the views, the cost report splice and the
    background history scan's 4 h cadence, U-8 (T-44..T-48).

Every fixture is a real JSONL transcript tree, a real ledger file and a temp index. Nothing
is mocked.

Run: python3 tests/test_effectiveness.py
"""
import datetime as dt
import glob
import json
import os
import re
import stat
import subprocess
import sys
import tempfile
import threading
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))
import bench_fixture  # noqa: E402  home_vars: every variable that names the home here
import file_trouble  # noqa: E402  a directory that refuses new files, on both systems
import system_python  # noqa: E402  the system's Python, as igorlmctl runs this script
_ENV_DIR = tempfile.mkdtemp(prefix="eff-test-env-")
os.environ["IGORLM_CLAUDE_SETTINGS"] = os.path.join(_ENV_DIR, "absent-settings.json")
for _var in ("IGORLM_EFF_INDEX", "IGORLM_USAGE_INDEX", "IGORLM_EVIDENCE_HOLDOUT_END"):
    os.environ.pop(_var, None)
from igorlm import briefing_log as bl
from igorlm import cost
from igorlm import eff_events as ev
from igorlm import effectiveness as eff
from igorlm import statefile as sf
from igorlm import transcripts as tx
from igorlm.hostos import files as hostfiles
from igorlm.hostos import launchers as hostlaunchers
from igorlm.hostos import locks as hostlocks

MS = "mcp__igorlm__"
EFF_SCRIPT = os.path.join(ROOT, "igorlm", "effectiveness.py")
NOW = time.time()
FR10 = {"scorecard", "headline", "per_tool", "breakdowns", "flags", "gate", "bash",
        "controls", "doctrine_fit", "intake", "local", "join", "errors", "index", "caveats"}


def iso(t):
    return dt.datetime.fromtimestamp(t, dt.timezone.utc).isoformat().replace("+00:00", "Z")


class Tx:
    """The rows of one transcript: an assistant row per tool_use (its own message, with a
    usage block for the cost scanner) and a user row with its tool_result 0.5 s later."""

    def __init__(self, tag, t0=NOW - 2 * 86400, cwd="/w", model="claude-opus-5-5", ts=True):
        self.tag, self.t, self.cwd, self.model, self.ts = tag, t0, cwd, model, ts
        self.rows, self.n, self.ids = [], 0, []

    def use(self, name, inp, result="ok", err=False, no_result=False, mid=None):
        """One tool_use (its own assistant message unless `mid` names a shared one, as parallel
        calls in one message have) and its result."""
        tid = f"toolu_{self.tag}_{self.n:03d}"
        self.n += 1
        block = {"type": "tool_use", "id": tid, "name": name, "input": inp}
        row = {"type": "assistant", "cwd": self.cwd,
               "message": {"id": mid or "msg_" + tid, "model": self.model, "content": [block],
                           "usage": {"input_tokens": 10, "output_tokens": 5}}}
        res = {"type": "user", "message": {"content": [
            {"type": "tool_result", "tool_use_id": tid, "content": result, "is_error": err}]}}
        if self.ts:
            row["timestamp"], res["timestamp"] = iso(self.t), iso(self.t + 0.5)
        self.rows += [row] if no_result else [row, res]
        self.t += 1.0
        self.ids.append(tid)
        return tid

    def ms(self, tool, inp, answer="ok", **kw):
        return self.use(MS + tool, inp, answer, **kw)

    def read(self, path, result="x" * 100, **kw):
        return self.use("Read", {"file_path": path}, result, **kw)

    def bash(self, cmd, result="out", **kw):
        return self.use("Bash", {"command": cmd}, result, **kw)

    def digest(self, path="/w/a.c", answer="a.c:3 does x", question="what does a do", **kw):
        return self.ms("digest", {"paths": [path], "question": question}, answer, **kw)


def write_rows(path, rows, mode="w"):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, mode, encoding="utf-8", newline="\n") as f:     # Claude Code's own bytes
        f.write("".join(json.dumps(r) + "\n" for r in rows))
    return path


def private(path):
    """Whether `path` is the user's alone, where a mode is what says so (hostfiles: Windows
    keeps a state file private by its place under the profile, not by a mode)."""
    return not hostfiles.MODES_ENFORCED or stat.S_IMODE(os.stat(path).st_mode) == 0o600


def age(path, seconds):
    t = time.time() - seconds
    os.utime(path, (t, t))


def paths(d):
    return (os.path.join(d, "projects"), os.path.join(d, "state", "eff.json"),
            os.path.join(d, "ledger.jsonl"))


def report(d, **kw):
    """effectiveness.report_data over the temp tree, all time, building when needed. The
    subagent-briefing log is read from the temp tree too, never ~/.local/state/igorlm."""
    root, idx, led = paths(d)
    args = dict(days=None, roots=[root], index_path=idx, ledger_path=led, allow_cold=True,
                settle_s=0, briefing_dir=os.path.join(d, "state"))
    args.update(kw)
    return eff.report_data(**args)


def load_index(d):
    with open(paths(d)[1]) as f:
        return json.load(f)


def calls_of(data, tool="ALL"):
    return data["per_tool"].get(tool, {}).get("calls", 0)


# --- Phase 3 ---------------------------------------------------------------------------
def t34_only_the_three_transcript_kinds_feed_the_analyzer():
    with tempfile.TemporaryDirectory() as d:
        root = paths(d)[0]
        main, sub, wf, decoy = Tx("m"), Tx("s"), Tx("w"), Tx("j")
        main.digest()
        main.read("/w/a.c")
        sub.ms("search", {"pattern": "p", "paths": ["/w"], "question": "q"})
        wf.ms("run_and_digest", {"script": "make", "question": "q"}, "exit code: 0")
        decoy.digest("/w/z.c")
        write_rows(os.path.join(root, "p1", "s1.jsonl"), main.rows)
        write_rows(os.path.join(root, "p1", "s1", "subagents", "agent-a.jsonl"), sub.rows)
        wfdir = os.path.join(root, "p1", "s1", "subagents", "workflows", "wf_1")
        write_rows(os.path.join(wfdir, "agent-b.jsonl"), wf.rows)
        write_rows(os.path.join(wfdir, "journal.jsonl"), decoy.rows)
        write_rows(os.path.join(root, "p1", "s1", "notes", "deep.jsonl"), decoy.rows)
        usage_idx = os.path.join(d, "usage.json")
        before = cost.scan_claude_usage(roots=[root], index_path=usage_idx)["models"]
        data = report(d)
        assert calls_of(data) == 3, data["per_tool"]
        kinds = {k: v["calls"] for k, v in data["breakdowns"]["kind"].items()}
        assert kinds == {"main": 1, "subagent": 1, "workflow": 1}, kinds
        assert set(data["breakdowns"]["project"]) == {"p1"}
        after = cost.scan_claude_usage(roots=[root], index_path=usage_idx)["models"]
        assert before == after, "the cost index is independent of the effectiveness index"
        assert load_index(d)["schema"] == eff.SCHEMA


def chunked_rows():
    t = Tx("i")
    t.digest("/w/a.c", "a.c:3")
    for _ in range(3):
        t.use("TodoWrite", {})
    t.read("/w/a.c")                                  # a re-read inside K, across chunks
    t.ms("search", {"pattern": "foo_bar", "paths": ["/w"], "question": "where is foo_bar"},
         "a.c:9")
    t.use("Grep", {"pattern": "foo_bar\\(", "path": "/w"}, "a.c:9:foo_bar(")
    t.bash("tail -5 big.log  # direct")
    return t.rows


def t35_chunked_scans_equal_one_pass():
    rows = chunked_rows()
    lines = [json.dumps(r) + "\n" for r in rows]
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(paths(d)[0], "p", "s.jsonl")
        write_rows(path, rows)
        one = report(d)
        one_days = load_index(d)["days"]
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(paths(d)[0], "p", "s.jsonl")
        os.makedirs(os.path.dirname(path))
        cuts = [1, 5, 9, len(lines)]                  # 1: a tool_use without its result
        done = 0
        for k, cut in enumerate(cuts):
            with open(path, "a", encoding="utf-8", newline="\n") as f:
                f.write("".join(lines[done:cut]))
                if cut < len(lines):                  # a trailing partial line
                    f.write(lines[cut][:25])
            report(d, settle_s=10 ** 9)
            done = cut
            if cut < len(lines):                      # drop the partial line again
                with open(path, "rb+") as f:
                    f.truncate(sum(len(x.encode()) for x in lines[:cut]))
        assert load_index(d)["days"] == {}, "nothing settles while the file is active"
        last = report(d)
        assert load_index(d)["days"] == one_days, "chunked != one pass"
        assert last["per_tool"] == one["per_tool"]


def t36_an_active_file_is_provisional_and_settles_to_the_same_numbers():
    with tempfile.TemporaryDirectory() as d:
        root, idx, led = paths(d)
        t = Tx("a")
        t.digest()
        t.read("/w/a.c")
        path = write_rows(os.path.join(root, "p", "s.jsonl"), t.rows)
        data = report(d, settle_s=None)               # default settle: 6 h idle
        assert data["index"]["provisional_calls"] == 1, data["index"]
        assert load_index(d)["days"] == {}, "provisional calls are never persisted"
        age(path, 7 * 3600)
        settled = report(d, settle_s=None)
        assert settled["index"]["provisional_calls"] == 0
        entry = load_index(d)["files"][path]
        assert entry["eff"]["log"] == [] and load_index(d)["days"], entry
        assert settled["per_tool"] == data["per_tool"], "settling changes no number"
        more = Tx("b")
        more.digest("/w/b.c", "b.c:1")
        write_rows(path, more.rows, mode="a")
        again = report(d, settle_s=None)
        assert again["index"]["stats"]["resumed_segments"] == 1, again["index"]["stats"]
        assert calls_of(again) == 2 and again["index"]["provisional_calls"] == 1


def t37_settled_history_survives_the_transcripts_deletion():
    with tempfile.TemporaryDirectory() as d:
        t = Tx("a")
        t.digest()
        t.read("/w/a.c")
        path = write_rows(os.path.join(paths(d)[0], "p", "s.jsonl"), t.rows)
        first = report(d)
        days = load_index(d)["days"]
        os.remove(path)
        gone = report(d)
        assert load_index(d)["days"] == days and gone["per_tool"] == first["per_tool"]


def t37b_an_unsettled_file_that_is_deleted_settles():
    with tempfile.TemporaryDirectory() as d:
        t = Tx("u")
        t.digest()
        path = write_rows(os.path.join(paths(d)[0], "p", "s.jsonl"), t.rows)
        report(d, settle_s=10 ** 9)
        assert load_index(d)["days"] == {}
        os.remove(path)
        assert calls_of(report(d, settle_s=10 ** 9)) == 1 and load_index(d)["days"]


def t37c_a_truncated_file_settles_and_starts_a_new_segment():
    with tempfile.TemporaryDirectory() as d:
        a, b = Tx("t1"), Tx("t2")
        for _ in range(3):
            a.digest()
        b.digest("/w/b.c", "b")
        path = write_rows(os.path.join(paths(d)[0], "p", "s.jsonl"), a.rows)
        report(d, settle_s=10 ** 9)
        write_rows(path, b.rows)                      # smaller than the old offset
        data = report(d, settle_s=10 ** 9)
        entry = load_index(d)["files"][path]
        assert [u["id"] for u in entry["eff"]["log"]] == b.ids, entry["eff"]
        assert calls_of(data) == 4 and data["index"]["provisional_calls"] == 1
        assert data["index"]["stats"].get("resumed_segments", 0) == 0, "a reset is no resume"


def read_bytes(path):
    with open(path, "rb") as f:
        return f.read()


def two_roots(d):
    a, b = Tx("ra"), Tx("rb")
    a.digest()
    a.digest()
    b.digest("/w/b.c", "b")
    write_rows(os.path.join(d, "rootA", "p", "s.jsonl"), a.rows)
    write_rows(os.path.join(d, "rootB", "p", "s.jsonl"), b.rows)
    return os.path.join(d, "rootA"), os.path.join(d, "rootB")


def t37d_another_roots_set_is_scanned_in_memory_and_never_saved():
    """Decision 2026-10-09 (orchestrator): an index built for other roots is used fresh, in
    memory, unsaved and unpruned, with a warning — as the cost index does."""
    with tempfile.TemporaryDirectory() as d:
        ra, rb = two_roots(d)
        report(d, roots=[ra])
        before = read_bytes(paths(d)[1])
        data = report(d, roots=[rb])
        assert any("built for" in w for w in data["index"]["warnings"]), data["index"]
        assert calls_of(data) == 1 and read_bytes(paths(d)[1]) == before, "never saved"


def t37e_roots_a_then_b_then_a_counts_nothing_twice():
    with tempfile.TemporaryDirectory() as d:
        ra, rb = two_roots(d)
        assert calls_of(report(d, roots=[ra])) == 2
        report(d, roots=[rb])
        assert calls_of(report(d, roots=[ra])) == 2, "A -> B -> A must not double-count A"


def t37f_a_cost_run_on_other_roots_leaves_the_effectiveness_index_alone():
    with tempfile.TemporaryDirectory() as d:
        ra, rb = two_roots(d)
        effidx = os.path.join(d, eff.INDEX_NAME)
        led = paths(d)[2]
        eff.report_data(days=None, roots=[ra], index_path=effidx, ledger_path=led,
                        allow_cold=True, settle_s=0)
        before = read_bytes(effidx)
        data = cost.report_data(days=None, roots=[rb], index_path=os.path.join(d, "usage.json"),
                                ledger_path=led, pricing_path=os.path.join(d, "absent.toml"))
        info = data["effectiveness"]["index"]
        assert info["status"] == "error" and any("built for" in w for w in info["warnings"])
        assert read_bytes(effidx) == before
        assert calls_of(eff.report_data(days=None, roots=[ra], index_path=effidx,
                                        ledger_path=led, settle_s=0)) == 2


def t38_replays_count_once_and_the_seen_set_prunes_to_live_files():
    with tempfile.TemporaryDirectory() as d:
        root = paths(d)[0]
        a = Tx("x")
        for _ in range(3):
            a.digest()
        b = Tx("y")
        b.digest("/w/b.c", "b")
        write_rows(os.path.join(root, "p", "s1.jsonl"), a.rows)
        write_rows(os.path.join(root, "p", "s2.jsonl"), a.rows + b.rows)   # a fork replays
        data = report(d)
        assert calls_of(data) == 4, data["per_tool"]["ALL"]
    with tempfile.TemporaryDirectory() as d:
        root = paths(d)[0]
        old, new = Tx("o", t0=NOW - 10 * 86400), Tx("n", t0=NOW - 86400)
        for t in (old, new):
            t.digest()
            t.digest()
        po = write_rows(os.path.join(root, "p", "old.jsonl"), old.rows)
        pn = write_rows(os.path.join(root, "p", "new.jsonl"), new.rows)
        report(d)
        assert len(sf.SeenSet.unpack(load_index(d)["seen"])) == 4
        os.remove(po)
        report(d)
        seen = sf.SeenSet.unpack(load_index(d)["seen"])
        assert len(seen) == 2 and all(sf.id_hash(i) in seen for i in new.ids)
        os.remove(pn)
        report(d)
        assert len(sf.SeenSet.unpack(load_index(d)["seen"])) == 2, "no live files: no prune"


def small_tree(d, tag="c"):
    t = Tx(tag)
    t.digest()
    t.read("/w/a.c")
    return write_rows(os.path.join(paths(d)[0], "p", f"{tag}.jsonl"), t.rows)


def t39_a_corrupt_or_old_schema_index_is_kept_aside_and_rebuilt():
    with tempfile.TemporaryDirectory() as d:
        small_tree(d)
        report(d)
        idx = paths(d)[1]
        with open(idx, "w") as f:
            f.write("{broken")
        data = report(d)
        assert any("corrupt" in w for w in data["index"]["warnings"]), data["index"]
        assert glob.glob(idx + ".corrupt-*") and calls_of(data) == 1
        with open(idx, "w") as f:
            json.dump({"schema": 0, "files": {}}, f)
        data = report(d)
        assert any("upgraded from schema 0" in w for w in data["index"]["warnings"])
        assert os.path.exists(idx + ".v0.bak") and calls_of(data) == 1
        assert private(idx + ".v0.bak")


def t39b_concurrent_scanners_equal_one_scan():
    with tempfile.TemporaryDirectory() as d:          # a held lock: nothing is saved
        small_tree(d)
        report(d)
        root, idx, led = paths(d)
        more = Tx("held")
        more.digest("/w/b.c", "b")
        write_rows(os.path.join(root, "p", "c.jsonl"), more.rows, mode="a")
        before = read_bytes(idx)
        with open(idx + ".lock", "a", encoding="utf-8") as held:
            hostlocks.acquire(held.fileno())              # the lock a running scan holds
            _, info = eff.update_index(roots=[root], index_path=idx, ledger_path=led,
                                       settle_s=0, lock_timeout=0.2)
        assert read_bytes(idx) == before and any("lock" in w for w in info["warnings"])
    with tempfile.TemporaryDirectory() as d:
        for k in range(6):
            small_tree(d, f"c{k}")
        threads = [threading.Thread(target=report, args=(d,)) for _ in range(2)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(60)
        both = load_index(d)["days"]
        assert not glob.glob(os.path.join(os.path.dirname(paths(d)[1]), "*.tmp"))
    with tempfile.TemporaryDirectory() as d:
        for k in range(6):
            small_tree(d, f"c{k}")
        report(d)
        assert load_index(d)["days"] == both, "two concurrent scans == one scan"


def t39c_a_read_only_state_dir_reports_from_memory():
    with tempfile.TemporaryDirectory() as d:
        path = small_tree(d)
        report(d)
        state = os.path.dirname(paths(d)[1])
        more = Tx("late")
        more.digest("/w/b.c", "b")
        write_rows(path, more.rows, mode="a")
        with file_trouble.refusing(state) as refused:
            if not refused:
                print("  SKIP t39c: this user (root) writes into a directory that refuses "
                      "files; the case runs for every other user")
                return
            data = report(d)
        assert any("not saved" in w for w in data["index"]["warnings"]), data["index"]
        assert calls_of(data) == 2, "figures come from this run's in-memory index"


def t40_other_metric_versions_are_a_labelled_series_break():
    with tempfile.TemporaryDirectory() as d:
        small_tree(d)
        before = report(d)
        idx = load_index(d)
        day = next(iter(idx["days"]))
        idx["days"][day]["0"] = idx["days"][day][eff.series()]
        sf.save_state(paths(d)[1], idx)
        data = report(d, scan=False)
        assert data["per_tool"] == before["per_tool"], "version 0 is not merged in"
        assert data["index"]["series_breaks"] == ["0"], data["index"]


def t41_the_saved_index_holds_no_text_and_is_private():
    secret = ("why does zebra_quux_function leak", "ANSWER_TEXT_77 lives at secret_dir",
              "/w/secret_dir/zebra.c", "grep -rn zebra_quux /w/secret_dir")
    with tempfile.TemporaryDirectory() as d:
        t = Tx("p")
        t.ms("digest", {"paths": [secret[2]], "question": secret[0]}, secret[1])
        t.read(secret[2])
        t.use("Bash", {"command": secret[3]}, "zebra.c:1:x")
        write_rows(os.path.join(paths(d)[0], "proj", "s.jsonl"), t.rows)
        report(d)
        late = Tx("p2")
        late.digest("/w/secret_dir/b.c", "b")
        write_rows(os.path.join(paths(d)[0], "proj", "s.jsonl"), late.rows, mode="a")
        report(d)                                     # a second save: the .bak exists
        assert private(paths(d)[1] + ".bak")
        with open(paths(d)[1], encoding="utf-8") as f:
            raw = f.read()
        for s in secret + ("zebra", "secret_dir", "ANSWER_TEXT"):
            assert s not in raw, f"{s!r} persisted"
        assert private(paths(d)[1])


def t42_report_shape_windows_and_unknown_days():
    with tempfile.TemporaryDirectory() as d:
        root = paths(d)[0]
        for tag, t0, ts in (("r", NOW - 2 * 86400, True), ("o", NOW - 20 * 86400, True),
                            ("u", NOW, False)):
            t = Tx(tag, t0=t0, ts=ts)
            t.digest()
            write_rows(os.path.join(root, "p", f"{tag}.jsonl"), t.rows)
        data = report(d)
        assert FR10 <= set(data), FR10 - set(data)
        json.dumps(data)
        assert calls_of(data) == 3
        assert calls_of(report(d, days=30)) == 2 and calls_of(report(d, days=7)) == 1, \
            "an unknown day counts in all-time totals only"
        assert {"kind", "project", "model", "week"} <= set(data["breakdowns"])
        assert any("subagent" in c for c in data["caveats"]), data["caveats"]


def cli_env(d):
    """run_cli's environment: every data path the script reads is under `d`, and so is HOME
    (never the caller's home)."""
    root, idx, led = paths(d)
    home = os.path.join(d, "home")
    os.makedirs(home, exist_ok=True)
    env = dict(os.environ, IGORLM_CLAUDE_PROJECTS=root, IGORLM_EFF_INDEX=idx,
               IGORLM_LEDGER=led, IGORLM_EFF_SETTLE_S="0",
               IGORLM_USAGE_INDEX=os.path.join(d, "usage.json"), **bench_fixture.home_vars(home))
    return hostlaunchers.python_utf8(env)            # UTF-8 output, as igorlmctl starts it


def run_cli(d, *args):
    """The script on the system's Python (python3 | python: tests/system_python.py), the
    interpreter `igorlmctl effectiveness` runs it on."""
    return subprocess.run([system_python.exe(), EFF_SCRIPT, *args], env=cli_env(d),
                          capture_output=True, text=True, encoding="utf-8", timeout=120, cwd=d)


def t43_the_json_cli_runs_as_a_script_on_system_python():
    with tempfile.TemporaryDirectory() as d:
        small_tree(d)
        r = run_cli(d, "--json", "--no-scan")
        assert r.returncode == 0, r.stderr
        assert json.loads(r.stdout)["index"]["status"] == "not built"
        r = run_cli(d, "--json")
        assert r.returncode == 0 and json.loads(r.stdout)["index"]["status"] == "not built"
        assert not os.path.exists(paths(d)[1]), "no cold build without --build"
        r = run_cli(d, "--build", "--json", "--days", "30")
        data = json.loads(r.stdout)
        assert r.returncode == 0 and data["index"]["status"] == "ok", r.stderr
        assert calls_of(data) == 1
        r = run_cli(d)
        assert r.returncode == 0 and "effectiveness" in r.stdout.lower(), r.stdout



# --- Phase 4 ---------------------------------------------------------------------------
BASELINE = {   # the 2026-10-09 investigation's figures, as scorecard inputs (value, n)
    "ok": 3488, "A1": (53.0, 3488), "A2": (25.9, 1500), "A3": (1.8, 1200),
    "A4": (60.7, 3300), "R1": (39.1, 2120), "R2": (30.0, 69493), "R3": (2.8, 2051),
    "M2": (77.0, 900),
    "A5": {"describe_image": (80.0, 25), "clew_digest": (15.8, 300), "search": (8.3, 2051),
           "digest": (6.2, 1600), "run_and_digest": (2.5, 200), "draft": (40.0, 7)}}


def t44_grade_boundaries_and_minimum_samples():
    g = lambda metric, value, n: eff.grade(metric, value, n)["grade"]
    assert (g("A1", 60.0, 500), g("A1", 59.9, 500), g("A1", 44.9, 500)) == \
        ("GOOD", "WATCH", "POOR")
    assert (g("A2", 20.0, 50), g("A2", 35.0, 50), g("A2", 35.1, 50)) == ("GOOD", "WATCH", "POOR")
    assert (g("A3", -10.0, 50), g("A3", 5.0, 50), g("A3", 5.1, 50)) == ("GOOD", "WATCH", "POOR")
    assert (g("A4", 70.0, 50), g("A4", 49.9, 50)) == ("GOOD", "POOR")
    assert (g("R1", 15.0, 50), g("R2", 20.1, 200), g("R3", 1.0, 30), g("R3", 2.01, 30)) == \
        ("GOOD", "POOR", "GOOD", "POOR")
    na = "insufficient data"
    assert (g("A1", 70.0, 99), g("A2", 10.0, 29), g("R1", 39.0, 49), g("R2", 30.0, 199)) == \
        (na, na, na, na)
    assert (g("A5", 50.0, 19), g("A5", 50.0, 20), g("A1", None, 500)) == (na, "POOR", na)
    a1 = eff.grade("A1", 53.0, 3488)
    assert (a1["good"], a1["poor"], a1["n"], a1["value"]) == (60.0, 45.0, 3488, 53.0), a1
    assert "60" in a1["rule"] and "45" in a1["rule"], "each grade states its threshold"
    assert eff.THRESHOLDS["A1"] == ("high", 60.0, 45.0) and eff.MIN_SAMPLES["verdict"] == 100


def t45_baseline_verdicts_trend_headline_and_confounder():
    card = eff.scorecard(BASELINE)
    assert card["answer_value"]["verdict"] == "MIXED", card["answer_value"]
    assert card["routing"]["verdict"] == "POOR", card["routing"]
    grades = {m: card["metrics"][m]["grade"] for m in ("A1", "A2", "A3", "A4", "R1", "R2", "R3")}
    assert grades == {"A1": "WATCH", "A2": "WATCH", "A3": "WATCH", "A4": "WATCH", "R1": "POOR",
                      "R2": "POOR", "R3": "POOR"}, grades
    a5 = {t: v["grade"] for t, v in card["a5"].items()}
    assert a5["describe_image"] == "POOR" and a5["run_and_digest"] == "GOOD"
    assert a5["draft"] == "insufficient data", "fewer than 20 calls is never graded"
    assert card["metrics"]["A1"]["baseline"] == 53.0
    small = dict(BASELINE, ok=99)
    assert eff.scorecard(small)["answer_value"]["verdict"] == "insufficient data"
    weeks = [("W36", 62.0, 100), ("W37", 60.0, 100), ("W38", 61.0, 100), ("W39", 59.0, 100),
             ("W40", 50.0, 100)]
    assert eff.trend(weeks)["arrow"] == "↓", eff.trend(weeks)
    assert eff.trend(weeks[:-1] + [("W40", 57.0, 100)])["arrow"] == "", "|Δ| < 5 pp"
    assert eff.trend(weeks[:-1] + [("W40", 50.0, 49)])["arrow"] == "", "n < 50 this week"
    assert eff.trend([("W39", 10.0, 49), ("W40", 50.0, 100)])["arrow"] == "", "n < 50 before"
    assert eff.trend([("W39", 30.0, 60), ("W40", 40.0, 60)])["arrow"] == "↑"
    assert eff.rising_alert([("W39", 36.0, 60), ("W40", 37.0, 60)])
    assert not eff.rising_alert([("W39", 30.0, 60), ("W40", 37.0, 60)])
    h = {"days": 30, "n": 3488, "acted": 53.0, "reread": 32.3, "full": 0.4, "net_kept": 60.7}
    assert "a locator: it finds the right lines" in eff.headline(dict(h, m2=77.0))
    assert "a partial locator" in eff.headline(dict(h, m2=60.0))
    assert "often points at the wrong place" in eff.headline(dict(h, m2=40.0))
    line = eff.headline(dict(h, m2=77.0))
    assert line.startswith("Last 30 days: Claude acted directly on 53.0% of 3,488") and \
        "Net kept: 60.7% of the claim (capped view; the claim is an upper bound)." in line, line
    cells = [{"model": "claude-opus-5-5", "kind": "workflow", "rr": 48.0, "n": 900},
             {"model": "claude-fable-5-1", "kind": "main", "rr": 15.0, "n": 700}]
    conf = eff.confounder(cells, no_flag=33.9, overall=32.3)
    assert "opus-5-5 workflow 48.0%" in conf and "not driven by flagged answers" in conf, conf
    assert "not driven" not in eff.confounder(cells, no_flag=45.0, overall=32.3)


def t45b_a3_compares_search_with_directory_sweeps():
    """A3's baseline (+1.8 pp = 42.4 − 40.6) is search RR@10 against the cited re-read after
    DIRECTORY sweeps (the report's M10), not after every grep."""
    key = lambda fam, *v: json.dumps(list(v), separators=(",", ":"))
    win = {"2026-10-01": {
        "calls": {key("calls", "search", "main", "p", "m", "fast", "chosen", "", "ts"):
                  {"calls": 10, "ok": 10, "rr_k": 5}},
        "ctrl": {key("ctrl", "main", "p", "m"): {"grep_calls": 10, "grep_cited": 1,
                                                 "dgrep_calls": 40, "dgrep_cited": 20}}}}
    value, n = eff._score_inputs(win)["A3"]
    assert (value, n) == (0.0, 10), (value, n)


def rich_tree(d, project="p1"):
    root = paths(d)[0]
    for k in range(3):
        t = Tx(f"v{k}", t0=NOW - (k + 1) * 86400)
        t.digest("/w/a.c", "a.c:3 does x")
        t.read("/w/a.c")
        t.ms("search", {"pattern": "foo", "paths": ["/w"], "question": "where"}, "a.c:9")
        t.use("Grep", {"pattern": "foo", "path": "/w"}, "a.c:9:foo")
        t.bash("tail -5 x.log  # direct")
        t.ms("describe_image", {"path": "/w/x.png"}, "IGORLM ERROR: no such file: /w/x.png")
        write_rows(os.path.join(root, project, f"s{k}.jsonl"), t.rows)


def t46_views_fit_the_width_escape_and_add_no_hues():
    with tempfile.TemporaryDirectory() as d:
        rich_tree(d, project="p&b;x")      # a directory name both systems allow (no `<`)
        data = report(d, days=30)
        for colour in (False, True):
            lines = eff.terminal_lines(data, width=100, colour=colour)
            plain = [eff.strip_ansi(x) for x in lines]
            assert all(len(x) <= 100 for x in plain), max(plain, key=len)
            # 20 before R4 (feature_subagent_briefing), whose block is 4 lines at most; the gate
            # retune block (2 lines) and the footer A/B (1 line while empty) came with
            # feature_offset_gaps_phase5.
            assert any("answer value" in x for x in plain) and len(lines) <= 27, plain
        html = eff.html_section(data)
        for bad in ("http://", "https://", "//cdn", "<script", "p&b;x"):
            assert bad not in html, f"found {bad!r}"
        assert "p&amp;b;x" in html and "<table" in html and "Effectiveness" in html
        assert not eff.HEX_RE.findall(html), "colours come from the cost report's CSS roles"
        quiet = eff.report_data(days=30, roots=[paths(d)[0]], index_path=os.path.join(d, "x.json"))
        line = eff.terminal_lines(quiet)
        assert len(line) == 1 and "igorlmctl effectiveness --build" in line[0], line
        assert "igorlmctl effectiveness --build" in eff.html_section(quiet)


def t47_the_cost_report_carries_the_section_and_survives_its_failure():
    with tempfile.TemporaryDirectory() as d:
        rich_tree(d)
        root, _, led = paths(d)
        k = {"roots": [root], "index_path": os.path.join(d, "usage.json"), "ledger_path": led,
             "pricing_path": os.path.join(d, "absent.toml")}
        effidx = os.path.join(d, eff.INDEX_NAME)
        data = cost.report_data(days=None, **k)["effectiveness"]
        assert data["index"]["status"] == "not built", data["index"]
        assert data["index"]["scan"]["bytes_read"] == 0 and not os.path.exists(effidx)
        assert "igorlmctl effectiveness --build" in cost.report(days=None, color=False, **k)
        eff.report_data(days=None, roots=[root], index_path=effidx, ledger_path=led,
                        allow_cold=True, settle_s=0)
        data = cost.report_data(days=None, **k)
        assert data["effectiveness"]["per_tool"]["ALL"]["calls"] == 9
        text = cost.report(days=None, color=False, width=100, **k)
        assert "IgorLM effectiveness" in text and "answer value" in text
        assert all(len(x) <= 100 for x in text.splitlines())
        assert "Effectiveness" in cost.render_html(days=None, **k)
    with tempfile.TemporaryDirectory() as d:
        rich_tree(d)
        root, _, led = paths(d)
        k = {"roots": [root], "index_path": os.path.join(d, "usage.json"), "ledger_path": led,
             "pricing_path": os.path.join(d, "absent.toml")}
        os.mkdir(os.path.join(d, eff.INDEX_NAME))          # forced failure: a directory
        data = cost.report_data(days=None, **k)
        assert data["effectiveness"]["index"]["status"] == "error", data["effectiveness"]
        assert any("effectiveness" in c.lower() for c in data["caveats"]), data["caveats"]
        assert data["claude_usd"] >= 0 and cost.report(days=None, color=False, **k)
        assert "Effectiveness" in cost.render_html(days=None, **k)


def t48_the_history_scan_is_due_every_four_hours():
    # feature_dashboard U-8: every 4 h (was once a day), so no record is lost to cleanup.
    assert eff.SCAN_INTERVAL_S == 4 * 3600, eff.SCAN_INTERVAL_S
    assert eff.due_for_scan(None, NOW) and eff.due_for_scan(NOW - 4 * 3600, NOW)
    assert not eff.due_for_scan(NOW - (4 * 3600 - 1), NOW)
    with tempfile.TemporaryDirectory() as d:
        small_tree(d)
        root, idx, led = paths(d)
        usage = os.path.join(d, "usage.json")
        out = {}
        th = threading.Thread(target=lambda: out.update(eff.background_scan(
            roots=[root], index_path=idx, usage_index_path=usage, ledger_path=led)))
        th.start()
        th.join(120)
        assert out["effectiveness"]["status"] == "ok" and out["cost"]["status"] == "ok", out
        assert os.path.exists(idx) and os.path.exists(usage)
        last = eff.last_scan_time(idx)
        assert last is not None and not eff.due_for_scan(last, time.time())
        assert "gi" not in sys.modules, "the background scan never imports GTK"


def t36b_a_reset_before_any_use_does_not_hide_a_later_resume():
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(paths(d)[0], "p", "s.jsonl")
        write_rows(path, [{"type": "user", "message": {"content": "x" * 4000}}])
        report(d, settle_s=10 ** 9)
        a = Tx("ra0")
        a.digest()
        write_rows(path, a.rows)                      # truncated before any tool call
        report(d, settle_s=10 ** 9)
        report(d)                                     # settles
        b = Tx("ra1")
        b.digest("/w/b.c", "b")
        write_rows(path, b.rows, mode="a")
        data = report(d, settle_s=10 ** 9)
        assert data["index"]["stats"].get("resumed_segments", 0) == 1, data["index"]["stats"]


def t36c_settling_mid_scan_never_breaks_result_matching():
    idx = eff._fresh(["/r"])
    store = eff._Store(idx, [])
    consumer = eff._Consumer(store)
    tf = tx.TranscriptFile("/r/p/s.jsonl", "/r", "main", "p", "s", "", "")
    entry, t = {}, Tx("z")
    t.digest()
    consumer.on_row(tf, entry, t.rows[0])            # the tool_use
    store.settle(entry)                               # settled before its result arrives
    consumer.on_row(tf, entry, t.rows[1])            # its result: an orphan, not an IndexError
    assert idx["stats"]["orphan_results"] == 1


def t39d_a_busy_index_gives_the_cost_path_its_saved_figures_fast():
    with tempfile.TemporaryDirectory() as d:
        small_tree(d)
        report(d)
        root, idx, led = paths(d)
        with open(idx + ".lock", "a", encoding="utf-8") as held:
            hostlocks.acquire(held.fileno())              # the lock a running scan holds
            t0 = time.monotonic()
            data = eff.report_data(days=None, roots=[root], index_path=idx, ledger_path=led)
            elapsed = time.monotonic() - t0
        assert elapsed < 10, f"the cost path waited {elapsed:.1f}s for the lock"
        assert data["index"]["status"] == "ok" and calls_of(data) == 1, data["index"]
        assert any("busy" in w for w in data["index"]["warnings"]), data["index"]["warnings"]
        assert data["index"]["scan"].get("bytes_read", 0) == 0


def t42b_one_rule_for_the_effectiveness_index_path():
    saved = {k: os.environ.pop(k, None) for k in ("IGORLM_EFF_INDEX", "IGORLM_USAGE_INDEX")}
    try:
        top = os.path.abspath(os.sep)                    # `/` | the current drive's root
        x, u, env, v = (os.path.join(top, name) for name in ("x", "u", "env", "v"))
        given, usage = os.path.join(x, "e.json"), os.path.join(u, "usage.json")
        assert eff.index_path_for(given, usage) == given
        os.environ["IGORLM_EFF_INDEX"] = os.path.join(env, "e.json")
        assert eff.index_path_for(None, usage) == os.path.join(u, eff.INDEX_NAME), \
            "an explicit usage index wins: a cost run on temp state stays on temp state"
        assert eff.index_path_for(None, None) == os.path.join(env, "e.json")
        del os.environ["IGORLM_EFF_INDEX"]
        os.environ["IGORLM_USAGE_INDEX"] = os.path.join(v, "usage.json")
        assert eff.index_path_for(None, None) == os.path.join(v, eff.INDEX_NAME), \
            "the CLI and the scan follow IGORLM_USAGE_INDEX like the cost path"
    finally:
        for k, v in saved.items():
            os.environ.pop(k, None)
            if v is not None:
                os.environ[k] = v


def t42c_quiet_shapes_flags_per_tool_sample_floors_and_honesty_copy():
    with tempfile.TemporaryDirectory() as d:
        quiet = eff.report_data(days=30, index_path=os.path.join(d, "none.json"))
        assert (quiet["index"]["provisional_calls"], quiet["index"]["series_breaks"]) == (0, [])
        rich_tree(d)
        data = report(d)
        assert data["flags"]["per_tool"]["describe_image"]["incidence"]["ERROR"] == 100.0
        assert "upper bound" in data["headline"]
        html = eff.html_section(data)
        assert 'class="caveats"' in html and "upper bound" in html
    key = lambda *v: json.dumps(list(v), separators=(",", ":"))
    win = {"2026-10-01": {
        "calls": {key("search", "main", "p", "m", "fast", "chosen", "", "ts"):
                  {"calls": 40, "ok": 40, "rr_k": 20}},
        "ctrl": {key("main", "p", "m"): {"dgrep_calls": 4, "dgrep_cited": 2}}}}
    assert eff._score_inputs(win)["A3"][0] is None, "4 sweeps are too few to compare with"
    h = {"days": 30, "n": 3488, "acted": 53.0, "reread": 32.3, "full": 0.4, "net_kept": 60.7}
    assert "too few" in eff.headline(dict(h, m2=90.0, m2_n=10))
    assert eff.BASELINES["M2"] == 82.6, "M2 is baselined on the full answer (deviation 3)"


def t43c_the_cli_runs_get_a_scratch_home():
    """bug_install_check_reads_live_host Task 2.2 (owner decision D-6): run_cli gives the
    script a HOME inside the test's own directory, never the home of whoever started the suite."""
    with tempfile.TemporaryDirectory() as d:
        env = cli_env(d)
        for var in bench_fixture.home_vars(""):          # HOME, and USERPROFILE where it is
            home = env[var]
            assert home != os.environ.get(var), (var, home)
            assert os.path.isdir(home) and home.startswith(d + os.sep), (var, home)


def t43b_the_cli_rejects_bad_arguments_and_honours_no_color():
    with tempfile.TemporaryDirectory() as d:
        for bad in (("--days", "abc"), ("--days", "-3"), ("--settle-s", "x"), ("--bogus",)):
            r = run_cli(d, *bad)
            assert r.returncode == 2 and "usage" in r.stderr and "Traceback" not in r.stderr, \
                (bad, r.stderr)
    assert eff.colour_wanted(None, {"NO_COLOR": "1"}, isatty=True) is False
    assert eff.colour_wanted(None, {}, isatty=True) is True
    assert eff.colour_wanted(None, {}, isatty=False) is False
    assert eff.colour_wanted(True, {"NO_COLOR": "1"}, isatty=False) is True


def weekly_tree(d, weeks):
    """weeks: [(day, reread)] — 60 digests of distinct files on that local day (no re-asks),
    each followed by a re-read of its file or not."""
    for k, (day, reread) in enumerate(weeks):
        start = dt.datetime.combine(day, dt.time(0, 1)).timestamp() + 60
        t = Tx(f"wk{k}", t0=start)
        for i in range(60):
            path = f"/w/f{k}_{i}.c"
            t.digest(path, f"f{k}_{i}.c:3 does x", question=f"what does unit {k} {i} do")
            if reread:
                t.read(path)
        write_rows(os.path.join(paths(d)[0], "p", f"w{k}.jsonl"), t.rows)


def t45c_trends_compare_this_week_with_complete_prior_weeks_of_the_whole_history():
    today = dt.date.today()
    monday = today - dt.timedelta(days=today.weekday())
    with tempfile.TemporaryDirectory() as d:          # the first, partial week is no baseline
        weekly_tree(d, [(monday - dt.timedelta(days=8), False),
                        (monday - dt.timedelta(days=4), True), (today, True)])
        for days in (7, None):
            arrow = report(d, days=days)["scorecard"]["metrics"]["A1"]["trend"]
            assert arrow == "", (days, arrow)
    with tempfile.TemporaryDirectory() as d:          # independent of the report window
        weekly_tree(d, [(monday - dt.timedelta(days=15), True),
                        (monday - dt.timedelta(days=11), False),
                        (monday - dt.timedelta(days=4), False), (today, True)])
        for days in (7, None):
            arrow = report(d, days=days)["scorecard"]["metrics"]["A1"]["trend"]
            assert arrow == "↓", (days, arrow)


def t47b_a_renderer_failure_leaves_the_cost_views_standing():
    broken = {"index": {"status": "ok"}}              # a shape the renderers cannot draw
    for render in (eff.terminal_lines, eff.html_section):
        try:
            render(broken)
        except KeyError:
            continue
        raise AssertionError(f"{render.__name__} drew a broken shape")
    d = {"effectiveness": broken, "caveats": []}
    lines = cost._effectiveness_lines(d, False, 100)
    assert any("unavailable" in x for x in lines) and all(len(x) <= 100 for x in lines), lines
    assert any("Effectiveness" in c for c in d["caveats"]), d["caveats"]
    html = cost._effectiveness_html(d)
    assert "<h2>Effectiveness</h2>" in html and "unavailable" in html, html


def t48b_background_scan_status_is_kept_and_a_stale_or_failed_scan_is_shown():
    assert eff.due_for_scan(NOW + 3600, NOW), "a last scan in the future (clock skew) is due"
    with tempfile.TemporaryDirectory() as d:
        small_tree(d)
        root, idx, led = paths(d)
        usage = os.path.join(d, "usage.json")
        eff.background_scan(roots=[root], index_path=idx, usage_index_path=usage,
                            ledger_path=led)
        st = eff.scan_status(idx)
        assert st["last_success"] and not st.get("last_error"), st
        state = json.load(open(idx))
        state["last_scan"], state["built_at"] = NOW - 3 * 86400, NOW - 10 * 86400
        sf.save_state(idx, state, mode=0o600)
        warn = report(d, scan=False)["index"]["warnings"]
        assert any("last background scan 3 days ago" in w for w in warn), warn
        # U-8: the views warn once no scan ran for 24 h (was 2 days), in hours below 2 days.
        assert eff.STALE_SCAN_S == 86400, eff.STALE_SCAN_S
        for ago, said in ((23 * 3600, None), (25 * 3600, "last background scan 25 hours ago")):
            state["last_scan"] = time.time() - ago
            sf.save_state(idx, state, mode=0o600)
            warn = [w for w in report(d, scan=False)["index"]["warnings"]
                    if "background scan" in w]
            assert (warn == []) if said is None else any(said in w for w in warn), (ago, warn)
    with tempfile.TemporaryDirectory() as d:
        small_tree(d)
        root, idx, led = paths(d)
        os.makedirs(os.path.dirname(idx))
        with open(idx, "w") as f:
            json.dump({"schema": 99, "files": {}, "days": {}, "seen": {}, "ledger_used": {}}, f)
        out = eff.background_scan(roots=[root], index_path=idx,
                                  usage_index_path=os.path.join(d, "usage.json"),
                                  ledger_path=led)
        assert out["effectiveness"]["status"] == "error", out
        assert out["effectiveness"]["scan"]["bytes_read"] == 0, "no in-memory cold build"
        st = eff.scan_status(idx)
        assert "newer" in st["last_error"] and not st.get("last_success"), st

# --- Phase 5 ---------------------------------------------------------------------------
def t30b_footers_join_exactly_and_the_report_splits_exact_from_time():
    """Phase 5 (FR-8, FR-21, M13): an answer ending in `[ms:<id>]` joins the ledger row with
    that call_id, an error included; an old answer with no footer still joins by time and
    note; a footered answer never joins, by time, a row carrying another call_id. The report
    splits the join rate of calls with a result into exact and by-time, in JSON and in the
    terminal block."""
    with tempfile.TemporaryDirectory() as d:
        root, _, led = paths(d)
        t = Tx("j")
        t0 = t.t
        t.digest(answer="a.c:3 does x\n[ms:aaaaaaaaaaa1]")
        t.ms("search", {"pattern": "p", "paths": ["/w"], "question": "q"},
             "IGORLM ERROR: no such paths: '/w'\n[ms:aaaaaaaaaaa2]")
        t.digest(answer="a.c:4 does y")                       # before Phase 5: no footer
        t.digest(answer="b.c:1 does z\n[ms:aaaaaaaaaaa4]")    # its row never reached the ledger
        write_rows(os.path.join(root, "p", "s.jsonl"), t.rows)
        row = {"source_bytes": 400, "returned_chars": 20, "est_claude_tokens_avoided": 95,
               "ok": True, "note": "", "ms": 5, "prompt_tokens": 1, "completion_tokens": 1}
        write_rows(led, [
            dict(row, ts=t0 + 0.4, tool="digest", call_id="aaaaaaaaaaa1"),
            dict(row, ts=t0 + 1.4, tool="search", call_id="aaaaaaaaaaa2", ok=False,
                 kind="early_return", est_claude_tokens_avoided=0, source_bytes=0,
                 prompt_tokens=0, completion_tokens=0),
            dict(row, ts=t0 + 2.4, tool="digest"),             # an old row: no call_id
            dict(row, ts=t0 + 3.4, tool="digest", call_id="bbbbbbbbbbbb")])
        data = report(d)
        j = data["join"]
        assert j["by_method"] == {"exact": 2, "ts": 1, "none": 1}, j
        assert (j["exact_pct"], j["ts_pct"], j["err_unlogged"]) == (50.0, 25.0, 0), j
        text = "\n".join(eff.terminal_lines(data, 100, False))
        assert "(answered: 50.0% exact, 25.0% by time)" in text, text
        # Wide values wrap at a word instead of being cut mid-word at the width.
        data["index"].update(provisional_calls=123_456, provisional_files=1234)
        data["join"].update(join_pct=99.95, exact_pct=99.55, ts_pct=0.45)
        lines = eff.terminal_lines(data, 100, False)
        assert all(len(line) <= 100 for line in lines), lines
        words = " ".join(line.strip() for line in lines)
        assert "provisional 123,456 calls, 1234 active files" in words, lines[-3:]


# --- feature_evidence_pack: the Evidence A/B ----------------------------------------------
def _ab_row(**kw):
    row = {"source_bytes": 4000, "returned_chars": 400, "est_claude_tokens_avoided": 900,
           "ok": True, "note": "", "ms": 5, "prompt_tokens": 1, "completion_tokens": 1}
    row.update(kw)
    return row


def ab04_evidence_ab_splits_eligible_calls_by_their_ledger_arm():
    """feature_evidence_pack A/B: each eligible call (digest, search, clew_digest,
    clew_explore) counts under its joined ledger row's evidence_arm, the exact footer join
    first and the time join second; a row without the field is "pre"; an ineligible tool
    and an unjoined call are left out. Per arm: n, re-read @10 to understand and for edit,
    cited-line hit, acted directly and NET kept, in the JSON, the terminal and the HTML."""
    with tempfile.TemporaryDirectory() as d:
        root, _, led = paths(d)
        t = Tx("ab")
        t0 = t.t
        t.digest("/w/alpha.c", "alpha.c:3 does x\n[ms:00000000000a]", "how is the loop bounded")
        t.read("/w/alpha.c")                                         # 1: on call re-reads
        t.digest("/w/alpha.c", "alpha.c:9 frees it\n[ms:00000000000b]", "which caller frees it")
        t.digest("/w/beta.c", "beta.c:3 sets y\n[ms:00000000000c]", "where is the timeout set")
        t.read("/w/beta.c")                                          # 4: read, then edited
        t.use("Edit", {"file_path": "/w/beta.c", "old_string": "a", "new_string": "b"})
        t.digest("/w/alpha.c", "alpha.c:4 returns z", "what does the parser return")
        t.ms("run_and_digest", {"script": "ls", "question": "q"},
             "exit code: 0\n[ms:00000000000e]")                     # 7: not an eligible tool
        t.digest("/w/gamma.c", "gamma.c:1 is old\n[ms:00000000000f]", "is the cache warm")
        t.digest("/w/gamma.c", "gamma.c:2 lost\n[ms:000000000010]", "why is the row lost")
        write_rows(os.path.join(root, "p", "s.jsonl"), t.rows)
        write_rows(led, [
            _ab_row(ts=t0 + 0.4, tool="digest", call_id="00000000000a", evidence_arm="on"),
            _ab_row(ts=t0 + 2.4, tool="digest", call_id="00000000000b", evidence_arm="on"),
            _ab_row(ts=t0 + 3.4, tool="digest", call_id="00000000000c",
                    evidence_arm="holdout"),
            _ab_row(ts=t0 + 6.4, tool="digest", evidence_arm="holdout"),    # time join
            _ab_row(ts=t0 + 7.4, tool="run_and_digest", call_id="00000000000e",
                    evidence_arm="on"),
            _ab_row(ts=t0 + 8.4, tool="digest", call_id="00000000000f")])   # no field: pre
        data = report(d)
    ab = data["evidence_ab"]
    on, hold, pre = (ab["arms"][a] for a in ("on", "holdout", "pre"))
    assert (on["n"], hold["n"], pre["n"]) == (2, 2, 1), ab
    assert (on["rr_k"], on["rr_edit_k"], on["acted_directly"]) == (50.0, 0.0, 50.0), on
    assert (hold["rr_k"], hold["rr_edit_k"], hold["acted_directly"]) == (0.0, 50.0, 50.0), hold
    assert on["net_kept"] is not None and "m2_hit" in on and "bare_line_refs" in on, on
    assert (ab["rr_k_diff_pp"], ab["status"], ab["window"]) == (50.0, "too early", None), ab
    assert ab["tools"] == ["digest", "search", "clew_digest", "clew_explore"], ab
    json.dumps(data)
    lines = eff.terminal_lines(data, 100, False)
    assert all(len(x) <= 100 for x in lines), lines
    text = " ".join(x.strip() for x in lines)
    for part in ("Evidence A/B", "re-read @10 on 50.0% vs holdout 0.0% (+50.0 pp)",
                 "n 2 / 2", "too early (needs 100 per arm)", "window not started"):
        assert part in text, (part, text)
    html = eff.html_section(data)
    assert "Evidence A/B" in html and "Re-read @10 for edit" in html, html[-900:]


def _ab_calls(d, arms):
    """One digest per entry of `arms`, footered, each joined exactly to a row of that arm."""
    root, _, led = paths(d)
    t, rows = Tx("ab5"), []
    for k, arm in enumerate(arms):
        cid = f"{k:012x}"
        t.digest("/w/alpha.c", f"alpha.c:{k + 1} does x\n[ms:{cid}]", f"question {k}")
        rows.append(_ab_row(ts=t.t - 0.6, tool="digest", call_id=cid, evidence_arm=arm))
    write_rows(os.path.join(root, "p", "s.jsonl"), t.rows)
    write_rows(led, rows)


def ab05_too_early_until_each_arm_has_min_samples_and_the_window_dates_show():
    """The A/B line says "too early" until both arms reach MIN_SAMPLES["AB"] ok calls, and
    shows the holdout window's dates from the stamp the daemon wrote beside the ledger."""
    n = eff.MIN_SAMPLES["AB"]
    assert n == 100, n
    with tempfile.TemporaryDirectory() as d:
        _ab_calls(d, ["on"] * n + ["holdout"] * (n - 1))
        ab = report(d)["evidence_ab"]
    assert (ab["arms"]["on"]["n"], ab["arms"]["holdout"]["n"]) == (n, n - 1), ab
    assert ab["status"] == "too early", ab
    with tempfile.TemporaryDirectory() as d:
        _ab_calls(d, ["on"] * n + ["holdout"] * n)
        start = time.time() - 3 * 86400
        with open(os.path.join(d, "evidence-holdout.json"), "w") as f:
            json.dump({"start": start, "end": start + 14 * 86400}, f)
        data = report(d)
    ab = data["evidence_ab"]
    want = {"start": dt.date.fromtimestamp(start).isoformat(),
            "end": dt.date.fromtimestamp(start + 14 * 86400 - 1).isoformat()}   # exclusive
    assert (ab["status"], ab["window"]) == ("ok", want), ab
    text = " ".join(x.strip() for x in eff.terminal_lines(data, 100, False))
    assert f"window {want['start']} → {want['end']}" in text, text
    assert "too early" not in eff.ab_summary(ab), "the evidence A/B is readable (the footer's own"\
        " block, later in the report, may still say too early)"
    html = eff.html_section(data)
    assert "Evidence A/B" in html and want["end"] in html


def ab06_the_window_bounds_the_arms_and_pre_is_what_came_before_it():
    """A/B gate M1, M2, L1: on and holdout count only inside the holdout window's dates; pre
    counts only before its start (a no-field row after deploy, such as search's ok early
    return, is not baseline); an end stamped at local midnight closes the day before; and
    pre's bare-line count is unmeasured (its records predate the counter)."""
    with tempfile.TemporaryDirectory() as d:
        root, _, led = paths(d)
        old, new = Tx("abo", t0=NOW - 25 * 86400), Tx("abn")
        old.digest("/w/alpha.c", "alpha.c:3 does x", "is the cache warm")
        rows = [_ab_row(ts=old.t - 0.6, tool="digest")]                         # pre
        for k, arm in enumerate(("on", "holdout", None)):
            cid = f"{k + 1:012x}"
            new.digest("/w/beta.c", f"beta.c:{k + 1} does y\n[ms:{cid}]", f"question {k}")
            rows.append(_ab_row(ts=new.t - 0.6, tool="digest", call_id=cid,
                                **({"evidence_arm": arm} if arm else {})))
        write_rows(os.path.join(root, "p", "old.jsonl"), old.rows)
        write_rows(os.path.join(root, "p", "new.jsonl"), new.rows)
        write_rows(led, rows)
        stamp = os.path.join(d, "evidence-holdout.json")
        midnight = dt.datetime.combine(dt.date.fromtimestamp(NOW - 6 * 86400),
                                       dt.time()).timestamp()
        with open(stamp, "w") as f:                      # a window that closed 6 days ago
            json.dump({"start": NOW - 20 * 86400, "end": midnight}, f)
        closed = report(d)["evidence_ab"]
        with open(stamp, "w") as f:                      # a window still open
            json.dump({"start": NOW - 3 * 86400, "end": NOW + 11 * 86400}, f)
        data = report(d)
    arms = closed["arms"]
    assert (arms["on"]["n"], arms["holdout"]["n"], arms["pre"]["n"]) == (0, 0, 1), closed
    want_end = dt.date.fromtimestamp(midnight - 1).isoformat()
    assert closed["window"]["end"] == want_end, (closed["window"], want_end)
    arms = data["evidence_ab"]["arms"]
    assert (arms["on"]["n"], arms["holdout"]["n"], arms["pre"]["n"]) == (1, 1, 1), arms
    assert arms["pre"]["bare_line_refs"] is None and arms["on"]["bare_line_refs"] == 0
    html = eff.html_section(data)
    assert "Cited-line hit (n)" in html and "Calls with bare line refs" in html, html[-900:]


def ab07_the_report_takes_the_window_from_the_stamp_never_from_its_env():
    """Final gate M1 and L3: the daemon stamped its effective end; the report run with a
    different IGORLM_EVIDENCE_HOLDOUT_END still shows the stamped dates. A missing stamp
    reads "window not started (no stamp yet)", an unreadable one "window unknown"."""
    from igorlm import evidence as evp
    with tempfile.TemporaryDirectory() as d:
        _ab_calls(d, ["on", "holdout"])
        start = NOW - 3 * 86400
        end = start + 5 * 86400
        evp.pick_arm(True, d, now=start, env={           # the daemon, with a holdout running
            "IGORLM_EVIDENCE_HOLDOUT": "0.2",
            "IGORLM_EVIDENCE_HOLDOUT_END": dt.datetime.fromtimestamp(end).isoformat()})
        os.environ["IGORLM_EVIDENCE_HOLDOUT_END"] = "2001-01-01"      # the report's env
        try:
            ab = report(d)["evidence_ab"]
        finally:
            os.environ.pop("IGORLM_EVIDENCE_HOLDOUT_END", None)
        want = {"start": dt.date.fromtimestamp(start).isoformat(),
                "end": dt.date.fromtimestamp(end - 1).isoformat()}
        assert ab["window"] == want, (ab["window"], want)
        with open(os.path.join(d, "evidence-holdout.json"), "w") as f:
            f.write("{torn")
        text = eff.ab_summary(report(d)["evidence_ab"])
        assert "window unknown (stamp unreadable)" in text, text
        os.unlink(os.path.join(d, "evidence-holdout.json"))
        text = eff.ab_summary(report(d)["evidence_ab"])
        assert "window not started (no stamp yet)" in text, text


def ab08_a_stamp_an_old_run_left_still_renders_the_ab_block_with_the_holdout_closed():
    """T-2.5 (feature_offset_gaps_round2 Phase 2, user decision 2026-11-06): the holdout's
    default fraction is now 0, so the daemon never touches the stamp, but a stamp the
    earlier daemon wrote (fraction 0.2, the daemon's own fields) and the ledger rows that
    carry `evidence_arm: "holdout"` still produce the whole A/B block: both arms' counts,
    the verdict and the window's dates, in the JSON, the terminal and the HTML."""
    from igorlm import evidence as evp
    n = eff.MIN_SAMPLES["AB"]
    with tempfile.TemporaryDirectory() as d:
        _ab_calls(d, ["on"] * n + ["holdout"] * n)
        start = time.time() - 3 * 86400
        end = start + 14 * 86400
        stamp = os.path.join(d, "evidence-holdout.json")
        with open(stamp, "w") as f:
            json.dump({"start": start, "stamped_end": end, "end": end, "fraction": 0.2,
                       "start_utc": evp._iso(start), "end_utc": evp._iso(end)}, f)
        with open(stamp, "rb") as f:
            before = f.read()
        assert {evp.pick_arm(True, d, env={}) for _ in range(20)} == {"on"}   # today's daemon
        with open(stamp, "rb") as f:
            assert f.read() == before, "the closed default leaves the stamp alone"
        data = report(d)
    ab = data["evidence_ab"]
    want = {"start": dt.date.fromtimestamp(start).isoformat(),
            "end": dt.date.fromtimestamp(end - 1).isoformat()}
    assert (ab["status"], ab["window"], ab["window_status"]) == ("ok", want, "ok"), ab
    assert (ab["arms"]["on"]["n"], ab["arms"]["holdout"]["n"]) == (n, n), ab
    text = " ".join(x.strip() for x in eff.terminal_lines(data, 100, False))
    assert "Evidence A/B" in text and f"window {want['start']} → {want['end']}" in text, text
    assert "too early" not in eff.ab_summary(ab), ab
    html = eff.html_section(data)
    assert "Evidence A/B" in html and want["end"] in html, html[-900:]


def so_a4_the_search_claim_cap_is_a_dated_series_break():
    """feature_search_output (user decision 2026-10-12): search's ledger credit fell from up
    to 100 KB to one grep's worth, 30,000 chars per pattern. That moves A4's denominator on
    the deploy day with no change in behaviour, so it is a series break: dated by the first
    search row carrying `claim_cap` (another tool's field is not the marker), A4's trend
    compares only the weeks that start on or after it, and the views name it while it is
    recent. A ledger without the marker has no break."""
    today = dt.date.today()
    at = lambda k: dt.datetime.combine(today - dt.timedelta(days=k), dt.time(12)).timestamp()
    row = lambda k, **kw: dict({"ts": at(k), "tool": "search", "source_bytes": 50_000,
                                "returned_chars": 2_000, "est_claude_tokens_avoided": 7_000,
                                "ok": True}, **kw)
    ledger = [row(20), dict(row(15), tool="digest", claim_cap=30_000),
              row(9, claim_cap=30_000), row(3, claim_cap=30_000)]
    start = today - dt.timedelta(days=9)
    monday = start + dt.timedelta(days=-start.weekday() % 7)
    (brk,) = eff.claim_breaks(ledger)
    assert brk == {"metric": "A4", "tool": "search", "date": start.isoformat(),
                   "trend_from": eff.iso_week(monday.isoformat()),
                   "why": eff.CLAIM_BREAKS[0][3], "recent": True}, brk
    assert "100,000" in brk["why"] and "30,000" in brk["why"], brk["why"]
    assert eff.claim_breaks([row(20)]) == [] and eff.claim_breaks([]) == []
    old = eff.claim_breaks(ledger, now=time.time() + 70 * 86400)
    assert old[0]["recent"] is False and old[0]["date"] == brk["date"], old
    inp = lambda a4: dict(BASELINE, A4=(a4, 100), DS=(30.0, 100))
    weekly = [(f"2026-W{w}", inp(30.0), True) for w in range(38, 43)] + \
        [("2026-W43", inp(60.0), False)]
    assert eff.scorecard(BASELINE | {"DS": (30.0, 100)}, weekly)["metrics"]["A4"]["trend"] \
        == "↑", "the step would read as an improvement"
    wed = {"metric": "A4", "tool": "search", "date": "2026-10-21", "trend_from": "2026-W43",
           "why": "x", "recent": True}
    card = eff.scorecard(BASELINE | {"DS": (30.0, 100)}, weekly, breaks=[wed])
    assert card["metrics"]["A4"]["trend"] == "" and card["metrics"]["A4"]["series_break"] == \
        wed, card["metrics"]["A4"]
    assert "series_break" not in card["metrics"]["A1"]
    with tempfile.TemporaryDirectory() as d:
        rich_tree(d)
        write_rows(paths(d)[2], ledger)
        data = report(d, days=30)
        got = data["scorecard"]["metrics"]["A4"]["series_break"]
        assert got["date"] == start.isoformat(), got
        lines = eff.terminal_lines(data, width=100, colour=False)
        text = " ".join(x.strip() for x in lines)
        assert all(len(x) <= 100 for x in lines), max(lines, key=len)
        assert f"A4 series break {start.isoformat()}:" in text and "30,000" in text, text
        assert f"series break {start.isoformat()}" in eff.html_section(data)
    with tempfile.TemporaryDirectory() as d:
        rich_tree(d)
        write_rows(paths(d)[2], [row(20)])
        data = report(d, days=30)
        assert "series_break" not in data["scorecard"]["metrics"]["A4"]
        assert "series break" not in " ".join(eff.terminal_lines(data, 100, False))


# --- R4: subagent uptake (feature_subagent_briefing, Phase 3) ------------------------------
def _day(t):
    return dt.date.fromtimestamp(t).isoformat()


def fs13_r4_is_igorlm_per_100_direct_reads_with_a_200_read_floor():
    """T-13 (FR-10): direct reads are Read, Bash, Bash_direct, Grep and Glob; calls are the
    IgorLM category; under 200 direct reads the value is withheld."""
    cats = {"IgorLM": {"n": 10}, "Read": {"n": 150}, "Bash": {"n": 30}, "Grep": {"n": 10},
            "Glob": {"n": 5}, "Bash_direct": {"n": 5}, "Task": {"n": 99}, "clew": {"n": 9}}
    assert eff._r4(cats) == {"value": 5.0, "n": 200, "calls": 10, "status": "ok"}
    cats["Read"] = {"n": 149}
    r = eff._r4(cats)
    assert (r["value"], r["n"], r["status"]) == (None, 199, eff.INSUFFICIENT), r
    assert eff._r4({}) == {"value": None, "n": 0, "calls": 0, "status": eff.INSUFFICIENT}
    assert eff.MIN_SAMPLES["R4"] == 200 and eff.THRESHOLDS["R4"] == ("high", 8.0, 5.0)
    assert eff.BASELINES["R4"] == 5.1 and eff.R4_REFERENCE["date"] == "2026-10-13"


def fs14_briefed_state_covers_every_outcome():
    """T-14 (FR-10): n/a, pre, yes (agent-prefixed and bare ids), unknown, no; and load()
    reads the briefed keys, the covered day and the deploy day back from real files."""
    b = bl.Briefing(frozenset({"a1"}), "2026-10-10", "2026-10-08", frozenset({"d4"}))
    cases = [("main", "", "2026-10-12", "n/a"), ("subagent", "agent-a1", "2026-10-07", "pre"),
             ("subagent", "agent-d4", "2026-10-12", "n/a"),   # H1: IgorLM unavailable
             ("workflow", "d4", "2026-10-07", "pre"),
             ("subagent", "agent-a1", "2026-10-12", "yes"), ("workflow", "a1", "2026-10-12", "yes"),
             ("subagent", "agent-zz", "2026-10-09", "unknown"),
             ("subagent", "agent-zz", "unknown", "unknown"),
             ("subagent", "agent-zz", "2026-10-12", "no"), ("workflow", "", "2026-10-12", "no")]
    for kind, agent, day, want in cases:
        assert bl.briefed_state(kind, agent, day, b) == want, (kind, agent, day, want)
    assert bl.briefed_state("subagent", "agent-a1", "2026-10-12", bl.EMPTY) == "pre"
    with tempfile.TemporaryDirectory() as state:
        t = NOW - 3 * 86400
        bl.append(bl.record({"agent_id": "agent-a1"}, True, "ok", now=t), state)
        bl.append(bl.record({"agent_id": "b2"}, False, "daemon-down", now=t + 60), state)
        bl.append(bl.record({"agent_id": "agent-e5"}, False, "no-mcp-tools", now=t + 61), state)
        bl.append(bl.record({"agent_id": "f6"}, False, "no-doc", now=t + 62), state)
        bl.append(bl.record({"agent_id": "c3"}, True, "ok", now=t + 86400), state)
        got = bl.load(state)
        assert got == bl.Briefing(frozenset({"a1", "c3"}), _day(t), _day(t),
                                  frozenset({"b2", "e5"})), got
        assert bl.briefed_state("subagent", "agent-f6", _day(t + 86400), got) == "no", \
            "a doc failure with IgorLM up is a real miss"
        os.replace(bl.log_path(state), bl.log_path(state) + ".1")
        assert bl.load(state).covered == _day(t + 86400), "a rotated log covers from the next day"
    assert bl.load(os.path.join(tempfile.gettempdir(), "no-such-state-dir")) == bl.EMPTY


def _intake_key(kind, agent, briefed, cat):
    return eff.cl._key("intake", {"cat": cat, "kind": kind, "project": "p", "model": "m",
                                  "agent": agent, "briefed": briefed})


def _r4_win(rows):
    """Buckets from (day, kind, agent, briefed, IgorLM calls, direct Reads) rows."""
    win = {}
    for day, kind, agent, briefed, calls, reads in rows:
        inc = {_intake_key(kind, agent, briefed, "IgorLM"): {"n": calls},
               _intake_key(kind, agent, briefed, "Read"): {"n": reads}}
        eff.cl.merge_buckets(win, {day: {"intake": inc}})
    return win


def fs15_r4_splits_at_the_deploy_day_grades_its_headline_and_leaves_the_verdicts():
    """T-15 (FR-10): pre/post values around the since day, briefed vs unbriefed after it,
    by kind and by agent type; the pooled-subagent headline is graded against the
    baseline; R4 stays out of GRADED, so no verdict can move."""
    win = _r4_win([("2026-10-01", "subagent", "Explore", "pre", 10, 250),
                   ("2026-10-02", "workflow", "workflow-subagent", "pre", 10, 250),
                   ("2026-10-02", "main", "main", "n/a", 30, 300),
                   ("2026-10-09", "subagent", "Explore", "yes", 30, 200),
                   ("2026-10-09", "workflow", "workflow-subagent", "no", 10, 200),
                   ("2026-10-09", "workflow", "general-purpose", "unknown", 2, 20)])
    r4 = eff._r4_section(win, "2026-10-08", dt.date(2026, 10, 13))
    assert r4["deploy"]["date"] == "2026-10-08" and r4["deploy"]["pre"]["value"] == 4.0
    assert r4["deploy"]["post"]["value"] == round(100 * 42 / 420, 2), r4["deploy"]
    assert r4["deploy"]["post"]["n"] == 420 and r4["deploy"]["trend_from"] == "2026-W42"
    assert r4["briefed"]["yes"]["value"] == 15.0 and r4["briefed"]["no"]["value"] == 5.0
    assert r4["briefed"]["unknown"]["n"] == 20 and "pre" not in r4["briefed"]
    assert r4["by_kind"]["main"]["value"] == 10.0, r4["by_kind"]
    assert set(r4["by_agent"]) == {"Explore", "workflow-subagent", "general-purpose"}
    assert r4["by_agent"]["Explore"] == {"value": round(4000 / 450, 2), "n": 450, "calls": 40,
                                         "status": "ok"}
    head = r4["headline"]
    assert head["metric"] == "R4" and head["n"] == 920 and head["baseline"] == 5.1
    assert head["value"] == round(100 * 62 / 920, 2) and head["grade"] == "WATCH", head
    cross = r4["by_agent_briefed"]                    # H1: the per-type falsifier
    assert cross["Explore"]["yes"]["value"] == 15.0 and set(cross["Explore"]) == {"yes"}
    assert set(cross) == {"Explore", "workflow-subagent", "general-purpose"}, cross
    assert cross["workflow-subagent"]["no"]["n"] == 200
    assert eff.GRADED == ("A1", "A2", "A3", "A4", "R1", "R2", "R3")
    card = eff.scorecard(eff._score_inputs(win))
    assert set(card["metrics"]) == set(eff.GRADED) and "R4" not in card["metrics"]
    assert eff._r4_section(win, None, dt.date(2026, 10, 13))["deploy"] is None


def _briefing_tree(d):
    """IT-4's fixture: a main session, an Explore subagent the hook briefed (logged by its
    bare id), and a workflow agent it never saw; 2 direct reads + 1 IgorLM call each."""
    root, state = paths(d)[0], os.path.join(d, "state")
    t0 = NOW - 2 * 86400
    for rel, tag in (("p1/s1.jsonl", "m"), ("p1/s1/subagents/agent-a1.jsonl", "a"),
                     ("p1/s1/subagents/workflows/wf_1/agent-b2.jsonl", "b")):
        t = Tx(tag, t0=t0)
        t.digest()
        t.read("/w/a.c")
        t.bash("ls")
        write_rows(os.path.join(root, *rel.split("/")), t.rows)
    for rel, kind in (("p1/s1/subagents/agent-a1", "Explore"),
                      ("p1/s1/subagents/workflows/wf_1/agent-b2", "workflow-subagent")):
        with open(os.path.join(root, *rel.split("/")) + ".meta.json", "w") as f:
            json.dump({"agentType": kind}, f)
    bl.append(bl.record({"agent_id": "a1", "agent_type": "Explore"}, True, "ok",
                        now=t0 - 86400), state)
    return state


def it4_a_briefed_subagent_reads_as_briefed_end_to_end():
    """IT-4 (FR-8..10): transcripts with meta files, a hook log and its since file ->
    update_index -> report_data: R4 by agent type and briefed=yes for the logged agent,
    no for the unlogged one, n/a for main; the settled index agrees with the provisional."""
    with tempfile.TemporaryDirectory() as d:
        state = _briefing_tree(d)
        for kw in ({"settle_s": 10 ** 9}, {}):       # provisional first, then settled
            r4 = report(d, briefing_dir=state, **kw)["r4"]
            assert {k: v["n"] for k, v in r4["by_agent"].items()} == \
                {"Explore": 2, "workflow-subagent": 2}, r4["by_agent"]
            assert {k: (v["n"], v["calls"]) for k, v in r4["briefed"].items()} == \
                {"yes": (2, 1), "no": (2, 1)}, r4["briefed"]
            assert {k: v["n"] for k, v in r4["by_kind"].items()} == \
                {"main": 2, "subagent": 2, "workflow": 2}, r4["by_kind"]
            assert r4["deploy"]["date"] == _day(NOW - 3 * 86400)
            assert r4["deploy"]["post"]["n"] == 4 and r4["deploy"]["pre"]["n"] == 0
        cells = eff.cl.rollup(_settled_view(d), "intake", by=("kind", "agent", "briefed"))
        assert set(cells) == {("main", "main", "n/a"), ("subagent", "Explore", "yes"),
                              ("workflow", "workflow-subagent", "no")}, set(cells)


def _settled_view(d):
    idx = load_index(d)
    view = {}
    for day, by_series in idx["days"].items():
        eff.cl.merge_buckets(view, {day: by_series[eff.series()]})
    return view


def fs16_every_view_carries_r4():
    """T-16 (FR-10): report_data()["r4"] is present (also when nothing is built); the
    terminal and HTML views render the R4 rows within the width, escaped and hue-free."""
    with tempfile.TemporaryDirectory() as d:
        state = _briefing_tree(d)
        data = report(d, briefing_dir=state)
        assert {"headline", "by_kind", "by_agent", "deploy", "briefed", "reference"} <= \
            set(data["r4"]), data["r4"].keys()
        for colour in (False, True):
            plain = [eff.strip_ansi(x) for x in eff.terminal_lines(data, 100, colour)]
            assert all(len(x) <= 100 for x in plain), max(plain, key=len)
            assert any(x.startswith("  R4 IgorLM per 100 reads") for x in plain), plain
            assert any(x.lstrip().startswith("by kind: main") for x in plain), plain
            assert any(f"briefing deployed {_day(NOW - 3 * 86400)}" in x for x in plain), plain
            assert any("briefed" in x and "unbriefed" in x
                       for x in plain), plain
            assert any("by agent: Explore" in x for x in plain), plain
        assert len(eff._r4_lines(data["r4"], eff._painter(False), 100)) == 4, "4 lines at most"
        html = eff.html_section(data)
        assert "R4" in html and "Explore" in html and "workflow-subagent" in html
        assert "briefing deployed" in html.lower() and not eff.HEX_RE.findall(html)
        quiet = eff.report_data(days=30, roots=[paths(d)[0]], index_path=os.path.join(d, "x"),
                                briefing_dir=state)
        assert quiet["r4"] == {}, quiet["r4"]


def t20_the_engine_mix_groups_ledger_rows_by_the_engine_that_served_them():
    """T-20 / FR-7 (feature_fast_overflow_remote): rows, share, failures, p50/p90 (of the ok
    rows: a fast failure must not flatter an engine's latency) and bins per `engine` value;
    rows without one are "pre"; fast rows that reasoned are counted, overall and per engine
    (a suppression that failed). Rendered as one terminal line once any row has an engine."""
    def row(engine=None, ms=1000, ok=True, model="fast", reasoning=None):
        r = {"ts": NOW, "tool": "digest", "ms": ms, "ok": ok, "model": model}
        if engine is not None:
            r["engine"] = engine
        if reasoning is not None:
            r["reasoning_tokens"] = reasoning
        return r

    rows = ([row("local", ms) for ms in (1_000, 2_000, 3_000, 4_000, 50_000)]
            + [row("remote", 1_500, reasoning=0), row("remote", 7_000, reasoning=3),
               row("remote", 9_000, ok=False)]
            + [row("local+remote", 20_000), row(ms=400), row(ms=800, model="smart",
                                                             reasoning=900)])
    mix = eff._engines(rows)
    assert mix["rows"] == 11 and mix["fast_reasoned"] == 1, mix
    by = mix["by_engine"]
    assert list(by) == ["local", "remote", "pre", "local+remote"], list(by)
    assert (by["local"]["rows"], by["local"]["share"]) == (5, round(500 / 11, 2)), by["local"]
    assert (by["local"]["p50_ms"], by["local"]["p90_ms"]) == (3_000, 50_000), by["local"]
    assert by["local"]["latency"] == {"<=2s": 2, "<=5s": 2, "<=60s": 1}, by["local"]
    assert (by["remote"]["rows"], by["remote"]["failed"], by["remote"]["p50_ms"],
            by["remote"]["p90_ms"]) == (3, 1, 1_500, 7_000), by["remote"]
    assert (by["remote"]["fast_reasoned"], by["local"]["fast_reasoned"],
            by["pre"]["fast_reasoned"]) == (1, 0, 0), by
    assert by["pre"]["rows"] == 2 and by["local+remote"]["rows"] == 1, by
    assert eff._engines([]) == {"rows": 0, "by_engine": {}, "fast_reasoned": 0}
    line = eff._engine_lines(mix, 100)
    assert len(line) == 1 and len(line[0]) <= 100 and line[0].lstrip().startswith("engines:"), line
    assert "remote 3 (27%)" in line[0], line
    assert eff._engine_lines(eff._engines([row(), row()]), 100) == [], "no engine yet: no line"


# --- feature_performance_report Phase 1: the effectiveness scan survives cwd-less rows -------
def blob_row(blocks, agent_id=None):
    """A row of the cwd-less shape Claude Code writes since 2026-10-16 (type
    `api-request-blob`): keys hash/message/sessionId/type, plus agentId in a subagent
    transcript; message {content, role}; no cwd, no timestamp. Every one observed repeats
    tool blocks the file's ordinary rows already carried, so `blocks` is passed in. Keys only:
    every value here is a placeholder."""
    content = [dict(b, caller="placeholder") if b.get("type") == "tool_use" else b
               for b in blocks]
    row = {"type": "api-request-blob", "hash": "h-1", "sessionId": "s-1",
           "message": {"role": "user", "content": content}}
    if agent_id:
        row["agentId"] = agent_id
    return row


def tool_blocks(rows):
    """Every tool_use / tool_result block of ordinary transcript rows, in order."""
    return [b for r in rows for b in r["message"]["content"]
            if b.get("type") in ("tool_use", "tool_result")]


def scan_tree(d, **kw):
    """update_index over the temp tree, never reading ~/.local/state/igorlm."""
    root, idx, led = paths(d)
    args = dict(roots=[root], index_path=idx, ledger_path=led, settle_s=0, allow_cold=True,
                briefing=bl.EMPTY)
    args.update(kw)
    return eff.update_index(**args)


def rt03_rows_without_a_cwd_never_stop_the_scan():
    """RT-03 / EC-08 (Task 1.1): a transcript holding the cwd-less row shape with a Bash
    `grep -rn PATTERN` made update_index raise TypeError, incremental and cold alike, so the
    index froze from 2026-10-16 12:02. Now the scan is ok, both files settle, the repeated
    blocks count once (dup_uses), and a cwd-less use seen nowhere else is still logged (no
    cwd, no timestamp: day "unknown", no grep target)."""
    with tempfile.TemporaryDirectory() as d:
        root = paths(d)[0]
        t = Tx("n")
        t.bash("grep -rn PATTERN")
        t.digest()
        main = write_rows(os.path.join(root, "p", "s.jsonl"),
                          t.rows + [blob_row(tool_blocks(t.rows))])
        sub = Tx("o")
        sub.bash("ls")
        lone = {"type": "tool_use", "id": "toolu_lone", "name": "Bash",
                "input": {"command": "grep -rn PATTERN"}}
        subpath = write_rows(os.path.join(root, "p", "s", "subagents", "agent-x.jsonl"),
                             sub.rows + [blob_row(tool_blocks(sub.rows), "x"),
                                         blob_row([lone], "x")])
        idx, info = scan_tree(d, settle_s=10 ** 9)
        assert info["status"] == "ok", info
        logged = {u["id"]: u for u in idx["files"][subpath]["eff"]["log"]}
        assert logged["toolu_lone"]["day"] == "unknown" and "gr" not in logged["toolu_lone"]
        idx, info = scan_tree(d)
        assert info["status"] == "ok" and info["scan"]["settled"] == 2, info
        for path in (main, subpath):
            e = idx["files"][path]["eff"]
            assert e["log"] == [] and e["segments"] == 1, (path, e)
        stats = load_index(d)["stats"]
        assert stats["dup_uses"] == 3 and "unclassifiable" not in stats, stats


def rt04_an_error_status_shows_the_real_error_not_the_build_hint():
    """RT-04 (Task 1.3): from 2026-10-16 the cost report read "error: not built — run
    `igorlmctl effectiveness --build`", but --build crashed the same way. Only "not built"
    (no index file yet) gets that hint; "error" and "busy" show their first warning."""
    crash = "TypeError: stat: path should be string, bytes, os.PathLike or integer, not NoneType"
    for status in ("error", "busy"):
        data = {"index": {"status": status, "warnings": [crash]}}   # cost._effectiveness's shape
        html, lines = eff.html_section(data), eff.terminal_lines(data, width=100)
        for view in (html, "\n".join(lines)):
            assert "--build" not in view and "not built" not in view, view
        assert f"{status}: {crash}" in html, html
        assert lines[0].startswith(f"── IgorLM effectiveness ── {status}: TypeError: stat"), lines
        assert all(len(x) <= 100 for x in lines) and "NoneType" in "".join(lines), lines
    assert eff.terminal_lines({"index": {"status": "error"}}) == \
        ["── IgorLM effectiveness ── error "], "no warning: the status alone"
    nb = {"index": {"status": "not built", "warnings": []}}
    assert "igorlmctl effectiveness --build" in eff.html_section(nb)
    assert "igorlmctl effectiveness --build" in eff.terminal_lines(nb)[0]
    with tempfile.TemporaryDirectory() as d:               # real failing input: a directory
        rich_tree(d)
        root, _, led = paths(d)
        k = {"roots": [root], "index_path": os.path.join(d, "usage.json"), "ledger_path": led,
             "pricing_path": os.path.join(d, "absent.toml")}
        os.mkdir(os.path.join(d, eff.INDEX_NAME))
        text = cost.report(days=None, color=False, width=100, **k)
        line = [x for x in text.splitlines() if "IgorLM effectiveness" in x]
        assert line and "error: " in line[0], line
        html = cost.render_html(days=None, **k)
        section = re.search(r"<h2>Effectiveness</h2>\n<p class=\"sub\">([^<]*)</p>", html)
        assert section and section.group(1).startswith("error: "), section
        for view in (text, html):          # the section and the cost report's caveat alike
            assert "effectiveness --build" not in view, "an error is not a missing index"


def t01_the_isolation_helper_skips_counts_and_keeps_the_first_signature():
    """T-01 (FR-14, D-3): the helper every block summary goes through. A plain function that
    raises on real malformed input gives None, bumps `unclassifiable`, keeps the FIRST
    signature (type and file:line, never the exception text, which can quote the row), and
    later calls still run. The raising functions are test input, not stand-ins."""
    store = eff._Store(eff._fresh(["/r"]), ledger=[], briefing=bl.EMPTY)
    secret = "SECRET-ROW-TEXT"
    row = {"type": "api-request-blob", "hash": secret, "message": {"role": "user"}}

    def as_count(r):
        return int(r["hash"])                    # ValueError quoting the row's value

    def needs_cwd(r):
        return os.path.isdir(r.get("cwd"))       # the 10-16 failure: TypeError

    assert store.isolated(as_count, row) is None
    assert store.isolated(needs_cwd, row) is None
    assert store.isolated(len, "abc") == 3, "the calls after a failure still run"
    sig = store.stats["unclassifiable_first"]
    assert store.stats["unclassifiable"] == 2 and store.skipped == 2, store.stats
    assert re.fullmatch(r"ValueError at test_effectiveness\.py:\d+", sig), sig
    assert secret not in sig and "int()" not in sig, "no exception text, so no row text"
    # Gate M1: a failure below an igorlm frame names that frame too ("… via eff_events.py:N").
    deep = eff._Store(eff._fresh(["/r"]), ledger=[], briefing=bl.EMPTY)
    assert deep.isolated(ev.absp, "rel", 5) is None
    assert re.search(r" via eff_events\.py:\d+$", deep.stats["unclassifiable_first"]), deep.stats


def tm01_a_block_whose_summary_raises_is_skipped_counted_and_shown():
    """TM-01 (FR-14, D-3). MOCK, APPROVED by the user 2026-10-19 (plan "User decisions"):
    eff_events.use_summary is replaced for this test only, and restored in `finally`, by a
    function that raises on one marked tool_use id and hands every other block to the real
    one. After Task 1.1 no known real input makes the summary raise, so this is the only way
    to prove _Consumer routes through the isolation helper: the scan goes on, the count
    reaches info["warnings"] (scan and --no-scan alike), and the other blocks are counted."""
    real = ev.use_summary
    with tempfile.TemporaryDirectory() as d:
        t = Tx("m")
        t.digest()
        marked = t.digest("/w/b.c", "b.c:1")
        t.read("/w/a.c")
        write_rows(os.path.join(paths(d)[0], "p", "s.jsonl"), t.rows)

        def raises_on_marked(block, row):
            if block.get("id") == marked:
                raise TypeError("planted failure")
            return real(block, row)

        ev.use_summary = raises_on_marked
        try:
            _, info = scan_tree(d)
        finally:
            ev.use_summary = real
        assert info["status"] == "ok" and info["scan"]["unclassifiable"] == 1, info
        want = re.compile(r"^1 transcript block .*TypeError at test_effectiveness\.py:\d+")
        assert any(want.search(w) for w in info["warnings"]), info["warnings"]
        stats = load_index(d)["stats"]
        assert (stats["unclassifiable"], stats["orphan_results"]) == (1, 1), stats
        data = report(d, scan=False)
        assert calls_of(data) == 1, "the other digest is still classified"
        assert any(want.search(w) for w in data["index"]["warnings"]), data["index"]
        assert "planted" not in json.dumps(load_index(d)), "no exception text is saved"


# --- feature_performance_report Phase 5 (Task 5.1): html_parts, html_section unchanged ------
GOLDEN = os.path.join(ROOT, "tests", "fixtures", "perf_golden")
PART_NAMES = ["title", "headline", "verdicts", "scorecard", "break", "ab", "gate_retune",
              "footer_ab", "confounder", "trend", "tools", "breakdowns", "routing", "r4", "intake",
              "errors", "footer", "caveats"]


def rt06_html_section_is_the_join_of_its_named_parts_and_unchanged():
    """RT-06: the golden was captured from html_section BEFORE the html_parts split (a real
    report_data, saved as JSON); the section is byte-identical, and the performance page's
    named parts join back into it, in today's order."""
    with open(os.path.join(GOLDEN, "eff_section_data.json")) as f:
        data = json.load(f)
    with open(os.path.join(GOLDEN, "eff_section.html")) as f:
        golden = f.read()
    assert eff.html_section(data) == golden
    parts = eff.html_parts(data)
    assert list(parts) == PART_NAMES, list(parts)
    assert "\n".join(p for p in parts.values() if p) == golden
    for status in ("not built", "error", "busy"):
        info = {"status": status, "warnings": ["boom <x>"], "hint": eff.NOT_BUILT_HINT}
        parts = eff.html_parts({"index": info})
        assert list(parts) == ["title", "status"], list(parts)
        assert eff.html_section({"index": info}) == "\n".join(parts.values())


def t_a43_locate_is_out_of_a1_a2_and_rr10_and_has_its_own_rates():
    """T-A43 (feature_igorlm_share_boost FR-12): locate calls bucket apart, so A1, A2 and
    re-read @10 count no locate n; the locate section carries L1 and L2 and its one line."""
    def rec(tool, m):
        return {"day": "2026-10-19", "tool": tool, "outcome": "ok", "m": m, "attr": {},
                "flags": []}
    recs = {"calls": [rec("digest", {"x_direct": 1}), rec("locate", {"l1": 1}),
                      rec("locate", {"l2": 1})]}
    win = eff.cl.bucket_increments(recs, {"kind": "main", "project": "p"})
    inp = eff._score_inputs(win)
    assert (inp["A1"], inp["A2"], inp["RR"]) == ((100.0, 1), (0.0, 1), (0.0, 1)), inp
    per_tool = eff._per_tool(win)
    assert per_tool["ALL"]["calls"] == 1, "ALL still leaves locate out"
    assert per_tool["locate"]["calls"] == 2, "FR-4.2: the table has its own locate row"
    loc = eff._locate(win)
    assert loc == {"calls": 2, "ok": 2, "err": 0, "L1": 50.0, "L2": 50.0}, loc
    line = eff.locate_line(loc)
    assert "L1" in line and "50.0%" in line and "n=2" in line, line
    assert eff.locate_line(eff._locate({})) is None, "no line before the first locate call"


def t_a44_the_fingerprint_covers_gate_kinds():
    """T-A44 / NFR-9: a change to the kinds vocabulary rebuilds the index."""
    assert os.path.join(eff._PKG_DIR, "gate_kinds.py") in eff.CODE_FILES, eff.CODE_FILES


def t_c17_the_direct_reasons_table_in_json_terminal_and_html():
    """T-C16, T-C17, T-C19 (feature_igorlm_share_boost FR-26, FR-27): data["bash"] carries
    `direct_reasons`, one row per category (count, share, pre-emptive, after a redirect) and
    the top 5 example texts (at most 60 chars, paths redacted before the index saw them);
    the terminal and the HTML routing part show it; the bare-direct fix-it is counted apart
    and never as a gate redirect, so R1's inputs ignore it."""
    from igorlm import gate_kinds as gk
    fixit = "PreToolUse:Bash hook error: " + gk.bare_direct_fixit()
    cat_gate = "PreToolUse:Bash hook error: " + gk.bash_redirect(
        "digest", 'paths: ["/w/big.log"], question: "..."',
        gk.why(gk.BASH_CAT, seg="cat big.log", kb=900), 400)
    with tempfile.TemporaryDirectory() as d:
        t = Tx("r")
        t.bash("cat a.c  # direct: need exact lines of /w/secret_dir/a.c")
        t.bash("ls -la  # direct", result=fixit, err=True)
        t.bash("ls -la  # direct: listing is tiny")
        t.bash("cat big.log", result=cat_gate, err=True)
        t.bash("cat big.log  # direct: need exact lines of /w/secret_dir/big.log")
        t.bash("tail x.log  # direct")
        write_rows(os.path.join(paths(d)[0], "proj", "s.jsonl"), t.rows)
        data = report(d)
        with open(paths(d)[1]) as f:
            raw = f.read()
    assert "secret_dir" not in raw, "a path in a reason reached the index"
    g = data["gate"]
    assert (g["denials"], g["fixits"], g["responses"]) == (1, 1, {"direct": 100.0}), g
    assert gk.BASH_BARE_DIRECT not in g["by_gate"], g["by_gate"]
    dr = data["bash"]["direct_reasons"]
    assert dr["n"] == 4 == data["bash"]["direct"], (dr, data["bash"])
    rows = {r["category"]: r for r in dr["rows"]}
    assert rows["verbatim"] == {"category": "verbatim", "count": 2, "share": 50.0,
                                "pre_emptive": 1, "after_redirect": 1}, rows
    assert (rows["small"]["count"], rows["bare"]["count"]) == (1, 1), rows
    counts = [r["count"] for r in dr["rows"]]
    assert counts == sorted(counts, reverse=True), counts
    ex = dr["examples"]
    assert ex[0] == {"text": "need exact lines of <path>", "category": "verbatim",
                     "count": 2}, ex
    assert len(ex) <= 5 and all(len(e["text"]) <= 60 for e in ex), ex
    lines = eff.terminal_lines(data, 100, False)
    text = "\n".join(lines)
    assert "# direct reasons" in text and "need exact lines of <path>" in text, text
    assert all(len(x) <= 100 for x in lines), [x for x in lines if len(x) > 100]
    html = eff.html_parts(data)["routing"]
    assert "# direct reasons" in html and "need exact lines of &lt;path&gt;" in html, html
    data["bash"].pop("direct_reasons")
    assert "# direct reasons" not in eff.html_parts(data)["routing"], "old data renders as before"
    assert "# direct reasons" not in "\n".join(eff.terminal_lines(data, 100, False))


# --- feature_offset_gaps_round2 Phase 4: the fix-it by day, locate and pass-through rows -----
def _noon(year, month, day):
    return dt.datetime(year, month, day, 12, tzinfo=dt.timezone.utc).timestamp()


def _fixit_text():
    from igorlm import gate_kinds as gk
    return "PreToolUse:Bash hook error: " + gk.bare_direct_fixit()


def rt_41_the_report_shows_bare_direct_and_fixits_by_day_and_the_deploy_day():
    """RT-4.1 (FR-4.1): 3 bare `# direct` uses on day A (before the fix-it's deploy day) and
    on day B one refused bare use. The JSON has `fixits = 1`, a row per day (bash calls,
    `# direct`, bare, fix-its) and the pre/post-deploy split; the routing HTML shows the
    "by day" table with the deploy-day caveat (the terminal block is unchanged); a report saved
    before the feature (no `direct_by_day`) renders as before."""
    day_a, day_b = ev.local_day(_noon(2026, 10, 12)), ev.local_day(_noon(2026, 11, 2))
    with tempfile.TemporaryDirectory() as d:
        a = Tx("a", t0=_noon(2026, 10, 12))
        for _ in range(3):
            a.bash("ls -la  # direct")
        a.bash("ls -la  # direct: listing is tiny")
        b = Tx("b", t0=_noon(2026, 11, 2))
        b.bash("ls -la  # direct", result=_fixit_text(), err=True)
        b.bash("ls -la  # direct: listing is tiny")
        write_rows(os.path.join(paths(d)[0], "proj", "a.jsonl"), a.rows)
        write_rows(os.path.join(paths(d)[0], "proj", "b.jsonl"), b.rows)
        data = report(d)
    assert data["gate"]["fixits"] == 1 and data["gate"]["denials"] == 0, data["gate"]
    by = data["bash"]["direct_by_day"]
    assert by["deploy_day"] == "2026-10-19", by
    assert by["rows"] == [{"day": day_a, "bash": 4, "direct": 4, "bare": 3, "fixits": 0},
                          {"day": day_b, "bash": 2, "direct": 1, "bare": 0, "fixits": 1}], by
    assert by["earlier"] == {"bash": 0, "direct": 0, "bare": 0, "fixits": 0}, by
    assert by["split"]["before"] == {"bash": 4, "direct": 4, "bare": 3, "fixits": 0}, by
    assert by["split"]["from"] == {"bash": 2, "direct": 1, "bare": 0, "fixits": 1}, by
    json.dumps(data)
    html = eff.html_parts(data)["routing"]
    assert "Bare # direct and fix-its by day" in html and "2026-10-19" in html, html
    for cell in (day_a, day_b, "<td>3</td>"):
        assert cell in html, cell
    note = " ".join(html.split("foot\">")[-1].split())
    assert "before it 3 bare of 4 # direct; from it 0 bare of 1 # direct and 1 fix-its" in note, \
        note
    assert "by day" not in "\n".join(eff.terminal_lines(data, 100, False)), \
        "the terminal block is at its line cap (t46): the by-day view is HTML only"
    data["bash"].pop("direct_by_day")
    assert "by day" not in eff.html_parts(data)["routing"], "old data renders as before"


def t_41b_only_the_last_fourteen_days_are_rows_and_older_ones_total_up():
    """FR-4.1: the by-day table shows the 14 most recent days that have data, oldest first;
    every older day, and an undated one, is one "earlier" total, so nothing is lost; the
    split totals the days before the deploy day and the days from it (undated days in
    neither)."""
    days = [(dt.date(2026, 10, 10) + dt.timedelta(days=n)).isoformat() for n in range(16)]
    recs = {"bash": [], "gate": []}
    for day in days:
        recs["bash"].append({"id": None, "day": day, "model": "m",
                             "m": {"bash": 2, "direct": 1, "direct_bare": 1}})
    recs["gate"].append({"id": None, "day": days[-1], "model": "m", "gate": "bash:bare-direct",
                         "m": {"fixits": 1}})
    recs["bash"].append({"id": None, "day": "unknown", "model": "m",
                         "m": {"bash": 5, "direct": 5, "direct_bare": 5}})
    win = eff.cl.bucket_increments(recs, {"kind": "main", "project": "p"})
    by = eff._direct_by_day(win)
    assert [r["day"] for r in by["rows"]] == days[2:], by["rows"]
    assert by["earlier"] == {"bash": 9, "direct": 7, "bare": 7, "fixits": 0}, by["earlier"]
    assert by["rows"][-1] == {"day": days[-1], "bash": 2, "direct": 1, "bare": 1, "fixits": 1}
    assert by["split"]["before"] == {"bash": 18, "direct": 9, "bare": 9, "fixits": 0}, by["split"]
    assert by["split"]["from"] == {"bash": 14, "direct": 7, "bare": 7, "fixits": 1}, by["split"]
    assert eff._direct_by_day({}) == {}, "no Bash call at all: no block"
    gate_only = eff.cl.bucket_increments({"gate": [
        {"id": None, "day": "2026-10-20", "model": "m", "gate": "read", "m": {"denials": 2}}]},
        {"kind": "main", "project": "p"})
    assert eff._direct_by_day(gate_only) == {}, "a day of Read redirects only is no Bash row"
    assert eff._html_by_day({}) == "" and eff._html_by_day(None) == ""


def rt_42_the_per_tool_table_has_a_locate_row_and_all_leaves_it_out():
    """RT-4.2 (FR-4.2): a window with two locate calls shows a `locate` row with the standard
    counters (calls, errors, re-read @10, full re-read, acted directly) while ALL, A1, A2 and
    re-read @10 are still the calls family only; the L1/L2 line is unchanged; the table's note
    says what the row and its sub-rows are."""
    with tempfile.TemporaryDirectory() as d:
        t = Tx("l")
        t.digest(path="/w/z.c")
        loc = "/w/f.c:10-40  the parser\n/w/g.c:100-130  config"
        t.ms("locate", {"paths": ["/w/f.c", "/w/g.c"], "question": "where is the parser?"}, loc)
        t.use("Read", {"file_path": "/w/f.c", "offset": 12, "limit": 20})
        t.read("/w/g.c")
        for _ in range(12):
            t.use("TodoWrite", {"todos": []})
        t.ms("locate", {"paths": ["/w/f.c"], "question": "where is the lexer?"}, loc)
        write_rows(os.path.join(paths(d)[0], "proj", "s.jsonl"), t.rows)
        data = report(d)
    row = data["per_tool"]["locate"]
    assert (row["calls"], row["ok"], row["err"]) == (2, 2, 0), row
    assert (row["rr_k"], row["rr_full_k"], row["acted_directly"]) == (50.0, 50.0, 50.0), row
    assert data["per_tool"]["ALL"]["calls"] == 1, "ALL is the calls family"
    assert data["errors"]["per_tool"]["locate"]["calls"] == 2
    assert (data["locate"]["L1"], data["locate"]["L2"]) == (50.0, 50.0), data["locate"]
    html = eff.html_parts(data)["tools"]
    assert "<td>locate</td><td>2</td>" in html, html
    assert "ALL leaves locate out" in html and "locate (excerpt)" in html \
        and "run_and_digest (passthrough)" in html, html


def _ledger_row(t0, tool, **kw):
    row = {"ts": t0 + 0.4, "tool": tool, "source_bytes": 90_000, "returned_chars": 1_500,
           "est_claude_tokens_avoided": 20_000, "ok": True, "note": "", "ms": 5,
           "prompt_tokens": 1, "completion_tokens": 1}
    row.update(kw)
    return row


def t_42c_the_excerpt_and_passthrough_sub_rows_follow_their_parent_row():
    """T-4.2, T-4.3 (FR-4.2): joined ledger rows carrying the new fields put calls in the
    `locate (excerpt)` and `run_and_digest (passthrough)` sub-rows, shown right after their
    parent row. The excerpt row adds the re-read-of-excerpted-range figure (a Read overlapping
    a returned range within 10 calls); the pass-through row is counted in calls and nets 0."""
    loc = "/w/f.c:10-40  the parser\n[ms:aaaaaaaaaaa1]"
    with tempfile.TemporaryDirectory() as d:
        t = Tx("x")
        rows = []
        t0 = t.t
        t.ms("locate", {"paths": ["/w/f.c"], "question": "where is the parser?",
                        "excerpt": True}, loc)
        rows.append(_ledger_row(t0, "locate", call_id="aaaaaaaaaaa1", narrow="hit",
                                excerpt=True, excerpt_chars=900, excerpted=[["/w/f.c", 10, 40]]))
        t.use("Read", {"file_path": "/w/f.c", "offset": 20, "limit": 5})
        for _ in range(12):
            t.use("TodoWrite", {"todos": []})
        t0 = t.t
        t.ms("locate", {"paths": ["/w/f.c"], "question": "where is the lexer?", "excerpt": True},
             "/w/f.c:50-60  the lexer\n[ms:aaaaaaaaaaa2]")
        rows.append(_ledger_row(t0, "locate", call_id="aaaaaaaaaaa2", narrow="off",
                                excerpt=True, excerpt_chars=700, excerpted=[["/w/f.c", 50, 60]]))
        for _ in range(12):
            t.use("TodoWrite", {"todos": []})
        t0 = t.t
        t.ms("run_and_digest", {"script": "wc -l f.c", "question": "how many lines"},
             "exit code: 0\n40 f.c\n[ms:aaaaaaaaaaa3]")
        rows.append(_ledger_row(t0, "run_and_digest", call_id="aaaaaaaaaaa3", kind="passthrough",
                                source_bytes=120, returned_chars=130,
                                est_claude_tokens_avoided=0, prompt_tokens=0,
                                completion_tokens=0))
        t0 = t.t
        t.ms("run_and_digest", {"script": "make test", "question": "did it pass"},
             "exit code: 0\npassed\n[ms:aaaaaaaaaaa4]")
        rows.append(_ledger_row(t0, "run_and_digest", call_id="aaaaaaaaaaa4",
                                source_bytes=40_000, returned_chars=300,
                                est_claude_tokens_avoided=9_000))
        write_rows(os.path.join(paths(d)[0], "proj", "s.jsonl"), t.rows)
        write_rows(paths(d)[2], rows)
        data = report(d)
    subs = data["sub_rows"]
    assert list(subs) == ["locate (excerpt)", "run_and_digest (passthrough)"], list(subs)
    ex, pt = subs["locate (excerpt)"], subs["run_and_digest (passthrough)"]
    assert (ex["parent"], ex["calls"], ex["ok"]) == ("locate", 2, 2), ex
    assert (ex["excerpt_n"], ex["excerpt_reread"]) == (2, 50.0), ex
    assert (pt["parent"], pt["calls"], pt["ok"]) == ("run_and_digest", 1, 1), pt
    assert (pt["net"]["n"], pt["net"]["claim"], pt["net"]["capped"]) == (1, 0, 0), pt["net"]
    assert data["per_tool"]["locate"]["calls"] == 2
    assert data["per_tool"]["run_and_digest"]["calls"] == 2, "a sub-row is a subset, not extra"
    assert data["per_tool"]["ALL"]["calls"] == 2
    json.dumps(data)
    html = eff.html_parts(data)["tools"]
    labels = re.findall(r"<tr><td>([^<]*)</td>", html)
    assert labels.index("\u21b3 locate (excerpt)") == labels.index("locate") + 1, labels
    assert labels.index("\u21b3 run_and_digest (passthrough)") \
        == labels.index("run_and_digest") + 1 and labels[-1] == "ALL", labels
    assert "Re-read of excerpted range: 50.0% of 2 locate calls" in html, html
    caveats = " ".join(data["caveats"])
    assert "locate (excerpt)" in caveats and "run_and_digest (passthrough)" in caveats, caveats


def t_42d_a_passthrough_adds_no_flags_errors_or_signatures_to_the_report():
    """FR-2.2 follow-up, end to end (real transcript rows, a real ledger file, the report):
    the same noisy command output (PARTIAL, no matches, IGORLM ERROR in a log) returned by a
    pass-through adds nothing to run_and_digest's flag incidence, error rate (A5) or error
    signatures, and counts as a no-flag call; returned by a model-path call (the control) it
    counts as before."""
    noisy = ("exit code: 0\nPARTIAL results; no matches; TRUNCATED; IGORLM ERROR in the "
             "log\n```\ncode\n```\n")
    with tempfile.TemporaryDirectory() as d:
        t, rows = Tx("pd"), []
        for k, kind in enumerate(("passthrough", None, "passthrough")):
            t0 = t.t
            t.ms("run_and_digest", {"script": f"make {k}", "question": "q"},
                 f"{noisy}[ms:bbbbbbbbbbb{k}]")
            extra = {"kind": kind, "source_bytes": 300, "returned_chars": 420,
                     "est_claude_tokens_avoided": 0} if kind else {}
            rows.append(_ledger_row(t0, "run_and_digest", call_id=f"bbbbbbbbbbb{k}", **extra))
            for _ in range(12):
                t.use("TodoWrite", {"todos": []})
        write_rows(os.path.join(paths(d)[0], "proj", "s.jsonl"), t.rows)
        write_rows(paths(d)[2], rows)
        data = report(d)
    row = data["per_tool"]["run_and_digest"]
    assert (row["calls"], row["ok"], row["err"]) == (3, 2, 1), row
    block = data["flags"]["per_tool"]["run_and_digest"]
    assert block["incidence"]["PARTIAL"] == round(100 / 3, 2) == block["incidence"]["ERROR"], block
    assert (block["no_flag_n"], block["flagged_n"]) == (2, 0), block
    errs = data["errors"]["per_tool"]["run_and_digest"]
    assert (errs["calls"], errs["err"]) == (3, 1), errs
    assert sum(x["n"] for x in data["errors"]["signatures"]["run_and_digest"]) == 1, \
        data["errors"]["signatures"]
    pt = data["sub_rows"]["run_and_digest (passthrough)"]
    assert (pt["calls"], pt["ok"], pt["err"]) == (2, 2, 0), pt


def ec_42b_a_report_without_the_new_fields_has_no_sub_rows():
    """EC-4.2: a ledger from before the feature (no excerpt, no kind) joins as before: the
    plain rows only, no sub-row, no sub-row marker in the table."""
    with tempfile.TemporaryDirectory() as d:
        t = Tx("p")
        t0 = t.t
        t.ms("locate", {"paths": ["/w/f.c"], "question": "q"}, "/w/f.c:10-40  x\n[ms:aaaaaaaaaaa1]")
        t1 = t.t
        t.ms("run_and_digest", {"script": "make", "question": "q"},
             "exit code: 0\n[ms:aaaaaaaaaaa2]")
        write_rows(os.path.join(paths(d)[0], "proj", "s.jsonl"), t.rows)
        write_rows(paths(d)[2], [_ledger_row(t0, "locate", call_id="aaaaaaaaaaa1"),
                                 _ledger_row(t1, "run_and_digest", call_id="aaaaaaaaaaa2")])
        data = report(d)
    assert data["sub_rows"] == {}, data["sub_rows"]
    assert data["per_tool"]["locate"]["calls"] == 1 and data["per_tool"]["ALL"]["calls"] == 1
    html = eff.html_parts(data)["tools"]
    assert "\u21b3" not in html and "excerpted range" not in html, html


# --- feature_offset_gaps_phase5: the gate retune block and the footer A/B ------------------------
def _edit(t, path):
    return t.use("Edit", {"file_path": path, "old_string": "a", "new_string": "b"})


def band_01_reads_by_span_band_and_edited_later_are_in_the_gate_retune_block():
    """T-04 (FR-3): ok Reads of the Read tool by span band (<=60, 61-120, >120, whole), with the
    share of each band's reads whose file is edited later: in the JSON, the terminal and the
    HTML. A failed Read is not counted."""
    with tempfile.TemporaryDirectory() as d:
        root, _, led = paths(d)
        t = Tx("band")
        t.use("Read", {"file_path": "/w/a.c", "offset": 1, "limit": 40})
        t.use("Read", {"file_path": "/w/b.c", "offset": 1, "limit": 100})
        t.use("Read", {"file_path": "/w/c.c", "offset": 1, "limit": 100})
        t.use("Read", {"file_path": "/w/c2.c", "offset": 5, "limit": 61})
        t.use("Read", {"file_path": "/w/d.c", "offset": 1, "limit": 300})
        t.use("Read", {"file_path": "/w/d.c", "offset": 400, "limit": 250})
        t.read("/w/e.c")
        t.use("Read", {"file_path": "/w/f.c", "offset": 1, "limit": 100}, "boom", err=True)
        _edit(t, "/w/c.c")
        write_rows(os.path.join(root, "p", "s.jsonl"), t.rows)
        data = report(d)
    g = data["gate_retune"]
    assert g["bands"] == {
        "le60": {"reads": 1, "edited": 0, "edited_pct": 0.0},
        "61-120": {"reads": 3, "edited": 1, "edited_pct": 33.33},
        "gt120": {"reads": 2, "edited": 0, "edited_pct": 0.0},
        "whole": {"reads": 1, "edited": 0, "edited_pct": 0.0}}, g["bands"]
    assert g["reads"] == 7, g
    text = " ".join(x.strip() for x in eff.terminal_lines(data, 100, False))
    assert "Gate retune" in text and "61-120 3 (33.3% edited later)" in text, text
    assert "<=60 1" in text and ">120 2" in text and "whole 1" in text, text
    html = eff.html_section(data)
    assert "Gate retune" in html and "61-120" in html and "33.3%" in html, html[-900:]


def band_02_an_empty_ledger_renders_every_block_and_says_so():
    """Acceptance (Phase 1, 3): no reads, no gate responses, no footer rows: every figure is
    absent (None), the footer A/B reads "too early" (no stamp yet), nothing raises."""
    with tempfile.TemporaryDirectory() as d:
        rich_tree(d)
        data = report(d)
    g, f = data["gate_retune"], data["footer_ab"]
    assert g["bands"]["61-120"] == {"reads": 0, "edited": 0, "edited_pct": None}, g
    assert g["tripwires"]["insist"]["tripped"] is None, g["tripwires"]
    assert f["status"] == "too early" and f["window"] is None, f
    assert f["window_status"] == "no stamp" and f["verdict"]["keep"] is None, f
    assert f["arms"]["on"]["exposures"] == 0 and f["arms"]["on"]["r4"] is None, f
    text = " ".join(x.strip() for x in eff.terminal_lines(data, 100, False))
    assert "Footer A/B" in text and "too early" in text and "no stamp yet" in text, text
    html = eff.html_section(data)
    assert "Footer A/B" in html and "exit rule" in html and "too early" in html, html[-600:]
    empty = eff._empty_report(30, {"status": "ok"})
    assert "gate_retune" in empty and "footer_ab" in empty


def _footer_stamp(d, start, end=None):
    with open(os.path.join(d, "footer-holdout.json"), "w") as f:
        json.dump({"start": start, "end": end or start + 14 * 86400}, f)


def _fx_groups(d, groups, t0=None):
    """A transcript and its ledger. groups: [(arm, reads, par, reread)]: a digest tagged with
    that footer arm (a parallel pair in one message when par; arm None writes a row with no
    footer fields), then `reads` Reads of files nothing covered, or, with reread, of the
    digest's own file. Every group's exposure ends at the next group's digest."""
    root, _, led = paths(d)
    t, rows = Tx("fx", t0=t0 or NOW - 10 * 86400), []

    def one(k, arm, mid=None, tag=""):
        cid = f"{k:08x}{tag}"
        t.digest(f"/w/f{k}{tag}.c", f"f{k}.c:3 does x\n[ms:{cid}]", f"question {k}{tag} {k * 31}",
                 mid=mid)
        extra = {} if arm is None else {"footer_arm": arm, "footer_shown": arm == "on"}
        rows.append(_ab_row(ts=t.t - 0.6, tool="digest", call_id=cid, **extra))
    for k, (arm, reads, par, reread) in enumerate(groups):
        if par:
            one(k, arm, mid=f"msg_pair_{k}", tag="a")
            one(k, arm, mid=f"msg_pair_{k}", tag="b")
        else:
            one(k, arm, tag="a")
        for r in range(reads):
            t.read(f"/w/f{k}{'b' if par else 'a'}.c" if reread else f"/w/r{k}_{r}.c")
    write_rows(os.path.join(root, "p", "s.jsonl"), t.rows)
    write_rows(led, rows)


def _alternate(n, on, hold):
    """n groups per arm, alternating on, holdout, ...: on = (reads, par, reread) for the on
    arm, hold likewise."""
    return [(arm,) + (on if arm == "on" else hold) for _ in range(n) for arm in ("on", "holdout")]


def _closed_window(d):
    _footer_stamp(d, NOW - 20 * 86400)          # ended 6 days ago: the day-14 verdict is due


def fab_01_exposures_go_to_the_preceding_footers_arm_and_off_rows_count_for_neither():
    """T-09 (attribution, FR-7): a digest's exposure counts under the arm of ITS footer; a row
    with no footer fields is `off` and in neither arm; R4 is the arm's next IgorLM calls per
    100 direct reads inside its exposures; PAR is the share of the next call-bearing messages
    with two or more calls (two uses sharing a message id)."""
    groups = [(None, 1, False, False)] + _alternate(100, (2, False, False), (4, True, False))
    with tempfile.TemporaryDirectory() as d:
        _fx_groups(d, groups)
        _closed_window(d)
        f = report(d)["footer_ab"]
    on, hold = f["arms"]["on"], f["arms"]["holdout"]
    assert (on["exposures"], hold["exposures"]) == (100, 100), f["arms"]
    assert (on["reads"], hold["reads"]) == (200, 400), f["arms"]
    # each on exposure ends at the next group's digest (a holdout PAIR: two calls in one
    # message); each holdout exposure ends at the next on group's single digest, except the
    # last (the segment ends)
    assert (on["next_calls"], hold["next_calls"]) == (200, 99), f["arms"]
    assert (on["par"], on["par_msgs"]) == (100.0, 100) and (hold["par"], hold["par_msgs"]) == (0.0, 99)
    assert (on["r4"], hold["r4"]) == (100.0, 24.75), f["arms"]
    assert on["calls"] == 100 and hold["calls"] == 200, "ok calls per arm: the pairs are two"
    assert f["unattributed"]["calls"] == 1, "the row without footer fields is off"
    assert (on["a1"], hold["a1"]) == (100.0, 100.0), f["arms"]


def fab_02_the_exit_rule_keeps_auto_on_an_r4_or_par_gain_and_turns_off_otherwise():
    """T-09 (acceptance): the fixtures reproduce the exit rule both ways, on the same
    reads-per-exposure shape. R4 x1.2 keeps auto; PAR +5 points keeps it; neither turns it
    off; and a worse A1 (more than 2 points) turns it off despite an R4 gain."""
    cases = [
        ("r4", _alternate(100, (2, False, False), (4, False, False)), True),
        ("par", _alternate(100, (6, False, False), (3, True, False)), True),
        ("neither", _alternate(100, (3, False, False), (3, False, False)), False),
        ("a1", _alternate(100, (2, False, True), (4, False, False)), False)]
    for name, groups, keep in cases:
        with tempfile.TemporaryDirectory() as d:
            _fx_groups(d, groups)
            _closed_window(d)
            f = report(d)["footer_ab"]
        v = f["verdict"]
        assert (f["status"], v["keep"]) == ("final", keep), (name, f["status"], v, f["arms"])
        assert ("keep `auto`" in v["text"]) == keep and ("`off`" in v["text"]) != keep, v
        if name == "a1":
            assert v["a1_diff_pp"] < -2.0 and v["r4_ratio"] >= 1.2, v
    with tempfile.TemporaryDirectory() as d:
        _fx_groups(d, _alternate(100, (2, False, False), (4, False, False)))
        _closed_window(d)
        text = " ".join(x.strip() for x in eff.terminal_lines(report(d), 100, False))
        html = eff.html_section(report(d))
    for part in ("Footer A/B", "R4 on 50.0 vs holdout 24.8", "PAR on", "A1 on", "keep `auto`",
                 "exposures 100 / 100", "exit rule", "1.2x"):
        assert part in text, (part, text)
    assert "Footer A/B" in html and "exit rule" in html, html[-900:]


def fab_03_too_early_below_100_exposures_per_arm_or_7_days_and_interim_in_between():
    """T-09 (FR-7): "too early" under 100 exposures in either arm, or before day 7 of the
    window, whatever the numbers say; with both met but the window open it is interim (the
    verdict is shown, not final); with no stamp it says the window has not started."""
    with tempfile.TemporaryDirectory() as d:
        _fx_groups(d, _alternate(99, (2, False, False), (4, False, False)))
        _closed_window(d)
        f = report(d)["footer_ab"]
    assert f["status"] == "too early" and f["verdict"]["keep"] is None, f
    assert f["arms"]["on"]["exposures"] == 99, f
    with tempfile.TemporaryDirectory() as d:                     # enough calls, but day 3
        _fx_groups(d, _alternate(100, (2, False, False), (4, False, False)), t0=NOW - 2 * 86400)
        _footer_stamp(d, NOW - 3 * 86400, NOW + 11 * 86400)
        f = report(d)["footer_ab"]
    assert f["status"] == "too early" and f["days"] == {"elapsed": 4, "of": 14}, f
    assert "7 days" in f["verdict"]["text"], f["verdict"]
    with tempfile.TemporaryDirectory() as d:                     # day 11 of 14, still open
        _fx_groups(d, _alternate(100, (2, False, False), (4, False, False)),
                   t0=NOW - 9 * 86400)
        _footer_stamp(d, NOW - 10 * 86400, NOW + 4 * 86400)
        f = report(d)["footer_ab"]
    assert f["status"] == "interim" and f["verdict"]["keep"] is True, f
    assert "interim" in f["verdict"]["text"], f["verdict"]
    with tempfile.TemporaryDirectory() as d:
        _fx_groups(d, _alternate(100, (2, False, False), (4, False, False)))
        f = report(d)["footer_ab"]
    assert (f["status"], f["window"], f["window_status"]) == ("too early", None, "no stamp"), f
    assert "no stamp yet" in eff.footer_ab_summary(f)


def fab_04_the_window_comes_from_the_footers_own_stamp_and_bounds_the_arms():
    """T-09: the window is read from footer-holdout.json beside the ledger, never the evidence
    pack's stamp or this process's env; calls outside it are not exposures."""
    from igorlm import evidence as evp
    with tempfile.TemporaryDirectory() as d:
        _fx_groups(d, _alternate(100, (2, False, False), (4, False, False)))
        with open(os.path.join(d, evp.HOLDOUT_FILE), "w") as f:
            json.dump({"start": NOW - 20 * 86400, "end": NOW - 6 * 86400}, f)
        f = report(d)["footer_ab"]
        assert (f["window"], f["window_status"]) == (None, "no stamp"), "the evidence stamp"
        _footer_stamp(d, NOW - 40 * 86400, NOW - 30 * 86400)
        f = report(d)["footer_ab"]
        assert f["arms"]["on"]["exposures"] == 0 and f["status"] == "too early", f
        start = NOW - 12 * 86400
        _footer_stamp(d, start, start + 14 * 86400)
        f = report(d)["footer_ab"]
        assert f["arms"]["on"]["exposures"] == 100 and f["window"] == {
            "start": dt.date.fromtimestamp(start).isoformat(),
            "end": dt.date.fromtimestamp(start + 14 * 86400 - 1).isoformat()}, f
        with open(os.path.join(d, "footer-holdout.json"), "w") as fh:
            fh.write("{torn")
        f = report(d)["footer_ab"]
        assert (f["window_status"], f["status"]) == ("unreadable", "too early"), f
        assert "stamp unreadable" in eff.footer_ab_summary(f)


# --- a transcript in this system's own spellings (what Windows adds) ------------------------
def _taken_for(path):
    """The spellings THIS system's file system takes for the real path `path`: its own, and
    on Windows also `/` separators, another letter case and a lower-case drive (the case VS
    Code starts Claude Code with). On Linux only the first."""
    cands = (path, path.replace(os.sep, "/"), path.swapcase(), path[:1].lower() + path[1:])
    return [p for p in dict.fromkeys(cands) if os.path.exists(p) and os.path.samefile(p, path)]


def tw20_the_project_dir_rule_and_its_display_name():
    """T-W20: Claude Code names a project's transcript directory after the project's path,
    with every character that is no ASCII letter or digit turned into `-`. The names under a
    real ~/.claude/projects on both systems follow it (`-home-me-proj` on Linux;
    `C--Users-me-proj` and, for a session VS Code started, `c--Projects-x` on Windows). The
    report shows a project under the home directory without the home's prefix, whatever
    letter case the system that ignores case recorded the home in."""
    assert eff.project_dir("/home/me/my_proj.v2") == "-home-me-my-proj-v2"
    assert eff.project_dir("C:\\Users\\me\\My Proj") == "C--Users-me-My-Proj"
    assert eff.project_dir("c:\\Projects\\IgorLM") == "c--Projects-IgorLM"
    assert eff.project_dir("C:/Users/me/proj") == "C--Users-me-proj"
    home = os.path.expanduser("~")
    for spelled in _taken_for(home):
        under = eff.project_dir(os.path.join(spelled, "work", "proj"))
        assert eff.project_display(under) == "work-proj", (spelled, under)
    assert eff.project_display(eff.project_dir(home)) == eff.project_dir(home), "the home itself"
    elsewhere = eff.project_dir(os.path.join(os.path.dirname(home) or home, "zz-other", "proj"))
    assert eff.project_display(elsewhere) == elsewhere, "not under the home: shown whole"
    assert eff.project_display("p1") == "p1"


def tw21_a_session_recorded_in_this_systems_spellings_is_measured_end_to_end():
    """T-W21: the report's own question, on a transcript as Claude Code writes it here. The
    session's working directory, the digest's path, the Read that follows, a Bash view and a
    PowerShell view each spell the same real file another way this system takes for it (on
    Windows: backslashes, `/`, a lower-case drive, another letter case, Git Bash's `/c/...`).
    The scan finds the transcript in the directory Claude Code names after the project,
    counts every one of those follow-ups as a re-read of the answered file, and shows the
    project by its name."""
    import gate_stubs                                  # bash_spelling: Git Bash's drive form
    with tempfile.TemporaryDirectory() as d:
        d = os.path.realpath(d)
        proj = os.path.join(d, "work", "My.Proj_1")
        path = os.path.join(proj, "Src", "Main.c")
        os.makedirs(os.path.dirname(path))
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            f.write("int main(void) { return 0; }\n")
        ways = _taken_for(path)
        follow_ups = [lambda t, p: t.read(p), lambda t, p: t.bash(f"cat {p.replace(os.sep, '/')}"),
                      lambda t, p: t.bash(f'sed -n "1,9p" "{p}"'),
                      lambda t, p: t.bash(f"head -5 {gate_stubs.bash_spelling(path)}"),
                      lambda t, p: t.use("PowerShell", {"command": f"Get-Content {p}"})]
        n = 0
        for cwd in _taken_for(proj):
            for asked in ways:
                for spelled in ways:
                    for follow in follow_ups:
                        t = Tx(f"w{n}", cwd=cwd)
                        t.digest(asked, "Main.c:1 defines main")
                        follow(t, spelled)
                        write_rows(os.path.join(paths(d)[0], eff.project_dir(cwd),
                                                f"s{n}.jsonl"), t.rows)
                        n += 1
        t = Tx("other", cwd=proj)                      # the control: another file is no re-read
        t.digest(path, "Main.c:1 defines main")
        t.read(os.path.join(proj, "Src", "Other.c"))
        write_rows(os.path.join(paths(d)[0], eff.project_dir(proj), "other.jsonl"), t.rows)
        data = report(d)
        row = data["per_tool"]["digest"]
        assert (row["calls"], row["ok"]) == (n + 1, n + 1), row
        assert row["rr_k"] == round(100.0 * n / (n + 1), 2), (n, row["rr_k"])
        assert row["acted_directly"] == round(100.0 / (n + 1), 2), row
        assert data["index"]["status"] == "ok" and not data["index"]["warnings"], data["index"]
        shown = {name: v["calls"] for name, v in data["breakdowns"]["project"].items()}
        assert sum(shown.values()) == n + 1, shown
        # A file system that ignores case keeps ONE directory for the names that differ only
        # in case (the first one made), so the names are compared as that system compares.
        named = {eff.project_display(eff.project_dir(cwd)).lower() for cwd in _taken_for(proj)}
        assert {name.lower() for name in shown} == named and len(shown) == len(named), shown
        assert all(name.lower().endswith("work-my-proj-1") for name in shown), shown
        idx = load_index(d)
        assert not idx["stats"].get("unclassifiable"), idx["stats"]


TESTS = [band_01_reads_by_span_band_and_edited_later_are_in_the_gate_retune_block,
         band_02_an_empty_ledger_renders_every_block_and_says_so,
         fab_01_exposures_go_to_the_preceding_footers_arm_and_off_rows_count_for_neither,
         fab_02_the_exit_rule_keeps_auto_on_an_r4_or_par_gain_and_turns_off_otherwise,
         fab_03_too_early_below_100_exposures_per_arm_or_7_days_and_interim_in_between,
         fab_04_the_window_comes_from_the_footers_own_stamp_and_bounds_the_arms,
         t_c17_the_direct_reasons_table_in_json_terminal_and_html,
         rt_41_the_report_shows_bare_direct_and_fixits_by_day_and_the_deploy_day,
         t_41b_only_the_last_fourteen_days_are_rows_and_older_ones_total_up,
         rt_42_the_per_tool_table_has_a_locate_row_and_all_leaves_it_out,
         t_42c_the_excerpt_and_passthrough_sub_rows_follow_their_parent_row,
         t_42d_a_passthrough_adds_no_flags_errors_or_signatures_to_the_report,
         ec_42b_a_report_without_the_new_fields_has_no_sub_rows,
         t34_only_the_three_transcript_kinds_feed_the_analyzer,
         t_a43_locate_is_out_of_a1_a2_and_rr10_and_has_its_own_rates,
         t_a44_the_fingerprint_covers_gate_kinds,
         t35_chunked_scans_equal_one_pass,
         t36_an_active_file_is_provisional_and_settles_to_the_same_numbers,
         t37_settled_history_survives_the_transcripts_deletion,
         t37b_an_unsettled_file_that_is_deleted_settles,
         t37c_a_truncated_file_settles_and_starts_a_new_segment,
         t37d_another_roots_set_is_scanned_in_memory_and_never_saved,
         t37e_roots_a_then_b_then_a_counts_nothing_twice,
         t37f_a_cost_run_on_other_roots_leaves_the_effectiveness_index_alone,
         t38_replays_count_once_and_the_seen_set_prunes_to_live_files,
         t39_a_corrupt_or_old_schema_index_is_kept_aside_and_rebuilt,
         t39b_concurrent_scanners_equal_one_scan,
         t39c_a_read_only_state_dir_reports_from_memory,
         t40_other_metric_versions_are_a_labelled_series_break,
         t41_the_saved_index_holds_no_text_and_is_private,
         t42_report_shape_windows_and_unknown_days,
         t43_the_json_cli_runs_as_a_script_on_system_python,
         t44_grade_boundaries_and_minimum_samples,
         t45_baseline_verdicts_trend_headline_and_confounder,
         t45b_a3_compares_search_with_directory_sweeps,
         t46_views_fit_the_width_escape_and_add_no_hues,
         t47_the_cost_report_carries_the_section_and_survives_its_failure,
         t48_the_history_scan_is_due_every_four_hours,
         t36b_a_reset_before_any_use_does_not_hide_a_later_resume,
         t36c_settling_mid_scan_never_breaks_result_matching,
         t39d_a_busy_index_gives_the_cost_path_its_saved_figures_fast,
         t42b_one_rule_for_the_effectiveness_index_path,
         t42c_quiet_shapes_flags_per_tool_sample_floors_and_honesty_copy,
         t43b_the_cli_rejects_bad_arguments_and_honours_no_color,
         t43c_the_cli_runs_get_a_scratch_home,
         t45c_trends_compare_this_week_with_complete_prior_weeks_of_the_whole_history,
         t47b_a_renderer_failure_leaves_the_cost_views_standing,
         t48b_background_scan_status_is_kept_and_a_stale_or_failed_scan_is_shown,
         t30b_footers_join_exactly_and_the_report_splits_exact_from_time,
         ab04_evidence_ab_splits_eligible_calls_by_their_ledger_arm,
         ab05_too_early_until_each_arm_has_min_samples_and_the_window_dates_show,
         ab06_the_window_bounds_the_arms_and_pre_is_what_came_before_it,
         ab07_the_report_takes_the_window_from_the_stamp_never_from_its_env,
         ab08_a_stamp_an_old_run_left_still_renders_the_ab_block_with_the_holdout_closed,
         so_a4_the_search_claim_cap_is_a_dated_series_break,
         fs13_r4_is_igorlm_per_100_direct_reads_with_a_200_read_floor,
         fs14_briefed_state_covers_every_outcome,
         fs15_r4_splits_at_the_deploy_day_grades_its_headline_and_leaves_the_verdicts,
         it4_a_briefed_subagent_reads_as_briefed_end_to_end,
         fs16_every_view_carries_r4,
         t20_the_engine_mix_groups_ledger_rows_by_the_engine_that_served_them,
         rt03_rows_without_a_cwd_never_stop_the_scan,
         rt04_an_error_status_shows_the_real_error_not_the_build_hint,
         t01_the_isolation_helper_skips_counts_and_keeps_the_first_signature,
         tm01_a_block_whose_summary_raises_is_skipped_counted_and_shown,
         rt06_html_section_is_the_join_of_its_named_parts_and_unchanged,
         tw20_the_project_dir_rule_and_its_display_name,
         tw21_a_session_recorded_in_this_systems_spellings_is_measured_end_to_end]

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
