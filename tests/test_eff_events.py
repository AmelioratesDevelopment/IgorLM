#!/usr/bin/env python3
"""Tests for igorlm/eff_events.py — transcript row -> compact use/result summary.

The effectiveness classifier never sees raw transcript rows. It sees what this module keeps:
which files a tool call read, edited, grepped or globbed (resolved like the shell would),
what an IgorLM call covered, and a capped, normalized view of each result. Bash is the hard
part: the oracle's tokenizer (ported, not re-derived) splits on && || ; and newlines, then on
bare pipes, follows `cd`, and separates reads from in-place edits and redirect writes.
The properties pinned:

  * IgorLM scope per tool, with `isfile`/`isdir` decided at ingest; an unknown future tool
    is measured through generic scope keys with no code change (T-06),
  * Bash reads, edits, greps, `# direct` and its reason, exactly as D7–D9 define them (T-08),
  * result normalization and the Task 1.3 size caps: answers capped at 20,000 chars but
    flagged from the full text, grep output reduced to a basename token set (T-09).

PATHS. A summary keeps each path as ONE text (igorlm/hostos/spelling.py `recorded`, pinned by
tests/test_hostos_spelling.py): the path itself on Linux, the system's comparison key with
`/` on Windows. Every expectation below names its path through `R`, that same rule, so a
case says one thing on both systems: "the call read THAT file". The fixture's `/w` is a
directory on Linux and, read the way Git Bash spells a drive, drive W: on Windows. `sh()` is a
path as a Bash command spells it on this system. T-W1..T-W3 pin what Windows adds: one file
in every spelling Claude Code records is one text.

Fixtures are real rows and real temp files/directories; nothing is mocked.

Run: python3 tests/test_eff_events.py
"""
import json
import os
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))
import gate_stubs  # noqa: E402  bash_spelling: a path as Git Bash may also spell it
from igorlm import eff_events as ev  # noqa: E402
from igorlm.hostos import spelling  # noqa: E402

MS = "mcp__igorlm__"
R = spelling.recorded            # the one text a summary keeps for a path
ABS = os.path.join(os.path.abspath(os.sep), "abs", "a.py")     # absolute on this system


def sh(path):
    """`path` as a Bash command spells it unquoted on this system: with `/` (a backslash is
    the shell's escape character, on Windows too)."""
    return path.replace(os.sep, "/")


def arow(block, cwd="/w", ts="2026-10-01T12:00:00Z", mid="msg_1", model="claude-opus-5-5"):
    """An assistant transcript row carrying one tool_use block."""
    return {"type": "assistant", "timestamp": ts, "cwd": cwd, "uuid": "u-1",
            "message": {"id": mid, "model": model, "content": [block]}}


def use(name, inp, cwd="/w", **kw):
    block = {"type": "tool_use", "id": "toolu_1", "name": name, "input": inp}
    return ev.use_summary(block, arow(block, cwd=cwd, **kw))


def result(content, u, is_error=False, ts="2026-10-01T12:00:05Z"):
    block = {"type": "tool_result", "tool_use_id": u["id"], "content": content,
             "is_error": is_error}
    row = {"type": "user", "timestamp": ts, "message": {"content": [block]}}
    return ev.result_summary(block, row, u)


def bash(cmd, cwd="/w"):
    return use("Bash", {"command": cmd}, cwd=cwd)


def t06_igorlm_scope_per_tool_and_generic_keys_for_unknown_tools():
    with tempfile.TemporaryDirectory() as d:
        f = os.path.join(d, "notes")              # a real file with no extension
        open(f, "w").close()
        sub = os.path.join(d, "sub")
        os.mkdir(sub)
        u = use(MS + "digest", {"paths": ["notes", "sub", "src/*.c", "x/y.c"],
                                "question": "q"}, cwd=d)
        assert u["ms"] == "digest"
        assert u["sc"] == [R(f), R(sub), R(d + "/src/*.c"), R(d + "/x/y.c")], u["sc"]
        assert u["ex"] == [R(f), R(d + "/x/y.c")], "file -> explicit; dir, glob -> scope only; " \
            "missing x/y.c is explicit because it has an extension (EC-07)"
        u = use(MS + "describe_image", {"path": "shot.png"}, cwd=d)
        assert u["sc"] == [R(d + "/shot.png")] and u["ex"] == [R(d + "/shot.png")]
        u = use(MS + "clew_digest", {"target": sub, "question": "q", "subject": "foo"})
        assert u["sc"] == [R(sub)] and "ex" not in u, "a directory is scope only (empty -> absent)"
        u = use(MS + "commit_message", {}, cwd=d)
        assert u["sc"] == [R(d)], "commit_message defaults to the cwd repo"
        u = use(MS + "run_and_digest", {"script": "cd sub && wc -l data/x.log | sort",
                                        "question": "q"}, cwd=d)
        assert u["sc"] == [R(sub + "/data/x.log")], u["sc"]
        u = use(MS + "draft", {"instruction": "i", "context_paths": ["a.py"],
                               "out_path": "b.py"}, cwd=d)
        assert u["sc"] == [R(d + "/a.py")] and u["ed"] == [R(d + "/b.py")], "draft out_path"
        u = use(MS + "clew_explore", {"target": sub, "question": "q"})
        assert u["sc"] == [R(sub)], "clew_explore scopes by target (D4)"
        u = use(MS + "future_tool", {"target": sub, "paths": ["k.md"], "repo_path": d},
                cwd=d)
        assert sorted(u["sc"]) == sorted([R(d + "/k.md"), R(sub), R(d)]), u["sc"]
        assert u["ex"] == [R(d + "/k.md")], "an unknown tool is measured by generic keys (FR-15)"


def t08_bash_reads_edits_greps_and_direct_flags():
    u = bash("cd a && sed -n '5,9p' b.c")
    assert u["br"] == [[R("/w/a/b.c"), True]] and u["lr"] == [[5, 9]], (u.get("br"), u.get("lr"))
    u = bash('grep "x\\|y" f.c')
    assert u["gr"] == [[[R("/w/f.c")], "x\\|y", False]], u.get("gr")
    assert "br" not in u, "a grep is a search, not a read"
    u = bash("sudo cat f.c | head")
    assert u["br"] == [[R("/w/f.c"), True]], "a pipe into head makes the read ranged"
    u = bash("cat f.c")
    assert u["br"] == [[R("/w/f.c"), False]] and u["lr"] == [[1, ev.BIG_LINE]]
    u = bash("sed -i s/a/b/ f.c")
    assert R("/w/f.c") in u["ed"] and "br" not in u, "sed -i is an edit, not a read"
    u = bash("perl -pi -e 's/a/b/' f.c")
    assert R("/w/f.c") in u["ed"] and "br" not in u
    u = bash("echo x > g.txt 2>/dev/null; tee -a h.txt")
    assert u["ed"] == [R("/w/g.txt"), R("/w/h.txt")], u.get("ed")
    u = bash("cat f.c > f.c.bak && cat g.c >> g.c")
    assert u["br"] == [[R("/w/f.c"), False]], "a path the same command writes is not a read"
    u = bash("cd sub && cat x.c > y.txt")
    assert (u["br"], u["ed"]) == ([[R("/w/sub/x.c"), False]], [R("/w/sub/y.txt")]), \
        "a redirect resolves against the cd-tracked cwd (deliberate deviation 7)"
    u = bash("grep -e 'a b' -r src/")
    assert u["gr"] == [[[R("/w/src")], "a b", False]], "the pattern is the argument after -e"
    u = bash("git grep foo_bar")
    assert u["gr"] == [[[R("/w")], "foo_bar", False]], "git grep is recursive over the cwd"
    assert "gr" not in bash("git status"), "only `git grep` is a grep"
    with tempfile.TemporaryDirectory() as d:
        u = bash("rg foo", cwd=d)
        assert u["gr"] == [[[R(d)], "foo", True]], "recursive grep with no target sweeps the cwd"
        os.mkdir(os.path.join(d, "src"))
        u = bash("grep -rn foo.c src/", cwd=d)
        assert u["gr"] == [[[R(d + "/src")], "foo.c", True]], u.get("gr")
    u = bash("ls | grep -r foo")
    assert "gr" not in u, "a grep reading a pipe is a filter, not a file search"
    u = bash("cat ~/x.txt")
    assert u["br"] == [[R(os.path.expanduser("~/x.txt")), False]], "~ expands (EC-06)"
    u = bash("tail -n 50 big.log  # direct")
    assert u.get("dr") and not u.get("rs") and u["cat"] == "Bash_direct"
    u = bash("tail -n 50 big.log  # direct: huge log")
    assert u.get("dr") and u.get("rs")
    u = bash("cat f.c | head -20")
    assert u["bw"] == "bounded_pipe" and u["lr"] == [[1, 20]]
    assert bash("grep -l foo src/").get("bw") == "count_or_list"
    assert bash("git diff HEAD~1").get("gd") and not bash("git status").get("gd")


def t08b_tool_events_for_read_edit_grep_glob():
    u = use("Read", {"file_path": "a.py", "offset": 115, "limit": 20})
    assert u["rd"] == [[R("/w/a.py"), True]] and u["lr"] == [[115, 135]] and u["cat"] == "Read"
    u = use("Read", {"file_path": ABS})
    assert u["rd"] == [[R(ABS), False]] and u["lr"] == [[1, ev.BIG_LINE]]
    u = use("Read", {"file_path": ABS, "offset": 0})
    assert u["rd"] == [[R(ABS), False]] and u["lr"] == [[1, ev.BIG_LINE]], \
        "offset 0 is not ranged, and its range agrees"
    for name, key in (("Edit", "file_path"), ("Write", "file_path"),
                      ("MultiEdit", "file_path"), ("NotebookEdit", "notebook_path")):
        assert use(name, {key: "n.ipynb"})["ed"] == [R("/w/n.ipynb")], name
    with tempfile.TemporaryDirectory() as d:
        os.mkdir(os.path.join(d, "src"))
        u = use("Grep", {"pattern": "foo", "path": "src"}, cwd=d)
        assert u["gr"] == [[[R(d + "/src")], "foo", True]] and u["cat"] == "Grep"
        u = use("Grep", {"pattern": "foo", "path": "nope"}, cwd=d)
        assert u["gr"] == [[[R(d + "/nope")], "foo", False]], "a missing path is no dir target"
        assert use("Grep", {"pattern": "foo"}, cwd=d)["gr"][0][0] == [R(d)], "defaults to cwd"
        assert use("Glob", {"pattern": "*.c"}, cwd=d)["gl"] == [R(d)]
    u = use("Read", {"file_path": "a.py"}, ts="2026-10-01T12:00:00Z", mid="msg_9",
            model="claude-fable-5-1")
    assert (u["id"], u["nm"], u["mid"], u["mdl"]) == ("toolu_1", "Read", "msg_9",
                                                     "claude-fable-5-1")
    assert u["ts"] == ev.parse_ts("2026-10-01T12:00:00Z") and u["day"] == ev.local_day(u["ts"])
    assert use("Read", {}, ts=None)["day"] == "unknown"
    cats = {"Task": "Task", "Agent": "Task", "WebFetch": "Web", MS + "digest": "IgorLM",
            "mcp__plugin_clew_clew__dossier": "clew", "mcp__other__x": "other_mcp",
            "TodoWrite": "other"}
    for name, cat in cats.items():
        assert use(name, {})["cat"] == cat, name


def t09_results_normalize_and_respect_the_size_caps():
    u = use("Read", {"file_path": "a.py"})
    assert result("abc", u)["ch"] == 3
    r = result([{"type": "text", "text": "ab"}, {"type": "text", "text": "cd"}], u)
    assert r["ch"] == 5 and not r.get("err")
    r = result([{"type": "text", "text": "x"}, {"type": "image", "source": {}},
                {"type": "image", "source": {}}], u)
    assert r["ch"] == 1 + 12800 and r["img"] == 2, "6,400 chars per image (EC-18)"
    assert result("boom", u, is_error=True)["err"] is True
    m = use(MS + "digest", {"paths": ["a.py"], "question": "q"})
    wrapped = json.dumps({"result": "hello [see a.py:3]"})
    r = result(wrapped, m)
    assert r["ans"] == "hello [see a.py:3]" and r["ch"] == len(wrapped), "JSON wrapper unwrapped"
    big = "w" * 49_990 + "⚠ ANSWER CUT OFF"
    r = result(big, m)
    assert len(r["ans"]) == ev.ANSWER_CAP == 20_000 and r["ch"] == len(big)
    assert r["fl"] == ["CUT_OFF"], "flags come from the full answer, before the cap"
    r = result("IGORLM ERROR: no such file: /x/y.c", m)
    assert r["mse"] and r["fl"] == ["ERROR"] and r["esig"] == "no such file: <path>"
    r = result("ok\n~7 result lines scanned; raw hits: /tmp/h.txt\n```c\nx\n```\n[ms:a1b2c3d4e5f6]",
               m)
    assert (r["raw"], r["nl"], r["code"], r["ft"]) == (["/tmp/h.txt"], 7, True, "a1b2c3d4e5f6")
    g = use("Grep", {"pattern": "foo", "path": "src"})
    lines = [f"src/mod{i % 300}/file_{i % 300}.c:{i}:foo here" for i in range(60_000)]
    out = "\n".join(lines)
    assert len(out) > 2_000_000
    r = result(out, g)
    assert len(r["tok"]) <= ev.GREP_TOKEN_CAP == 200 and "file_0.c" in r["tok"], len(r["tok"])
    assert "ans" not in r, "a grep result keeps tokens, never its text"
    assert "ans" not in result("x" * 100, u), "a Read result keeps only its size"
    r = result('12:#include "config_store.h"\n40:  init(); // see boot.c', bash("grep -n x a.c"))
    assert r["tok"] == ["config_store.h", "boot.c"], "no path heads: basename-like words count"


def t09c_malformed_rows_degrade_instead_of_raising():
    block = {"type": "tool_use", "id": "t", "name": 7, "input": "not a dict"}
    u = ev.use_summary(block, {"message": "not a dict", "cwd": 3, "timestamp": "garbage"})
    assert (u.get("nm"), u["mdl"], u["day"], u["cat"]) == (None, "unknown", "unknown", "other")
    u = use("Grep", {"pattern": None, "path": ["not", "a", "str"]})
    assert u["gr"] == [[[R("/w")], "", False]], u
    r = result([{"type": "text", "text": {"nested": 1}}, {"type": "text", "text": "ok"}, 5],
               use("Read", {"file_path": "a.py"}))
    assert r["ch"] == len("\nok"), r
    for bad_mid, uuid, want in ((["m"], "u-9", "u-9"), ("", "u-9", "u-9"), ({"a": 1}, 4, None)):
        row = {"type": "assistant", "uuid": uuid, "message": {"id": bad_mid, "content": []}}
        u = ev.use_summary({"type": "tool_use", "id": "t", "name": "Read", "input": {}}, row)
        assert u.get("mid") == want, (bad_mid, u.get("mid"))
    for bad_id in (["toolu_1"], {"x": 1}, 7):
        u = ev.use_summary({"type": "tool_use", "id": bad_id, "name": "Read", "input": {}},
                           arow({}))
        assert "id" not in u, f"a non-string tool_use id is dropped, not kept: {bad_id!r}"


def t06b_glob_scopes_are_normalized():
    u = use(MS + "digest", {"paths": ["./src/*.c", "src/../lib/[ab]*.h"], "question": "q"})
    assert u["sc"] == [R("/w/src/*.c"), R("/w/lib/[ab]*.h")], u["sc"]
    assert "ex" not in u, "a glob is never an explicit file"


def t09b_denials_and_long_inputs_are_capped():
    d = use("Read", {"file_path": "/w/big.py"})
    text = ("PreToolUse:Read hook error: /w/big.py is 900 lines / 40 KB. Machine policy: "
            "offload big understanding-reads to the local LLM. Call "
            'mcp__igorlm__digest(paths: ["/w/big.py"], question: "...") instead')
    r = result(text, d, is_error=True)
    assert (r["gk"], r["gt"]) == ("read", R("/w/big.py")), r
    assert "gk" not in result(text, d, is_error=False), "a denial is an error result (D10)"
    mark = " Machine policy: offload it to the local LLM."
    kinds = {"`grep -rn foo_bar .` greps for the symbol `foo_bar` in a clew-INDEXED repo.":
             "bash:clew",
             "`grep -rn foo .` is a recursive search whose raw hits would land in context.":
             "bash:grep",
             "`cat big.log` dumps 900 KB into context.": "bash:cat",
             "`journalctl` without a line cap.": "bash:journalctl",
             "`git log` without a commit cap.": "bash:gitlog",
             "`make` is a build/test run — you need the verdict, not the log.": "bash:build",
             "a reworded rule nobody taught the analyzer.": "other"}
    for why, kind in kinds.items():
        r = result("PreToolUse:Bash hook error: " + why + mark, bash("x"), is_error=True)
        assert r["gk"] == kind and "gt" not in r, (kind, r)
    r = result("/w/big.py is 900 lines / 40 KB." + mark, d, is_error=True)
    assert r["gt"] == R("/w/big.py"), "a deny text that starts with the path names its target"
    q = "why " * 400
    m = use(MS + "search", {"pattern": "p" * 300, "paths": ["src"], "question": q})
    assert len(m["q"]) == ev.QUESTION_CAP and m["qn"] == len(q)
    assert len(m["pat"]) == ev.PATTERN_CAP and m["nk"] == "p" * 50
    m = use(MS + "run_and_digest", {"script": "make " + "x" * 500, "question": "q"})
    assert len(m["scr"]) == ev.SCRIPT_CAP and m["nk"] == ("make " + "x" * 500)[:50]
    assert len(bash("echo " + "y" * 5000)["cmd"]) == ev.COMMAND_CAP
    m = use(MS + "digest", {"paths": ["a.c"], "question": "(1) a (2) b (3) c (4) d — cite "
                            "file:line, quote exactly", "model": "smart"})
    assert (m["qp"], m.get("qc"), m.get("qx"), m["msm"]) == (4, True, True, "smart")
    assert use(MS + "digest", {"paths": ["a.c"], "question": "q"})["msm"] == "fast"
    assert use(MS + "describe_image", {"path": "/i/shot.png"})["nk"] == "shot.png"


def ep_t05_answer_signals_come_from_the_body_not_the_evidence_block():
    """feature_evidence_pack T-05 (FR-6): the server-read evidence block can quote source
    holding `IGORLM ERROR`, a ``` line or a TRUNCATED marker. None of it makes the call
    failed, code-bearing or flagged; the cover text keeps the block (Claude received it), and
    the footer is still parsed."""
    m = use(MS + "digest", {"paths": ["a.py"], "question": "q"})
    block = "\n".join(["── evidence: cited lines, verbatim (read by the server, not the model) ──",
                       "✓ a.py:1-3", "1\tERR = 'IGORLM ERROR: x'", "2\t```",
                       "3\t# ⚠ INPUT TRUNCATED — y", "── end evidence ──"])
    text = f"a.py:2 holds the marker.\n\n{block}\n[ms:a1b2c3d4e5f6]"
    r = result(text, m)
    assert not r.get("mse") and not r.get("code") and not r.get("fl"), r
    assert not r.get("esig") and not r.get("raw"), r
    assert r["ans"] == text.rsplit("\n", 1)[0], "the cover text keeps the block"
    assert r["ft"] == "a1b2c3d4e5f6", r
    r = result("IGORLM ERROR: x\n```\ny\n```", m)
    assert r["mse"] and r["code"] and r["fl"] == ["ERROR"], "outside a block they still count"


def ab02_a_result_counts_its_bare_line_refs():
    """feature_evidence_pack diagnostic: the answer's `line N` mentions that name no file
    are counted (`blr`), and none is stored when there are none."""
    m = use(MS + "digest", {"paths": ["a.py"], "question": "q"})
    assert result("set at line 12 and read at line 30", m)["blr"] == 2
    assert "blr" not in result("set at a.py:12", m)
    s = use(MS + "search", {"pattern": "x", "paths": ["a.py"], "question": "q"})
    assert "blr" not in result("set at line 12", s), "only digest answers are counted"


def blob_row(block, agent_id=None):
    """A row of the cwd-less shape Claude Code writes since 2026-10-16 (type
    `api-request-blob`): keys hash/message/sessionId/type, plus agentId in a subagent
    transcript; message {content, role}; no cwd, no timestamp. Keys only: every value here
    is a placeholder."""
    row = {"type": "api-request-blob", "hash": "h-1", "sessionId": "s-1",
           "message": {"role": "user", "content": [block]}}
    if agent_id:
        row["agentId"] = agent_id
    return row


def blob_bash(cmd, agent_id=None):
    """use_summary of a Bash tool_use block (observed keys: caller/id/input/name/type) in a
    cwd-less row."""
    block = {"type": "tool_use", "id": "toolu_b1", "name": "Bash", "caller": "placeholder",
             "input": {"command": cmd}}
    return ev.use_summary(block, blob_row(block, agent_id))


def rt01_a_recursive_grep_without_a_cwd_has_no_target_and_never_raises():
    """RT-01 (Task 1.1): `grep -rn foo` with no path falls back to its cwd. A row with no cwd
    passed None on to os.path.isdir, and the TypeError froze every effectiveness scan from
    2026-10-16 12:02. With no cwd there is no target; with one, the target is still the cwd,
    and a `cd` inside the command still gives the grep its directory."""
    reads, edits, greps, globs = ev.bash_events("grep -rn foo", None)
    assert (reads, edits, greps, globs) == ([], [], [], []), greps
    with tempfile.TemporaryDirectory() as d:
        assert ev.bash_events("grep -rn foo", d)[2] == [[[R(d)], "foo", True]]
        assert ev.bash_events(f"cd {sh(d)} && rg foo", None)[2] == [[[R(d)], "foo", True]]
    u = blob_bash("grep -rn PATTERN")
    assert "gr" not in u and u["cmd"] == "grep -rn PATTERN", u
    assert (u["day"], u["mdl"], u["cat"]) == ("unknown", "unknown", "Bash"), u


def rt02_a_glob_without_paths_or_cwd_has_no_target():
    """RT-02 (Task 1.1): `ls` / `find` / `tree` with no path and no cwd gave the glob list
    [None] (eff_events.py:271), which the classifier later compares as a path. Now it gives
    no target; with a cwd it is still the cwd, and an explicit path is kept either way."""
    for cmd in ("ls", "find -name '*.py'", "tree"):
        assert ev.bash_events(cmd, None)[3] == [], cmd
        assert ev.bash_events(cmd, "/w")[3] == [R("/w")], cmd
    assert ev.bash_events("ls /etc/x", None)[3] == [R("/etc/x")]
    assert "gl" not in blob_bash("ls -la", agent_id="a-1")


def powershell(cmd, cwd):
    return use("PowerShell", {"command": cmd}, cwd=cwd)


def ps01_a_powershell_call_is_a_shell_call_with_the_bash_fields():
    """PS-1: Claude Code's PowerShell tool is the other shell tool. Its call is summarised
    with the Bash call's own keys and the Bash intake category (one shell channel), `nm`
    keeps the real tool name, and what it read and searched comes from the gate's parser:
    a view is a read ([path, ranged], with its line range), a whole file piped on is a ranged
    read, a recursive Select-String or findstr /s is a grep with a directory target, a
    program (rg, git grep) is read as in Bash. `# direct`, its reason and category are the
    one grammar's. Paths are this system's, so the same case holds on Linux and Windows."""
    assert ev.SHELL_TOOLS == {"Bash", "PowerShell"}
    assert ev.intake_category("PowerShell") == "Bash"
    assert ev.intake_category("PowerShell", direct=True) == "Bash_direct"
    with tempfile.TemporaryDirectory() as d:
        d = os.path.realpath(d)
        os.mkdir(os.path.join(d, "src"))
        f, sub = R(os.path.join(d, "f.c")), R(os.path.join(d, "src", "g.c"))
        u = powershell("Get-Content f.c", d)
        assert (u["nm"], u["cat"], u["cmd"]) == ("PowerShell", "Bash", "Get-Content f.c"), u
        assert u["br"] == [[f, False]] and u["lr"] == [[1, ev.BIG_LINE]], u
        u = powershell("Get-Content f.c | Select-Object -Skip 4 -First 5", d)
        assert u["br"] == [[f, True]] and u["lr"] == [[5, 9]] and u["bw"] == "bounded_pipe", u
        u = powershell("cd src; (gc g.c)[9..29]", d)
        assert u["br"] == [[sub, True]] and u["lr"] == [[10, 30]], u
        u = powershell("Get-Content f.c -Tail 50", d)
        assert u["br"] == [[f, True]] and "lr" not in u, "the last lines have no numbers"
        u = powershell("Get-Content f.c | Select-String foo", d)
        assert u["br"] == [[f, True]] and "gr" not in u, "a whole file piped on: a ranged read"
        u = powershell("Get-ChildItem src -Recurse | Select-String 'foo_bar' | select -First 5", d)
        assert u["gr"] == [[[R(os.path.join(d, "src"))], "foo_bar", True]] and "br" not in u, u
        u = powershell("findstr /s /n foo_bar *.c", d)
        assert u["gr"] == [[[R(d)], "foo_bar", True]], u
        u = powershell("gci -r | sls foo # direct: need every raw hit to quote", d)
        assert u["gr"] and u["dr"] and u["rs"] and u["cat"] == "Bash_direct", u
        assert (u["rt"], u["rc"]) == ("need every raw hit to quote", "verbatim"), u
        u = powershell("Get-ChildItem # direct", d)
        assert u["dr"] and not u.get("rs") and u["rc"] == "bare" and u["cat"] == "Bash_direct"
        u = powershell("Get-ChildItem # directory listing", d)
        assert not u.get("dr") and u["cat"] == "Bash", u
        assert powershell("git diff HEAD~1", d).get("gd")
        assert powershell("pytest -q | Select-Object -Last 20", d)["bw"] == "bounded_pipe"
        u = powershell("rg foo_bar", d)                # a program: read as Bash reads it
        assert u["gr"] == [[[R(d)], "foo_bar", True]], u
        for cmd in ("Get-Content $f", "foreach ($x in 1) { gc f.c }", "gc 'unbalanced",
                    "", "Get-ChildItem"):
            u = powershell(cmd, d)                      # not itemised, counted all the same
            assert (u["nm"], u["cat"]) == ("PowerShell", "Bash") and "br" not in u, (cmd, u)
    block = {"type": "tool_use", "id": "toolu_p1", "name": "PowerShell",
             "input": {"command": "Get-ChildItem -Recurse | Select-String foo"}}
    u = ev.use_summary(block, blob_row(block))          # a row with no cwd
    assert u["cat"] == "Bash" and "gr" not in u and "br" not in u, u
    u = use("PowerShell", {"command": 7}, cwd="/w")     # a malformed input degrades
    assert u["cat"] == "Bash" and "cmd" not in u, u


# ---- one file, every spelling Claude Code records (what Windows adds) ----------------------
def _real_tree(d):
    """A real file with capitals in its path, one directory down. (directory, file)."""
    d = os.path.realpath(d)
    path = os.path.join(d, "Src", "Main.c")
    os.makedirs(os.path.dirname(path))
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write("int main(void) { return 0; }\n")
    return d, path


def _taken_for(path):
    """{name: spelling} of the spellings THIS system's file system takes for the real file
    `path`: its own, and on Windows also `/` separators, another letter case and a
    lower-case drive (the case VS Code starts Claude Code with). On Linux only the first."""
    cands = {"native": path, "forward slashes": path.replace(os.sep, "/"),
             "other case": path.swapcase(), "first letter lowered": path[:1].lower() + path[1:]}
    return {n: s for n, s in cands.items() if os.path.exists(s) and os.path.samefile(s, path)}


def tw1_one_file_in_every_spelling_is_one_recorded_path():
    """T-W1: a Read, an Edit, a Bash read and a PowerShell view of one real file record ONE
    path, however the call spelled it: the system's own way, with `/`, in another letter case
    where the file system ignores case, as Git Bash spells a drive (`/c/dir/f.c`), quoted in
    a Bash command, or relative to a working directory that is itself spelled another way.
    The spellings are the ones this system's file system takes for the file (os.path.samefile
    judges), so the same case holds on Linux, where there is one."""
    with tempfile.TemporaryDirectory() as d:
        d, path = _real_tree(d)
        want = R(path)
        spellings = _taken_for(path)
        assert "native" in spellings and (os.sep == "/" or len(spellings) == 4), spellings
        for name, spelled in spellings.items():
            assert use("Read", {"file_path": spelled}, cwd=d)["rd"] == [[want, False]], name
            assert use("Edit", {"file_path": spelled}, cwd=d)["ed"] == [want], name
            assert bash(f"cat {sh(spelled)}", cwd=d)["br"] == [[want, False]], name
            assert bash(f'sed -n "1,9p" "{spelled}"', cwd=d)["br"] == [[want, True]], \
                f"{name}: a quoted path keeps its backslashes in bash"
            assert powershell(f"Get-Content {spelled}", d)["br"] == [[want, False]], name
            assert use(MS + "digest", {"paths": [spelled], "question": "q"}, cwd=d)["ex"] == \
                [want], name
        shell_way = gate_stubs.bash_spelling(path)          # /c/dir/Src/Main.c on Windows
        assert bash(f"cat {shell_way}", cwd=d)["br"] == [[want, False]], shell_way
        assert bash(f"cd {gate_stubs.bash_spelling(d)} && head -5 Src/Main.c",
                    cwd=None)["br"] == [[want, True]], "a cd to the shell's spelling"
        for name, cwd in _taken_for(d).items():             # the row's cwd, spelled each way
            assert use("Read", {"file_path": "Src/Main.c"}, cwd=cwd)["rd"] == [[want, False]], name
            own = os.path.join("Src", "Main.c")             # this system's relative spelling
            assert use("Read", {"file_path": own}, cwd=cwd)["rd"] == [[want, False]], name
            assert use("Grep", {"pattern": "main", "path": "Src"}, cwd=cwd)["gr"] == \
                [[[R(os.path.dirname(path))], "main", True]], name
        other = os.path.join(d, "Src", "Other.c")
        assert use("Read", {"file_path": other}, cwd=d)["rd"] != [[want, False]]


def tw2_what_a_summary_compares_with_a_path_is_read_this_systems_way():
    """T-W2: the texts a recorded path is later compared with. A search's output names the
    file the system's way (`C:\\dir\\Main.c:3:` on Windows): its basename is kept as a
    recorded path's basename is. A gate denial names its target in the call it suggests, as
    JSON (a backslash and a letter outside ASCII are escaped there): the target is the
    recorded path. A `# direct` reason never carries a path of this system into the index.
    A redirect to the shell's own device is no edit."""
    from igorlm import gate_kinds as gk
    with tempfile.TemporaryDirectory() as d:
        d, path = _real_tree(d)
        base = os.path.basename(R(path))
        u = bash(f"grep -rn main {sh(d)}", cwd=d)
        assert u["gr"] == [[[R(d)], "main", True]], u
        for line in (f"{path}:1:int main(void)", f"{sh(path)}:1:int main(void)",
                     os.path.join("Src", "Main.c") + ":1:int main(void)"):
            assert result(line, u)["tok"] == [base], line
        late = "x" * (ev.GREP_TEXT_SCAN + 10) + f"\n{path}:1:int main(void)"
        assert base in result(late, u)["tok"], "a file part is read from every line"
        odd = os.path.join(d, "Src", "naïve file.py")        # a space, and a letter beyond ASCII
        read = use("Read", {"file_path": odd}, cwd=d)
        for text in (gk.read_whole(odd, 900, 40, 500, 120),
                     gk.read_range(odd, 1, 300, 300, 18, 120),
                     gk.bash_view("sed -n '1,300p' x", odd, 1, 300, 300, 10, 120)):
            r = result("PreToolUse:Read hook error: " + text, read, is_error=True)
            assert r["gt"] == R(odd) == read["rd"][0][0], (text, r.get("gt"))
        r = result(gk.read_whole(path, 900, 40, 500, 120).split(" Call ")[0], read, is_error=True)
        assert r.get("gt") in (R(path), None), "a bare leading path is the target when read"
        secret = os.path.join(d, "secret_dir", "f.c")
        own = os.path.join("secret_dir", "g.c")
        u = bash(f"sed -n '1,300p' {sh(secret)}  # direct: exact lines of {secret} and {own} "
                 "to quote", cwd=d)
        assert u.get("rs") and "secret_dir" not in u["rt"], u["rt"]
        assert u["rt"] == "exact lines of <path> and <path> to quote", u["rt"]
        u = bash("make > /dev/null 2>&1; echo done > out.txt", cwd=d)
        assert u["ed"] == [R(os.path.join(d, "out.txt"))], u.get("ed")


def tw3_a_backslash_in_a_command_word_is_a_separator_or_a_pattern():
    """T-W3: a program run from PowerShell is given paths this system's own way
    (`Src\\Sub` on Windows, `Src/Sub` on Linux): they are its targets. A search pattern that
    holds a backslash is never taken for a path, in either shell."""
    with tempfile.TemporaryDirectory() as d:
        d, path = _real_tree(d)
        os.makedirs(os.path.join(d, "Src", "Sub"))
        own_dir, own_file = os.path.join("Src", "Sub"), os.path.join("Src", "Main.c")
        u = powershell(f"rg foo_bar {own_dir}", d)
        assert u["gr"] == [[[R(os.path.join(d, "Src", "Sub"))], "foo_bar", True]], u
        u = powershell(f"git grep -n main -- {own_file}", d)
        assert u["gr"] == [[[R(path)], "main", False]], u
        u = powershell(f"rg foo_bar {path}", d)
        assert u["gr"] == [[[R(path)], "foo_bar", False]], u
        for pattern in ("foo\\.bar", "\\bmain\\b", "a\\|b", "\\d+"):
            u = bash(f"grep -rn '{pattern}' Src/", cwd=d)
            assert u["gr"] == [[[R(os.path.join(d, "Src"))], pattern, True]], (pattern, u)
            u = powershell(f"rg '{pattern}' Src{os.sep}", d)
            assert u["gr"] == [[[R(os.path.join(d, "Src"))], pattern, True]], (pattern, u)


def t_a40_new_denial_kinds_come_from_the_gates_own_texts():
    """T-A40 (feature_igorlm_share_boost FR-12): read:range and bash:view are recognised
    from the very texts the gates print (gate_kinds' builders), every redirect still carries
    GATE_MARK, the old kinds still classify, and eff_events reads gate_kinds' vocabulary."""
    from igorlm import gate_kinds as gk
    d = use("Read", {"file_path": "/w/big.py", "offset": 1, "limit": 300})
    texts = {gk.read_range("/w/big.py", 1, 300, 300, 18, 120): (gk.READ_RANGE, R("/w/big.py")),
             gk.read_whole("/w/big.py", 900, 40, 500, 120): (gk.READ, R("/w/big.py")),
             gk.bash_view("sed -n '1,300p' big.c", "/w/big.c", 1, 300, 300, 10, 120):
                 (gk.BASH_VIEW, R("/w/big.c"))}
    for text, (kind, target) in texts.items():
        assert gk.GATE_MARK in text, text
        r = result("PreToolUse:Read hook error: " + text, d, is_error=True)
        assert (r["gk"], r["gt"]) == (kind, target), (kind, r)
    for kind in gk.WHY:
        why = gk.why(kind, seg="x", kb=900, pattern="foo_bar")
        text = gk.bash_redirect("search", 'pattern: "x"', why, 400)
        assert gk.GATE_MARK in text and ev.gate_kind(text) == kind, (kind, text)
    assert ev.gate_kind("a reworded rule nobody taught the analyzer.") == "other"
    assert ev._GATE_KINDS is gk.KINDS, "one vocabulary"


def t_c16_direct_and_its_reason_come_from_the_one_grammar():
    """FR-25/FR-26 (feature_igorlm_share_boost C.5, D-10): `dr`, `rs`, the capped reason
    text `rt` and its category `rc` come from gate_kinds.direct_marker, the grammar the Bash
    gate uses. `# directory` is not the marker; a bare marker is category `bare`; paths in a
    reason are redacted before it reaches the index; the fix-it denial is its own kind."""
    from igorlm import gate_kinds as gk
    u = bash("ls ~/x  # directory listing")
    assert not u.get("dr") and u["cat"] == "Bash", u
    u = bash("tail -n 50 big.log  # direct")
    assert u.get("dr") and not u.get("rs") and u["rc"] == "bare" and "rt" not in u, u
    u = bash("tail -n 50 big.log  # DIRECT: ok")
    assert u.get("dr") and not u.get("rs") and u["rc"] == "bare", "too short is bare"
    u = bash("tail -n 50 big.log  # direct - huge log, need the raw tail")
    assert u.get("rs") and u["rt"] == "huge log, need the raw tail" and u["rc"] == "verbatim"
    long_reason = "exact lines of /w/secret_dir/f.c and ~/k/x.c to quote " + "y" * 120
    u = bash("sed -n '1,300p' /w/secret_dir/f.c  # direct: " + long_reason)
    assert u.get("rs") and u["rc"] == "verbatim" and len(u["rt"]) <= ev.REASON_CAP == 80, u
    assert "secret_dir" not in u["rt"] and "~/k" not in u["rt"], u["rt"]
    assert u["rt"].startswith("exact lines of <path> and <path> to quote"), u["rt"]
    d = bash("ls -la  # direct")
    r = result("PreToolUse:Bash hook error: " + gk.bare_direct_fixit(), d, is_error=True)
    assert r["gk"] == gk.BASH_BARE_DIRECT and "gt" not in r, r
    r = result(gk.bare_direct_fixit(), d, is_error=False)
    assert "gk" not in r, "only an error result is a denial"


def _denial_row(text, ts="2026-11-06T16:00:07.000Z"):
    """A user row carrying one denied tool_use's result, in the shape Claude Code writes a
    PreToolUse hook denial (read from real transcripts, 2026-11-06, then scrubbed to a
    synthetic id, session and cwd): an `is_error` tool_result whose content is ONE string,
    `PreToolUse:Bash hook error: <the hook's reason>`, and the row-level denial markers."""
    block = {"type": "tool_result", "tool_use_id": "toolu_1", "content": text, "is_error": True}
    row = {"type": "user", "timestamp": ts, "cwd": "/w", "sessionId": "s-1", "uuid": "u-2",
           "parentUuid": "u-1", "isSidechain": False, "userType": "external",
           "toolDenialKind": "permission-rule", "toolUseResult": "Error: " + text,
           "sourceToolAssistantUUID": "u-1", "message": {"role": "user", "content": [block]}}
    return block, row


def t_41_the_fixit_denial_in_the_real_row_shape_is_a_fixit():
    """T-4.1 (feature_offset_gaps_round2 FR-4.1): the bare-`# direct` fix-it, delivered as
    Claude Code delivers a hook denial, is read as `bash:bare-direct` (the analyzer's `fixits`
    counter), with no target and not as a redirect. The text is the gate's own builder, so a
    reworded fix-it that nobody taught the analyzer fails here, not silently in the report.
    The older unprefixed harness shape (a bare reason string) is read the same way."""
    from igorlm import gate_kinds as gk
    u = bash("tail -n 50 big.log  # direct")
    reason = gk.bare_direct_fixit()
    block, row = _denial_row("PreToolUse:Bash hook error: " + reason)
    r = ev.result_summary(block, row, u)
    assert r["err"] is True and r["gk"] == gk.BASH_BARE_DIRECT and "gt" not in r, r
    assert not gk.is_redirect_kind(r["gk"]), "a fix-it is not a redirect (FR-27)"
    block, row = _denial_row(reason)
    assert ev.result_summary(block, row, u)["gk"] == gk.BASH_BARE_DIRECT
    block["content"] = [{"type": "text", "text": "PreToolUse:Bash hook error: " + reason}]
    assert ev.result_summary(block, row, u)["gk"] == gk.BASH_BARE_DIRECT, "text-block shape"


def ec_41_a_result_that_only_quotes_the_fixit_text_is_not_a_fixit():
    """EC-4.1: greps, reads and test output that QUOTE the fix-it text (the repo's own
    source and tests do) are ok results, not denials; only an error result is one."""
    from igorlm import gate_kinds as gk
    u = bash("grep -rn needs gate_kinds.py")
    quoted = f'27:FIXIT_MARK = "{gk.FIXIT_MARK}"\n42:    return f"IgorLM gate: {gk.FIXIT_MARK}."'
    block, row = _denial_row(quoted)
    block["is_error"] = False
    r = ev.result_summary(block, row, u)
    assert not r.get("err") and "gk" not in r, r
    block, row = _denial_row(gk.bare_direct_fixit())
    block["is_error"] = False
    assert "gk" not in ev.result_summary(block, row, u), "an ok result is never a denial"


TESTS = [t06_igorlm_scope_per_tool_and_generic_keys_for_unknown_tools,
         t_41_the_fixit_denial_in_the_real_row_shape_is_a_fixit,
         ec_41_a_result_that_only_quotes_the_fixit_text_is_not_a_fixit,
         t_c16_direct_and_its_reason_come_from_the_one_grammar,
         t_a40_new_denial_kinds_come_from_the_gates_own_texts,
         t06b_glob_scopes_are_normalized,
         t08_bash_reads_edits_greps_and_direct_flags,
         t08b_tool_events_for_read_edit_grep_glob,
         t09_results_normalize_and_respect_the_size_caps,
         t09b_denials_and_long_inputs_are_capped,
         t09c_malformed_rows_degrade_instead_of_raising,
         ep_t05_answer_signals_come_from_the_body_not_the_evidence_block,
         ab02_a_result_counts_its_bare_line_refs,
         ps01_a_powershell_call_is_a_shell_call_with_the_bash_fields,
         rt01_a_recursive_grep_without_a_cwd_has_no_target_and_never_raises,
         rt02_a_glob_without_paths_or_cwd_has_no_target,
         tw1_one_file_in_every_spelling_is_one_recorded_path,
         tw2_what_a_summary_compares_with_a_path_is_read_this_systems_way,
         tw3_a_backslash_in_a_command_word_is_a_separator_or_a_pattern]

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
