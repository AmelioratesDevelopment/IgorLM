#!/usr/bin/env python3
"""Tests for search's listing in the server (feature_search_output, Phase 2).

search returns a short model synthesis over a grep-like hits block that the server builds
from the full raw output (search_hits.py), reports what it searched when nothing matched, and
credits the ledger with one grep's worth of output per pattern (30,000 chars, M4's cap)
instead of 100 KB. Pinned:

  * the absence report names the paths, pattern kind, case rule and file rule (so_t11),
  * the tail's order (header, synthesis, hits block, footer) and the honest counterfactual on
    a real 50 KB raw output (so_t12), the constant bound to the analyzer's (so_t13),
  * the new prompt by default and main's prompt under IGORLM_SEARCH_LISTING=0, and a parse
    that fails falls back to main's path (so_t14),
  * one owner per citation: a cited file the clew dossier showed and that has no hits goes
    to the evidence pack after the hits block, nothing is quoted twice (so_t17),
  * search end to end (TM-01): the block's exact lines, `*` marks and `unverified` lines, the
    footer last, the ledger row's facts and outcome fields read WITHOUT the block (RT-03,
    RT-04), evidence off and the holdout arm keeping numbers but no text, and the kill switch
    restoring main's prose answer with the evidence pack's search path (T-16).

MOCKING (RULE 5): TM-01 only, APPROVED by the user on 2026-10-12 (the plan's "User decisions
(2026-10-12)"): a scripted model reply in place of server._chat. GNU grep (ripgrep where it is
installed), every file and every raw output are real. Configuration overrides as in
test_ledger_telemetry.py: the ledger dir, IGORLM_BACKENDS, IGORLM_MAX_INPUT_TOKENS,
CLEW_MCP and the IGORLM_SEARCH_* / IGORLM_EVIDENCE_* knobs.

The same assertions hold on Linux and on Windows: a path the hits or the evidence block
prints is compared in the one spelling IgorLM prints (hostpaths.shown, the path itself on
Linux), while a citation in the scripted reply names its file as the system spells it
(`C:\\dir\\a.py:4` on Windows) and must verify all the same.

Run: .venv/bin/python tests/test_search_output.py
"""
import contextlib
import json
import os
import shutil
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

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


# Hermetic before import, as every server suite: no host backends.toml, a fixed window.
os.environ["IGORLM_BACKENDS"] = _write_config(LOCAL_ONLY_CONFIG)
os.environ["IGORLM_MAX_INPUT_TOKENS"] = "100000"
from igorlm import server  # noqa: E402
from igorlm import answer_signals as sig  # noqa: E402
from igorlm import eff_classify as cl  # noqa: E402
from igorlm import evidence as ev  # noqa: E402
from igorlm import search_hits as sh  # noqa: E402
from igorlm.hostos import paths as hostpaths  # noqa: E402
from igorlm.hostos import tools as hosttools  # noqa: E402

shown = hostpaths.shown     # a path as the blocks print it: `/` between its parts on both systems

KNOBS = ("IGORLM_SEARCH_LISTING", "IGORLM_SEARCH_BLOCK_CHARS", "IGORLM_SEARCH_PARSE_BYTES",
         "IGORLM_EVIDENCE", "IGORLM_EVIDENCE_HOLDOUT", "IGORLM_EVIDENCE_HOLDOUT_DAYS",
         "IGORLM_EVIDENCE_HOLDOUT_END")
GREP = hosttools.find("grep") or "/usr/bin/grep"     # the grep search() itself falls back to
MODE_TEXT = "regex · case-sensitive · hidden and .gitignored files searched"
OLD_SEARCH_SYSTEM = (
    "You are IgorLM, a distillation engine. You are given ripgrep output "
    "(file:line:text, with -C context lines). Answer the question by listing the "
    "RELEVANT hits as file:line with a short verbatim quote each, grouped by file. "
    "Ignore irrelevant matches. If nothing relevant is present, say exactly that — "
    "never guess. Be compact: the caller pays for every token."
)
USAGE = {"prompt_tokens": 7, "completion_tokens": 3}


@contextlib.contextmanager
def isolated(**env):
    """A temp ledger dir; the knobs cleared, the evidence holdout off, then `env` applied."""
    saved_env = {k: os.environ.get(k) for k in KNOBS}
    saved = (server.LEDGER_DIR, server.LEDGER, server.CLEW_MCP)
    with tempfile.TemporaryDirectory() as d:
        for k in KNOBS:
            os.environ.pop(k, None)
        os.environ["IGORLM_EVIDENCE_HOLDOUT"] = "0"
        os.environ.update(env)
        server.LEDGER_DIR, server.LEDGER = d, os.path.join(d, "ledger.jsonl")
        server.CLEW_MCP = os.path.join(d, "no-clew-mcp")      # search's enrichment stays off
        try:
            yield d
        finally:
            server.LEDGER_DIR, server.LEDGER, server.CLEW_MCP = saved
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


def write(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(text)
    return path


class ScriptedModel:
    """TM-01 (APPROVED by the user 2026-10-12): a scripted model reply in place of
    server._chat. It records the messages each call sent."""

    def __init__(self, reply, finish="stop"):
        self.reply, self.finish, self.calls = reply, finish, []

    def __call__(self, model_key, messages, max_tokens, **kw):
        self.calls.append(messages)
        return self.reply, dict(USAGE), 11, self.finish


@contextlib.contextmanager
def scripted(reply, finish="stop"):
    """TM-01 (APPROVED by the user 2026-10-12): install ScriptedModel for one block."""
    model, real = ScriptedModel(reply, finish), server._chat
    server._chat = model
    try:
        yield model
    finally:
        server._chat = real


def grep_into(raw, targets, pattern, context=2):
    """The raw output search's grep fallback writes (same flags, the paths and the locale
    given to the engine the same way), into `raw`."""
    with open(raw, "wb") as sink:
        r = subprocess.run([GREP, "-rnH", f"-C{context}", "-E", "-e", pattern, "--",
                            *map(hosttools.slashed, targets)],
                           stdout=sink, stderr=subprocess.PIPE, text=True, timeout=60,
                           env=hosttools.unix_env())
    assert r.returncode == 0 and not r.stderr, (r.returncode, r.stderr)
    return os.path.getsize(raw)


def run_of(raw, targets, pattern, size, **kw):
    """A _SearchRun as search's engine leaves it, from a real raw output."""
    fed, note = server._read_capped(raw, model_key="fast")   # Task 3.4: model_key required
    fields = dict(pattern=pattern, targets=list(targets), raw=raw, size=size, fed=fed,
                  note=note, nlines=fed.count("\n"), context=2,
                  mode=sh.describe_mode(True, False, False))
    fields.update(kw)
    return server._SearchRun(**fields)


def big_tree(tree):
    """About 50 KB of raw grep output: 40 files, 25 hits each."""
    for i in range(40):
        write(os.path.join(tree, f"m{i:02d}.py"),
              "".join(f"needle_q = {i * 100 + k}  # {'pad' * 6}\n" for k in range(25)))
    return os.path.join(tree, "m00.py")


# ---- no doubles ------------------------------------------------------------------------------
def so_t11_the_absence_report_names_what_was_searched():
    """T-11 (FR-6, EC-09; T-50 continuity): an absent pattern over two real directories
    answers without the model and names the paths, the pattern kind, the case rule and the
    file rule, then the case tip; the row is still an ok early return flagged NOT_FOUND."""
    with isolated() as d, tempfile.TemporaryDirectory() as t1, \
            tempfile.TemporaryDirectory() as t2:
        write(os.path.join(t1, "a.txt"), "hay\n")
        write(os.path.join(t2, "b.txt"), "hay\n")
        out = server.search(pattern="absent_zz", paths=[t1, t2], question="q")
        (row,) = rows(d)
        assert sig.strip_footer(out) == (
            f"no matches for 'absent_zz' in 2 path(s): {t1}; {t2} (regex, case-sensitive, "
            "hidden and .gitignored files searched) — pattern is all lower-case and the search "
            "was CASE-SENSITIVE; retry with ignore_case=True before concluding it is absent"), out
        assert (row["ok"], row["kind"], row["source_bytes"]) == (True, "early_return", 0), row
        assert "NOT_FOUND" in row["flags"], row
        out = server.search(pattern="Absent.Zz", paths=[t1], question="q", regex=False,
                            ignore_case=True, all_files=False)
        rule = ("ripgrep ignore rules honoured" if shutil.which("rg")
                else "hidden and .gitignored files searched")
        assert sig.strip_footer(out) == \
            f"no matches for 'Absent.Zz' in 1 path(s): {t1} (fixed string, ignore-case, {rule})"


def so_t12_the_tail_orders_the_block_and_charges_one_grep_per_pattern():
    """T-12 (FR-1, FR-10, EC-07): the tail on a real 50 KB raw output and a literal synthesis:
    header, synthesis, hits block, in that order; the analyzer still reads the header's line
    count and raw path; the row's source_bytes is the raw size and its credit is
    30,000 // 4 - len(out) // 4. With a model window smaller than the raw output the header
    keeps its OUTPUT TRUNCATED note, and the block's counts stay complete."""
    with isolated() as d, tempfile.TemporaryDirectory() as tree:
        first = big_tree(tree)
        raw = os.path.join(d, "search-t12.out")
        size = grep_into(raw, [tree], "needle_q")
        assert 30_000 < size < 100_000, size          # about 50 KB: past the 30,000 cap
        run = run_of(raw, [tree], "needle_q", size)
        hits = server._parse_hits(run)
        synth = f"needle_q is first set at {first}:1."
        reply = (synth, dict(USAGE), 11, "stop")
        out = server._search_finish(run, hits, reply, server._Evidence(True))
        (row,) = rows(d)
        os.environ["IGORLM_MAX_INPUT_TOKENS"] = "3000"        # EC-07: a window under the raw
        try:
            small = run_of(raw, [tree], "needle_q", size)
        finally:
            os.environ["IGORLM_MAX_INPUT_TOKENS"] = "100000"
        cut = server._search_finish(small, server._parse_hits(small), reply,
                                    server._Evidence(True))
    head = f"~{run.nlines:,} result lines scanned; raw hits: {raw}\n\n"
    assert out.startswith(head + synth
                          + f"\n\n── hits: 1,000 in 40 files under {shown(tree)} · "), out[:400]
    assert out.endswith("\n" + sh.CLOSE) and "\nm00.py (25)\n* 1: needle_q = 0" in out, out
    assert sig.nlines(out) == run.nlines and sig.raw_paths(out) == [raw]
    assert sig.flags(out) == [] and sig.citations(out) == [[first, 1]]
    assert len(out) - len(head + synth) <= sh.BLOCK_CHARS, len(out) - len(head + synth)
    assert row["source_bytes"] == size, row
    assert row["est_claude_tokens_avoided"] == 30_000 // 4 - len(out) // 4, row
    assert row["returned_chars"] == len(out), row
    assert cut.startswith("⚠ OUTPUT TRUNCATED") and small.nlines < run.nlines, cut[:200]
    assert "\n\n── hits: 1,000 in 40 files under " in cut and sig.flags(cut) == ["TRUNCATED"]


def so_t13_the_counterfactual_cap_is_the_analyzers():
    """T-13 (FR-10): one constant in the daemon, bound to eff_classify's M4 cap (the daemon
    does not import the analyzer)."""
    assert server.SEARCH_COUNTERFACTUAL_CHARS == cl.SEARCH_CAP == 30_000


def so_t14_the_prompt_follows_the_kill_switch():
    """T-14 (FR-7, FR-11): the new SEARCH_SYSTEM by default; main's own prompt, byte for byte,
    when IGORLM_SEARCH_LISTING=0; the clew hint after either. A raw file that cannot be
    parsed takes main's path too, never an exception."""
    on = server._search_messages("p", "FED", "Q", listing=True)
    off = server._search_messages("p", "FED", "Q", listing=False)
    assert on[0]["content"] == server.SEARCH_SYSTEM + server.SEARCH_CLEW_HINT
    assert off[0]["content"] == OLD_SEARCH_SYSTEM + server.SEARCH_CLEW_HINT
    assert server.SEARCH_SYSTEM_NO_LISTING == OLD_SEARCH_SYSTEM
    assert server.SEARCH_CLEW_HINT == (" If a clew dossier is attached, use it for "
                                       "callers/callees/definition and cite its file:line.")
    assert on[1] == off[1] == {"role": "user",
                               "content": "SEARCH RESULTS for 'p':\nFED\n\nQUESTION: Q"}
    prompt = server.SEARCH_SYSTEM
    assert "do not list or quote" in prompt and "at most 6 lines" in prompt, prompt
    assert "file:line" in prompt and "say exactly that" in prompt, prompt
    with isolated() as d, tempfile.TemporaryDirectory() as tree:
        write(os.path.join(tree, "a.py"), "needle_q = 1\n")
        raw = os.path.join(d, "search-t14.out")
        run = run_of(raw, [tree], "needle_q", grep_into(raw, [tree], "needle_q"))
        assert isinstance(server._parse_hits(run), sh.Hits)
        os.environ["IGORLM_SEARCH_LISTING"] = "0"
        assert server._parse_hits(run) is None
        os.environ.pop("IGORLM_SEARCH_LISTING")
        assert server._parse_hits(run._replace(raw=os.path.join(d, "gone.out"))) is None


def so_t17_one_owner_per_citation_with_a_clew_dossier():
    """User rule (2026-10-12): a cited line is quoted once. The hits block owns every
    citation of a file with hits; a cited file without hits that the clew dossier showed
    goes to the evidence pack, read from disk after the hits block; any other citation is
    the evidence pack's to refuse. The hits block then marks none of them."""
    with isolated() as d, tempfile.TemporaryDirectory() as tree:
        a = write(os.path.join(tree, "a.py"), "pad\nhelper_z()\npad\n")
        write(os.path.join(tree, "defs.py"), "import os\ndef helper_impl():\n    pass\n")
        write(os.path.join(tree, "q.py"), "nothing here\n")
        raw = os.path.join(d, "search-t17.out")
        run = run_of(raw, [tree], "helper_z", grep_into(raw, [tree], "helper_z"),
                     clew_files=("defs.py",))
        synth = "a.py:2 calls it; the body is at defs.py:2, and q.py:1 is unrelated."
        out = server._search_finish(run, server._parse_hits(run),
                                    (synth, dict(USAGE), 11, "stop"), server._Evidence(True))
    hits_part, _, ev_part = out.partition(sh.CLOSE)
    assert "\n* 2: helper_z()\n" in hits_part and "unverified" not in hits_part, hits_part
    defs = os.path.join(tree, "defs.py")
    assert ev_part == "\n\n" + "\n".join([
        ev.OPEN, f"✓ {shown(defs)}:1-3", "1\timport os", "2\tdef helper_impl():", "3\t    pass",
        "⚠ unverified q.py:1: not among the files the model was shown", ev.CLOSE]), ev_part
    assert "helper_z()" not in ev_part and a not in ev_part, "nothing quoted twice"


def so_t18_pcre_syntax_is_retried_even_when_the_engine_did_not_warn():
    """An inline flag in a regex (`(?i)`) is PCRE syntax. GNU grep in ERE mode matches nothing
    and exits 1; grep 3.8 and later also warn, the 3.0 that Git for Windows ships says nothing.
    search() retries the pattern in PCRE mode either way, so the hits are found, never a
    silent "no matches". (ripgrep, where installed, reads the flag natively.) TM-01's scripted
    model reply stands in for the model."""
    with isolated() as d, tempfile.TemporaryDirectory() as tree:
        write(os.path.join(tree, "a.py"), "pad\nNeedle_X = 1\nneedle_x = 2\n")
        with scripted("Two assignments."):
            out = server.search(pattern="(?i)needle_x", paths=[tree], question="where?")
        (row,) = rows(d)
    assert "no matches" not in out and "IGORLM ERROR" not in out, out
    assert (row["ok"], row.get("hits_total")) == (True, 2), row
    assert "\n  2: Needle_X = 1\n" in out and "\n  3: needle_x = 2\n" in out, out


def so_t19_a_machine_with_no_search_engine_fails_loud_and_names_the_fix():
    """search needs ripgrep or grep. With neither (PATH names an empty directory, and
    IGORLM_BASH a file that is not there, so Git for Windows' grep cannot be found either)
    the tool fails loud, says what to install, and runs nothing: never a "no matches". No
    double: the environment is the configuration."""
    with isolated() as d, tempfile.TemporaryDirectory() as tree:
        write(os.path.join(tree, "a.py"), "needle_x = 1\n")
        saved = {k: os.environ.get(k) for k in ("PATH", "IGORLM_BASH")}
        os.makedirs(os.path.join(d, "empty-bin"))
        os.environ.update(PATH=os.path.join(d, "empty-bin"),
                          IGORLM_BASH=os.path.join(d, "no-bash"))
        try:
            assert server._search_engines() == (None, None)
            out = server.search(pattern="needle_x", paths=[tree], question="where?")
        finally:
            for k, v in saved.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
    assert sig.strip_footer(out) == f"IGORLM ERROR: {server.NO_SEARCH_ENGINE}", out
    assert "ripgrep" in out and "grep" in out and "no matches" not in out, out


def so_t20_the_pattern_reaches_the_engine_as_it_was_given():
    """A pattern is searched for as written, by ripgrep and by the grep fallback alike.
    Measured 2026-12-20 with Git for Windows' grep (the fallback on a Windows machine without
    ripgrep): started from Python it expands an argument as a file pattern and drops its
    backslashes, so `log\.error\(` failed with "Unmatched ( or \(", and a pattern with `*`
    or braces could become file names. hosttools.command gives it the arguments unchanged.
    Each pattern is run on this machine's engine and on grep alone. TM-01's scripted model
    reply stands in for the model."""
    lines = ["log.error('boom')", "logXerror(", "it's {a,b} here", "back\\slash", 'say "hi"',
             "star*name", "plain"]
    cases = [("log\\.error\\(", True, 1), ("it's", False, 3), ("{a,b}", False, 3),
             ("\\{a,b\\}", True, 3), ("back\\\\slash", True, 4), ("back\\slash", False, 4),
             ('say "hi"', False, 5), ('"hi"', False, 5), ("star*name", False, 6),
             ("star\\*name", True, 6), ("^plain$", True, 7)]
    grep_only = (None, hosttools.find("grep"))
    assert grep_only[1], "this machine has a grep"
    real = server._search_engines
    with isolated() as d, tempfile.TemporaryDirectory() as tree:
        write(os.path.join(tree, "a.py"), "".join(line + "\n" for line in lines))
        write(os.path.join(tree, "star-name"), "a file a pattern could expand to\n")
        try:
            for engines in (real, lambda: grep_only):
                server._search_engines = engines
                for pattern, regex, line in cases:
                    with scripted("One hit."):
                        out = server.search(pattern=pattern, paths=[tree], question="where?",
                                            regex=regex)
                    row = rows(d)[-1]
                    assert "IGORLM ERROR" not in out and "no matches" not in out, (pattern, out)
                    assert (row["ok"], row.get("hits_total")) == (True, 1), (pattern, row)
                    assert f"\n  {line}: {lines[line - 1]}\n" in out, (pattern, out)
        finally:
            server._search_engines = real


def so_w01_a_path_that_names_no_drive_is_refused_like_a_relative_one():
    """FR-7 on both systems: the shared daemon (--transport http) refuses a relative path
    and searches an absolute one, `~/x` included. A path that starts at a separator is
    absolute on Linux; on Windows it names no drive (the system has to add the daemon's
    current one), so it is refused too, never searched on a drive the caller did not name."""
    saved, server._TRANSPORT = server._TRANSPORT, "http"
    try:
        with isolated(), tempfile.TemporaryDirectory() as tree:
            write(os.path.join(tree, "a.py"), "hay\n")
            rooted = os.sep + "igorlm-absent-dir"
            needs_drive = os.path.splitdrive(os.path.abspath(rooted))[0] != ""
            for path, refused in ((tree, False), (shown(tree), False),
                                  (os.path.join("~", "igorlm-absent-dir"), False),
                                  ("rel/x", True), (".", True), ("a.py", True),
                                  (rooted, needs_drive), ("/igorlm-absent-dir", needs_drive)):
                out = server.search(pattern="absent_zz", paths=[path], question="q")
                assert out.startswith("IGORLM ERROR: relative path(s)") == refused, (path, out)
                assert refused or out.startswith(("no matches for", "IGORLM ERROR: no such "
                                                  "paths")), (path, out)
    finally:
        server._TRANSPORT = saved


# ---- TM-01: search end to end with a scripted model reply -----------------------------------
def tm01_tree(tree):
    a = write(os.path.join(tree, "src", "a.py"), "".join(
        "needle_x = 4  # IGORLM ERROR in a hit\n" if i == 4 else
        "needle_x = 9  # results may be PARTIAL, see b.c:7\n" if i == 9 else f"pad {i}\n"
        for i in range(1, 13)))
    write(os.path.join(tree, "src", "b.py"), "pad\nneedle_x = 2\n")
    write(os.path.join(tree, "src", "z.txt"), "no match here\n")
    return a


def tm01_search_lists_every_hit_under_the_synthesis():
    """TM-01 (APPROVED by the user 2026-10-12) with FR-1, FR-5, FR-8, FR-10, RT-03, RT-04:
    the answer is the header, the synthesis, then the hits block, then the footer. The
    block lists both files with their lines, marks the two cited hits with their context,
    says which target had no hits, and marks the cited non-hit and no-hit-file citations.
    The row's outcome fields read the synthesis only (hit text holding IGORLM ERROR and
    PARTIAL raises no flag), and it carries the listing's facts and the honest credit."""
    with isolated() as d, tempfile.TemporaryDirectory() as tree, \
            tempfile.TemporaryDirectory() as other:
        a = tm01_tree(tree)
        reply = (f"needle_x is set at {a}:4 and again at a.py:9. b.py:300 is unrelated and "
                 "z.txt:1 holds no match.")
        with scripted(reply) as model:
            out = server.search(pattern="needle_x", paths=[tree, other], question="where?")
        (row,) = rows(d)
        raw, size = row["raw_path"], os.path.getsize(row["raw_path"])
        with open(raw) as f:
            nlines = f.read().count("\n")
    src = os.path.join(tree, "src")
    lines = [f"── hits: 3 in 2 files under {shown(src)} · {MODE_TEXT} ──", "a.py (2)",
             "  2- pad 2", "  3- pad 3", "* 4: needle_x = 4  # IGORLM ERROR in a hit",
             "  5- pad 5", "  6- pad 6", "  7- pad 7", "  8- pad 8",
             "* 9: needle_x = 9  # results may be PARTIAL, see b.c:7", "  10- pad 10",
             "  11- pad 11", "b.py (1)", "  2: needle_x = 2", f"no hits: {shown(other)}",
             "⚠ unverified b.py:300: not a hit or context line",
             "⚠ unverified z.txt:1: not among the files with hits", sh.CLOSE]
    block = "\n\n" + "\n".join(lines)
    body = f"~{nlines:,} result lines scanned; raw hits: {raw}\n\n{reply}{block}"
    assert sig.strip_footer(out) == body, out
    assert sig.parse_footer(out) == row["call_id"] and out.endswith(f"[ms:{row['call_id']}]")
    assert model.calls[0][0]["content"] == server.SEARCH_SYSTEM + server.SEARCH_CLEW_HINT
    assert row["source_bytes"] == size and row["returned_chars"] == len(body), row
    assert row["est_claude_tokens_avoided"] == min(size, 30_000) // 4 - len(body) // 4, row
    facts = {k: row.get(k) for k in ("hits_total", "hit_files", "block_chars", "hits_cited",
                                      "hits_unverified", "claim_cap")}
    assert facts == {"hits_total": 3, "hit_files": 2, "block_chars": len(block),
                     "hits_cited": 2, "hits_unverified": 2, "claim_cap": 30_000}, facts
    assert row["flags"] == [] and row["nlines"] == nlines, row
    assert row["cited"] == [[a, 4], ["a.py", 9], ["b.py", 300], ["z.txt", 1]], row["cited"]
    assert (row["evidence_arm"], row["evidence_chars"]) == ("on", 0), row


def tm01_search_without_evidence_keeps_numbers_and_drops_text():
    """TM-01 (APPROVED by the user 2026-10-12) with FR-8: evidence=False and the holdout arm
    list every file, count and line number, the cited ones starred, but no text line."""
    for kwargs, env, arm in (({"evidence": False}, {}, "off"),
                             ({}, {"IGORLM_EVIDENCE_HOLDOUT": "1"}, "holdout")):
        with isolated(**env) as d, tempfile.TemporaryDirectory() as tree:
            a = tm01_tree(tree)
            with scripted(f"needle_x is set at {a}:4 and a.py:9."):
                out = server.search(pattern="needle_x", paths=[tree], question="q", **kwargs)
            (row,) = rows(d)
        tail = "\n".join([f"── hits: 3 in 2 files under {shown(os.path.join(tree, 'src'))} · "
                          f"{MODE_TEXT} ──", "a.py (2)", "  lines: *4 *9", "b.py (1)",
                          "  lines: 2", sh.CLOSE])
        assert sig.strip_footer(out).endswith("a.py:9.\n\n" + tail), (arm, out)
        assert "needle_x = " not in sig.strip_footer(out).split("a.py:9.")[1], arm
        assert (row["evidence_arm"], row["hits_total"]) == (arm, 3), row


def tm01_the_kill_switch_restores_mains_prose_answer():
    """TM-01 (APPROVED by the user 2026-10-12) with T-16 (FR-11): IGORLM_SEARCH_LISTING=0
    sends main's prompt and appends no hits block; feature_evidence_pack's search path quotes
    the cited lines from disk instead; the ledger credit stays honest."""
    with isolated(IGORLM_SEARCH_LISTING="0") as d, tempfile.TemporaryDirectory() as tree:
        a = tm01_tree(tree)
        reply = f"needle_x is set at {a}:4."
        with scripted(reply) as model:
            out = server.search(pattern="needle_x", paths=[tree], question="q")
        (row,) = rows(d)
        size = os.path.getsize(row["raw_path"])
    body = sig.strip_footer(out)
    assert "── hits" not in body and body.split(reply)[1].startswith("\n\n" + ev.OPEN), body
    assert f"\n✓ {shown(a)}:2-6\n" in body, body
    assert model.calls[0][0]["content"] == OLD_SEARCH_SYSTEM + server.SEARCH_CLEW_HINT
    assert "hits_total" not in row and row["claim_cap"] == 30_000, row
    assert row["est_claude_tokens_avoided"] == min(size, 30_000) // 4 - len(body) // 4, row


TESTS = [so_t11_the_absence_report_names_what_was_searched,
         so_t12_the_tail_orders_the_block_and_charges_one_grep_per_pattern,
         so_t13_the_counterfactual_cap_is_the_analyzers,
         so_t14_the_prompt_follows_the_kill_switch,
         so_t17_one_owner_per_citation_with_a_clew_dossier,
         so_t18_pcre_syntax_is_retried_even_when_the_engine_did_not_warn,
         so_t19_a_machine_with_no_search_engine_fails_loud_and_names_the_fix,
         so_t20_the_pattern_reaches_the_engine_as_it_was_given,
         so_w01_a_path_that_names_no_drive_is_refused_like_a_relative_one,
         tm01_search_lists_every_hit_under_the_synthesis,
         tm01_search_without_evidence_keeps_numbers_and_drops_text,
         tm01_the_kill_switch_restores_mains_prose_answer]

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
