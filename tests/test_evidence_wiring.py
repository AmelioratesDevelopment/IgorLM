#!/usr/bin/env python3
"""Tests for the evidence pack's server wiring (feature_evidence_pack, Phase 3).

digest, search, clew_digest and clew_explore end through ONE success tail, server._answer_tail:
the evidence block is built from the model's own text, then the cut-off marker, then
out = head + text + block, then the ledger row charged len(out); Phase 5's _tracked wrapper
appends the `[ms:<call_id>]` footer after that, so the footer stays the last line. Pinned:

  * _gather exposes exactly the complete lines it fed, and its content is unchanged (T-15),
  * the tail's order and its honest ledger arithmetic (T-16), evidence off and the holdout
    arm byte-identical to the shipped output (T-18, RT-02), the prompt sentence only when on
    (T-19),
  * _explore_finish attaches evidence only to an answer its gate let through (T-17),
  * the footer is still last and still joins the row (RT-03), and only the four tools gain
    the `evidence` parameter (RT-05),
  * the ledger row records the A/B arm and the evidence stats, and its outcome fields
    (flags, cited, answer_has_code) read the answer WITHOUT the block (TM-01, TM-02).

MOCKING (RULE 5): TM-01 and TM-02 APPROVED by the user on 2026-10-12 (the plan's "User
decisions (2026-10-12)"). Only these doubles are used:
  TM-01  a scripted model reply in place of server._chat, for digest and search; ripgrep
         and every file are real,
  TM-02  test_clew_digest.py's existing `_Ctx` stand-ins (scripted clew results and model
         reply, freshness neutralised), for clew_digest.
Everything else runs the real code on real files, with literal model answers as input data.
Configuration overrides, as in test_ledger_telemetry.py: the ledger dir, IGORLM_BACKENDS,
IGORLM_MAX_INPUT_TOKENS, CLEW_MCP, and the IGORLM_EVIDENCE_* knobs (the holdout is off
unless a test sets it).

Run: .venv/bin/python tests/test_evidence_wiring.py
"""
import asyncio
import contextlib
import inspect
import json
import os
import re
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


# Hermetic before import, as every server suite: no host backends.toml, a fixed window.
os.environ["IGORLM_BACKENDS"] = _write_config(LOCAL_ONLY_CONFIG)
os.environ["IGORLM_MAX_INPUT_TOKENS"] = "100000"
from igorlm import server  # noqa: E402
from igorlm import answer_signals as sig  # noqa: E402
from igorlm import evidence as ev  # noqa: E402
from igorlm import gate_journal as gj  # noqa: E402
from igorlm.hostos import paths as hostpaths  # noqa: E402

shown = hostpaths.shown     # a path as a block prints it (the path itself on Linux)
import test_clew_digest as clew_suite  # noqa: E402  (TM-02's stand-ins)

OPEN, CLOSE = ev.OPEN, ev.CLOSE
KNOBS = ("IGORLM_EVIDENCE", "IGORLM_EVIDENCE_HOLDOUT", "IGORLM_EVIDENCE_HOLDOUT_DAYS",
         "IGORLM_EVIDENCE_HOLDOUT_END", "IGORLM_EVIDENCE_CONTEXT", "IGORLM_EVIDENCE_LINES",
         "IGORLM_EVIDENCE_CHARS", "IGORLM_EVIDENCE_SCAN_BYTES", "IGORLM_SEARCH_LISTING")
CLEW = getattr(server.clew_digest, "fn", server.clew_digest)
EV_STATS = ("ev_cited", "ev_ok", "ev_unverified", "ev_capped")


@contextlib.contextmanager
def isolated(**env):
    """A temp ledger dir; the evidence knobs cleared, the holdout off, then `env` applied."""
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


def rows(d=None):
    path = server.LEDGER if d is None else os.path.join(d, "ledger.jsonl")
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def write(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(text)
    return path


def block(*lines):
    return "\n\n" + "\n".join((OPEN,) + lines + (CLOSE,))


class ScriptedModel:
    """TM-01 (APPROVED by the user 2026-10-12): a scripted model reply in place of
    server._chat. It records the messages each call sent."""

    def __init__(self, reply, finish="stop"):
        self.reply, self.finish, self.calls = reply, finish, []

    def __call__(self, model_key, messages, max_tokens, **kw):
        self.calls.append(messages)
        return self.reply, {"prompt_tokens": 7, "completion_tokens": 3}, 11, self.finish


@contextlib.contextmanager
def scripted(reply, finish="stop"):
    """TM-01 (APPROVED by the user 2026-10-12): install ScriptedModel for one block."""
    model, real = ScriptedModel(reply, finish), server._chat
    server._chat = model
    try:
        yield model
    finally:
        server._chat = real


# ---- no doubles: _gather, the tail, _explore_finish, prompts, schemas -------------------
def t15_gather_exposes_exactly_the_lines_it_fed():
    """T-15 (FR-1): per file, the complete numbered lines the model saw, and the file's line
    count only when it saw all of it; `content` is unchanged."""
    saved = os.environ["IGORLM_MAX_INPUT_TOKENS"]
    with tempfile.TemporaryDirectory() as d:
        a = write(os.path.join(d, "a.txt"), "a1\na2\na3\n")
        b = write(os.path.join(d, "b.txt"), "".join(f"b{i:02d}xxxxxxxxxx\n" for i in range(60)))
        os.environ["IGORLM_MAX_INPUT_TOKENS"] = "1334"          # ~400 chars of budget
        try:
            # Task 3.4 (deliberate edit): model_key is required (H2-10); values unchanged.
            content, total, note, fed = server._gather([a, b], True, model_key="fast")
            plain = server._gather([a], False, model_key="fast")
        finally:
            os.environ["IGORLM_MAX_INPUT_TOKENS"] = saved
    assert content.startswith(f"=== FILE: {a} ===\n1\ta1\n2\ta2\n3\ta3\n4\t\n\n"
                              f"=== FILE: {b} ===\n"), content[:200]
    assert fed[a] == (["a1", "a2", "a3"], 3), fed[a]
    lines, whole = fed[b]
    assert whole is None and 0 < len(lines) < 60 and "INPUT TRUNCATED" in note, (lines, note)
    assert lines == [f"b{i:02d}xxxxxxxxxx" for i in range(len(lines))], lines
    section = content.split(f"=== FILE: {b} ===\n", 1)[1]
    shown = "\n".join(f"{i}\t{line}" for i, line in enumerate(lines, 1))
    nxt = f"{len(lines) + 1}\tb{len(lines):02d}xxxxxxxxxx"
    assert section.startswith(shown) and not section.startswith(shown + "\n" + nxt), section
    assert total == sum(len(p) + 2 for p in content.split("\n\n")), "total is unchanged"
    assert plain == (f"=== FILE: {a} ===\na1\na2\na3\n", len(f"=== FILE: {a} ===\n") + 11, "",
                     {}), plain


def _composed(tree, answer, wanted=True, finish="stop"):
    """One tracked call that runs the real tail over a literal model answer."""
    @server._tracked
    def composed(question: str, answer: str) -> str:
        pack = server._Evidence(wanted)
        pack.from_disk([tree], None, display_base=tree)       # no known-path limit
        return server._answer_tail("HEAD\n\n", answer, finish,
                                   ("composed", 4000, {"prompt_tokens": 1}, 5, "n"), pack)
    return composed(question="q", answer=answer)


def t16_the_tail_appends_the_block_and_charges_it():
    """T-16 (FR-7): out = head + answer + block; returned_chars is len(out), so the block
    comes out of est_claude_tokens_avoided; the stats and the arm are in the row."""
    with isolated() as d, tempfile.TemporaryDirectory() as tree:
        write(os.path.join(tree, "src", "a.c"), "".join(f"a{i}\n" for i in range(1, 11)))
        answer = "x is set at src/a.c:4."
        out = _composed(tree, answer)
        (row,) = rows(d)
    body = sig.strip_footer(out)
    want = block("✓ src/a.c:2-6", *(f"{i}\ta{i}" for i in range(2, 7)))
    assert body == "HEAD\n\n" + answer + want, body
    assert row["returned_chars"] == len(body), row
    assert row["est_claude_tokens_avoided"] == 4000 // 4 - len(body) // 4, row
    assert (row["evidence_arm"], row["evidence_chars"], row["ev_cited"], row["ev_ok"],
            row["ev_unverified"], row["ev_capped"]) == ("on", len(want), 1, 1, 0, 0), row
    assert row["cited"] == [["src/a.c", 4]], "the block's ✓ labels are not citations"


def t16b_a_failed_build_keeps_the_answer_and_says_so_in_the_row():
    """Quality gate L7: when building the block fails, the answer is returned without it and
    the row records the failure, so "no block" is never confused with "no citation". The
    failure is provoked with real input data: a fed-file table entry that is not a line
    list."""
    @server._tracked
    def broken(question: str, answer: str) -> str:
        pack = server._Evidence(True)
        pack.from_memory({"/w/a.c": None})
        return server._answer_tail("HEAD\n\n", answer, "stop", ("broken", 400, {}, 5, "n"), pack)
    with isolated() as d:
        out = broken(question="q", answer="see a.c:3")
        (row,) = rows(d)
    assert sig.strip_footer(out) == "HEAD\n\nsee a.c:3", out
    assert row["evidence_arm"] == "on" and row["evidence_chars"] == 0, row
    assert row["evidence_error"].startswith("TypeError"), row


def t18_evidence_off_and_the_holdout_leave_the_output_unchanged():
    """T-18 (FR-5, NFR-3) and RT-02 for the tail: off (caller or kill switch) and holdout
    give exactly the shipped output, cut-off marker included; the row only gains the arm."""
    cases = (({}, False, "off"), ({"IGORLM_EVIDENCE": "0"}, True, "off"),
             ({"IGORLM_EVIDENCE_HOLDOUT": "1"}, True, "holdout"))
    for env, wanted, arm in cases:
        with isolated(**env) as d, tempfile.TemporaryDirectory() as tree:
            write(os.path.join(tree, "a.c"), "a1\n")
            out = _composed(tree, "see a.c:1", wanted, finish="length")
            (row,) = rows(d)
        golden = "HEAD\n\nsee a.c:1" + server.CUT_OFF_MARKER
        assert sig.strip_footer(out) == golden, (arm, out)
        assert row["returned_chars"] == len(golden), row
        assert (row["evidence_arm"], row["evidence_chars"]) == (arm, 0), row
        assert not any(k in row for k in EV_STATS), row
    with isolated() as d, tempfile.TemporaryDirectory() as tree:
        write(os.path.join(tree, "a.c"), "".join(f"a{i}\n" for i in range(1, 30)))
        out = _composed(tree, "first a.c:3 and then the last one, a.c:2", finish="length")
    assert sig.strip_footer(out) == ("HEAD\n\nfirst a.c:3 and then the last one, a.c:2"
                                     + server.CUT_OFF_MARKER
                                     + block("✓ a.c:1-5", *(f"{i}\ta{i}" for i in range(1, 6)))), \
        "marker before the block; the cut-off citation at the end is dropped"


def _explore_tail(answer, wanted=True, fresh="", finish="stop"):
    """_explore_finish on a real _ExploreRun over this repository, its evidence filled by
    run.ev.add from a dossier in clew's captured shape (test_clew_explore.py 2026-10-09),
    pointing at _repo_root's real line."""
    line = inspect.getsourcelines(server._repo_root)[1]
    dossier = json.dumps({"subject": "_repo_root", "subject_kind": "function",
                          "name": "_repo_root", "file": "igorlm/server.py",
                          "line_start": line, "line_end": line + 12,
                          "callers": [{"name": "clew_digest", "file": "igorlm/server.py"}]})

    @server._tracked
    def explore_tail(question: str, answer: str) -> str:
        run = server._ExploreRun(question, ROOT, "fast", 4, 1500, [], fresh)
        run.evidence = server._Evidence(wanted)
        run.requested = 1
        run.ev.add("dossier", {"subject": "_repo_root"}, dossier, False)
        return server._explore_finish(run, answer=answer, finish=finish)
    return explore_tail(question="Who calls _repo_root?", answer=answer), line, dossier


def t17_explore_attaches_evidence_only_after_its_gate():
    """T-17 (FR-8, FR-10): a grounded answer gets ✓ lines read from this repo; an answer
    citing a file absent from the evidence is withheld by the unchanged gate, with no
    block and no evidence stats; a stale index opens the block with its note; evidence off
    is the shipped output, transcript included (RT-02)."""
    line = inspect.getsourcelines(server._repo_root)[1]
    cite = f"_repo_root is defined at igorlm/server.py:{line}."
    with isolated() as d:
        out, _, _ = _explore_tail(cite)
        (row,) = rows(d)
    body = sig.strip_footer(out)
    assert f"\n✓ igorlm/server.py:{line - 2}-{line + 2}\n" in body, body[-600:]
    assert f"\n{line}\tdef _repo_root(path):\n" in body and body.endswith(CLOSE), body[-600:]
    assert (row["evidence_arm"], row["ev_ok"], row["returned_chars"]) == ("on", 1, len(body))
    with isolated() as d:
        out, _, _ = _explore_tail("It is defined in igorlm/ghost.py:3.")
        (row,) = rows(d)
    assert out.startswith("IGORLM ERROR") and OPEN not in out, out[:300]
    assert row["ok"] is False and not any(k in row for k in EV_STATS), row
    stale = "⚠ clew index is stale (data) — answered from the STALE index. "
    with isolated():
        out, _, _ = _explore_tail(cite, fresh=stale)
    assert sig.strip_footer(out).split(OPEN + "\n", 1)[1].startswith(ev.STALE_NOTE), out[-900:]
    with isolated():
        out, _, dossier = _explore_tail(cite, wanted=False, finish="length")
        path = re.search(r"transcript: (\S+\.json)", out).group(1)
        with open(path) as f:
            outcome = json.load(f)["outcome"]
    assert sig.strip_footer(out) == (
        f"clew_explore: 0 model turn(s), 1 clew call(s), {len(dossier):,} chars of evidence; "
        f"transcript: {path}\n\n{cite}{server.CUT_OFF_MARKER}"), out
    assert outcome == {"answer": cite + server.CUT_OFF_MARKER, "finish": "length"}, outcome


def t11b_stale_means_exactly_a_warning_freshness_note():
    """FR-10 wiring: the evidence block's moved-lines note follows the clew freshness note.
    Every note clew_state writes that starts with the warning sign marks the evidence
    stale, and no other note does (`refreshed before answering` is current)."""
    from igorlm import clew_state
    states = ("current", "data", "schema_older", "schema_newer", "code", "not_built",
              "unknown")
    with isolated(), tempfile.TemporaryDirectory() as root:
        for state in states:
            for job in ("done", "failed", "running", "none"):
                note = clew_state.freshness_note(state, "detail", job, "why")
                pack = server._Evidence(True)
                pack.from_disk([root], [], root, note)
                assert pack.stale == note.startswith("⚠"), (state, job, note)


def t19_the_prompt_sentence_only_when_evidence_is_on():
    """T-19 (FR-9): DIGEST_SYSTEM_NUMBERED and CLEW_SYSTEM gain the sentence only on the
    `on` arm; SEARCH_SYSTEM and EXPLORE_SYSTEM never change."""
    for env, wanted, on in (({}, True, True), ({}, False, False),
                            ({"IGORLM_EVIDENCE_HOLDOUT": "1"}, True, False),
                            ({"IGORLM_EVIDENCE": "0"}, True, False)):
        with isolated(**env):
            pack = server._Evidence(wanted)
        for prompt in (server.DIGEST_SYSTEM_NUMBERED, server.CLEW_SYSTEM):
            want = prompt + server.EVIDENCE_PROMPT if on else prompt
            assert pack.system(prompt) == want, (env, wanted, pack.arm)
    # Live 2026-10-12: "cite exact file:start-end ranges" drew bare "line 521" and a literal
    # "file:1-616" (0 of 3 single-file digests parseable); naming the parts drew 3 of 3.
    assert "the file's path, a colon and its exact line range" in server.EVIDENCE_PROMPT
    assert "file:start-end" not in server.EVIDENCE_PROMPT
    assert "do not paste code" in server.EVIDENCE_PROMPT


def buc_d5_digest_tells_the_model_to_copy_paths_from_the_headers():
    """bug_bench_unverified_citations D5: dig-06 cited `/quarry/orders.py` for the header
    `=== FILE: <corpus>/sources/quarry/orders.py ===`. Both digest prompts now say to copy
    a file's path exactly from its header, locate's own wording; the other tools' prompts
    are unchanged."""
    rule = "Copy each file's path exactly from its === FILE: header."
    for prompt in (server.DIGEST_SYSTEM_NUMBERED, server.DIGEST_SYSTEM_PLAIN):
        assert rule in prompt, prompt
    for prompt in (server.CLEW_SYSTEM, server.SEARCH_SYSTEM_NO_LISTING, server.RUN_SYSTEM):
        assert "=== FILE:" not in prompt, prompt


def t20_clew_known_paths_are_its_file_fields_only():
    """Quality gates M5, N3 and L5: the clew tools may quote only the files clew's results
    name in a "file"/"path" field. A path inside a JSON string (a dossier body quoting
    `load("config/credentials.json")`) was never shown to the model, so it is not quotable,
    source extension or not. The grounding gate's source-path regex stays linear."""
    fed = json.dumps({"file": "a/b.c", "path": "conf/x.toml", "callers": [{"file": "d.h"}],
                      "body": 'load("config/credentials.json"); open("conf/.env") '
                              '// see "file": "s/secret.toml" in src/other.py'})
    with isolated(), tempfile.TemporaryDirectory() as root:
        pack = server._Evidence(True)
        pack.from_clew(root, fed, "")
        assert sorted(pack.source.known) == ["a/b.c", "conf/x.toml", "d.h"], pack.source.known
    t0 = time.monotonic()
    assert server._SRC_PATH_RE.findall("a" * 40_000 + " src/x.c") == ["src/x.c"]
    assert server._ungrounded_paths("see src/ghost.c:1 then a.c", "a.c") == ["src/ghost.c"]
    assert time.monotonic() - t0 < 0.5, time.monotonic() - t0


def t20b_a_clew_file_field_may_hold_an_escaped_backslash():
    """The Windows port: a clew that writes a path with backslashes writes them escaped in
    its JSON (`"file": "src\\\\a.py"`). The field is read with that one escape undone, so
    the file is quotable; any other escape still disqualifies the field, and a `"file"`
    quoted inside a JSON string (its quotes escaped) is still never a field. End to end,
    the cited file verifies when the system takes `src\\a.py` for a path under the root
    (it does on Windows; on Linux that is one odd file name, which does not exist)."""
    fed = json.dumps({"file": "src\\a.py", "path": "x/y.c", "odd": {"file": 'q"x.py'},
                      "body": 'see "file": "hidden\\secret.py" and "path": "p.c"'})
    assert '"file": "src\\\\a.py"' in fed, fed
    assert server._clew_files(fed) == ["src\\a.py", "x/y.c"], server._clew_files(fed)
    with isolated(), tempfile.TemporaryDirectory() as root:
        os.makedirs(os.path.join(root, "src"))
        with open(os.path.join(root, "src", "a.py"), "w", encoding="utf-8") as f:
            f.write("one\ntwo\nthree\n")
        pack = server._Evidence(True)
        pack.from_clew(root, fed, "")
        assert pack.source.known == ["src\\a.py", "x/y.c"], pack.source.known
        block = pack.block("a.py:2 does it", "stop")
        taken = os.path.exists(os.path.join(root, "src\\a.py"))
        assert ("\n✓ src/a.py:1-3\n" in block) == taken, block
        assert taken or "⚠ unverified a.py:2: " in block, block


def rt05_only_the_four_tools_gain_the_evidence_parameter():
    """RT-05: the schema change is exactly `evidence: bool = True` on four tools."""
    tools = {t.name: t.input_schema for t in asyncio.run(server.server.list_tools())}
    with_ev = sorted(n for n, s in tools.items() if "evidence" in s.get("properties", {}))
    assert with_ev == ["clew_digest", "clew_explore", "digest", "search"], with_ev
    for name in with_ev:
        prop = tools[name]["properties"]["evidence"]
        assert prop.get("type") == "boolean" and prop.get("default") is True, (name, prop)
        assert "evidence" not in tools[name].get("required", []), name


# ---- TM-01: digest and search with a scripted model reply ------------------------------
def tm01_digest_appends_what_the_model_was_fed_and_the_row_reads_the_body():
    """TM-01 (APPROVED by the user 2026-10-12, plan "User decisions"): digest with a
    scripted model reply over a real file. The block holds the fed lines; quoted source
    holding IGORLM ERROR and ``` raises no flag and no code mark in the row; the footer is
    still the last line and joins the row (RT-03); the prompt carries the sentence."""
    with isolated() as d, tempfile.TemporaryDirectory() as tree:
        src = write(os.path.join(tree, "src", "a.c"),
                    "line 1\nline 2\nline 3\nline 4\nmsg = \"IGORLM ERROR: x\"\n```\n"
                    "line 7\nline 8\n")
        reply = "The message is built at a.c:5."
        with scripted(reply) as model:
            out = server.digest(paths=[src], question="where is the message built?")
        (row,) = rows(d)
    want = block(f"✓ {shown(src)}:3-7", "3\tline 3", "4\tline 4", '5\tmsg = "IGORLM ERROR: x"',
                 "6\t```", "7\tline 7")
    body = sig.strip_footer(out)
    assert body == reply + want, body
    assert out.split("\n")[-1] == sig.format_footer(row["call_id"]), out[-40:]
    assert sig.parse_footer(out) == row["call_id"] and sig.answer_body(out).endswith(
        sig.format_footer(row["call_id"])), "RT-03: the footer is last and kept by the body"
    assert row["returned_chars"] == len(body), row
    assert row["est_claude_tokens_avoided"] == row["source_bytes"] // 4 - len(body) // 4
    assert (row["evidence_arm"], row["evidence_chars"], row["ev_ok"]) == ("on", len(want), 1)
    assert row["flags"] == [] and row["answer_has_code"] is False, row
    assert row["cited"] == [["a.c", 5]] and row["n_cited"] == 1, row
    assert model.calls[0][0]["content"] == server.DIGEST_SYSTEM_NUMBERED + server.EVIDENCE_PROMPT


def tm01_digest_off_holdout_and_plain_are_the_shipped_output():
    """TM-01 (APPROVED by the user 2026-10-12) and RT-02 for digest: evidence=False, the
    kill switch, line_numbers=False and the holdout arm return exactly main's output and
    send main's prompt; the row records the arm and zero evidence chars."""
    cases = (({"evidence": False}, {}, "off", True), ({}, {"IGORLM_EVIDENCE": "0"}, "off", True),
             ({"line_numbers": False}, {}, "off", False),
             ({}, {"IGORLM_EVIDENCE_HOLDOUT": "1"}, "holdout", True))
    for kwargs, env, arm, numbered in cases:
        with isolated(**env) as d, tempfile.TemporaryDirectory() as tree:
            src = write(os.path.join(tree, "a.c"), "one\ntwo\n")
            with scripted("two is at a.c:2.") as model:
                out = server.digest(paths=[src], question="q", **kwargs)
            (row,) = rows(d)
        assert sig.strip_footer(out) == "two is at a.c:2.", (kwargs, env, out)
        system = (server.DIGEST_SYSTEM_NUMBERED if numbered else server.DIGEST_SYSTEM_PLAIN)
        assert model.calls[0][0]["content"] == system, (kwargs, env)
        user = (f"=== FILE: {src} ===\n1\tone\n2\ttwo\n3\t" if numbered
                else f"=== FILE: {src} ===\none\ntwo\n")
        assert model.calls[0][1]["content"] == f"{user}\n\nQUESTION: q", model.calls[0][1]
        assert (row["evidence_arm"], row["evidence_chars"]) == (arm, 0), row
        assert row["returned_chars"] == len("two is at a.c:2.") and "ev_ok" not in row, row


def tm01_search_reads_cited_lines_from_disk_inside_its_targets():
    """TM-01 (APPROVED by the user 2026-10-12): search over a real tree with the real search
    engine (ripgrep, or the grep fallback where rg is missing) and a scripted reply. A full
    path and a bare file name (unique among the hits) resolve to ✓ lines; a path outside
    the targets is refused unread, and so is an in-scope file without a hit, which the
    model was never shown (quality gate M5); main's search prompt is sent; the row charges
    the block against search's capped counterfactual. Since feature_search_output this is
    search's path under its kill switch, IGORLM_SEARCH_LISTING=0 (its T-16), and the
    counterfactual is one grep's worth, 30,000 chars, no longer 100 KB."""
    with isolated(IGORLM_SEARCH_LISTING="0") as d, tempfile.TemporaryDirectory() as tree:
        a = write(os.path.join(tree, "pkg", "a.py"),
                  "".join(f"needle_x = {i}\n" if i in (4, 9) else f"pad {i}\n"
                          for i in range(1, 13)))
        write(os.path.join(tree, "pkg", "secret.toml"), "SENTINEL-NO-HIT = 1\n")
        reply = (f"needle_x is set at {a}:4 and again at a.py:9. Compare /etc/passwd:1 "
                 "and pkg/secret.toml:1.")
        with scripted(reply) as model:
            out = server.search(pattern="needle_x", paths=[tree], question="where is it set?")
        (row,) = rows(d)
        size = os.path.getsize(row["raw_path"])
    body = sig.strip_footer(out)
    tail = block(f"✓ {shown(a)}:2-11", *(f"{i}\t" + ("needle_x = " if i in (4, 9) else "pad ") + str(i)
                                  for i in range(2, 12)),
                 "⚠ unverified /etc/passwd:1: not in scope",
                 "⚠ unverified pkg/secret.toml:1: not among the files the model was shown")
    assert body.endswith(reply + tail), body[-700:]
    assert "root:" not in body and "SENTINEL" not in body
    assert model.calls[0][0]["content"].startswith(server.SEARCH_SYSTEM_NO_LISTING
                                                   + " If a clew dossier")
    assert server.EVIDENCE_PROMPT not in model.calls[0][0]["content"]
    assert row["est_claude_tokens_avoided"] == min(size, 30_000) // 4 - len(body) // 4, row
    assert (row["evidence_arm"], row["ev_ok"], row["ev_unverified"]) == ("on", 2, 2), row


def tm01_search_off_and_holdout_are_the_shipped_output():
    """TM-01 (APPROVED by the user 2026-10-12) and RT-02 for search (quality gate L10):
    evidence=False and the holdout arm return exactly main's search output. Since
    feature_search_output that holds under its kill switch, IGORLM_SEARCH_LISTING=0."""
    for kwargs, env, arm in (({"evidence": False}, {"IGORLM_SEARCH_LISTING": "0"}, "off"),
                             ({}, {"IGORLM_EVIDENCE_HOLDOUT": "1",
                                   "IGORLM_SEARCH_LISTING": "0"}, "holdout")):
        with isolated(**env) as d, tempfile.TemporaryDirectory() as tree:
            a = write(os.path.join(tree, "a.py"), "pad\nneedle_x = 2\n")
            reply = f"needle_x is set at {a}:2."
            with scripted(reply):
                out = server.search(pattern="needle_x", paths=[tree], question="q", **kwargs)
            (row,) = rows(d)
            raw = row["raw_path"]
            with open(raw) as f:
                nlines = f.read().count("\n")
        golden = f"~{nlines:,} result lines scanned; raw hits: {raw}\n\n{reply}"
        assert sig.strip_footer(out) == golden, (arm, out)
        assert (row["evidence_arm"], row["evidence_chars"]) == (arm, 0), row
        assert row["returned_chars"] == len(golden) and "ev_ok" not in row, row


_VOLATILE = {"ts", "call_id", "ms", "raw_path"}


def _journaled(tool, tree, a, journal_ok):
    """One digest or search call over `tree` with a scripted reply citing a.py:4; returns
    (answer without its footer and raw path, the row's stable facts, the journal records)."""
    with isolated(IGORLM_SEARCH_LISTING="0") as d:
        if not journal_ok:
            os.makedirs(gj.journal_path(d))          # a directory where the journal goes
        with scripted(f"needle_x is set at {a}:4."):
            if tool == "digest":
                out = server.digest(paths=[a], question="where is it set?")
            else:
                out = server.search(pattern="needle_x", paths=[tree], question="where?")
        (row,) = rows(d)
        recs = gj.tail_records(d) if journal_ok else None
    body = sig.strip_footer(out).replace(row.get("raw_path") or "\0", "<raw>")
    return body, {k: v for k, v in row.items() if k not in _VOLATILE}, recs


def rt_a3_journaling_leaves_answers_and_rows_unchanged():
    """RT-A3 (feature_igorlm_share_boost FR-7; TM-A2 APPROVED by the user 2026-10-19: the
    scripted reply). digest and search write each verified citation as a `cite` record in the
    journal beside the ledger, and a journal that cannot be written changes neither the answer
    nor any ledger fact."""
    with tempfile.TemporaryDirectory() as tree:
        a = os.path.realpath(write(os.path.join(tree, "pkg", "a.py"), "".join(
            "needle_x = 4\n" if i == 4 else f"pad {i}\n" for i in range(1, 13))))
        for tool in ("digest", "search"):
            body, facts, recs = _journaled(tool, tree, a, True)
            assert [(r["k"], r["p"], r["a"], r["b"]) for r in recs] == [(gj.CITE, a, 4, 4)], \
                (tool, recs)
            body2, facts2, _ = _journaled(tool, tree, a, False)
            assert (body2, facts2) == (body, facts), (tool, body, body2, facts, facts2)


# ---- TM-02: clew_digest with test_clew_digest's stand-ins -------------------------------
@contextlib.contextmanager
def in_repo_root():
    """test_clew_digest's _Ctx registers the repo root of "." — run from this repository."""
    cwd = os.getcwd()
    os.chdir(ROOT)
    try:
        yield
    finally:
        os.chdir(cwd)


def tm02_clew_digest_attaches_evidence_after_its_grounding_gate():
    """TM-02 (APPROVED by the user 2026-10-12, plan "User decisions"): clew_digest with
    test_clew_digest.py's existing _Ctx stand-ins. A grounded answer gets ✓ lines read from
    this repository; an ungrounded one is withheld by the unchanged gate, with no block and
    no evidence stats; evidence=False returns the shipped output (RT-02)."""
    line = inspect.getsourcelines(server._repo_root)[1]
    dossier = json.dumps({"subject": "_repo_root", "found": True, "file": "igorlm/server.py",
                          "lines": [line, line + 12], "signature": "_repo_root(path)"})
    good = f"_repo_root is defined at igorlm/server.py:{line}."
    with isolated(), in_repo_root(), clew_suite._Ctx([("dossier", dossier, False)], good):
        out = CLEW("where is _repo_root defined?", target=".", subject="_repo_root")
        (row,) = rows()
    body = sig.strip_footer(out)
    assert f"\n✓ igorlm/server.py:{line - 2}-{line + 2}\n" in body, body[-600:]
    assert f"\n{line}\tdef _repo_root(path):\n" in body, body[-600:]
    assert (row["evidence_arm"], row["ev_ok"], row["returned_chars"]) == ("on", 1, len(body))
    assert row["cited"] == [["igorlm/server.py", line]], row
    unseen = good + " Pinned in requirements.txt:1."       # passes the gate: not a source ext
    with isolated(), in_repo_root(), clew_suite._Ctx([("dossier", dossier, False)], unseen):
        out = CLEW("where is _repo_root defined?", target=".", subject="_repo_root")
    assert ("⚠ unverified requirements.txt:1: not among the files the model was shown"
            in out), out[-400:]
    with open(os.path.join(ROOT, "requirements.txt")) as f:
        assert f.readline().strip() not in sig.strip_footer(out).split(OPEN)[1], "unshown file"
    with isolated(), in_repo_root(), clew_suite._Ctx([("dossier", dossier, False)],
                                                     "It lives in igorlm/ghost.py:3."):
        out = CLEW("where is _repo_root defined?", target=".", subject="_repo_root")
        (row,) = rows()
    assert out.startswith("IGORLM ERROR") and OPEN not in out, out[:300]
    assert row["ok"] is False and not any(k in row for k in EV_STATS), row
    with isolated(), in_repo_root(), clew_suite._Ctx([("dossier", dossier, False)], good):
        out = CLEW("where is _repo_root defined?", target=".", subject="_repo_root",
                   evidence=False)
        (row,) = rows()
    joined = f"=== clew dossier ===\n{dossier}"
    raw = re.search(r"kept at (\S+)", out).group(1)
    assert sig.strip_footer(out) == (f"clew results: {len(joined):,} chars kept at {raw}\n\n"
                                     f"{good}"), out
    assert (row["evidence_arm"], row["evidence_chars"]) == ("off", 0), row


TESTS = [t15_gather_exposes_exactly_the_lines_it_fed,
         t16_the_tail_appends_the_block_and_charges_it,
         t16b_a_failed_build_keeps_the_answer_and_says_so_in_the_row,
         t17_explore_attaches_evidence_only_after_its_gate,
         t18_evidence_off_and_the_holdout_leave_the_output_unchanged,
         t11b_stale_means_exactly_a_warning_freshness_note,
         t19_the_prompt_sentence_only_when_evidence_is_on,
         buc_d5_digest_tells_the_model_to_copy_paths_from_the_headers,
         t20_clew_known_paths_are_its_file_fields_only,
         t20b_a_clew_file_field_may_hold_an_escaped_backslash,
         rt05_only_the_four_tools_gain_the_evidence_parameter,
         tm01_digest_appends_what_the_model_was_fed_and_the_row_reads_the_body,
         tm01_digest_off_holdout_and_plain_are_the_shipped_output,
         tm01_search_reads_cited_lines_from_disk_inside_its_targets,
         tm01_search_off_and_holdout_are_the_shipped_output,
         tm02_clew_digest_attaches_evidence_after_its_grounding_gate,
         rt_a3_journaling_leaves_answers_and_rows_unchanged]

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
