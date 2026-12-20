#!/usr/bin/env python3
"""Tests for the `locate` tool's server wiring (feature_igorlm_share_boost Phase A, A.4/A.5).

locate gathers the files under its own input cap, asks the fast model for ranges under its
own wall-clock budget, keeps only what verifies against the lines it fed, and records one
honest ledger row, the [ms:<id>] footer and `cite` records for the gate journal. A failed
call writes a `grant`, so the Read the caller falls back to is not denied. Pinned:

  TM-A2   the happy path: answer shape, prompt, model, 300 answer tokens, the 60 s budget
          handed down, the ledger row and its avoided tokens, the journal cites,
  EC-A18  NONE is "nothing located", with no cite,
  EC-A17  a blown budget is an IGORLM ERROR naming it, a failure row and a grant,
  EC-A16  the input cap's loud partial note, and a range past the shown part dropped,
  FR-7    the finisher's grant targets (paths, or a clew target's repo root), pure,
  IT-A2   locate -> journal -> the Read gate allows the cited range and denies another;
  feature_offset_gaps_round2 Phase 1 (TM-1A):
  T-1.5   an input over 40,000 chars is narrowed to keyword windows with true line numbers
          (RT-1.1: the identifier on line 2,900 of a 150 KB file is still located),
  T-1.6   excerpt=True appends the file's own lines; the row names them and avoided counts
          them once,
  RT-1.2  locate takes excerpt=True and its schema shows it,
  EC-1.3  a narrowed pass that verifies nothing is retried once on the whole files,
  EC-1.4  a cap hit on that retry is loud; EC-1.5 no retry without budget left for it,
  the narrowing knob's 0 turns it off, and a small input keeps today's path (`off`);
  bug_locate_directory_paths (RTM-01):
  RTM-01  a bare directory reaches the model: locate verifies a range below it (whole-file
          and narrowed feeds), digest's evidence quotes a cited line below it, with no clew
          on PATH.

MOCKING (RULE 5): TM-A2 (a scripted model reply, or a sleep past the budget, in place of
server._chat) and TM-A1 (tests/gate_stubs.py's daemon socket and balancer /status, for
IT-A2) are APPROVED by the user 2026-10-19 (the plan's D-14). TM-1A, the same scripted
model re-used for the narrowing, excerpt and ledger tests (a list of replies, one per
call), is APPROVED by the user 2026-11-06 (feature_offset_gaps_round2). RTM-01, the same
scripted model for locate and digest over a directory, is APPROVED by the user 2026-11-25
(bug_locate_directory_paths). Files, the ledger,
the journal and the gate subprocess are real.

Run: .venv/bin/python tests/test_locate_tool.py
"""
import asyncio
import contextlib
import json
import os
import subprocess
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


os.environ["IGORLM_BACKENDS"] = _write_config(LOCAL_ONLY_CONFIG)
os.environ["IGORLM_MAX_INPUT_TOKENS"] = "100000"
from igorlm import server  # noqa: E402
from igorlm import answer_signals as sig  # noqa: E402
from igorlm import gate_journal as gj  # noqa: E402
from igorlm.hostos import paths as hostpaths  # noqa: E402

shown = hostpaths.shown     # a path as locate prints it (the path itself on Linux)
from igorlm import locate as loc  # noqa: E402

KNOBS = ("IGORLM_LOCATE_BUDGET_S", "IGORLM_LOCATE_MAX_INPUT", "IGORLM_LOCATE_NARROW_CHARS")


@contextlib.contextmanager
def isolated(**env):
    """A temp HOME-like tree: the ledger dir (which is also the journal's state dir) lives in
    it; the locate knobs are cleared, then `env` applied."""
    saved_env = {k: os.environ.get(k) for k in (*KNOBS, *env)}
    saved = (server.LEDGER_DIR, server.LEDGER, server._TRANSPORT)
    with tempfile.TemporaryDirectory() as home:
        for k in KNOBS:
            os.environ.pop(k, None)
        os.environ.update(env)
        state = os.path.join(home, ".local", "state", "igorlm")
        server.LEDGER_DIR, server.LEDGER = state, os.path.join(state, "ledger.jsonl")
        try:
            yield home
        finally:
            server.LEDGER_DIR, server.LEDGER, server._TRANSPORT = saved
            for k, v in saved_env.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v


def rows():
    if not os.path.exists(server.LEDGER):
        return []
    with open(server.LEDGER) as f:
        return [json.loads(line) for line in f if line.strip()]


def write(path, n_lines, width=60, age_s=3600):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write("".join(f"{i:05d} " + "x" * (width - 7) + "\n" for i in range(1, n_lines + 1)))
    old = time.time() - age_s
    os.utime(path, (old, old))
    return os.path.realpath(path)


class ScriptedModel:
    """TM-A2 (APPROVED by the user 2026-10-19) and TM-1A (APPROVED 2026-11-06): a scripted
    reply in place of server._chat (a list: one per call, the last repeated), or, with
    `sleep`, a model slower than the caller's timeout: it waits out the timeout and raises
    DeadlineExceeded, as _post_json does when its wall-clock cap expires."""

    def __init__(self, reply="NONE", sleep=0.0):
        self.replies = list(reply) if isinstance(reply, list) else [reply]
        self.sleep, self.calls = sleep, []

    def __call__(self, model_key, messages, max_tokens, **kw):
        self.calls.append((model_key, messages, max_tokens, kw))
        timeout = kw.get("timeout")
        if self.sleep and timeout is not None and self.sleep > timeout:
            time.sleep(timeout)
            raise server.DeadlineExceeded(timeout)
        reply = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        return reply, {"prompt_tokens": 70, "completion_tokens": 30}, 12, "stop"


@contextlib.contextmanager
def scripted(reply="NONE", sleep=0.0):
    model, real = ScriptedModel(reply, sleep), server._chat
    server._chat = model
    try:
        yield model
    finally:
        server._chat = real


def tm_a2_locate_answers_verified_ranges_and_records_them():
    """TM-A2 (FR-1..FR-4, FR-6): shape, prompt, budget, row, avoided tokens, cites."""
    with isolated() as home:
        a = write(os.path.join(home, "repo", "a.py"), 40)
        b = write(os.path.join(home, "repo", "b.py"), 200)
        reply = (f"{a}:10-14 — the parser\nb.py:100-130 config loader\n"
                 "/other/x.py:1-3 not fed\n" f"{a}:200-210 past the end")
        with scripted(reply) as model:
            out = server.locate(paths=[a, b], question="where is the config parsed?")
        (row,) = rows()
        records = gj.tail_records(server.LEDGER_DIR)
    body = sig.strip_footer(out)
    lines = body.split("\n")
    assert lines[0].startswith("2 ranges in 2 files"), lines[0]
    assert lines[1:3] == [f"{shown(a)}:8-16  the parser",
                          f"{shown(b)}:98-132  config loader"], lines
    assert lines[3] == "(2 cited ranges dropped: not in the lines read)", lines
    assert sig.parse_footer(out) == row["call_id"], "the footer joins the row"
    key, messages, max_tokens, kw = model.calls[0]
    assert (key, max_tokens, kw.get("timeout")) == ("fast", 300, 60), (key, max_tokens, kw)
    assert messages[0]["content"] == loc.system_prompt(8), messages[0]
    assert "where is the config parsed?" in messages[1]["content"]
    assert (row["tool"], row["ok"], row["returned_chars"]) == ("locate", True, len(body)), row
    assert row["source_bytes"] > 240 * 60, row
    ranges = (16 - 8 + 1 + 132 - 98 + 1) * 60          # the located lines, newlines included
    assert row["est_claude_tokens_avoided"] == (row["source_bytes"] - ranges - len(body)) // 4, \
        (row, ranges)
    cites = [(r["p"], r["a"], r["b"]) for r in records if r["k"] == gj.CITE]
    assert cites == [(a, 8, 16), (b, 98, 132)], records


def ec_a18_none_is_nothing_located_and_no_cite():
    """EC-A18 / FR-5."""
    with isolated() as home:
        a = write(os.path.join(home, "repo", "a.py"), 40)
        with scripted("NONE"):
            out = server.locate(paths=[a], question="where is the moon?")
        (row,) = rows()
        records = gj.tail_records(server.LEDGER_DIR)
    assert sig.strip_footer(out).startswith("nothing located in 1 file"), out
    assert row["ok"] is True and records == [], (row, records)


def ec_a17_a_blown_budget_fails_loud_and_grants_the_paths():
    """EC-A17 / FR-4 / FR-7: the error names the budget; the finisher grants the paths."""
    with isolated(IGORLM_LOCATE_BUDGET_S="0.3") as home:
        a = write(os.path.join(home, "repo", "a.py"), 40)
        with scripted("unused", sleep=2.0):
            t0 = time.monotonic()
            out = server.locate(paths=[a], question="where?")
            took = time.monotonic() - t0
        (row,) = rows()
        records = gj.tail_records(server.LEDGER_DIR)
    assert out.startswith("IGORLM ERROR: locate exceeded its 0.3 s budget"), out
    assert took < 1.5, took
    assert (row["ok"], row["kind"]) == (False, "DeadlineExceeded"), row
    assert [(r["k"], r["p"]) for r in records] == [(gj.GRANT, a)], records


def ec_a16_the_input_cap_is_loud_and_bounds_the_ranges():
    """EC-A16: a file over the cap is cut with digest's loud note; a range past the shown
    part is dropped."""
    with isolated(IGORLM_LOCATE_MAX_INPUT="3000") as home:
        a = write(os.path.join(home, "repo", "a.py"), 200)
        with scripted(f"{a}:5-8 early\n{a}:150-160 late") as model:
            out = server.locate(paths=[a], question="where?")
    body = sig.strip_footer(out)
    assert "INPUT TRUNCATED" in body and "PARTIAL" in body, body
    assert f"{shown(a)}:3-10  early" in body and "1 cited range dropped" in body, body
    assert len(model.calls[0][1][1]["content"]) < 3500, len(model.calls[0][1][1]["content"])


def t_a4_max_hits_relative_paths_and_the_schema():
    """FR-3 cap through the tool; relative paths refused under http; the schema."""
    with isolated() as home:
        a = write(os.path.join(home, "repo", "a.py"), 400)
        reply = "\n".join(f"{a}:{20 * i + 1}-{20 * i + 3} r{i}" for i in range(12))
        with scripted(reply):
            body = sig.strip_footer(server.locate(paths=[a], question="q", max_hits=3))
        assert body.split("\n")[0].startswith("3 ranges in 1 file"), body
        assert len(body.split("\n")) == 4, body
        server._TRANSPORT = "http"
        with scripted("NONE") as model:
            out = server.locate(paths=["repo/a.py"], question="q")
        assert out.startswith("IGORLM ERROR: relative path") and not model.calls, out
    tools = {t.name: t for t in asyncio.run(server.server.list_tools())}
    props = tools["locate"].input_schema["properties"]
    assert sorted(props) == ["excerpt", "max_hits", "paths", "question"], props
    assert props["max_hits"].get("default") == 8, props["max_hits"]
    assert props["excerpt"] == {"default": False, "title": "Excerpt", "type": "boolean"}, \
        props["excerpt"]
    assert getattr(server.locate, "__igorlm_tracked__", False), "locate runs inside _tracked"


def t_a6b_the_finisher_grants_paths_or_a_clew_repo_root():
    """FR-7 (pure): which paths a failed call unblocks. Absolute paths and glob roots;
    relative ones are skipped; a clew target grants its repo root."""
    with tempfile.TemporaryDirectory() as d:
        repo = os.path.realpath(os.path.join(d, "repo"))
        os.makedirs(os.path.join(repo, ".git"))
        os.makedirs(os.path.join(repo, "src", "deep"))
        got = server._grant_targets({"paths": [os.path.join(repo, "src", "*.c"), "rel/x.c"]})
        assert got == [os.path.join(repo, "src")], got
        got = server._grant_targets({"target": os.path.join(repo, "src", "deep")})
        assert got == [repo], got
        assert server._grant_targets({"script": "ls"}) == []


def it_a2_locate_then_the_read_gate_allows_the_cited_range_only():
    """IT-A2 (TM-A1 + TM-A2): a scripted locate journals its cites in the state dir the gate
    reads; the gate subprocess allows a 145-line Read of the cited range and denies an
    uncited one."""
    import gate_stubs                           # TM-A1
    sock, daemon = gate_stubs.start_stub_daemon()
    httpd, balancer = gate_stubs.start_stub_balancer()
    hook = gate_stubs.hook_argv("read")         # the Read hook as settings.json registers it
    try:
        with isolated() as home:
            big = write(os.path.join(home, "repo", "big.c"), 1000)
            with scripted(f"{big}:100-240 the block"):
                server.locate(paths=[big], question="where is the block?")
            env = gate_stubs.home_env(home, IGORLM_DAEMON_PORT=str(daemon),
                                      IGORLM_BALANCER_PORT=str(balancer))

            def gate(offset, limit):
                data = json.dumps({"session_id": "it", "tool_input": {
                    "file_path": big, "offset": offset, "limit": limit}})
                return subprocess.run(hook, input=data, capture_output=True, text=True,
                                      env=env, timeout=20).stdout
            assert gate(98, 145) == "", "the cited range passes"
            assert '"deny"' in gate(400, 150), "an uncited range is denied"
    finally:
        httpd.shutdown()
        sock.close()


def write_lines(path, lines, age_s=3600):
    """A real file of `lines`, aged so no gate treats it as freshly modified."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write("".join(line + "\n" for line in lines))
    old = time.time() - age_s
    os.utime(path, (old, old))
    return os.path.realpath(path)


def haystack(n_lines=3_000, needle_at=2_900, width=50):
    """A ~150 KB file whose only `frobnicate_widget` is the definition on `needle_at`."""
    lines = [f"{i:05d} " + "x" * (width - 6) for i in range(1, n_lines + 1)]
    lines[needle_at - 1] = "def frobnicate_widget(config):"
    return lines


def fed_content(model, call=0):
    """What the model was fed on its `call`-th completion: the user message before the
    question."""
    return model.calls[call][1][1]["content"].split("\n\nQUESTION: ")[0]


QUESTION = "where is frobnicate_widget defined?"


def t_1_5_a_large_input_is_narrowed_to_keyword_windows():
    """T-1.5 / RT-1.1 (FR-1.2, FR-1.4, FR-1.6): a 150 KB file and a question naming one
    identifier: the model is fed under 40,000 chars holding that line under its TRUE number,
    the range is still located and verified, and the row records the narrowing."""
    with isolated() as home:
        lines = haystack()
        a = write_lines(os.path.join(home, "repo", "big.py"), lines)
        with scripted(f"{a}:2900-2903 frobnicate_widget definition") as model:
            out = server.locate(paths=[a], question=QUESTION)
        (row,) = rows()
    fed = fed_content(model)
    assert len(fed) < 40_000 and len(model.calls) == 1, (len(fed), len(model.calls))
    assert "2900\tdef frobnicate_widget(config):" in fed, "the line keeps its true number"
    assert fed.startswith(f"=== FILE: {a} (lines shown: 2870-2930 of 3000) ==="), fed[:120]
    body = sig.strip_footer(out)
    assert f"{shown(a)}:2898-2905  frobnicate_widget definition" in body, body
    assert "narrowed to 1 keyword window" in body, body
    assert (row["narrow"], row["windows"], row["excerpt"]) == ("hit", 1, False), row
    assert row["source_bytes"] == row["narrow_chars"] == len(fed), row
    assert row["full_chars"] > 150_000, row
    ranges = sum(len(lines[n - 1]) + 1 for n in range(2898, 2906))
    assert row["est_claude_tokens_avoided"] == (row["source_bytes"] - ranges - len(body)) // 4


def t_1_6_excerpt_returns_the_files_own_lines_and_counts_them_once():
    """T-1.6 (FR-1.5, FR-1.6): excerpt=True appends the located lines verbatim from the file
    (not the model's words), at most 40; the row says excerpt, how many chars it added and
    which lines; avoided subtracts only the lines left to Read; the cites are journaled as
    without it."""
    with isolated() as home:
        src = [f"value_{i} = compute({i})  # line {i}" for i in range(1, 201)]
        a = write_lines(os.path.join(home, "repo", "a.py"), src)
        with scripted(f"{a}:50-52 the values\n{a}:120-180 a wide block") as model:
            out = server.locate(paths=[a], question="where are the values?", excerpt=True)
        (row,) = rows()
        records = gj.tail_records(server.LEDGER_DIR)
    body = sig.strip_footer(out)
    gutter = [r for r in body.split("\n") if r[:1].isdigit() and "\t" in r]
    assert len(gutter) == 40 and gutter[0] == f"48\t{src[47]}", gutter[:2]
    assert all(r.split("\t", 1)[1] == src[int(r.split("\t")[0]) - 1] for r in gutter)
    assert "excerpt" not in fed_content(model), "the model never sees the excerpt"
    assert (row["excerpt"], row["narrow"]) == (True, "off"), row
    assert row["excerpted"] == [[a, 48, 54], [a, 118, 150]], row["excerpted"]
    assert row["excerpt_chars"] == len(body) - len(sig.answer_body(body)), row
    unread = sum(len(src[n - 1]) + 1 for n in range(151, 183))
    assert row["est_claude_tokens_avoided"] == (row["source_bytes"] - unread - len(body)) // 4
    assert [(r["p"], r["a"], r["b"]) for r in records if r["k"] == gj.CITE] == \
        [(a, 48, 54), (a, 118, 182)], records


def ec_1_3_a_narrowed_pass_that_verifies_nothing_is_retried_whole():
    """EC-1.3 (FR-1.3): NONE over the windows -> one more call on the whole file, the row
    says `retry` and adds up both calls' tokens."""
    with isolated() as home:
        a = write_lines(os.path.join(home, "repo", "big.py"), haystack())
        with scripted(["NONE", f"{a}:10-12 found on the whole file"]) as model:
            out = server.locate(paths=[a], question=QUESTION)
        (row,) = rows()
    assert len(model.calls) == 2, len(model.calls)
    assert len(fed_content(model, 0)) < 40_000 < len(fed_content(model, 1)), "whole retry"
    body = sig.strip_footer(out)
    assert f"{shown(a)}:8-14  found on the whole file" in body, body
    assert "retried on the whole" in body, body
    assert (row["narrow"], row["prompt_tokens"], row["completion_tokens"]) == ("retry", 140, 60)
    assert row["source_bytes"] == row["full_chars"] > 150_000 and row["narrow_chars"] < 40_000


def ec_1_4_a_cap_hit_on_the_retry_is_loud():
    """EC-1.4: the 200 KB cap (here 20,000) bounds the retry, with digest's loud note."""
    with isolated(IGORLM_LOCATE_NARROW_CHARS="5000", IGORLM_LOCATE_MAX_INPUT="20000") as home:
        a = write_lines(os.path.join(home, "repo", "big.py"), haystack())
        with scripted(["NONE", f"{a}:3-5 early"]) as model:
            out = server.locate(paths=[a], question=QUESTION)
        (row,) = rows()
    assert len(fed_content(model, 0)) <= 5_000 and len(fed_content(model, 1)) <= 20_000
    body = sig.strip_footer(out)
    assert "INPUT TRUNCATED" in body and "PARTIAL" in body, body
    assert f"{shown(a)}:1-7  early" in body, body
    assert row["narrow"] == "retry" and "TRUNCATED" in row["flags"], row


def ec_1_5_no_retry_without_budget_left_and_the_knob_turns_narrowing_off():
    """EC-1.5 (FR-1.3): with less than the retry's minimum left, the narrowed answer stands
    and says why; IGORLM_LOCATE_NARROW_CHARS=0 feeds the whole file as before."""
    with isolated(IGORLM_LOCATE_BUDGET_S="5") as home:
        a = write_lines(os.path.join(home, "repo", "big.py"), haystack())
        with scripted("NONE") as model:
            out = server.locate(paths=[a], question=QUESTION)
        (row,) = rows()
    assert len(model.calls) == 1 and row["narrow"] == "hit", (model.calls, row)
    body = sig.strip_footer(out)
    assert "nothing located" in body and "too little for a whole-file retry" in body, body
    with isolated(IGORLM_LOCATE_NARROW_CHARS="0") as home:
        a = write_lines(os.path.join(home, "repo", "big.py"), haystack())
        with scripted("NONE") as model:
            server.locate(paths=[a], question=QUESTION)
        (row,) = rows()
    assert len(fed_content(model)) > 150_000 and row["narrow"] == "off", row
    assert (row["narrow_chars"], row["windows"], row["full_chars"]) == (0, 0, row["source_bytes"])


def t_1_5b_a_small_input_keeps_todays_path_and_says_off():
    """FR-1.3 / NFR-G5: under 40,000 chars the feed is today's whole-file gather, byte for
    byte, and the row carries every new field with its `off` value."""
    with isolated() as home:
        a = write(os.path.join(home, "repo", "a.py"), 200)
        with scripted(f"{a}:10-12 x") as model:
            server.locate(paths=[a], question="where is frobnicate_widget?")
        (row,) = rows()
        content, total, _, _ = server._gather([a], True, 200 * 1024,   # Task 3.4: key
                                              model_key=None)            # beside a budget
    assert fed_content(model) == content, "the whole-file feed, unchanged"
    assert {k: row[k] for k in ("narrow", "narrow_chars", "full_chars", "windows", "excerpt",
                                "excerpt_chars", "excerpted")} == {
        "narrow": "off", "narrow_chars": 0, "full_chars": total, "windows": 0,
        "excerpt": False, "excerpt_chars": 0, "excerpted": []}, row


def rtm_01_locate_and_digest_answer_over_a_directory():
    """RTM-01 (bug_locate_directory_paths; the scripted model APPROVED by the user
    2026-11-25): a bare directory reaches the model. locate verifies a range in dir/sub/b.py
    on the whole-file feed and on the narrowed one; digest answers and its evidence quotes a
    cited line of a file below the directory. No clew is on PATH (clew stays optional)."""
    with tempfile.TemporaryDirectory() as bare, isolated(IGORLM_EVIDENCE_HOLDOUT="0",
                                                          PATH=bare) as home:
        # One spelling of the directory for the tool and for the paths compared with what it
        # fed: write_lines gives the real path, and a hosted Windows runner's temp folder is
        # spelled by its short name (RUNNER~1 for runneradmin), which the real path is not.
        d = os.path.join(os.path.realpath(home), "repo")
        write_lines(os.path.join(d, "a.py"), ["def alpha():", "    return 1"])
        b = write_lines(os.path.join(d, "sub", "b.py"), ["def beta():", "    return 2"])
        with scripted(f"{b}:1-2 beta") as model:
            whole = sig.strip_footer(server.locate(paths=[d], question="where is beta?"))
        whole_fed = fed_content(model)
        big = write_lines(os.path.join(d, "sub", "big.py"), haystack())
        with scripted(f"{big}:2900-2903 frobnicate_widget definition") as model:
            narrowed = sig.strip_footer(server.locate(paths=[d], question=QUESTION))
        narrowed_fed = fed_content(model)
        with scripted(f"beta returns 2 ({b}:1-2).") as model:
            digested = server.digest(paths=[d], question="what does beta return?")
    assert f"=== FILE: {b} ===" in whole_fed and "def beta():" in whole_fed, whole_fed
    assert f"{shown(b)}:1-" in whole and "beta" in whole, whole
    assert len(narrowed_fed) < 40_000 and "def frobnicate_widget" in narrowed_fed
    assert f"{shown(big)}:2898-2905" in narrowed and "narrowed to" in narrowed, narrowed
    assert not digested.startswith("IGORLM ERROR"), digested
    assert "beta returns 2" in digested and "def beta():" in digested, digested


TESTS = [tm_a2_locate_answers_verified_ranges_and_records_them,
         rtm_01_locate_and_digest_answer_over_a_directory,
         t_1_5_a_large_input_is_narrowed_to_keyword_windows,
         t_1_6_excerpt_returns_the_files_own_lines_and_counts_them_once,
         ec_1_3_a_narrowed_pass_that_verifies_nothing_is_retried_whole,
         ec_1_4_a_cap_hit_on_the_retry_is_loud,
         ec_1_5_no_retry_without_budget_left_and_the_knob_turns_narrowing_off,
         t_1_5b_a_small_input_keeps_todays_path_and_says_off,
         ec_a18_none_is_nothing_located_and_no_cite,
         ec_a17_a_blown_budget_fails_loud_and_grants_the_paths,
         ec_a16_the_input_cap_is_loud_and_bounds_the_ranges,
         t_a4_max_hits_relative_paths_and_the_schema,
         t_a6b_the_finisher_grants_paths_or_a_clew_repo_root,
         it_a2_locate_then_the_read_gate_allows_the_cited_range_only]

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
