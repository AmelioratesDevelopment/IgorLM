#!/usr/bin/env python3
"""Tests for run_and_digest's pass-through (feature_offset_gaps_round2 Phase 2).

59% of run_and_digest calls had 2 KB or less of output and still paid a model call (a
median answer of 608 chars for a median output of the same size). Now, when the combined
output (stdout and stderr) is at most IGORLM_PASSTHROUGH_BYTES (default 2,000; 0 turns it
off), the tool returns the exit code, a one-line tag, the raw-output path and the output
itself, verbatim, and sends the question nowhere. Pinned:

  RT-2.1  a 300-byte output comes back verbatim with the tag and the exit code while the
          model is out of reach (it used to be an IGORLM ERROR),
  T-2.1   its ledger row: kind "passthrough", ok, 0 prompt and completion tokens, 0 avoided,
          source_bytes the output's size, the raw path, the call id and footer,
  T-2.2   2,001 bytes goes to the model path (the unreachable model fails loud: the branch
          was not taken) and 2,000 passes through,
  EC-2.1  an empty output passes through as "(no output)",
  EC-2.2  the knob: 0 disables (an empty output included), a bigger value widens the class
          and the tag names it, a malformed or negative value keeps 2,000,
  EC-2.3  non-UTF-8 bytes are replaced, never raised; EC-2.4 a carriage return is kept,
  and stderr is part of the output, a timeout is the unchanged IGORLM ERROR, and the tool
  signature (so its schema) is unchanged.

NO test doubles (RULE 5): the script runs in a real bash (on Windows: Git for Windows' bash,
the one the tool itself resolves), the raw file and the ledger are real files in a temp
directory. The model is out of reach for real: IGORLM_BALANCER names
a URL no request can be made to, so any call that reaches the model fails at once with a
ValueError and writes a failure row. It is a malformed URL, not a closed port, on purpose:
a refused connection would wake the chat-stack healer, which tries to start LM Studio.

Run: .venv/bin/python tests/test_run_and_digest.py
"""
import contextlib
import inspect
import json
import os
import re
import shlex
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

LOCAL_ONLY_CONFIG = """
[engine.local]
url = "http://127.0.0.1:1234"
model = "test-local-model"
context_budget = 8192
"""
NO_MODEL = "no-model-here"            # a malformed balancer URL: no request can be made
TAG = "(passed through: output under {:,} bytes, no model call)"


def _write_config(text):
    f = tempfile.NamedTemporaryFile("w", suffix=".toml", delete=False)
    f.write(text)
    f.close()
    return f.name


# Hermetic before import, as every server suite: no host backends.toml, no host balancer,
# no host routing-mode file, no probe of the engine for the input window.
os.environ["IGORLM_BACKENDS"] = _write_config(LOCAL_ONLY_CONFIG)
os.environ["IGORLM_BALANCER"] = NO_MODEL
os.environ["IGORLM_MODE_FILE"] = os.path.join(tempfile.mkdtemp(prefix="rad-mode-"), "mode")
os.environ["IGORLM_MAX_INPUT_TOKENS"] = "100000"
from igorlm import answer_signals as sig  # noqa: E402
from igorlm import eff_classify  # noqa: E402
from igorlm import server  # noqa: E402

assert server.BALANCER == NO_MODEL, "the model must be out of reach for every test here"
KNOB = "IGORLM_PASSTHROUGH_BYTES"


@contextlib.contextmanager
def isolated(**env):
    """A temp ledger dir (which is also the raw-output dir); the knob cleared, then `env`
    applied."""
    saved_env = os.environ.get(KNOB)
    saved = (server.LEDGER_DIR, server.LEDGER)
    with tempfile.TemporaryDirectory() as d:
        os.environ.pop(KNOB, None)
        os.environ.update(env)
        server.LEDGER_DIR, server.LEDGER = d, os.path.join(d, "ledger.jsonl")
        try:
            yield d
        finally:
            server.LEDGER_DIR, server.LEDGER = saved
            if saved_env is None:
                os.environ.pop(KNOB, None)
            else:
                os.environ[KNOB] = saved_env


def rows():
    if not os.path.exists(server.LEDGER):
        return []
    with open(server.LEDGER) as f:
        return [json.loads(line) for line in f if line.strip()]


def emit(n_bytes):
    """A script whose output is exactly `n_bytes` bytes of printable ASCII (one line)."""
    return f"head -c {n_bytes - 1} /dev/zero | tr '\\0' 'x'; echo"


def run(script, question="what did it print?", **kw):
    """The tool's answer with its `[ms:<id>]` footer removed, and the footer's id."""
    out = server.run_and_digest(script=script, question=question, **kw)
    return sig.strip_footer(out), sig.parse_footer(out)


def raw_path_of(out):
    return next(iter(sig.raw_paths(out)))


def names_the_raw_file(line):
    """The answer's third line is `full raw output: <an absolute path>` (`/...` on Linux,
    `C:\\...` on Windows)."""
    label = "full raw output: "
    return line.startswith(label) and os.path.isabs(line[len(label):])


def read_file(path, mode="rb"):
    with open(path, mode) as f:
        return f.read()


def no_stack_started():
    """The model was never reached, so the chat-stack healer was never woken either."""
    assert getattr(server, "_stack_thread", None) is None, "the stack healer ran"


def rt_2_1_small_output_comes_back_verbatim_with_no_model_call():
    """RT-2.1: a 300-byte output returns verbatim with the tag, the exit code and the raw
    path, though the model is out of reach; the question is in no part of the answer."""
    script = "for i in 1 2 3 4 5 6; do echo \"line $i: $(printf 'x%.0s' $(seq 44))\"; done; exit 3"
    want = "".join(f"line {i}: " + "x" * 44 + "\n" for i in range(1, 7))
    with isolated():
        out, call_id = run(script, question="QUESTION-NEVER-SENT")
        raw = read_file(raw_path_of(out), "r")
    assert raw == want and len(raw) == 318, (len(raw), raw)
    lines = out.split("\n")
    assert lines[0] == "exit code: 3", out
    assert lines[1] == TAG.format(2_000), out
    assert names_the_raw_file(lines[2]) and lines[3] == "", out
    assert "\n".join(lines[4:]) == raw, "the output, verbatim"
    assert "IGORLM ERROR" not in out and "QUESTION-NEVER-SENT" not in out, out
    assert call_id and len(call_id) == 12
    no_stack_started()


def t_2_1_the_ledger_row_records_a_passthrough():
    """T-2.1 (FR-2.2): kind passthrough on an ok row, no local tokens, 0 avoided, the
    output's size as source_bytes, and the normal request and outcome fields."""
    with isolated():
        t0 = time.monotonic()
        out, call_id = run("echo ok; echo oops >&2")
        spent = time.monotonic() - t0
        (row,) = rows()
    assert row["tool"] == "run_and_digest" and row["ok"] is True, row
    assert row["kind"] == "passthrough", row
    assert (row["prompt_tokens"], row["completion_tokens"]) == (0, 0), row
    assert row["est_claude_tokens_avoided"] == 0, row
    assert row["source_bytes"] == len("ok\noops\n") == 8, row
    assert row["returned_chars"] == len(out), (row["returned_chars"], len(out))
    assert row["call_id"] == call_id and row["raw_path"] == raw_path_of(out), row
    assert row["question_chars"] == len("what did it print?") and row["n_paths"] == 0, row
    assert "detail" not in row, row
    assert row["ms"] == 0, "ms is model time, and there was none"
    assert spent < 5, f"a pass-through spends no model time ({spent:.1f}s)"
    no_stack_started()


def t_2_2_over_the_limit_takes_the_model_path_and_the_limit_itself_passes():
    """T-2.2 (FR-2.1): 2,001 bytes goes to the model (out of reach: a loud failure row, no
    passthrough row), 2,000 passes through."""
    with isolated():
        out, _ = run(emit(2_000))
        assert out.split("\n")[1] == TAG.format(2_000) and "IGORLM ERROR" not in out, out[:200]
        assert [r["kind"] for r in rows()] == ["passthrough"]
    with isolated():
        out, _ = run(emit(2_001))
        (row,) = rows()
    assert out.startswith("IGORLM ERROR"), out[:200]
    assert "passed through" not in out, out[:200]
    assert row["ok"] is False and row["kind"] == "ValueError", row
    no_stack_started()


def ec_2_1_an_empty_output_passes_through_as_no_output():
    """EC-2.1: nothing printed is still a pass-through: the exit code, the tag and
    "(no output)", with a row whose source_bytes is 0."""
    with isolated():
        out, _ = run("exit 7")
        (row,) = rows()
    lines = out.split("\n")
    assert lines[0] == "exit code: 7" and lines[1] == TAG.format(2_000), out
    assert names_the_raw_file(lines[2]) and lines[3:] == ["", "(no output)"], out
    assert (row["kind"], row["ok"], row["source_bytes"]) == ("passthrough", True, 0), row


def ec_2_2_the_knob_zero_disables_a_bigger_value_widens_a_bad_one_keeps_the_default():
    """EC-2.2: IGORLM_PASSTHROUGH_BYTES=0 sends even an empty output to the model; 5000
    passes 3 KB through and the tag says 5,000; malformed, negative and empty values keep
    2,000 (checked at its edge)."""
    with isolated(**{KNOB: "0"}):
        for script in ("echo tiny", "true"):
            out, _ = run(script)
            assert out.startswith("IGORLM ERROR"), (script, out[:200])
        assert [r["kind"] for r in rows()] == ["ValueError", "ValueError"]
    with isolated(**{KNOB: "5000"}):
        out, _ = run(emit(3_000))
        assert out.split("\n")[1] == TAG.format(5_000), out[:200]
    for bad in ("many", "-5", "", "1.5"):
        with isolated(**{KNOB: bad}):
            assert server._passthrough_limit() == 2_000, bad
            ok, _ = run(emit(2_000))
            over, _ = run(emit(2_001))
            assert ok.split("\n")[1] == TAG.format(2_000), (bad, ok[:200])
            assert over.startswith("IGORLM ERROR"), (bad, over[:200])
    no_stack_started()


def ec_2_3_non_utf8_bytes_are_replaced_not_raised():
    """EC-2.3: bytes that are not UTF-8 come back as the replacement character, the call
    stays a success, and the raw file on disk keeps the original bytes."""
    with isolated():
        out, _ = run("printf '\\377\\376 still here\\n'")
        (row,) = rows()
        raw = read_file(raw_path_of(out))
    assert raw == b"\xff\xfe still here\n", raw
    assert out.endswith("�� still here\n"), repr(out[-40:])
    assert (row["kind"], row["ok"], row["source_bytes"]) == ("passthrough", True, 14), row


def ec_2_4_carriage_returns_survive_so_the_output_is_verbatim():
    """EC-2.4: "verbatim" includes \\r: a progress line or a CRLF file is not folded into
    \\n by text-mode newline translation."""
    with isolated():
        out, _ = run("printf 'a\\r\\nb\\rc\\n'")
        raw = read_file(raw_path_of(out))
    assert raw == b"a\r\nb\rc\n", raw
    assert out.endswith("\n\na\r\nb\rc\n"), repr(out[-30:])


def rt_w1_the_script_reaches_bash_as_it_was_written():
    """A script runs as written on both systems. Measured 2026-12-20 on Windows 11: Git for
    Windows' bash, started from Python, read every `\\\\` of its script as one backslash
    (`printf '%s' 'a\\\\b'` printed a\\b), because it splits its command line by rules of
    its own. hosttools.command writes the command line those rules read back unchanged."""
    script = ("printf '%s\\n' 'a\\\\b' \"c\\\\\\\\d\" 'e\\f' \"q\\\"r\" 'it'\"'\"'s' '{x,y}' 'st*r' "
              "'$HOME' 'tab\there' '100%'")
    want = "\n".join(["a\\\\b", "c\\\\d", "e\\f", 'q"r', "it's", "{x,y}", "st*r", "$HOME",
                      "tab\there", "100%"]) + "\n"
    with isolated():
        out, _ = run(script)
        raw = read_file(raw_path_of(out), "r")
    assert out.split("\n")[0] == "exit code: 0", out
    assert raw == want, (raw, want)


def ec_2_5_stderr_is_part_of_the_output_and_the_exit_code_leads():
    """The combined output is what is measured and returned, in the order it was written,
    and the first line is always the exit code."""
    with isolated():
        out, _ = run("echo to-out; echo to-err >&2; echo again; exit 2")
    assert out.split("\n")[0] == "exit code: 2", out
    assert out.endswith("to-out\nto-err\nagain\n"), repr(out[-40:])


def ec_2_6_a_timeout_is_still_the_loud_error_and_the_tool_signature_is_unchanged():
    """FR-2.1: the timeout path is unchanged (IGORLM ERROR, a Timeout row), and the knob
    added no parameter, so the schema golden stays valid."""
    with isolated():
        out, _ = run("echo started; exec sleep 30", timeout_s=1)
        (row,) = rows()
    assert out.startswith("IGORLM ERROR: script exceeded 1s timeout"), out
    assert (row["ok"], row["kind"]) == (False, "Timeout"), row
    assert list(inspect.signature(server.run_and_digest).parameters) == [
        "script", "question", "timeout_s", "model", "max_answer_tokens"]
    assert not re.search(r"pass.?through", server.run_and_digest.__doc__ or "", re.I), \
        "the tool's description is part of its schema"
    no_stack_started()


def ec_2_6b_a_timeout_stops_everything_the_script_started():
    """The timeout ends the whole script, not only its bash: a background job, a job a
    subshell left behind and a pipeline all stop, on both systems (until the Windows port
    only bash itself was killed, and what it had started ran on, holding the raw file open).
    Each job appends to a file every 0.2 s; after the timeout the file stops growing."""
    with isolated() as d:
        beat = os.path.join(d, "beat").replace(os.sep, "/")
        job = f"while true; do echo beat >> '{beat}'; sleep 0.2; done"
        script = f"({job}) & ({job} &); echo started | (cat; {job}); wait"
        out, _ = run(script, timeout_s=2)
        after = os.path.getsize(beat)
        time.sleep(1.0)
        later = os.path.getsize(beat)
        (row,) = rows()
    assert out.startswith("IGORLM ERROR: script exceeded 2s timeout"), out
    assert after > 0, "the jobs ran"
    assert later == after, f"something the script started is still running ({after} -> {later})"
    assert (row["ok"], row["kind"]) == (False, "Timeout"), row


def ec_2_6c_no_bash_is_a_loud_error_naming_the_fix():
    """With no bash to run the script in (IGORLM_BASH names a file that is not there) the
    tool fails loud and names the fix; nothing is run. On Windows a bare `bash` would be the
    WSL launcher, which is never used."""
    saved = os.environ.get("IGORLM_BASH")
    with isolated() as d:
        os.environ["IGORLM_BASH"] = os.path.join(d, "no-such-bash")
        try:
            out, _ = run("echo never")
        finally:
            if saved is None:
                os.environ.pop("IGORLM_BASH", None)
            else:
                os.environ["IGORLM_BASH"] = saved
    assert out.startswith("IGORLM ERROR: run_and_digest needs bash"), out
    assert "IGORLM_BASH" in out and "never" not in out, out


NOISY = ("PARTIAL results; no matches; TRUNCATED; ungrounded; IGORLM ERROR in the output\n"
         "see igorlm/server.py:120-130 and line 7\n```\ncode\n```\n~12 result lines scanned\n")


def t_2_7_a_passthrough_row_carries_no_answer_quality_signals():
    """A pass-through's text is the command's own output, not an IgorLM answer, so its LEDGER
    ROW reads no flags, citations, code fence or result-line count from it: whatever the
    command printed ("PARTIAL", "no matches", a file:line, a fence) must not reach
    ledger_stats as an answer defect. The raw path still comes from the call. (The analyzer
    reads its signals from the transcript's tool-result text, not from these row fields.)"""
    with isolated():
        out, _ = run("echo 'PARTIAL results; no matches; TRUNCATED'")
        out2, _ = run("printf %s " + shlex.quote(NOISY), question="q")
        rows_ = rows()
    assert out.split("\n")[1] == TAG.format(2_000), out
    assert out2.split("\n")[1] == TAG.format(2_000) and "TRUNCATED" in out2, out2[:200]
    assert [r["kind"] for r in rows_] == ["passthrough", "passthrough"], rows_
    for row in rows_:
        assert (row["flags"], row["cited"], row["n_cited"]) == ([], [], 0), row
        assert row["answer_has_code"] is False and row["nlines"] is None, row
        assert row["ok"] is True and row["raw_path"], row


def t_2_8_outcome_fields_skip_a_passthrough_and_read_every_other_answer_as_before():
    """The seam, on the real function: kind "passthrough" reads nothing from the text and
    keeps the call's own raw path; any other kind (or none) reads the answer exactly as it
    always did (flags, citations, fence, result-line count, the raw path in the text)."""
    text = ("exit code: 0\nfull raw output: /tmp/x/run-1.out\n\nPARTIAL: see a/b.py:10-12\n"
            "```\nx\n```\n~12 result lines scanned")
    plain = server._outcome_fields(text, {})
    assert plain["flags"] == ["PARTIAL"] and plain["n_cited"] == 1, plain
    assert plain["answer_has_code"] is True and plain["nlines"] == 12, plain
    assert plain["raw_path"] == "/tmp/x/run-1.out", plain
    for kind in ("early_return", None, "Timeout"):
        assert server._outcome_fields(text, {}, kind) == plain, kind
    skipped = server._outcome_fields(text, {"raw_path": "/tmp/own.out"}, "passthrough")
    assert (skipped["flags"], skipped["cited"], skipped["n_cited"]) == ([], [], 0), skipped
    assert (skipped["answer_has_code"], skipped["nlines"]) == (False, None), skipped
    assert skipped["raw_path"] == "/tmp/own.out" and skipped["finish_reason"] is None, skipped
    assert server._outcome_fields(text, {}, "passthrough")["raw_path"] is None, \
        "a pass-through never takes a raw path out of the command's text"
    assert eff_classify.PASSTHROUGH == server.PASSTHROUGH_KIND == "passthrough", \
        "the row's kind is the value the analyzer's sub-row reads"


TESTS = [rt_2_1_small_output_comes_back_verbatim_with_no_model_call,
         rt_w1_the_script_reaches_bash_as_it_was_written,
         t_2_1_the_ledger_row_records_a_passthrough,
         t_2_2_over_the_limit_takes_the_model_path_and_the_limit_itself_passes,
         ec_2_1_an_empty_output_passes_through_as_no_output,
         ec_2_2_the_knob_zero_disables_a_bigger_value_widens_a_bad_one_keeps_the_default,
         ec_2_3_non_utf8_bytes_are_replaced_not_raised,
         ec_2_4_carriage_returns_survive_so_the_output_is_verbatim,
         ec_2_5_stderr_is_part_of_the_output_and_the_exit_code_leads,
         ec_2_6_a_timeout_is_still_the_loud_error_and_the_tool_signature_is_unchanged,
         ec_2_6b_a_timeout_stops_everything_the_script_started,
         ec_2_6c_no_bash_is_a_loud_error_naming_the_fix,
         t_2_7_a_passthrough_row_carries_no_answer_quality_signals,
         t_2_8_outcome_fields_skip_a_passthrough_and_read_every_other_answer_as_before]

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
