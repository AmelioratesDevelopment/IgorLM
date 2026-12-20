#!/usr/bin/env python3
"""Tests for igorlm/context_fit.py (bug_search_context_overflow, Phase 1).

Every input budget converts tokens to chars at a fixed 3.3 chars/token, and dense input (ripgrep
output with its repeated path prefixes ran at 2.59-2.77) overflowed the engine's window: two
`search` calls on 2026-10-14 sent 185,919 and 198,750 tokens into a 172,032-token window and
failed with a generic error. The engine is the only token oracle, so the fix reads ITS counts
from the overflow 400 and refits the input by the measured ratio. Pinned here, stdlib only:

  * parse_overflow reads both counts from every wording the stack relays (the balancer's
    500-char relay of LM Studio's body, a bare llama-server body, the fields alone), also cut
    at 300 and 500 chars, and from nothing else: the balancer's own 400s and its 413, an empty
    body and invalid UTF-8 give None (T-01, FR-1, NFR-3),
  * refit_chars to the integer on both real failures, with its reserve rules and every
    "no smaller refit exists" case (T-02, FR-2, FR-4),
  * the refit note and the overflow error raise the flags the analyzer reads (T-11, FR-3),
  * the module (and every file this fix touches) parses as Python 3.11, and T-01/T-02 run on
    a real 3.11/3.12 interpreter when one exists (T-03, NFR-1);
  * feature_vram_tiers Task 1.3 (FR-3): window_chars() is the plan's § Q2 table (T-5) and
    min_chat_context() is 32,768 computed from the floor and the answer, rising with either
    (T-6).

Fixture strings are the engine's ERROR WORDING only (the plan's evidence E2), never hit content.
Nothing is mocked: pure functions on literal inputs.

Run: python3 tests/test_context_fit.py
"""
import ast
import glob
import json
import os
import shutil
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from igorlm import answer_signals as sig  # noqa: E402
from igorlm import context_fit as cf  # noqa: E402

# LM Studio's body for llama.cpp's exceed_context_size_error (E2), and the balancer's relay of
# it: {"error": {"message": <body[:500]>, "backend": ...}} written by json.dumps (balancer.py).
ENGINE_JSON = ('{"error":{"code":400,"message":"request (%d tokens) exceeds the available '
               'context size (%d tokens), try increasing it","type":"exceed_context_size_error",'
               '"n_prompt_tokens":%d,"n_ctx":%d}}')


def engine_body(n_prompt, n_ctx):
    return ENGINE_JSON % (n_prompt, n_ctx, n_prompt, n_ctx)


def relay_body(n_prompt, n_ctx, backend="local"):
    lms = "Engine protocol predict request returned 400: " + engine_body(n_prompt, n_ctx)
    return json.dumps({"error": {"message": lms[:500], "backend": backend}})


# The balancer's own refusals (balancer.py do_POST), worded as it writes them.
BALANCER_400S = (
    json.dumps({"error": {"message": "invalid JSON body"}}),
    json.dumps({"error": {"message": "unknown model 'nope'; expected one of "
                                     "['balanced', 'balanced-fast', 'local', 'local-fast']"}}),
    json.dumps({"error": {"message": "prompt ~124,000 tokens exceeds every backend's capacity "
                                     "(largest is 172,032); reduce context or compact"}}),
    json.dumps({"error": {"message": "all backends busy or unhealthy; queue timeout exceeded"}}),
)

K7RD = dict(prompt_chars=514_253, fixed_chars=832, fed_chars=513_421, n_prompt=185_919,
            n_ctx=172_032, max_tokens=1500, margin=15_000)
UBSL = dict(prompt_chars=513_922, fixed_chars=838, fed_chars=513_084, n_prompt=198_750,
            n_ctx=172_032, max_tokens=1500, margin=15_000)


# ---- T-01: the overflow is recognised in every wording, and only there -----------------------
def t01_parse_overflow_reads_every_relayed_wording():
    relay = relay_body(185_919, 172_032)
    assert cf.parse_overflow(relay) == (185_919, 172_032), relay
    assert cf.parse_overflow(relay.encode()) == (185_919, 172_032), "bytes must parse too"
    for cut in (300, 500):                        # _err_text's cut and the balancer's relay cut
        assert cf.parse_overflow(relay[:cut]) == (185_919, 172_032), (cut, relay[:cut])
    assert cf.parse_overflow(engine_body(198_750, 172_032)) == (198_750, 172_032)
    fields = '{"error":{"type":"exceed_context_size_error","n_prompt_tokens":9000,"n_ctx":8192}}'
    assert cf.parse_overflow(fields) == (9000, 8192), fields
    escaped = json.dumps({"error": {"message": fields}})      # the fields inside a relay string
    assert cf.parse_overflow(escaped) == (9000, 8192), escaped


def t01b_parse_overflow_rejects_everything_else():
    for body in BALANCER_400S:
        assert cf.parse_overflow(body) is None, body
    assert cf.parse_overflow("") is None
    assert cf.parse_overflow(b"") is None
    assert cf.parse_overflow(None) is None
    assert cf.parse_overflow(b"\xff\xfe\x00\x81 not utf-8 \xc3") is None
    # One count alone is not an overflow; a run of more than 9 digits is not a count (the ledger
    # facts stay bounded ints); a zero count is not a window.
    assert cf.parse_overflow('{"n_prompt_tokens":9000}') is None
    assert cf.parse_overflow('{"n_ctx":8192,"n_ctx_train":262144}') is None
    assert cf.parse_overflow("request (12345678901 tokens) exceeds the available context size "
                             "(172032 tokens)") is None
    assert cf.parse_overflow('{"n_prompt_tokens":9000,"n_ctx":0}') is None
    assert cf.parse_overflow('{"n_prompt_tokens":9000,"n_ctx_train":8192}') is None


# ---- T-02: the refit budget, to the integer ------------------------------------------------
def t02_refit_chars_on_both_real_failures():
    want_k = int(157_032 * 514_253 / 185_919 * 0.90) - 832
    want_u = int(157_032 * 513_922 / 198_750 * 0.90) - 838
    assert (want_k, want_u) == (390_084, 364_605), (want_k, want_u)
    assert cf.refit_chars(**K7RD) == want_k, cf.refit_chars(**K7RD)
    assert cf.refit_chars(**UBSL) == want_u, cf.refit_chars(**UBSL)
    assert cf.REFIT_HEADROOM == 0.90


def t02b_reserve_rules():
    # The margin, unless the window is small (a quarter of it) or the answer budget sent is
    # bigger (the smart policy sends max_tokens + THINK_BUDGET).
    assert cf.reserve_tokens(172_032, 1500, 15_000) == 15_000
    assert cf.reserve_tokens(172_032, 2000 + 16_000, 15_000) == 18_000
    assert cf.reserve_tokens(8192, 1500, 15_000) == 2048
    assert cf.reserve_tokens(8192, None, 15_000) == 2048
    smart = dict(K7RD, max_tokens=17_500)
    want = int((172_032 - 17_500) * 514_253 / 185_919 * 0.90) - 832
    assert cf.refit_chars(**smart) == want, (cf.refit_chars(**smart), want)
    small = dict(prompt_chars=40_000, fixed_chars=700, fed_chars=39_300, n_prompt=20_000,
                 n_ctx=8192, max_tokens=1500, margin=15_000)
    assert cf.refit_chars(**small) == int((8192 - 2048) * 40_000 / 20_000 * 0.90) - 700


def t02c_no_refit_when_none_can_help():
    assert cf.refit_chars(**dict(K7RD, n_prompt=0)) is None
    assert cf.refit_chars(**dict(K7RD, n_prompt=-5)) is None
    huge_fixed = dict(K7RD, fixed_chars=500_000, fed_chars=14_253)      # EC-03
    assert cf.refit_chars(**huge_fixed) is None
    assert "question" in cf.no_refit_reason(**huge_fixed), cf.no_refit_reason(**huge_fixed)
    not_smaller = dict(K7RD, fed_chars=300_000)                          # EC-04
    assert cf.refit_chars(**not_smaller) is None
    assert "smaller" in cf.no_refit_reason(**not_smaller), cf.no_refit_reason(**not_smaller)
    reserve_fills = dict(K7RD, n_ctx=8192, max_tokens=17_500)            # EC-05 on a small window
    assert cf.refit_chars(**reserve_fills) is None
    assert "reserve" in cf.no_refit_reason(**reserve_fills), cf.no_refit_reason(**reserve_fills)
    nothing_to_cut = dict(K7RD, fed_chars=0)                             # draft without context
    assert cf.refit_chars(**nothing_to_cut) is None
    # A small window and dense content, with a short question: the window is to blame, not
    # the question (quality gate L4).
    small_window = dict(prompt_chars=40_000, fixed_chars=300, fed_chars=39_700, n_prompt=40_000,
                        n_ctx=1600, max_tokens=500, margin=15_000)
    assert cf.refit_chars(**small_window) is None
    reason = cf.no_refit_reason(**small_window)
    assert "question" not in reason and "window" in reason, reason


# ---- T-11: the answer signals --------------------------------------------------------------
def t11_refit_note_and_error_raise_the_right_flags():
    note = cf.refit_note(185_919, 172_032, 514_253, 390_084, 513_421)
    assert note.startswith("⚠ INPUT TRUNCATED to fit the model's window"), note
    assert note.endswith("\n") and note.count("\n") == 1, "the note is one header line"
    for part in ("185,919", "172,032", "2.77 chars/token", "390,084", "513,421",
                 "treat as PARTIAL coverage"):
        assert part in note, (part, note)
    assert {"TRUNCATED", "PARTIAL"} <= set(sig.flags(note)), sig.flags(note)
    err = cf.overflow_error(185_919, 172_032)
    assert err.startswith("IGORLM ERROR: input too large for the local model"), err
    for part in ("185,919", "172,032", "narrow"):
        assert part in err, (part, err)
    assert "ERROR" in sig.flags(err)
    full = cf.overflow_error(20_000, 8192, cf.chars_per_token(40_000, 20_000), (10_400, 9_000),
                             "")
    for part in ("20,000", "8,192", "2.00 chars/token", "10,400", "9,000"):
        assert part in full, (part, full)
    why = cf.overflow_error(185_919, 172_032, None, None, "the question alone is too large")
    assert "the question alone is too large" in why, why
    assert cf.chars_per_token(None, 5) is None and cf.chars_per_token(10, 0) is None


def t11b_new_warnings_are_registered():
    """T-07 of test_answer_signals reads every ⚠ phrase in igorlm/*.py; the new ones must be
    listed with the flag they raise."""
    for phrase, flag in (("INPUT TRUNCATED to fit the model's window: {}", "TRUNCATED"),
                         ("NOT SEARCHED (no such path): {} — coverage is PARTIAL", "PARTIAL"),
                         ("OUTPUT TRUNCATED: the search engine was stopped at {}", "TRUNCATED")):
        entry = sig.warning_entry(phrase)
        assert entry is not None and entry[1] == flag, (phrase, entry)
        assert flag in sig.flags("⚠ " + phrase.replace("{}", "X")), phrase


# ---- T-03: Python 3.11 / 3.12 (a headless host runs 3.12) -----------------------------------
COMPAT_FILES = tuple(os.path.join(ROOT, p) for p in (
    "igorlm/context_fit.py", "igorlm/server.py", "igorlm/answer_signals.py",
    "igorlm/search_hits.py", "tests/test_context_fit.py", "tests/test_context_overflow.py"))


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


OLDER_CHECK = """
import json, sys
sys.path.insert(0, sys.argv[1])
from igorlm import context_fit as cf
relay = sys.argv[2]
assert cf.parse_overflow(relay) == (185919, 172032), relay
assert cf.parse_overflow(relay[:300]) == (185919, 172032)
assert cf.parse_overflow(b"\\xff\\xfe") is None
k = dict(prompt_chars=514253, fixed_chars=832, fed_chars=513421, n_prompt=185919,
         n_ctx=172032, max_tokens=1500, margin=15000)
assert cf.refit_chars(**k) == 390084, cf.refit_chars(**k)
print(json.dumps(list(sys.version_info[:2])))
"""


def t03_sources_parse_as_python_3_11():
    for path in COMPAT_FILES:
        with open(path, encoding="utf-8") as f:
            ast.parse(f.read(), filename=path, feature_version=(3, 11))
    pythons = older_pythons()
    if not pythons:
        print("  (no python3.11/3.12 interpreter here; the ast check above still ran)")
        return
    with tempfile.TemporaryDirectory() as tmp:
        for py in pythons:
            for path in COMPAT_FILES:
                r = subprocess.run([py, "-c", "import py_compile, sys; py_compile.compile("
                                    "sys.argv[1], cfile=sys.argv[2], doraise=True)", path,
                                    os.path.join(tmp, "x.pyc")], capture_output=True, text=True,
                                   timeout=60)
                assert r.returncode == 0, f"{py} cannot compile {path}:\n{r.stderr}"
            r = subprocess.run([py, "-I", "-c", OLDER_CHECK, ROOT, relay_body(185_919, 172_032)],
                               capture_output=True, text=True, timeout=60)
            assert r.returncode == 0, f"{py}: {r.stderr}"
    print(f"  (also compiled and ran on: {', '.join(pythons)})")


# ---- feature_vram_tiers Task 1.3: the one window rule (FR-3) ---------------------------------

def tv5_window_chars_is_the_q2_table():
    """T-5: window_chars(context) = int(max(20,000, context - 15,000) x 3.3) - 4,000, the plan's
    § Q2 numbers, and input_chars() is the same rule without the framing."""
    assert cf.window_chars(32_768) == 62_000, cf.window_chars(32_768)
    assert cf.window_chars(65_536) == 162_768, cf.window_chars(65_536)
    assert cf.window_chars(172_032) == 514_205, cf.window_chars(172_032)
    for ctx in (8_192, 32_768, 49_152, 65_536, 131_072, 172_032):
        assert cf.window_chars(ctx) == cf.input_chars(ctx) - cf.PROMPT_FRAMING, ctx
    assert cf.input_chars(1_000) == int(cf.INPUT_FLOOR_TOKENS * cf.CHARS_PER_TOKEN), \
        "below the floor the floor holds"
    assert (cf.CHARS_PER_TOKEN, cf.BUDGET_MARGIN_TOKENS, cf.INPUT_FLOOR_TOKENS,
            cf.PROMPT_FRAMING) == (3.3, 15_000, 20_000, 4_000)


def tv6_min_chat_context_is_computed_from_the_floor_and_the_answer():
    """T-6: 32,768 with today's constants (20,000 input + 1,213 framing + draft's 8,000-token
    answer = 29,213, rounded up to the next 4,096 step); it rises with the floor or the answer,
    and the default reads the module's constants at call time (not a hard-coded 32,768)."""
    assert cf.min_chat_context() == 32_768, cf.min_chat_context()
    assert cf.min_chat_context() % cf.CONTEXT_STEP_TOKENS == 0
    assert cf.min_chat_context(floor_tokens=30_000) == 40_960, cf.min_chat_context(
        floor_tokens=30_000)
    assert cf.min_chat_context(answer_tokens=16_000) == 40_960, cf.min_chat_context(
        answer_tokens=16_000)
    assert cf.min_chat_context(floor_tokens=1_000, answer_tokens=1_000) == 4_096
    saved = cf.INPUT_FLOOR_TOKENS
    try:
        cf.INPUT_FLOOR_TOKENS = 24_000
        assert cf.min_chat_context() == 36_864, "the default follows the floor constant"
    finally:
        cf.INPUT_FLOOR_TOKENS = saved
    assert cf.DRAFT_ANSWER_TOKENS == 8_000


TESTS = [t01_parse_overflow_reads_every_relayed_wording,
         t01b_parse_overflow_rejects_everything_else, t02_refit_chars_on_both_real_failures,
         t02b_reserve_rules, t02c_no_refit_when_none_can_help,
         t11_refit_note_and_error_raise_the_right_flags, t11b_new_warnings_are_registered,
         t03_sources_parse_as_python_3_11,
         tv5_window_chars_is_the_q2_table,
         tv6_min_chat_context_is_computed_from_the_floor_and_the_answer]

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
