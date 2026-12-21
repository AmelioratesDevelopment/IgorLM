#!/usr/bin/env python3
"""Tests for the server's side of bug_search_context_overflow.

On 2026-10-14 two `search` calls fed 513,421 chars of ripgrep output into a 172,032-token
window. The engine counted 185,919 and 198,750 tokens and answered 400, and IgorLM reported
a generic `HTTP Error 400` with the counts dropped from the ledger row. The input was that big
because the daemon resolved the caller's relative paths against its own cwd and silently
dropped the 8 of 9 that did not exist there. Pinned:

  * RT-01: the engine's overflow 400 becomes a typed ContextOverflow with an actionable
    IGORLM ERROR, and the row keeps both counts (FR-1, FR-4, FR-5),
  * RT-02: a given path that does not exist is named on a `⚠ NOT SEARCHED` line (FR-6),
  * RT-03 / T-06: under --transport http every path-taking tool refuses a relative path before
    running anything, naming the daemon's cwd; under stdio nothing changes (FR-7),
  * T-04 / T-05: the input budgets became parameters, and without one the window is unchanged
    (NFR-2, FR-2),
  * T-07: a hit count the parse cap cut short marks the row `hits_partial` (FR-8),
  * T-08 / T-09: the raw output is capped per file at a line boundary, and its retention by
    total bytes (FR-9, FR-10); T-09b / T-09c pin the byte rule's edges and its grace,
  * RT-04 (unplanned fix, 2026-10-14): the grep fallback's walk skips files named *.pyc, as
    ripgrep skips binary files, yet drops no other text hit silently, never changes what a
    pattern matches, and never reports a named file as an absence; PATH is narrowed to a link
    to the real grep, so it runs even where ripgrep is installed,
  * T-12 / T-13: the row with every new fact still fits 2 KB, and an _err row records its ms
    (NFR-4, FR-11),
  * RTM-01: the refit end to end through search, digest, run_and_digest and draft, the refit that
    overflows again, the 400 without counts, the smart reserve, and a call that fits sending one
    unchanged request (FR-2..FR-5, EC-01..EC-05, EC-09, EC-11, EC-20, NFR-2).

MOCKING (RULE 5): RTM-01 only, APPROVED by the user on 2026-10-14 (the plan's "User decisions
(2026-10-14)"): a scripted local HTTP endpoint (stdlib http.server on 127.0.0.1, an ephemeral
port) in place of the balancer, LM Studio and the model. It answers /status with one backend
and /v1/chat/completions with the engine's overflow 400 (the E2 relay wording) when
ceil(prompt_chars / 2.0) exceeds its window, else a canned completion with usage. RTM-02 (a
private llama.cpp engine) was REJECTED and is not written; nothing stands in for it. Everything
else is real: urllib HTTPErrors, GNU grep (ripgrep where installed, except in RT-04), files,
the ledger code.
Configuration overrides as in test_search_output.py: IGORLM_BACKENDS, IGORLM_MAX_INPUT_TOKENS,
the ledger dir, CLEW_MCP; and, so that nothing here can reach the live stack, IGORLM_BALANCER
and IGORLM_LMSTUDIO name the stand-in, IGORLM_LMS and IGORLM_BALANCER_UNIT name things that
do not exist, and IGORLM_MODE_FILE is a temp path.

Run: .venv/bin/python tests/test_context_overflow.py
"""
import contextlib
import http.server
import io
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from igorlm import answer_signals as sig  # noqa: E402
from igorlm.hostos import WINDOWS  # noqa: E402
from igorlm.hostos import paths as hostpaths  # noqa: E402
from igorlm.hostos import tools as hosttools  # noqa: E402

LOCAL_ONLY_CONFIG = """
[engine.local]
url = "http://127.0.0.1:1234"
model = "test-local-model"
context_budget = 8192
"""
STAND_IN_CTX = 8192                 # the stand-in engine's window, in tokens
STAND_IN_CPT = 2.0                  # and its chars per token
OMITTED = "\n... ⚠ MIDDLE OMITTED (output exceeded the local model's window) ...\n"
ENGINE_JSON = ('{"error":{"code":400,"message":"request (%d tokens) exceeds the available '
               'context size (%d tokens), try increasing it","type":"exceed_context_size_error",'
               '"n_prompt_tokens":%d,"n_ctx":%d}}')
NO_COUNTS = "Engine protocol predict request returned 400: the prompt is too long for this model"


def relay_body(n_prompt, n_ctx):
    """The balancer's relay of LM Studio's overflow body (E2): engine wording only."""
    lms = ("Engine protocol predict request returned 400: "
           + ENGINE_JSON % (n_prompt, n_ctx, n_prompt, n_ctx))
    return json.dumps({"error": {"message": lms[:500], "backend": "local"}})


def prompt_chars(messages):
    return sum(len(m["content"]) for m in messages if isinstance(m.get("content"), str))


class StandIn:
    """RTM-01 (APPROVED by the user 2026-10-14): a scripted local HTTP endpoint in place of the
    balancer + LM Studio + model. `mode` "fit" rejects a prompt over its window with the counts
    and answers one that fits; "reject" rejects every prompt with its counts; "nocounts"
    rejects every prompt with an overflow-shaped body that carries no counts. It records every
    request body it was sent. It never answers 502/503 and never refuses a connection, so the
    server's stack healer has no reason to run."""

    def __init__(self):
        self.lock = threading.Lock()
        self.reset()
        self.httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), self._handler())
        self.httpd.daemon_threads = True
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def reset(self, mode="fit", reply="The answer is in the input."):
        with self.lock:
            self.mode, self.reply, self.requests = mode, reply, []

    @property
    def base(self):
        return f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def answer(self, body):
        """(status, reply object) for one chat request."""
        with self.lock:
            self.requests.append(body)
            mode, reply = self.mode, self.reply
        tokens = math.ceil(prompt_chars(body.get("messages") or []) / STAND_IN_CPT)
        if mode == "nocounts":
            return 400, {"error": {"message": NO_COUNTS, "backend": "local"}}
        if mode == "reject" or tokens > STAND_IN_CTX:
            return 400, json.loads(relay_body(tokens, STAND_IN_CTX))
        return 200, {"choices": [{"message": {"role": "assistant", "content": reply},
                                  "finish_reason": "stop"}],
                     "usage": {"prompt_tokens": tokens, "completion_tokens": 9,
                               "total_tokens": tokens + 9}}

    def _handler(self):
        stand_in = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def _send(self, code, obj):
                data = json.dumps(obj).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                if self.path.rstrip("/") == "/status":
                    return self._send(200, {"backends": [{
                        "name": "local", "context_budget": STAND_IN_CTX, "limit": 1,
                        "healthy": True}]})
                self._send(400, {"error": {"message": f"stand-in: no GET {self.path}"}})

            def do_POST(self):
                raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
                if self.path.rstrip("/") != "/v1/chat/completions":
                    return self._send(400, {"error": {"message": f"stand-in: no {self.path}"}})
                self._send(*stand_in.answer(json.loads(raw)))

        return Handler


STAND_IN = StandIn()
SAFE = tempfile.mkdtemp(prefix="igorlm-overflow-test-")
# Hermetic before import, as every server suite, and nothing here can reach the live stack.
with open(os.path.join(SAFE, "backends.toml"), "w") as _f:
    _f.write(LOCAL_ONLY_CONFIG)
os.environ.update({
    "IGORLM_BACKENDS": os.path.join(SAFE, "backends.toml"),
    "IGORLM_MAX_INPUT_TOKENS": "100000",
    "IGORLM_BALANCER": STAND_IN.base + "/v1",
    "IGORLM_LMSTUDIO": STAND_IN.base + "/v1",
    "IGORLM_LMS": os.path.join(SAFE, "no-lms"),
    "IGORLM_BALANCER_UNIT": "igorlm-test-no-such-unit.service",
    "IGORLM_MODE_FILE": os.path.join(SAFE, "mode"),
})
os.environ.pop("IGORLM_MODE", None)
from igorlm import server  # noqa: E402

server.LEDGER_DIR, server.LEDGER = SAFE, os.path.join(SAFE, "ledger.jsonl")
KNOBS = ("IGORLM_SEARCH_LISTING", "IGORLM_SEARCH_BLOCK_CHARS", "IGORLM_SEARCH_PARSE_BYTES",
         "IGORLM_EVIDENCE", "IGORLM_EVIDENCE_HOLDOUT", "IGORLM_EVIDENCE_HOLDOUT_DAYS",
         "IGORLM_EVIDENCE_HOLDOUT_END")
FOOTER = re.compile(r"\[ms:([0-9a-f]{12})\]")


def restore_env(saved):
    """Put back the environment variables `saved` maps (None: the variable was unset)."""
    for k, v in saved.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v


@contextlib.contextmanager
def isolated(**env):
    """A temp ledger dir; the knobs cleared, the evidence holdout off, `env` applied; the
    stand-in reset; transport, cwd and the raw caps restored afterwards."""
    saved_env = {k: os.environ.get(k) for k in KNOBS}
    saved = (server.LEDGER_DIR, server.LEDGER, server.CLEW_MCP, server._TRANSPORT,
             server.RAW_MAX_BYTES, server.RAW_KEEP_FILES, server.RAW_KEEP_SECONDS,
             server.RAW_KEEP_BYTES, getattr(server, "RAW_BYTES_GRACE_SECONDS", None))
    cwd = os.getcwd()
    with tempfile.TemporaryDirectory() as d:
        for k in KNOBS:
            os.environ.pop(k, None)
        os.environ["IGORLM_EVIDENCE_HOLDOUT"] = "0"
        os.environ.update(env)
        server.LEDGER_DIR, server.LEDGER = d, os.path.join(d, "ledger.jsonl")
        server.CLEW_MCP = os.path.join(d, "no-clew-mcp")      # search's enrichment stays off
        STAND_IN.reset()
        try:
            yield d
        finally:
            os.chdir(cwd)
            (server.LEDGER_DIR, server.LEDGER, server.CLEW_MCP, server._TRANSPORT,
             server.RAW_MAX_BYTES, server.RAW_KEEP_FILES, server.RAW_KEEP_SECONDS,
             server.RAW_KEEP_BYTES, server.RAW_BYTES_GRACE_SECONDS) = saved
            restore_env(saved_env)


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


def footer_id(out):
    last = out.splitlines()[-1] if out else ""
    m = FOOTER.fullmatch(last)
    assert m, f"the answer's last line is not the [ms:<id>] footer: {last!r}"
    return m.group(1)


def raw_files(d):
    return sorted(n for n in os.listdir(d) if n.startswith(("search-", "run-", "clew-")))


def http_error(body, code=400):
    """A real urllib HTTPError carrying `body`, as _post_json raises it."""
    return urllib.error.HTTPError(f"{STAND_IN.base}/v1/chat/completions", code, "Bad Request",
                                  {}, io.BytesIO(body.encode()))


# ---- RT-01: the overflow is classified, and the row keeps its counts ---------------------------
def rt01_an_overflow_is_classified_and_the_row_keeps_the_counts():
    """Before the fix: kind HTTPError, detail `HTTP Error 400: Bad Request`, and the generic
    `do the work yourself` text with no remedy."""
    @server._tracked
    def overflowed(question: str) -> str:
        return server._err(http_error(relay_body(185_919, 172_032)), tool="search")

    with isolated() as d:
        out = overflowed(question="q")
        cid = footer_id(out)
        assert out.startswith("IGORLM ERROR: input too large for the local model"), out
        for part in ("185,919", "172,032", "narrow"):
            assert part in out, (part, out)
        r = rows(d)
        assert len(r) == 1, r
        row = r[0]
        assert (row["tool"], row["ok"], row["kind"], row["call_id"]) == \
            ("search", False, "ContextOverflow", cid), row
        assert "185919" in row["detail"] and "172032" in row["detail"], row["detail"]
        assert (row["overflow_tokens"], row["overflow_ctx"]) == (185_919, 172_032), row
        assert "ERROR" in row["flags"], row


def rt01b_other_http_errors_keep_their_text_and_the_row_keeps_the_body():
    """EC-12 / FR-5: the balancer's own 400 is not an overflow: today's answer text, and the
    row's detail now carries the engine body instead of `HTTP Error 400: Bad Request`."""
    body = json.dumps({"error": {"message": "unknown model 'nope'; expected one of "
                                            "['balanced', 'balanced-fast']"}})
    with isolated() as d:
        out = server._err(http_error(body), tool="digest")
        assert out == (f"IGORLM ERROR: local stack HTTP 400: {body[:300]} — do the work "
                       "yourself instead."), out
        row = rows(d)[0]
        assert row["kind"] == "HTTPError" and row["detail"] == "HTTP 400: " + body[:200], row
        bare = urllib.error.HTTPError("http://x", 400, "Bad Request", {}, None)
        server._err(bare, tool="digest")
        assert rows(d)[1]["detail"] == "HTTP Error 400: Bad Request", rows(d)[1]


# ---- RT-02: a missing path is named, never dropped -------------------------------------------
def rt02_missing_paths_are_named_not_dropped():
    """Before the fix the absence report said `in 1 path(s)` and never mentioned the missing
    one: a caller could not tell that half its sweep never ran."""
    with isolated() as d:
        a = os.path.dirname(write(os.path.join(d, "a", "x.txt"), "alpha\nbeta\n"))
        missing = os.path.join(d, "missing")
        out = server.search(pattern="zzq-absent-token", paths=[a, missing], question="q")
        footer_id(out)
        assert out.startswith("no matches for 'zzq-absent-token' in 1 path(s)"), out
        lines = [line for line in out.splitlines() if line.startswith("⚠ NOT SEARCHED")]
        assert len(lines) == 1, out
        # the given path, quoted as the line quotes it (a Windows path's `\` is doubled)
        assert lines[0].startswith("⚠ NOT SEARCHED (no such path):") \
            and repr(missing) in lines[0], out
        assert "PARTIAL" in sig.flags(out) and "NOT_FOUND" in sig.flags(out), sig.flags(out)
        assert STAND_IN.requests == [], "an absence needs no model"
        everything_missing = server.search(pattern="x", paths=[missing, missing + "2"],
                                           question="q")
        assert everything_missing.startswith("IGORLM ERROR: no such paths: "), \
            everything_missing                                              # EC-17 unchanged


# ---- RT-03 / T-06: relative paths under the shared daemon -----------------------------------
def tree_in_cwd(d):
    """cwd = `d`, which holds sub/x.txt; returns the relative dir."""
    write(os.path.join(d, "sub", "x.txt"), "alpha\n")
    os.chdir(d)
    return "sub"


def assert_refused(out, d, what):
    footer_id(out)
    assert out.startswith("IGORLM ERROR"), (what, out)
    # The daemon names its working directory as the system reports it: the resolved path on
    # Linux, and on Windows the spelling it was entered by (a hosted runner's temp folder is
    # spelled by its short name, RUNNER~1, which the resolved path is not).
    assert "absolute" in out and (os.path.realpath(d) in out or os.getcwd() in out), \
        (what, out)
    assert os.path.samefile(os.getcwd(), d), "the case's working directory is `d`"


def rt03_relative_paths_are_refused_under_http():
    """Before the fix the daemon searched (or read, or wrote, or ran git in) its own cwd."""
    with isolated() as d:
        work = os.path.join(d, "work")
        os.makedirs(work)
        sub = tree_in_cwd(work)
        server._TRANSPORT = "http"
        out = server.search(pattern="zzq-absent-token", paths=[sub], question="q")
        assert_refused(out, work, "search")
        assert repr(sub) in out, out
        assert raw_files(d) == [], "the refusal comes before ripgrep"
        assert_refused(server.search(pattern="alpha", paths=["sub/*.txt"], question="q"),
                       work, "search glob")                                     # EC-16
        assert_refused(server.digest(paths=["sub/x.txt"], question="q"), work, "digest")
        assert_refused(server.draft(instruction="i", out_path="made.txt"), work, "draft out")
        assert not os.path.exists(os.path.join(work, "made.txt")), "draft wrote a relative path"
        assert_refused(server.draft(instruction="i", out_path=os.path.join(work, "abs.txt"),
                                    context_paths=["sub/x.txt"]), work, "draft context")
        assert not os.path.exists(os.path.join(work, "abs.txt"))
        assert_refused(server.commit_message(), work, "commit_message default '.'")
        assert_refused(server.commit_message(repo_path="sub"), work, "commit_message")
        assert STAND_IN.requests == [], "no refused call may reach the model"
        r = rows(d)
        assert len(r) == 7 and all(not row["ok"] for row in r), r
        home = server.search(pattern="x", paths=["~/zzq-no-such-dir-for-this-test"],
                             question="q")                                      # EC-15
        assert home.startswith("IGORLM ERROR: no such paths"), home


def t06_stdio_resolves_relative_paths_as_before():
    """EC-14: under stdio the client spawned the server in its own project, so a relative
    path is still resolved against the process cwd."""
    with isolated() as d:
        work = os.path.join(d, "work")
        os.makedirs(work)
        sub = tree_in_cwd(work)
        server._TRANSPORT = "stdio"
        out = server.search(pattern="zzq-absent-token", paths=[sub], question="q")
        footer_id(out)
        assert out.startswith("no matches for 'zzq-absent-token' in 1 path(s): sub "), out
        assert "NOT SEARCHED" not in out, out


# ---- RT-04: the grep fallback skips binary files (unplanned fix, 2026-10-14) -----------------
@contextlib.contextmanager
def grep_fallback(d):
    """PATH holds grep and no ripgrep, so search takes its grep fallback even on a host with
    ripgrep, and LC_ALL is C.UTF-8, so a UTF-8 locale's rules apply whatever the host's
    locale is; both are restored afterwards.

    The one folder on PATH: on Linux a new one holding only a link to the real grep. Windows
    starts no program through such a link (grep.exe loads its libraries from the folder it is
    started in), so there PATH is the folder the real grep is in, the tools folder of Git for
    Windows, which ships no ripgrep; the check below fails loudly if one is ever there."""
    real = hosttools.find("grep")
    assert real, "these tests need grep (on Windows: the one Git for Windows installs)"
    if WINDOWS:
        only = os.path.dirname(real)
    else:
        only = os.path.join(d, "grep-only-bin")
        os.makedirs(only)
        os.symlink(real, os.path.join(only, "grep"))
    saved = {k: os.environ.get(k) for k in ("PATH", "LC_ALL")}
    os.environ.update(PATH=only, LC_ALL="C.UTF-8")
    try:
        assert server._search_engines() == (None, hosttools.on_path("grep")) \
            and hosttools.on_path("grep"), os.environ["PATH"]
        yield
    finally:
        restore_env(saved)


def binary_with(path, token):
    """A binary file (NUL bytes, like a .pyc) whose bytes contain `token`."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(b"\x00\x01" + token.encode() + b"\x00\x02" * 8)
    return path


def latin1_with(path, line):
    """A C file whose second line is `line` followed by a Latin-1 ° (byte 0xb0, not UTF-8)."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(b"int x;\n" + line.encode() + b" /* 25\xb0C */\n")
    return path


def hit_counts(d):
    """(hits_total, hit_files) of the last ledger row."""
    row = rows(d)[-1]
    return row.get("hits_total"), row.get("hit_files")


def rt04a_the_grep_fallback_lists_the_text_hit_and_skips_compiled_python():
    """Before the fix, live on a host without ripgrep: grep reported a __pycache__ .pyc's match
    on stderr (`binary file matches`), and search flagged its complete result `⚠ engine wrote
    to stderr, results may be PARTIAL`. The walk now skips compiled Python, as ripgrep skips
    binary files, and nothing else: a .py source, a name merely ending in `pyc` and a file
    under a directory named *.pyc are all still searched."""
    with isolated() as d, grep_fallback(d):
        tree = os.path.join(d, "tree")
        text = write(os.path.join(tree, "a.txt"), "x = 1\nthe needle is here\n")
        others = [write(os.path.join(tree, *parts), "needle = 1\n")
                  for parts in (("a.py",), ("apyc",), ("x.pyc", "inner.txt"))]
        binary_with(os.path.join(tree, "__pycache__", "a.cpython-312.pyc"), "needle")
        STAND_IN.reset(reply=f"{text}:2 holds it.")
        out = server.search(pattern="needle", paths=[tree], question="where?", context=0)
        footer_id(out)
        assert len(STAND_IN.requests) == 1, len(STAND_IN.requests)
        assert "binary file matches" not in out and "PARTIAL" not in out, out[:1500]
        assert "a.cpython-312.pyc" not in out, out[:1500]
        assert "the needle is here" in out, out[:1500]                  # the listing's hit line
        for path in others:                       # the hits block names each under the tree
            name = hostpaths.shown(os.path.relpath(path, tree))    # as an answer prints it
            assert f"\n{name} (1)\n" in out, (path, out[:1500])
        assert hit_counts(d) == (4, 4), rows(d)[-1]


def rt04b_a_match_only_in_compiled_python_is_an_absence_and_needs_no_model():
    """Before the fix grep exited 0 with no output and the binary notice on stderr, so search
    sent an empty window to the model and flagged it PARTIAL. Now it is a plain absence."""
    with isolated() as d, grep_fallback(d):
        cache = os.path.dirname(binary_with(os.path.join(d, "tree", "__pycache__", "a.pyc"),
                                            "needle"))
        out = server.search(pattern="needle", paths=[cache], question="q")
        footer_id(out)
        assert out.startswith("no matches for 'needle' in 1 path(s)"), out[:1500]
        assert "binary file matches" not in out and "PARTIAL" not in out, out[:1500]
        assert STAND_IN.requests == [], "an absence needs no model"


def rt04c_a_named_file_is_searched_and_keeps_the_binary_notice():
    """Quality gate M1: a binary file the caller named, or a glob matched, must not become a
    confident `no matches` (ripgrep prints `binary file matches` for a path it is given). A
    named .pyc is searched too: only the walk skips compiled Python."""
    with isolated() as d, grep_fallback(d):
        fw = binary_with(os.path.join(d, "build", "firmware.bin"), "needle")
        pyc = binary_with(os.path.join(d, "build", "mod.pyc"), "needle")
        for target in (fw, os.path.join(d, "build", "*.bin"), pyc):
            out = server.search(pattern="needle", paths=[target], question="q", context=0)
            footer_id(out)
            assert not out.startswith("no matches"), (target, out[:1500])
            assert "binary file matches" in out, (target, out[:1500])


def rt04d_a_text_hit_is_never_dropped_silently():
    """Quality gates H1 and G3-H1: grep -I dropped a matching line that holds a non-UTF-8 byte
    (a Latin-1 ° in a vendor comment) and every hit after a NUL past its first buffer (a log
    with a NUL block after a power cut), with nothing on stderr. Without -I each hit is listed
    or, where grep cannot print it, flagged by the binary notice as PARTIAL, as on main."""
    with isolated() as d, grep_fallback(d):
        vendor = os.path.dirname(latin1_with(os.path.join(d, "vendor", "temp.c"),
                                             "int needle_fn(void);"))
        log = os.path.join(d, "logs", "run.log")
        os.makedirs(os.path.dirname(log))
        with open(log, "wb") as f:
            f.write(b"needle one\n" + b"filler line\n" * 20_000 + b"\x00" * 64 + b"\nneedle two\n")
        STAND_IN.reset(reply="see the listing")
        for tree, last in ((vendor, "int needle_fn"), (os.path.dirname(log), "needle two")):
            for pattern in ("needle", "need.e", "needle|µs"):
                out = server.search(pattern=pattern, paths=[tree], question="q", context=0)
                footer_id(out)
                assert last in out or "binary file matches" in out, (pattern, out[:1500])


def rt04e_the_fallback_never_changes_what_a_pattern_matches():
    """Quality gates M2 and G3-M1: grep in the C locale missed `a°c` for `a.c` (`.` matches a
    byte there) and Unicode case folds such as `ſ` for `s`. The fallback keeps the locale."""
    with isolated() as d, grep_fallback(d):
        tree = os.path.join(d, "tree")
        cases = (("a.c", "the a°c line", True, False), ("CAFÉ", "un café noir", False, True),
                 ("mastlich", "maſtlich", True, True))
        for i, (pattern, line, regex, fold) in enumerate(cases):
            text = write(os.path.join(tree, str(i), "t.txt"), f"x\n{line}\n")
            STAND_IN.reset(reply=f"{text}:2 has it.")
            out = server.search(pattern=pattern, paths=[os.path.dirname(text)], question="q",
                                regex=regex, ignore_case=fold, context=0)
            footer_id(out)
            assert not out.startswith("no matches"), (pattern, out[:1500])
            assert hit_counts(d) == (1, 1), (pattern, rows(d)[-1])


def rt04f_an_older_greps_notice_among_the_hits_is_a_notice_not_a_result():
    """grep before 3.5 (the one Git for Windows ships is 3.0) writes `Binary file <file>
    matches` to stdout, among the hits. Before the fix, on Windows: the line reached the
    model as a search result and the answer was not flagged PARTIAL (RT-04c and RT-04d
    failed there). It is now moved to where a newer grep writes it, in its words; a hit
    line, and a line that only looks like the notice, stay."""
    with isolated() as d:
        binary = binary_with(os.path.join(d, "build", "fw.bin"), "needle")
        text = write(os.path.join(d, "build", "a.txt"), "needle\n")
        raw = os.path.join(d, "search-x.out")
        hit = f"{text}:1:needle\n"
        lookalike = f"Binary file {os.path.join(d, 'gone.bin')} matches\n"   # no such file
        with open(raw, "w", encoding="utf-8", newline="") as f:
            f.write(hit + f"Binary file {binary} matches\n" + lookalike)
        run = server._grep_notices_apart(server._EngineRun(0, "warn\n", False), raw)
        assert run == server._EngineRun(
            0, f"warn\ngrep: {binary}: binary file matches\n", False), run
        with open(raw, encoding="utf-8", newline="") as f:
            assert f.read() == hit + lookalike, "only the notice of an existing file is moved"
        plain = server._EngineRun(1, "", False)
        with open(raw, "w", encoding="utf-8", newline="") as f:
            f.write(hit)
        assert server._grep_notices_apart(plain, raw) is plain, "nothing to move: untouched"
        with open(raw, encoding="utf-8", newline="") as f:
            assert f.read() == hit


# ---- T-04 / T-05: the budgets as parameters --------------------------------------------------
def old_read_capped(rawfile, budget):
    """981ff44's _read_capped, its budget passed in: the byte-identity reference (NFR-2)."""
    size = os.path.getsize(rawfile)
    with open(rawfile, errors="replace") as f:
        if size <= budget:
            return f.read(), ""
        head = f.read(int(budget * 0.6))
        f.seek(max(0, size - int(budget * 0.4)))
        tail = f.read()
    fed = head + OMITTED + tail
    return fed, (f"⚠ OUTPUT TRUNCATED ({size:,} bytes; middle omitted) — "
                 "treat as partial coverage. ")


def t04_read_capped_takes_a_budget_and_is_unchanged_without_one():
    # feature_lmstudio_multi_engine Task 3.4 (deliberate edit): every sizing helper takes a
    # REQUIRED model_key (H2-10); "fast" without a budget, None beside an explicit one. The
    # migrated value is the same for both kinds, so every asserted value is unchanged.
    default = server._max_input_chars("fast") - server.PROMPT_FRAMING
    with tempfile.TemporaryDirectory() as d:
        small = write(os.path.join(d, "small.out"), "a:1:x\n" * 100)
        big = write(os.path.join(d, "big.out"), "".join(f"p/f.c:{i}:hit {i}\n"
                                                         for i in range(40_000)))
        multi = write(os.path.join(d, "multi.out"), "é" * 200_001 + "\nend\n")
        assert os.path.getsize(big) > default and os.path.getsize(multi) > default
        for path in (small, big, multi):
            assert server._read_capped(path, model_key="fast") == \
                old_read_capped(path, default), path
        n = 10_001
        for path in (big, multi):
            fed, note = server._read_capped(path, n, model_key=None)
            assert (fed, note) == old_read_capped(path, n), path
            with open(path, errors="replace") as f:
                text = f.read()
            assert fed.startswith(text[:int(n * 0.6)] + OMITTED), path
            assert note.startswith("⚠ OUTPUT TRUNCATED"), note
            assert len(fed) - len(OMITTED) <= n, (len(fed), n)
        with open(small) as f:
            assert server._read_capped(small, 10_000_000, model_key=None) == (f.read(), "")


def t05_gather_takes_a_budget_and_is_unchanged_without_one():
    with tempfile.TemporaryDirectory() as d:
        a = write(os.path.join(d, "a.txt"), "one\ntwo\n")
        b = write(os.path.join(d, "b.txt"), "".join(f"line {i} of b\n" for i in range(3000)))
        content, total, note, fed = server._gather([a], True, model_key="fast")  # Task 3.4 edit
        assert content == f"=== FILE: {a} ===\n1\tone\n2\ttwo\n3\t", content
        assert (total, note) == (len(content) + 2, ""), (total, note)
        assert fed == {a: (["one", "two"], 2)}, fed
        default = server._max_input_chars("fast") - server.PROMPT_FRAMING
        assert server._gather([a, b], True, model_key="fast") == \
            server._gather([a, b], True, budget=default, model_key=None)
        assert server._gather([a, b], False, model_key="fast") == \
            server._gather([a, b], False, budget=default, model_key=None)
        n = 5_000
        content, total, note, fed = server._gather([a, b], True, budget=n, model_key=None)
        assert total <= n and len(content) <= n, (total, len(content), n)
        assert "⚠ INPUT TRUNCATED" in note and "PARTIAL" in note, note
        with open(b) as f:
            b_lines = f.read().split("\n")
        shown, whole = fed[b]
        assert whole is None and 0 < len(shown) < 3000, (len(shown), whole)
        assert shown == b_lines[:len(shown)], "fed lines are the file's first lines"
        assert f"{len(shown)}\t{shown[-1]}" in content, "the last fed line is in the window"
        assert f"{len(shown) + 2}\t" not in content, "nothing past the fed lines but a cut one"
        plain, ptotal, pnote, pfed = server._gather([b], False, budget=n, model_key=None)
        assert ptotal <= n and pfed == {} and "⚠ INPUT TRUNCATED" in pnote


# ---- T-07: a hit count cut by the parse cap is marked ------------------------------------------
def t07_parse_hits_marks_a_partial_count():
    @server._tracked
    def parsed(question: str, raw: str = "", target: str = "") -> str:
        run = server._SearchRun(pattern="needle", targets=[target], raw=raw,
                                size=os.path.getsize(raw), fed="", note="", nlines=0, context=0,
                                mode=("regex",))
        hits = server._parse_hits(run)
        return f"parsed {hits.total}"

    with isolated(IGORLM_SEARCH_PARSE_BYTES="4096") as d:
        src = write(os.path.join(d, "t", "a.txt"), "".join(f"needle {i}\n" for i in range(400)))
        big = write(os.path.join(d, "big.raw"),
                    "".join(f"{src}:{i + 1}:needle {i}\n" for i in range(400)))
        small = write(os.path.join(d, "small.raw"), f"{src}:1:needle 0\n")
        assert os.path.getsize(big) > 4096
        parsed(question="q", raw=big, target=os.path.dirname(src))
        parsed(question="q", raw=small, target=os.path.dirname(src))
        r = rows(d)
        assert len(r) == 2, r
        assert r[0].get("hits_partial") is True, r[0]
        assert r[1].get("hits_partial") in (None, False), r[1]


# ---- T-08 / T-09: the raw output is bounded -------------------------------------------------
def engine_cmd(pattern, target):
    """The command search builds for this host's engine (ripgrep, else grep), -C0: the
    engine search itself finds (server._search_engines), given the path as search gives it."""
    rg, grep = server._search_engines()
    target = hosttools.slashed(target)
    if rg:
        return [rg, "-n", "-H", "--no-heading", "--color", "never", "-C0",
                *hosttools.RIPGREP_ARGS, "--no-ignore",
                "--hidden", "--glob", "!.git/", "-e", pattern, "--", target]
    return [grep, "-rnH", "-C0", "-E", "-e", pattern, "--", target]


def grep_cmd(*args):
    """A grep command line (the fallback engine itself, wherever this system keeps it)."""
    grep = hosttools.find("grep")
    assert grep, "these tests need grep (on Windows: the one Git for Windows installs)"
    return [grep, *args]


def t08_the_engine_is_stopped_at_the_raw_cap_on_a_line_boundary():
    cap = 64 * 1024
    with tempfile.TemporaryDirectory() as d:
        tree = os.path.join(d, "tree")
        write(os.path.join(tree, "a.txt"), "".join(f"needle line {i:05d} " + "y" * (i % 97) + "\n"
                                                   for i in range(6000)))
        cmd = engine_cmd("needle", tree)
        # started as search starts it (hosttools.command and unix_env: server._run_engine)
        full = subprocess.run(hosttools.command(cmd), capture_output=True, timeout=60,
                              env=hosttools.unix_env()).stdout
        assert len(full) > 4 * cap, len(full)
        raw = os.path.join(d, "search-x.out")
        r = server._run_engine(cmd, raw, cap)
        with open(raw, "rb") as f:
            got = f.read()
        assert r.capped is True and r.returncode == 0, r
        assert 0 < len(got) <= cap and got.endswith(b"\n"), len(got)
        assert full.startswith(got), "the raw file is the engine's own output, cut at a line"
        longest = max(len(line) for line in full.split(b"\n")) + 1
        assert len(got) > cap - longest, "copying stopped before the last whole line"
        note = server._raw_cap_note(cap)
        assert note.startswith("⚠ OUTPUT TRUNCATED: the search engine was stopped at"), note
        assert "TRUNCATED" in sig.flags(note), note
        whole = os.path.join(d, "search-y.out")
        r = server._run_engine(cmd, whole, 10 * len(full))
        with open(whole, "rb") as f:
            assert (r.capped, r.returncode, f.read()) == (False, 0, full), r
        none = server._run_engine(engine_cmd("zzq-absent-token", tree), whole, cap)
        assert (none.capped, none.returncode, os.path.getsize(whole)) == (False, 1, 0), none
        bad = server._run_engine(grep_cmd("-rnH", "-e", "x", "--", os.path.join(d, "no")),
                                 whole, cap)
        assert bad.returncode == 2 and bad.stderr.strip(), bad      # stderr kept apart, as before
        write(os.path.join(d, "long", "one.txt"), "needle " + "w" * (3 * cap) + "\n")
        r = server._run_engine(engine_cmd("needle", os.path.join(d, "long")), whole, cap)
        with open(whole, "rb") as f:
            got = f.read()
        assert r.capped and len(got) == cap and b"needle" in got, (r, len(got))   # not empty


def t08b_a_capped_engine_claims_no_absence_and_marks_the_count_partial():
    """Quality gate H1: the raw cap equals the parse cap by default, so a capped raw file is
    parsed whole. The listing must still not say `no hits:` for a target the engine never
    reached, must say its counts are partial, and the row must carry hits_partial."""
    @server._tracked
    def parsed(question: str, raw: str = "", targets: list[str] = ()) -> str:
        run = server._SearchRun(pattern="needle", targets=list(targets), raw=raw,
                                size=os.path.getsize(raw), fed="", note="", nlines=0,
                                context=0, mode=("regex",), capped=True)
        hits = server._parse_hits(run)
        return server._search_hits.render(hits, (), context=0, mode=run.mode).text

    cap = 64 * 1024
    with isolated() as d:
        a = os.path.dirname(write(os.path.join(d, "a", "x.txt"),
                                  "".join(f"needle {i}\n" for i in range(5000))))
        b = os.path.dirname(write(os.path.join(d, "b", "y.txt"), "needle in b\n"))
        raw = os.path.join(d, "search-x.out")
        r = server._run_engine(grep_cmd("-rnH", "-C0", "-E", "-e", "needle", "--", a, b), raw,
                               cap)
        assert r.capped, r
        with open(raw) as f:
            assert "y.txt" not in f.read(), "the cap was meant to stop the engine inside a"
        listing = parsed(question="q", raw=raw, targets=[a, b])
        assert "no hits:" not in listing, listing[-600:]
        assert "hit counts cover only" in listing, listing[:600]
        assert rows(d)[0].get("hits_partial") is True, rows(d)[0]


def t09_retention_keeps_total_raw_bytes_under_the_budget():
    """FR-10, and quality gate H2: the byte rule never removes a file written in the last
    RAW_BYTES_GRACE_SECONDS — the shared daemon runs calls side by side, and another call may
    still be writing or refitting from it — so only files past that grace count as reapable."""
    with isolated() as d:
        server.RAW_KEEP_FILES, server.RAW_KEEP_SECONDS = 200, 86_400
        server.RAW_KEEP_BYTES, server.RAW_BYTES_GRACE_SECONDS = 10_000, 600
        sacred = ["ledger.jsonl", "mode", "vision-server.pid", "vision-server.log",
                  "evidence-holdout.json"]
        for name in sacred:
            write(os.path.join(d, name), "k" * 50_000)
        base, made = time.time() - 5000, []
        for i in range(10):
            path = os.path.join(d, ("run-", "search-", "clew-")[i % 3] + f"{i:02d}.out")
            write(path, "r" * 3000)
            os.utime(path, (base + i, base + i))
            made.append(path)
        server._reap_raw_outputs()
        left = raw_files(d)
        total = sum(os.path.getsize(os.path.join(d, n)) for n in left)
        assert total <= 10_000, (total, left)
        assert left == sorted(os.path.basename(p) for p in made[-3:]), left    # the newest
        for name in sacred:
            assert os.path.getsize(os.path.join(d, name)) == 50_000, f"reaping touched {name}"
        in_use = write(os.path.join(d, "run-zz.out"), "u" * 50_000)        # written just now
        server._reap_raw_outputs()
        assert raw_files(d) == ["run-zz.out"], raw_files(d)
        assert os.path.getsize(in_use) == 50_000, "the byte rule removed a file still in use"


def aged(d, files):
    """Raw files from (name, size, age in seconds), each with a real mtime `age` s ago."""
    now = time.time()
    for name, size, age in files:
        path = write(os.path.join(d, name), "r" * size)
        os.utime(path, (now - age, now - age))


def t09b_a_total_at_the_budget_is_kept_and_past_it_every_older_file_goes():
    """FR-10's edge, pinned before the byte pass moved out of _reap_raw_outputs: a total
    exactly at RAW_KEEP_BYTES is inside the budget; the file that takes it past goes, and so
    does every older one, a 0-byte file included."""
    with isolated() as d:
        server.RAW_KEEP_FILES, server.RAW_KEEP_SECONDS = 200, 86_400
        server.RAW_KEEP_BYTES, server.RAW_BYTES_GRACE_SECONDS = 9_000, 600
        newest = [("run-a.out", 3000, 5000), ("search-b.out", 3000, 5001),
                  ("clew-c.out", 3000, 5002)]
        aged(d, newest)
        server._reap_raw_outputs()
        assert raw_files(d) == ["clew-c.out", "run-a.out", "search-b.out"], raw_files(d)
        aged(d, [("run-d.out", 1, 5003), ("run-e.out", 0, 5004)])
        server._reap_raw_outputs()
        assert raw_files(d) == ["clew-c.out", "run-a.out", "search-b.out"], raw_files(d)


def t09c_the_grace_spares_every_recent_file_but_never_beats_the_count_or_age_limit():
    """The grace spares every file written within it from the byte rule, not just the newest,
    while older files past it go; it never spares a file from the count or the age limit."""
    with isolated() as d:
        server.RAW_KEEP_FILES, server.RAW_KEEP_SECONDS = 200, 86_400
        server.RAW_KEEP_BYTES, server.RAW_BYTES_GRACE_SECONDS = 1_000, 600
        recent = ["run-1.out", "search-2.out", "clew-3.out", "run-4.out"]
        aged(d, [(name, 2000, age) for name, age in zip(recent, (10, 300, 400, 500))])
        aged(d, [("run-old1.out", 100, 5000), ("search-old2.out", 100, 5001)])
        server._reap_raw_outputs()
        assert raw_files(d) == sorted(recent), raw_files(d)       # all four over, all in grace
        server.RAW_KEEP_FILES = 2
        server._reap_raw_outputs()
        assert raw_files(d) == ["run-1.out", "search-2.out"], raw_files(d)     # count wins
        server.RAW_KEEP_FILES, server.RAW_KEEP_SECONDS = 200, 150
        server._reap_raw_outputs()
        assert raw_files(d) == ["run-1.out"], raw_files(d)       # age wins (300 s > 150 s)


# ---- T-12 / T-13: the row ------------------------------------------------------------------
def t12_a_row_with_every_new_fact_fits_2_kb():
    @server._tracked
    def worst(paths: list[str], question: str, max_answer_tokens: int = 2000) -> str:
        server._call_facts(overflow_tokens=999_999_999, overflow_ctx=999_999_999,
                           refit_chars=server.ROW_INT_MAX - 1, hits_partial=True,
                           raw_path="/" + "r" * 300, nlines=10 ** 9, hits_total=10 ** 9,
                           hit_files=10 ** 9, finish_reason="length")
        return server._err(http_error(relay_body(999_999_999, 999_999_999) + "é" * 400),
                           tool="search")

    with isolated() as d:
        out = worst(paths=["/" + "p" * 300 for _ in range(12)], question="q" * 5000)
        with open(os.path.join(d, "ledger.jsonl")) as f:
            last = f.read().splitlines()[-1]
        assert len(last.encode()) <= server.LEDGER_ROW_MAX_BYTES, len(last.encode())
        row = json.loads(last)
        assert (row["tool"], row["ok"], row["kind"], row["call_id"], row["n_paths"]) == \
            ("search", False, "ContextOverflow", footer_id(out), 12), row
        assert (row["overflow_tokens"], row["overflow_ctx"], row["refit_chars"],
                row["hits_partial"]) == (999_999_999, 999_999_999, server.ROW_INT_MAX - 1,
                                         True), row


def t13_an_err_row_records_the_elapsed_ms():
    @server._tracked
    def slow(question: str) -> str:
        time.sleep(0.03)
        return server._err(ValueError("boom"), tool="digest")

    with isolated() as d:
        slow(question="q")
        row = rows(d)[0]
        assert row["ok"] is False and row["ms"] >= 20, row


# ---- RTM-01: the refit end to end, through the approved stand-in --------------------------------
def window_of(message, start, end):
    """The shrinkable part of a user message: what lies between `start` and `end`."""
    i = message.index(start) + len(start)
    return message[i:message.rindex(end)]


def expected_refit(request, window, max_tokens):
    """refit_chars from what the stand-in saw on the first request."""
    from igorlm import context_fit as cf     # here, so the red run reports per test
    sent = prompt_chars(request["messages"])
    n_prompt = math.ceil(sent / STAND_IN_CPT)
    return cf.refit_chars(sent, sent - len(window), len(window), n_prompt, STAND_IN_CTX,
                          max_tokens, server.BUDGET_MARGIN_TOKENS), n_prompt


def assert_refit_row(d, tool, n_prompt, budget):
    r = rows(d)
    assert len(r) == 1, r
    row = r[0]
    assert (row["tool"], row["ok"]) == (tool, True), row
    assert (row["overflow_tokens"], row["overflow_ctx"], row["refit_chars"]) == \
        (n_prompt, STAND_IN_CTX, budget), row
    second = STAND_IN.requests[1]
    assert row["prompt_tokens"] == math.ceil(prompt_chars(second["messages"]) / STAND_IN_CPT), \
        "the row's usage is the accepted request's"
    assert {"TRUNCATED", "PARTIAL"} <= set(row["flags"]), row["flags"]
    return row


def assert_refit_header(out):
    lines = [line for line in out.splitlines()
             if line.startswith("⚠ INPUT TRUNCATED to fit the model's window")]
    assert len(lines) == 1, out[:2000]
    assert "PARTIAL" in lines[0] and f"{STAND_IN_CTX:,}-token window" in lines[0], lines[0]
    return lines[0]


def rtm01a_search_refits_once_and_says_so():
    """FR-2/FR-3/FR-6/FR-9 through search: the window is rebuilt at the refit budget, the
    header says so, the listing still covers every parsed hit, the missing path is named and
    the raw cap is announced. Before the fix: the 400 came back as a generic error."""
    with isolated() as d:
        tree = os.path.join(d, "tree")
        n_hits = 0
        for k in range(6):
            write(os.path.join(tree, f"m{k}.txt"),
                  "".join(f"needle {k}-{i} " + "z" * 40 + "\n" for i in range(220)))
            n_hits += 220
        missing = os.path.join(d, "missing")
        server.RAW_MAX_BYTES = 48 * 1024
        STAND_IN.reset(reply=f"{tree}/m0.txt:3 holds the first needle.")
        out = server.search(pattern="needle", paths=[tree, missing], question="where?",
                            context=0)
        footer_id(out)
        assert len(STAND_IN.requests) == 2, len(STAND_IN.requests)
        start, end = "SEARCH RESULTS for 'needle':\n", "\n\nQUESTION: where?"
        first = window_of(STAND_IN.requests[0]["messages"][1]["content"], start, end)
        second = window_of(STAND_IN.requests[1]["messages"][1]["content"], start, end)
        budget, n_prompt = expected_refit(STAND_IN.requests[0], first, 1500)
        assert budget and len(second.replace(OMITTED, "")) <= budget < len(first), \
            (len(second), budget, len(first))
        assert STAND_IN.requests[0]["messages"][0] == STAND_IN.requests[1]["messages"][0]
        line = assert_refit_header(out)
        assert f"{n_prompt:,}" in line, line
        assert "⚠ NOT SEARCHED (no such path):" in out and repr(missing) in out, out[:1500]
        assert "⚠ OUTPUT TRUNCATED: the search engine was stopped at" in out, out[:1500]
        raw = sig.raw_paths(out)[0]
        assert os.path.getsize(raw) <= 48 * 1024, os.path.getsize(raw)
        with open(raw) as f:
            raw_hits = sum(1 for line in f if re.match(r".+:\d+:", line))
        row = assert_refit_row(d, "search", n_prompt, budget)
        assert row["hits_total"] == raw_hits, (row["hits_total"], raw_hits)   # every parsed hit
        assert row["nlines"] == second.count("\n"), "nlines is the accepted window's"
        assert raw_hits < n_hits


def rtm01b_digest_refits_and_quotes_only_the_accepted_window():
    """EC-11: the evidence pack quotes lines of the refit window only; a citation of a line
    only the rejected window held is not quoted."""
    with isolated() as d:
        big = write(os.path.join(d, "big.txt"), "".join(f"row {i} marker-{i:05d}\n"
                                                         for i in range(1, 3001)))
        STAND_IN.reset(reply=f"See {big}:3 and {big}:2500.")
        out = server.digest(paths=[big], question="where?")
        footer_id(out)
        assert len(STAND_IN.requests) == 2, len(STAND_IN.requests)
        end = "\n\nQUESTION: where?"
        first = window_of(STAND_IN.requests[0]["messages"][1]["content"], "", end)
        second = window_of(STAND_IN.requests[1]["messages"][1]["content"], "", end)
        budget, n_prompt = expected_refit(STAND_IN.requests[0], first, 2000)
        assert len(second) <= budget < len(first), (len(second), budget, len(first))
        assert_refit_header(out)
        assert "marker-00003" in out, "a line of the accepted window is quoted"
        assert "marker-02500" not in out, "a line only the rejected window held was quoted"
        assert_refit_row(d, "digest", n_prompt, budget)


def rtm01c_run_and_digest_refits_the_fed_window():
    """EC-20: the exit code and raw path are unchanged; the fed window is refit."""
    with isolated() as d:
        STAND_IN.reset(reply="The last line is out line 03000.")
        out = server.run_and_digest(script="seq -f 'out line %05g' 1 3000", question="last?")
        footer_id(out)
        assert out.startswith("exit code: 0\n"), out[:200]
        assert len(STAND_IN.requests) == 2, len(STAND_IN.requests)
        start, end = "COMMAND OUTPUT (exit code 0):\n", "\n\nQUESTION: last?"
        first = window_of(STAND_IN.requests[0]["messages"][1]["content"], start, end)
        second = window_of(STAND_IN.requests[1]["messages"][1]["content"], start, end)
        budget, n_prompt = expected_refit(STAND_IN.requests[0], first, 2000)
        assert len(second.replace(OMITTED, "")) <= budget < len(first)
        assert_refit_header(out)
        raw = sig.raw_paths(out)[0]
        with open(raw) as f:
            assert f.read() == first, "the raw output is kept whole"
        assert_refit_row(d, "run_and_digest", n_prompt, budget)


def rtm01d_draft_refits_and_surfaces_its_note():
    """FR-3: draft says its reference material was cut (it used to drop _gather's note)."""
    with isolated() as d:
        ref = write(os.path.join(d, "ref.txt"), "".join(f"reference {i}\n" for i in range(4000)))
        dst = os.path.join(d, "out", "made.txt")
        STAND_IN.reset(reply="generated = True")
        out = server.draft(instruction="write it", out_path=dst, context_paths=[ref],
                           max_tokens=1500)
        footer_id(out)
        assert len(STAND_IN.requests) == 2, len(STAND_IN.requests)
        start, end = "REFERENCE MATERIAL:\n", "\n\nFILE TO PRODUCE"
        first = window_of(STAND_IN.requests[0]["messages"][1]["content"], start, end)
        second = window_of(STAND_IN.requests[1]["messages"][1]["content"], start, end)
        budget, n_prompt = expected_refit(STAND_IN.requests[0], first, 1500)
        assert len(second) <= budget < len(first)
        assert_refit_header(out)
        assert "⚠ INPUT TRUNCATED — " in out, "the gather note reaches the caller"
        with open(dst) as f:
            assert f.read() == "generated = True"
        assert_refit_row(d, "draft", n_prompt, budget)


def rtm01e_a_refit_that_overflows_again_fails_loud():
    """EC-02 / FR-4: exactly two requests, one actionable error naming both rejected counts,
    one failure row with the counts."""
    with isolated() as d:
        big = write(os.path.join(d, "big.txt"), "".join(f"row {i}\n" for i in range(5000)))
        STAND_IN.reset(mode="reject")
        out = server.digest(paths=[big], question="q")
        footer_id(out)
        assert len(STAND_IN.requests) == 2, len(STAND_IN.requests)
        assert out.startswith("IGORLM ERROR: input too large for the local model"), out
        n1, n2 = (math.ceil(prompt_chars(r["messages"]) / STAND_IN_CPT)
                  for r in STAND_IN.requests)
        assert f"{n1:,}" in out and f"{n2:,}" in out and "narrow" in out.lower(), out
        r = rows(d)
        assert len(r) == 1 and r[0]["ok"] is False and r[0]["kind"] == "ContextOverflow", r
        assert str(n1) in r[0]["detail"] and str(n2) in r[0]["detail"], r[0]["detail"]
        assert r[0]["overflow_tokens"] == n1 and r[0]["refit_chars"] > 0, r[0]


def rtm01f_a_400_without_counts_is_not_retried():
    """EC-01 / NFR-3: an overflow-shaped 400 with no counts gets no blind retry: the engine's
    own words reach the caller and the row."""
    with isolated() as d:
        big = write(os.path.join(d, "big.txt"), "".join(f"row {i}\n" for i in range(5000)))
        STAND_IN.reset(mode="nocounts")
        out = server.digest(paths=[big], question="q")
        assert len(STAND_IN.requests) == 1, len(STAND_IN.requests)
        assert out.startswith("IGORLM ERROR: local stack HTTP 400:") and NO_COUNTS in out, out
        row = rows(d)[0]
        assert row["kind"] == "HTTPError" and NO_COUNTS in row["detail"], row
        assert "overflow_tokens" not in row and "refit_chars" not in row, row


def rtm01g_a_call_that_fits_sends_one_unchanged_request():
    """NFR-2: an accepted call sends exactly the request it sent before the fix."""
    with isolated() as d:
        tree = os.path.join(d, "tree")
        write(os.path.join(tree, "a.txt"), "needle one\nhay\nneedle two\n")
        STAND_IN.reset(reply=f"{tree}/a.txt:1 is the first.")
        out = server.search(pattern="needle", paths=[tree], question="where?")
        assert len(STAND_IN.requests) == 1, STAND_IN.requests
        raw = sig.raw_paths(out)[0]
        with open(raw) as f:
            fed = f.read()
        sent = STAND_IN.requests[0]
        assert sent["messages"] == server._search_messages("needle", fed, "where?", True), sent
        assert (sent["model"], sent["max_tokens"], sent["temperature"]) == \
            ("balanced-fast", 1500, 0.2), sent
        assert "INPUT TRUNCATED" not in out and "NOT SEARCHED" not in out, out
        row = rows(d)[0]
        assert row["ok"] is True and not {"overflow_tokens", "refit_chars"} & set(row), row


def rtm01h_the_smart_reserve_counts_the_tokens_actually_sent():
    """EC-05: model=smart sends max_tokens + THINK_BUDGET, a reserve bigger than the
    stand-in's whole window, so no refit can help and none is sent."""
    with isolated() as d:
        big = write(os.path.join(d, "big.txt"), "".join(f"row {i}\n" for i in range(5000)))
        out = server.digest(paths=[big], question="q", model="smart")
        assert len(STAND_IN.requests) == 1, len(STAND_IN.requests)
        sent = STAND_IN.requests[0]["max_tokens"]
        assert sent == 2000 + server.THINK_BUDGET, sent
        assert out.startswith("IGORLM ERROR: input too large") and "reserve" in out, out
        assert rows(d)[0]["kind"] == "ContextOverflow"


def the_stack_healer_never_ran():
    """Safety tripwire: no request here ever looked like a stack outage."""
    assert server._stack_state["state"] == "unknown", server._stack_state


TESTS = [rt01_an_overflow_is_classified_and_the_row_keeps_the_counts,
         rt01b_other_http_errors_keep_their_text_and_the_row_keeps_the_body,
         rt02_missing_paths_are_named_not_dropped, rt03_relative_paths_are_refused_under_http,
         t06_stdio_resolves_relative_paths_as_before,
         rt04a_the_grep_fallback_lists_the_text_hit_and_skips_compiled_python,
         rt04b_a_match_only_in_compiled_python_is_an_absence_and_needs_no_model,
         rt04c_a_named_file_is_searched_and_keeps_the_binary_notice,
         rt04d_a_text_hit_is_never_dropped_silently,
         rt04e_the_fallback_never_changes_what_a_pattern_matches,
         rt04f_an_older_greps_notice_among_the_hits_is_a_notice_not_a_result,
         t04_read_capped_takes_a_budget_and_is_unchanged_without_one,
         t05_gather_takes_a_budget_and_is_unchanged_without_one,
         t07_parse_hits_marks_a_partial_count,
         t08_the_engine_is_stopped_at_the_raw_cap_on_a_line_boundary,
         t08b_a_capped_engine_claims_no_absence_and_marks_the_count_partial,
         t09_retention_keeps_total_raw_bytes_under_the_budget,
         t09b_a_total_at_the_budget_is_kept_and_past_it_every_older_file_goes,
         t09c_the_grace_spares_every_recent_file_but_never_beats_the_count_or_age_limit,
         t12_a_row_with_every_new_fact_fits_2_kb, t13_an_err_row_records_the_elapsed_ms,
         rtm01a_search_refits_once_and_says_so,
         rtm01b_digest_refits_and_quotes_only_the_accepted_window,
         rtm01c_run_and_digest_refits_the_fed_window, rtm01d_draft_refits_and_surfaces_its_note,
         rtm01e_a_refit_that_overflows_again_fails_loud,
         rtm01f_a_400_without_counts_is_not_retried,
         rtm01g_a_call_that_fits_sends_one_unchanged_request,
         rtm01h_the_smart_reserve_counts_the_tokens_actually_sent,
         the_stack_healer_never_ran]

if __name__ == "__main__":
    failed = 0
    try:
        for t in TESTS:
            try:
                t()
                print(f"PASS {t.__name__}")
            except Exception as e:
                failed += 1
                print(f"FAIL {t.__name__}: {type(e).__name__}: {e}")
    finally:
        STAND_IN.httpd.shutdown()
        shutil.rmtree(SAFE, ignore_errors=True)
    print(f"{len(TESTS) - failed}/{len(TESTS)} passed")
    sys.exit(1 if failed else 0)
