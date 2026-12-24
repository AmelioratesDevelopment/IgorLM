#!/usr/bin/env python3
"""feature_lmstudio_multi_engine Phase 3, Task 3.4: the daemon pre-sizes every call from the
balancer's published `input_budget` (D6), threads the call's key through every sizing helper
(H2-10), opts its balancer posts into the refittable refusal, and keeps d665c05's cap, cache
and retry before the first save (NFR-1).

Covers T-36 (a)(b)(c), T-42, T-44, T-47 (sizing and view-gate part), RT-9 and TM-6, and
feature_vram_tiers RT-3 (the window rule moved to context_fit changes no number).

HERMETIC: `balancer_stage.stage()` points HOME, IGORLM_BACKENDS, IGORLM_MODELS_FILE and the
mode file into a throwaway directory before anything is imported; IGORLM_LMS names a missing
binary (no real `lms` ever runs), IGORLM_LMSTUDIO a closed port, IGORLM_LMSTUDIO_HOME an
empty dir. The balancer of T-42/RT-9 is the REAL igorlm/balancer.py, in-process.

STUB /status (T-42, T-47, RT-9; the plan lists them no-mock: "against a stub /status"): a
stdlib listener that answers GET /status with a fixed document, the shape an older balancer or
a test stub serves; it answers no completion.

MOCKING (RULE 5): TM-6 only (APPROVED 2026-11-09, plan D7): a stub balancer on an ephemeral
port that answers the first chat POST with Task 2.6's overflow-shaped 400 and later POSTs with
a normal reply, recording each request (its headers and body).

Run: .venv/bin/python tests/test_daemon_budget.py (from the repo root)
"""
import ast
import contextlib
import http.server
import inspect
import io
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))
import balancer_stage as st  # noqa: E402

FILES = st.stage("igorlm-p3-budget-")
LOCAL_URL, REMOTE_URL = st.closed_url(), st.closed_url()
TWO_ENGINES = (st.toml_engine("local", LOCAL_URL, "local-model", budget=65536)
               + st.toml_engine("remote", REMOTE_URL, "remote-model", budget=40000))
FILES.write_toml(TWO_ENGINES)
_NOWHERE = os.path.join(tempfile.gettempdir(), "no-such-dir-igorlm-p3-budget")
os.environ.update({
    "IGORLM_LMS": os.path.join(_NOWHERE, "lms"),
    "IGORLM_NVIDIA_SMI": os.path.join(_NOWHERE, "nvidia-smi"),
    "IGORLM_LMSTUDIO": st.closed_url() + "/v1",
    "IGORLM_LMSTUDIO_HOME": tempfile.mkdtemp(prefix="igorlm-p3-budget-lms-"),
    "IGORLM_BALANCER_UNIT": "igorlm-test-no-such-unit.service",
    "IGORLM_EVIDENCE_HOLDOUT": "0",
})
for _k in ("IGORLM_MAX_INPUT_TOKENS", "IGORLM_CHAT_MODEL", "IGORLM_LMS_WAKE_GATE"):
    os.environ.pop(_k, None)
from igorlm import balancer as bal  # noqa: E402
from igorlm import routing_mode  # noqa: E402
from igorlm import server  # noqa: E402
from igorlm import view_policy  # noqa: E402

BAL_SRV, BAL_BASE = st.serve(bal.Handler)
CLOSED = st.closed_url()
server.BALANCER = CLOSED + "/v1"
DIGEST = getattr(server.digest, "fn", server.digest)
COMMIT = getattr(server.commit_message, "fn", server.commit_message)
SERVER_PY = os.path.join(ROOT, "igorlm", "server.py")
VIEW_POLICY_PY = os.path.join(ROOT, "igorlm", "view_policy.py")
BALANCER_PY = os.path.join(ROOT, "igorlm", "balancer.py")


def chars(tokens):
    """The daemon's conversion of a raw token budget (unchanged since d665c05)."""
    return int(max(20_000, tokens - server.BUDGET_MARGIN_TOKENS) * server.CHARS_PER_TOKEN)


def old_max_input_chars(status, cache):
    """d665c05's _max_input_chars, its /status and its cache passed in (the RT-9 reference)."""
    now = time.monotonic()
    if now - cache["t"] < 60:
        return cache["chars"]
    try:
        if status is None:
            raise OSError("down")
        budgets = [b["context_budget"] for b in status.get("backends", [])
                   if b.get("limit", 0) > 0]
        if budgets:
            tokens = max(20_000, min(budgets) - server.BUDGET_MARGIN_TOKENS)
            cache["chars"] = int(tokens * server.CHARS_PER_TOKEN)
    except Exception:
        pass
    cache["t"] = now
    return cache["chars"]


def row(name, budget, limit=1, healthy=True, **extra):
    return dict({"name": name, "model": f"{name}-model", "limit": limit,
                 "context_budget": budget, "healthy": healthy}, **extra)


class _Listener:
    """A stdlib HTTP listener on an ephemeral 127.0.0.1 port."""

    def __init__(self):
        outer = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def send(self, code, obj):
                data = json.dumps(obj).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                outer.on_get(self)

            def do_POST(self):
                raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
                outer.on_post(self, raw)

        self.httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.httpd.daemon_threads = True
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        self.port = self.httpd.server_address[1]

    def stop(self):
        self.httpd.shutdown()
        self.httpd.server_close()


class StatusStub(_Listener):
    """The stub /status (no-mock per the plan): a fixed document, counted."""

    def __init__(self, payload):
        self.payload, self.gets = payload, 0
        super().__init__()

    def on_get(self, h):
        if h.path.rstrip("/") == "/status":
            self.gets += 1
            return h.send(200, self.payload)
        h.send(404, {})

    def on_post(self, h, raw):
        h.send(500, {"error": "the /status stub answers no completion"})


def refusal(n_prompt, n_ctx):
    """Task 2.6's refittable refusal, as igorlm/balancer.py formats it (_answer, Refusal)."""
    return {"error": {
        "code": 400, "type": "exceed_context_size_error",
        "message": f"request ({n_prompt} tokens) exceeds the available context size "
                   f"({n_ctx} tokens), try increasing it — IgorLM balancer: no "
                   f"model in this policy that could hold it is available; refit and resend",
        "n_prompt_tokens": n_prompt, "n_ctx": n_ctx}}


class TooBigBalancer(_Listener):
    """TM-6 (APPROVED 2026-11-09, plan D7): a stub balancer. GET /status publishes
    `input_budget`; the first chat POST gets Task 2.6's overflow-shaped 400 with counts derived
    from that request, later POSTs a normal reply. Every POST is recorded (headers, body)."""

    def __init__(self, fast_budget, n_ctx):
        self.fast_budget, self.n_ctx, self.posts = fast_budget, n_ctx, []
        self.lock = threading.Lock()
        super().__init__()

    def on_get(self, h):
        if h.path.rstrip("/") == "/status":
            return h.send(200, {"backends": [row("peer", 131072), row("small", 50000)],
                                "input_budget": {"smart": self.fast_budget,
                                                 "fast": self.fast_budget}})
        h.send(404, {})

    def on_post(self, h, raw):
        body = json.loads(raw)
        with self.lock:
            self.posts.append(({k.lower(): v for k, v in h.headers.items()}, body))
            first = len(self.posts) == 1
        if first:
            n_prompt = int(server._prompt_chars(body["messages"]) / server.CHARS_PER_TOKEN)
            return h.send(400, refusal(n_prompt, self.n_ctx))
        h.send(200, {"choices": [{"message": {"role": "assistant", "content": "fine answer"},
                                  "finish_reason": "stop"}], "usage": {}})


@contextlib.contextmanager
def balancer_at(base):
    """The daemon's BALANCER pointed at `base`, with a cold budget cache."""
    before = server.BALANCER
    server.BALANCER = base + "/v1"
    server._budget_cache["t"] = 0.0
    try:
        yield
    finally:
        server.BALANCER = before
        server._budget_cache["t"] = 0.0


@contextlib.contextmanager
def saved(doc, reload_balancer=False):
    FILES.write_models(doc)
    if reload_balancer:
        bal.reload()
    try:
        yield
    finally:
        FILES.remove_models()
        if reload_balancer:
            bal.reload()


def selection(*entries, spread="fill-first", version=2):
    return {"schema": 1, "version": version, "connection": {}, "spread": spread,
            "vision": "auto", "entries": list(entries)}


def ref(name, enabled=True):
    return {"name": name, "enabled": enabled, "autoload": False, "location": "unknown"}


@contextlib.contextmanager
def ledger():
    before = (server.LEDGER_DIR, server.LEDGER)
    with tempfile.TemporaryDirectory() as d:
        server.LEDGER_DIR, server.LEDGER = d, os.path.join(d, "ledger.jsonl")
        try:
            yield d
        finally:
            server.LEDGER_DIR, server.LEDGER = before


def ledger_rows(d):
    path = os.path.join(d, "ledger.jsonl")
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


# ---- T-36: drift ------------------------------------------------------------------------
SIZERS = {"_max_input_chars": None, "_gather": 2, "_read_capped": 1, "_with_clew": 3,
          "_explore_budget": None, "_clew_builder": None}      # name -> budget's position
LITERAL_FAST_OK = {"locate", "_fast_retry_refusal"}               # T-36(b)'s named literals


def _src(path):
    with open(path) as f:
        return f.read()


def _functions(tree):
    """{name: FunctionDef} for every def in `tree`, nested ones included."""
    return {n.name: n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef,
                                                               ast.AsyncFunctionDef))}


def _calls_with_owner(tree):
    """(call, enclosing function name) for every Call node."""
    out = []

    def walk(node, owner):
        for child in ast.iter_child_nodes(node):
            inner = child.name if isinstance(child, (ast.FunctionDef,
                                                     ast.AsyncFunctionDef)) else owner
            if isinstance(child, ast.Call):
                out.append((child, owner))
            walk(child, inner)
    walk(tree, None)
    return out


def _mentions(node, word):
    return any((isinstance(n, ast.Constant) and n.value == word)
               or (isinstance(n, ast.Attribute) and n.attr == word)
               or (isinstance(n, ast.Name) and n.id == word) for n in ast.walk(node))


def t36a_no_module_aggregates_status_rows_into_a_cap():
    for path in (SERVER_PY, VIEW_POLICY_PY):
        src = _src(path)
        bad = []
        for call, owner in _calls_with_owner(ast.parse(src)):
            if (isinstance(call.func, ast.Name) and call.func.id in ("min", "max", "sorted")
                    and _mentions(call, "context_budget")
                    and owner not in ("_chat_load_settings", "doctor")
                    and not (owner or "").startswith("_doctor")):
                bad.append((owner, call.lineno))
        assert not bad, (path, bad)
        assert '"limit", 0) > 0' not in src, f"{path} keeps a copy of today's rule"
    assert "min context_budget" not in _src(SERVER_PY), "the :104 comment is updated"


def t36b_every_sizing_helper_takes_a_required_model_key():
    for name in SIZERS:
        p = inspect.signature(getattr(server, name)).parameters.get("model_key")
        assert p is not None and p.default is inspect.Parameter.empty, (name, p)
    bad = []
    for call, owner in _calls_with_owner(ast.parse(_src(SERVER_PY))):
        name = call.func.id if isinstance(call.func, ast.Name) else None
        if name not in SIZERS:
            continue
        key = next((k.value for k in call.keywords if k.arg == "model_key"), None)
        if key is None and name == "_max_input_chars" and call.args:
            key = call.args[0]
        pos = SIZERS[name]
        budget = next((k.value for k in call.keywords if k.arg == "budget"), None)
        if budget is None and pos is not None and len(call.args) > pos:
            budget = call.args[pos]
        explicit = budget is not None and not (isinstance(budget, ast.Constant)
                                               and budget.value is None)
        ok = (isinstance(key, (ast.Name, ast.Attribute))
              or (isinstance(key, ast.Constant) and key.value == "fast"
                  and owner in LITERAL_FAST_OK)
              or (isinstance(key, ast.Constant) and key.value is None and explicit))
        if not ok:
            bad.append((name, owner, call.lineno))
    assert not bad, bad
    # A closed file in a directory of its own: Windows does not let a second reader open a
    # NamedTemporaryFile that is still open for writing.
    with tempfile.TemporaryDirectory() as d:
        name = os.path.join(d, "raw.out")
        with open(name, "w", encoding="utf-8", newline="\n") as f:
            f.write("x\n")
        for fn in (lambda: server._max_input_chars(None),
                   lambda: server._gather([name], True, model_key=None),
                   lambda: server._read_capped(name, model_key=None),
                   lambda: server._explore_budget("q", 8, model_key=None)):
            try:
                fn()
            except TypeError:
                continue
            raise AssertionError("a sizing helper given neither a key nor a budget must raise")
        assert server._read_capped(name, 1000, model_key=None) == ("x\n", "")
    for fn in ("_resolve_policy",):
        assert _mentions(_functions(ast.parse(_src(SERVER_PY)))[fn], "work_kind"), fn
    backends_py = _src(os.path.join(ROOT, "igorlm", "backends.py"))
    assert _mentions(_functions(ast.parse(backends_py))["input_budget"], "work_kind")


FORBIDDEN = {"effective", "stored_selection", "models_path", "resolve_selection", "load",
             "_read_stored", "DEFAULT_MODELS_PATH", "DEFAULT_PATH"}      # backends.<name>
FORBIDDEN_LOCAL = {"_saved_effective", "_autoload_engine"}             # server.py readers


def _docstrings(fn):
    """The docstring nodes of `fn` and of the functions nested in it (prose, not code)."""
    return {id(n.body[0].value) for n in ast.walk(fn)
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.body
            and isinstance(n.body[0], ast.Expr) and isinstance(n.body[0].value, ast.Constant)}


def _reads_selection(fn, defs, seen=None):
    """What `fn`, or a function of the same module it calls, reaches of the selection:
    backends.<FORBIDDEN>, a FORBIDDEN_LOCAL reader, or a models.json / backends.toml literal
    in code (docstrings are prose and do not count)."""
    seen = set() if seen is None else seen
    hits, prose = [], _docstrings(fn)
    for n in ast.walk(fn):
        if (isinstance(n, ast.Attribute) and n.attr in FORBIDDEN
                and isinstance(n.value, ast.Name) and n.value.id == "backends"):
            hits.append(f"backends.{n.attr}")
        if isinstance(n, ast.Name) and n.id in FORBIDDEN_LOCAL:
            hits.append(n.id)
        if (isinstance(n, ast.Constant) and isinstance(n.value, str) and id(n) not in prose
                and ("models.json" in n.value or "backends.toml" in n.value)):
            hits.append(n.value)
        if (isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in defs
                and n.func.id not in seen):
            seen.add(n.func.id)
            hits += _reads_selection(defs[n.func.id], defs, seen)
    return hits


def t36c_sizing_never_reads_the_selection_and_the_balancer_uses_the_one_rule():
    defs = _functions(ast.parse(_src(SERVER_PY)))
    assert not _reads_selection(defs["_max_input_chars"], defs), \
        _reads_selection(defs["_max_input_chars"], defs)
    vdefs = _functions(ast.parse(_src(VIEW_POLICY_PY)))
    assert not _reads_selection(vdefs["_fetch_budget"], vdefs)
    src = _src(BALANCER_PY)
    assert "backends.input_budget(" in src and "def input_budget" not in src


# ---- T-42: the pre-size ------------------------------------------------------------------
def t42_the_presize_reads_the_published_budget_per_kind():
    stub = StatusStub({"backends": [row("local", 65536), row("remote", 40000)],
                       "input_budget": {"smart": 100_000, "fast": 50_000}})
    try:
        with balancer_at(stub.base):
            assert server._max_input_chars("smart") == chars(100_000)
            assert server._max_input_chars("fast") == chars(50_000)
            assert server._max_input_chars("commit") == chars(50_000), "every other key: fast"
            stub.payload = {"backends": [row("local", 65536), row("remote", 40000),
                                         row("off", 1000, limit=0)]}
            server._budget_cache["t"] = 0.0
            assert server._max_input_chars("smart") == chars(40_000), "no key: today's min"
            assert server._max_input_chars("fast") == chars(40_000)
            stub.payload = {"backends": [row("local", 65536)],
                            "input_budget": {"smart": 90_000, "fast": 30_000}}
            with saved(selection(ref("local"))):
                with open(FILES.models, "w") as f:
                    f.write("garbage")
                server._budget_cache["t"] = 0.0
                assert server._max_input_chars("smart") == chars(90_000), "never reads it"
                assert server._max_input_chars("fast") == chars(30_000)
    finally:
        stub.stop()


def t42_the_cache_is_60_s_migrated_and_budget_refresh_saved():
    stub = StatusStub({"backends": [], "input_budget": {"smart": 100_000, "fast": 100_000}})
    try:
        with balancer_at(stub.base):
            assert server._max_input_chars("fast") == chars(100_000)
            stub.payload = {"backends": [], "input_budget": {"smart": 70_000, "fast": 70_000}}
            server._budget_cache["t"] = time.monotonic() - 59
            assert server._max_input_chars("fast") == chars(100_000), "migrated: 60 s"
            server._budget_cache["t"] = time.monotonic() - 61
            assert server._max_input_chars("fast") == chars(70_000)
            stub.payload = {"backends": [], "input_budget": {"smart": 60_000, "fast": 60_000}}
            with saved(selection(ref("local"))):
                server._budget_cache["t"] = time.monotonic() - 1
                assert server._max_input_chars("fast") == chars(70_000), "saved: within 2 s"
                server._budget_cache["t"] = time.monotonic() - server.BUDGET_REFRESH_S - 0.5
                assert server._max_input_chars("fast") == chars(60_000), "saved: refetched"
        assert server.BUDGET_REFRESH_S == bal.BUDGET_REFRESH_S
    finally:
        stub.stop()


def t42_a_real_balancer_publishes_the_new_top_and_the_daemon_reads_it():
    FILES.write_toml(st.toml_engine("big", LOCAL_URL, "big-model", budget=131072)
                     + st.toml_engine("small", REMOTE_URL, "small-model", budget=40000))
    try:
        bal.reload()
        with balancer_at(BAL_BASE):
            for doc in (selection(ref("small"), ref("big")),
                        selection(ref("big", enabled=False), ref("small"))):
                with saved(doc, reload_balancer=True):
                    published = st.get(BAL_BASE, "/status")["input_budget"]
                    assert published["smart"] == 40000, published
                    server._budget_cache["t"] = 0.0
                    assert server._max_input_chars("smart") == chars(40000)
            with saved(selection(ref("big"), ref("small")), reload_balancer=True):
                server._budget_cache["t"] = 0.0
                assert server._max_input_chars("smart") == chars(131072)
    finally:
        FILES.write_toml(TWO_ENGINES)
        bal.reload()


def t42_the_refusal_is_an_overflow_and_never_a_stack_failure():
    body = json.dumps(refusal(9000, 6800))
    e = urllib.error.HTTPError("http://x/v1/chat/completions", 400, "Bad Request", {},
                               io.BytesIO(body.encode()))
    assert server._is_stack_failure(e) is False
    e = urllib.error.HTTPError("http://x/v1/chat/completions", 400, "Bad Request", {},
                               io.BytesIO(body.encode()))
    typed = server._engine_error(e)
    assert isinstance(typed, server.ContextOverflow), typed
    assert (typed.n_prompt, typed.n_ctx) == (9000, 6800)


# ---- T-44: the empty-answer fast retry ------------------------------------------------
def t44_the_fast_retry_runs_only_when_the_prompt_fits_the_fast_budget():
    stub = StatusStub({"backends": [], "input_budget": {"smart": 131072, "fast": 40000}})
    big = [{"role": "user", "content": "x" * (chars(40000) + 1)}]
    small = [{"role": "user", "content": "x" * 1000}]
    try:
        with balancer_at(stub.base):
            empty = ({}, 0, "finish=length")
            with saved(selection(ref("local"), ref("remote"))):
                why = server._fast_retry_refusal(big)
                assert why and "fast" in why, why
                assert server._fast_retry_refusal(small) == ""
                resolved = server._resolve_policy("smart")
                assert resolved == ("ordered", "ordered-fast", True), resolved
                model, n, note = server._empty_retry_plan(resolved, big, 500, empty)
                assert (model, n) == ("ordered", 500), "too big: stays on its own policy"
                assert note == why, note
                model, n, note = server._empty_retry_plan(resolved, small, 500, empty)
                assert (model, n) == ("ordered-fast", 500), "fits: today's fast retry"
                assert note.startswith("⚠ answered WITHOUT reasoning"), note
            gets = stub.gets
            assert server._fast_retry_refusal(big) == "", "migrated: today's condition"
            resolved = server._resolve_policy("smart")
            model, n, note = server._empty_retry_plan(resolved, big, 500, empty)
            assert (model, n) == (resolved[1], 500) and resolved[1] == "balanced-fast"
            assert note.startswith("⚠ answered WITHOUT reasoning"), note
            assert stub.gets == gets, "the migrated view sizes nothing for the retry"
    finally:
        stub.stop()


# ---- T-47: a broken backends.toml mid-session -------------------------------------------
def t47_sizing_survives_a_broken_backends_toml_and_the_gate_needs_none():
    stub = StatusStub({"backends": [row("local", 65536), row("remote", 40000)]})
    try:
        with balancer_at(stub.base):
            before = server._max_input_chars("fast")
            FILES.write_toml("[engine.local\nbroken")
            try:
                server._budget_cache["t"] = 0.0
                assert server._max_input_chars("fast") == before == chars(40000)
                with saved(selection(ref("local"))):
                    server._budget_cache["t"] = 0.0
                    assert server._max_input_chars("smart") == before
            finally:
                FILES.write_toml(TWO_ENGINES)
        with tempfile.TemporaryDirectory() as home:
            saved_env = {k: os.environ.get(k) for k in ("HOME", "IGORLM_BACKENDS")}
            os.environ["HOME"] = home
            os.environ["IGORLM_BACKENDS"] = os.path.join(home, "absent.toml")
            try:
                gate = view_policy.Health({"IGORLM_BALANCER_PORT": str(stub.port)})
                assert gate.budget_tokens() == 40000, "no backends.toml: today's min"
            finally:
                os.environ.update({k: v for k, v in saved_env.items() if v is not None})
        stub.payload = {"backends": [row("local", 65536)],
                        "input_budget": {"smart": 65536, "fast": 30000}}
        gate = view_policy.Health({"IGORLM_BALANCER_PORT": str(stub.port)})
        assert gate.budget_tokens() == 30000, "the published fast budget"
        gate = view_policy.Health({"IGORLM_BALANCER_PORT": CLOSED.rsplit(":", 1)[1]})
        assert gate.budget_tokens() is None, "a failed fetch allows, as today"
    finally:
        stub.stop()


# ---- RT-9: the migrated view is d665c05's --------------------------------------------------
def rt9_the_migrated_cap_cache_and_policy_equal_todays():
    payloads = [{"backends": [row("local", 65536), row("remote", 40000)]},
                {"backends": [row("local", 30000), row("remote", 40000)]},   # floor
                {"backends": [row("local", 65536, limit=0), row("remote", 50000)]},
                {"backends": []}]
    stub = StatusStub(payloads[0])
    try:
        with balancer_at(stub.base):
            ref_cache = {"t": 0.0, "chars": server.FALLBACK_INPUT_CHARS}
            for p in payloads:
                stub.payload = p
                server._budget_cache["t"] = ref_cache["t"] = 0.0
                want = old_max_input_chars(p, ref_cache)
                assert server._max_input_chars("fast") == want, (p, want)
                assert server._max_input_chars("smart") == want, (p, want)
            server.BALANCER = CLOSED + "/v1"                 # down: the last-known value
            server._budget_cache["t"] = ref_cache["t"] = 0.0
            assert server._max_input_chars("smart") == old_max_input_chars(None, ref_cache)
        with balancer_at(BAL_BASE):
            status = st.get(BAL_BASE, "/status")
            low = min(b["context_budget"] for b in status["backends"] if b["limit"] > 0)
            assert status["input_budget"] == {"smart": low, "fast": low}, status
            assert server._max_input_chars("smart") == chars(low) == \
                server._max_input_chars("fast")
            gate = view_policy.Health({"IGORLM_BALANCER_PORT": BAL_BASE.rsplit(":", 1)[1]})
            assert gate.budget_tokens() == low
        mode, _note = routing_mode.read_mode()
        pol = routing_mode.policies(mode)
        for key in ("fast", "smart"):
            got = {}

            @server._tracked
            def probe(question: str) -> str:
                got["policy"] = server._resolve_policy(key)[0]
                got["mode"] = server._current_call.get().facts.get("mode")
                return "ok"
            with ledger():
                probe("q")
            assert got == {"policy": pol[key], "mode": mode}, (key, got)
    finally:
        stub.stop()


# ---- TM-6: the refittable refusal through the daemon --------------------------------------
def tm6_digest_refits_once_on_the_balancers_refusal():
    stub = TooBigBalancer(fast_budget=100_000, n_ctx=40_000)
    try:
        with tempfile.TemporaryDirectory() as d, ledger() as led, balancer_at(stub.base):
            path = os.path.join(d, "big.txt")
            with open(path, "w") as f:
                f.write("".join(f"line {i} of the big file, padded to look like code\n"
                                for i in range(3500)))
            before = (server._stack_thread, server._stack_state["state"])
            out = DIGEST([path], "what is in it?", evidence=False)
            assert "fine answer" in out, out
            assert len(stub.posts) == 2, len(stub.posts)
            (h1, b1), (h2, b2) = stub.posts
            assert h1.get("x-igorlm-refit") == "1" and h2.get("x-igorlm-refit") == "1"
            s1, s2 = server._prompt_chars(b1["messages"]), server._prompt_chars(b2["messages"])
            assert s2 < s1, (s1, s2)
            r = ledger_rows(led)[-1]
            content = b2["messages"][-1]["content"].split("\n\nQUESTION: ")[0]
            assert len(content) <= r["refit_chars"], (len(content), r["refit_chars"])
            assert r["overflow_ctx"] == 40_000 and r["overflow_tokens"] > 40_000, r
            assert (server._stack_thread, server._stack_state["state"]) == before, \
                "the refusal is not a stack failure: the healer is not kicked"
    finally:
        stub.stop()


def tm6_commit_message_fails_with_the_actionable_overflow_error():
    stub = TooBigBalancer(fast_budget=100_000, n_ctx=4_000)
    try:
        with tempfile.TemporaryDirectory() as repo, ledger(), balancer_at(stub.base):
            git = ["git", "-C", repo]
            subprocess.run(git + ["init", "-q"], check=True)
            with open(os.path.join(repo, "a.txt"), "w") as f:
                f.write("hello\n" * 200)
            subprocess.run(git + ["add", "a.txt"], check=True)
            before = server._stack_thread
            out = COMMIT(repo)
            assert out.startswith("IGORLM ERROR: input too large for the local model"), out
            assert len(stub.posts) == 1 and stub.posts[0][0].get("x-igorlm-refit") == "1"
            assert server._stack_thread is before
    finally:
        stub.stop()


def rt3_the_window_numbers_do_not_move_with_the_rule():
    """feature_vram_tiers RT-3 (Task 1.3): with the window constants moved to context_fit, the
    daemon's input window and tool window are the same integers as before the move (literals
    from the old formula) for budgets 20,000, 50,536 and 157,032 tokens and the env override;
    server.py keeps no copy of the rule (one site: context_fit.input_chars)."""
    from igorlm import context_fit
    stub = StatusStub({"backends": [], "input_budget": {"smart": 157_032, "fast": 50_536}})
    try:
        with balancer_at(stub.base):
            assert server._max_input_chars("smart") == 468_705
            assert server._max_input_chars("fast") == 117_268
            assert server._window_chars("smart") == 464_705
            assert server._window_chars("fast") == 113_268
            stub.payload = {"backends": [], "input_budget": {"smart": 20_000, "fast": 20_000}}
            server._budget_cache["t"] = 0.0
            assert server._max_input_chars("fast") == 66_000
            assert server._window_chars("fast") == 62_000
    finally:
        stub.stop()
    os.environ["IGORLM_MAX_INPUT_TOKENS"] = "100000"
    try:
        assert server._max_input_chars("fast") == 330_000, "the override has no floor or margin"
    finally:
        os.environ.pop("IGORLM_MAX_INPUT_TOKENS")
    assert (server.CHARS_PER_TOKEN, server.BUDGET_MARGIN_TOKENS, server.PROMPT_FRAMING) == (
        context_fit.CHARS_PER_TOKEN, context_fit.BUDGET_MARGIN_TOKENS, context_fit.PROMPT_FRAMING)
    with open(SERVER_PY, encoding="utf-8") as f:
        src = f.read()
    assert "max(20_000" not in src and "\nCHARS_PER_TOKEN = 3.3" not in src, \
        "server.py holds its own copy of the window rule"


TESTS = [
    rt3_the_window_numbers_do_not_move_with_the_rule,
    t36a_no_module_aggregates_status_rows_into_a_cap,
    t36b_every_sizing_helper_takes_a_required_model_key,
    t36c_sizing_never_reads_the_selection_and_the_balancer_uses_the_one_rule,
    t42_the_presize_reads_the_published_budget_per_kind,
    t42_the_cache_is_60_s_migrated_and_budget_refresh_saved,
    t42_a_real_balancer_publishes_the_new_top_and_the_daemon_reads_it,
    t42_the_refusal_is_an_overflow_and_never_a_stack_failure,
    t44_the_fast_retry_runs_only_when_the_prompt_fits_the_fast_budget,
    t47_sizing_survives_a_broken_backends_toml_and_the_gate_needs_none,
    rt9_the_migrated_cap_cache_and_policy_equal_todays,
    tm6_digest_refits_once_on_the_balancers_refusal,
    tm6_commit_message_fails_with_the_actionable_overflow_error,
]

if __name__ == "__main__":
    st.run(TESTS, cleanup=(BAL_SRV.shutdown,))
