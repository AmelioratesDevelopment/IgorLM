#!/usr/bin/env python3
"""Tests for describe_image's vision routing, budget and failure ledger
(plan bug_describe_image_failures, Phases 1-2).

Why this exists (2026-10-12): every cold describe_image call first POSTed to LM Studio,
which JIT-loads the vision model on a GPU the 35B chat model has already filled: three
SIGABRTs and about 6 s before the code fell back to its own CPU llama-server. The
"hard wall-clock cap" in _post_chat did not cap anything, and five of the seven error
exits in describe_image wrote no ledger row.

HERMETIC: before server.py is imported, its documented env knobs point every external
dependency at something absent, so an unstubbed path can never touch the live stack:
IGORLM_LMS names a missing binary (every `lms` call returns rc 127), IGORLM_LMSTUDIO
and IGORLM_VISION_PORT name closed localhost ports, and IGORLM_VISION_VRAM_MB is so
high that the resolver never chooses an LM Studio load. That is configuration, not a
test double. The only doubles are the four the user approved in chat on 2026-10-12
(RTM-01..RTM-04), and bug_vision_two_variants' RTM-01 and RTM-02 (the `server._lms` replay,
approved by the user on 2026-11-18); each says so in its docstring.

bug_vision_two_variants fixtures: lms_ls_vision_two_variants.json and
lms_ps_vision_jit_variant.json (synthetic, in the shapes LM Studio printed; each "_source"
describes it), and lms_get_already_downloaded.txt: an `lms get` output as
IgorLM logged it (run-20261118-111724.log:1398-1406, byte for byte, IgorLM's own
"igorlm: vision resolution -> failed: download failed (rc=0): " prefix removed). It is the
last 300 characters of what lms printed, so it starts mid-word ("lving download plan").

Fixtures in tests/fixtures/ were captured read-only on 2026-10-12 11:35:
lms_ps_idle_remote.json (`lms ps --json`), lms_ls_vision.json (the two
qwen3-vl-4b-instruct rows of `lms ls --json`), llama_server_models.json (GET /v1/models
of the own engine). Only the machine-specific values were then replaced (de-branding
rule, test_repo_layout): the LM Link device hash, the remote instances' name prefix and
the home directory. Shapes, keys and every other value are as captured.

Run: .venv/bin/python tests/test_vision_resolution.py (from the repo root)
"""
import contextlib
import copy
import io
import json
import os
import socket
import sys
import tempfile
import threading
import time
import urllib.error

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIXTURES = os.path.join(ROOT, "tests", "fixtures")
sys.path.insert(0, ROOT)

LOCAL_ONLY_CONFIG = """
[engine.local]
url = "http://127.0.0.1:1234"
model = "test-local-model"
context_budget = 8192
"""


def _closed_port():
    """A localhost port nothing listens on (bound once, then released)."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


_cfg = tempfile.NamedTemporaryFile("w", suffix=".toml", delete=False)
_cfg.write(LOCAL_ONLY_CONFIG)
_cfg.close()
os.environ["IGORLM_BACKENDS"] = _cfg.name
os.environ["IGORLM_LMS"] = os.path.join(tempfile.gettempdir(), "no-such-dir", "lms")
os.environ["IGORLM_LMSTUDIO"] = f"http://127.0.0.1:{_closed_port()}/v1"
os.environ["IGORLM_VISION_PORT"] = str(_closed_port())
os.environ["IGORLM_VISION_VRAM_MB"] = str(10 ** 9)
from igorlm import server  # noqa: E402

DESCRIBE = getattr(server.describe_image, "fn", server.describe_image)


def _fixture(name):
    with open(os.path.join(FIXTURES, name)) as f:
        return json.load(f)


def _vision_row(**changes):
    """A VISION_MODEL `lms ps` row, shaped like the real local row in the fixture."""
    row = copy.deepcopy(_fixture("lms_ps_idle_remote.json")[0])
    row.update(modelKey=server.VISION_MODEL, identifier=server.VISION_MODEL, vision=True)
    row.update(changes)
    return row


def _reply(content):
    return {"choices": [{"message": {"content": content}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 90, "completion_tokens": 7}}


def _rows(path):
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return [json.loads(line) for line in f]


@contextlib.contextmanager
def isolated_state():
    """Ledger, pidfile and argv sidecar in a temp dir; vision and own-engine state reset
    and restored; any resolver thread a test started is joined before the next test."""
    names = ("LEDGER_DIR", "LEDGER", "_OWN_PIDFILE", "_OWN_ARGSFILE")
    saved = {k: getattr(server, k) for k in names if hasattr(server, k)}
    saved_state, saved_own = dict(server._vision_state), dict(server._own)
    with tempfile.TemporaryDirectory() as d:
        server.LEDGER_DIR = d
        server.LEDGER = os.path.join(d, "ledger.jsonl")
        server._OWN_PIDFILE = os.path.join(d, "vision-server.pid")
        if "_OWN_ARGSFILE" in saved:
            server._OWN_ARGSFILE = os.path.join(d, "vision-server.args")
        server._vision_state.update(state="unknown", detail="", ts=0.0)
        server._own.update(pid=None, last=0.0)
        try:
            yield d
        finally:
            th = server._vision_thread
            if th is not None:
                th.join(10)
            for k, v in saved.items():
                setattr(server, k, v)
            server._vision_state.update(saved_state)
            server._own.update(saved_own)


@contextlib.contextmanager
def stubbed(**stubs):
    """Replace module attributes of server for the duration, then restore them."""
    saved = {k: getattr(server, k) for k in stubs}
    for k, v in stubs.items():
        setattr(server, k, v)
    try:
        yield
    finally:
        for k, v in saved.items():
            setattr(server, k, v)


def _image(d, name="shot.png", data=b"\x89PNG\r\n\x1a\nnot really an image"):
    path = os.path.join(d, name)
    with open(path, "wb") as f:
        f.write(data)
    return path


# ---- RT-01: the probe counts only local, settled instances ----------------------------
def rt01_probe_counts_only_local_settled_instances():
    """RT-01 (H3, FR-1): an LM Link (remote) instance, an instance that is still loading
    and a row whose status field is missing (EC-11) are NOT 'loaded locally'. The old
    `_vision_probe` counted any row whose identifier or modelKey matched."""
    loaded = server._vision_loaded_locally
    assert loaded(_fixture("lms_ps_idle_remote.json")) is False     # no vision row today
    assert loaded(None) is False                                    # listing failed
    assert loaded([]) is False
    remote = _vision_row(identifier="remote-" + server.VISION_MODEL,
                         deviceIdentifier="0123456789abcdef0123456789abcdef")
    assert loaded([remote]) is False, "an LM Link instance on another device is not local"
    assert loaded([_vision_row(status="loading")]) is False, "an in-flight JIT load"
    no_status = _vision_row()
    del no_status["status"]
    assert loaded([no_status]) is False, "EC-11: format drift fails safe (not loaded)"
    for status in ("idle", "processingPrompt", "generating"):
        assert loaded([_vision_row(status=status)]) is True, status
    assert loaded([remote, _vision_row()]) is True
    assert server._vision_remote_ids([remote, _vision_row()]) == ["remote-" + server.VISION_MODEL]
    assert server._vision_remote_ids(None) == []


# ---- RT-02: a healthy own engine is routed without a pid ------------------------------
def rt02_healthy_own_engine_is_routed_without_a_pid():
    """RT-02 (H5, FR-3, EC-3): routing depends on what serves the model, never on whether
    a pid or pidfile is known. Neither endpoint means 'resolve first' (None), never
    LM Studio, whose JIT load is what crashes on a full GPU (FR-2)."""
    own = (server._own_base(), server.VISION_MODEL)
    assert server._pick_vision_endpoint(True, False) == own
    assert server._pick_vision_endpoint(True, True) == own
    assert server._pick_vision_endpoint(False, True) == (server.LMSTUDIO, server.VISION_MODEL)
    assert server._pick_vision_endpoint(False, False) is None
    assert server._models_list_has_vision(_fixture("llama_server_models.json")) is True
    assert server._models_list_has_vision({"data": [{"id": "some-other-model"}]}) is False
    assert server._models_list_has_vision({}) is False
    assert server._models_list_has_vision(None) is False


# ---- RT-03 / T-1: own-engine argv ------------------------------------------------------
def _flag(args, name):
    return args[args.index(name) + 1]


def rt03_own_engine_argv_has_capacity_flags():
    """RT-03 (H2, FR-5): one slot (no shared 8,192-token KV pool to co-evict), a cap on
    image tokens and an explicit thread count, keeping CPU-only placement."""
    args = server._own_engine_args("/b/llama-server", "/m/w.gguf", "/m/mmproj-F16.gguf")
    assert args[:3] == ["/b/llama-server", "--model", "/m/w.gguf"], args
    assert _flag(args, "--parallel") == "1", args
    assert int(_flag(args, "--threads")) >= 1, args
    assert int(_flag(args, "--image-max-tokens")) >= 1, args
    assert _flag(args, "-ngl") == "0", args
    assert _flag(args, "--ctx-size") == str(server.VISION_CTX), args
    assert _flag(args, "--port") == str(server.VISION_OWN_PORT), args
    assert _flag(args, "--mmproj") == "/m/mmproj-F16.gguf", args
    assert "--mmproj" not in server._own_engine_args("/b/llama-server", "/m/w.gguf", None)


def t1_engine_argv_and_budget_honour_their_env_knobs():
    """T-1 (FR-5, FR-6): IGORLM_VISION_THREADS, IGORLM_VISION_IMAGE_MAX_TOKENS and
    IGORLM_VISION_BUDGET_S are read when used; a garbage value falls back to the default."""
    knobs = ("IGORLM_VISION_THREADS", "IGORLM_VISION_IMAGE_MAX_TOKENS",
             "IGORLM_VISION_BUDGET_S")
    saved = {k: os.environ.get(k) for k in knobs}
    try:
        os.environ.update(IGORLM_VISION_THREADS="6", IGORLM_VISION_IMAGE_MAX_TOKENS="512",
                          IGORLM_VISION_BUDGET_S="30")
        args = server._own_engine_args("/b/llama-server", "/m/w.gguf", None)
        assert _flag(args, "--threads") == "6", args
        assert _flag(args, "--image-max-tokens") == "512", args
        assert server._vision_budget_s() == 30
        for k in knobs:
            os.environ[k] = "lots"
        args = server._own_engine_args("/b/llama-server", "/m/w.gguf", None)
        assert _flag(args, "--image-max-tokens") == "1024", args
        assert server._vision_budget_s() == 240
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def ec10_stale_adopted_engine_is_restarted_when_idle():
    """EC-10 (FR-5, Task 2.2): an engine whose recorded argv differs from today's (or has
    no record: started by older code) is stopped once idle 60 s, and restarted with the
    current argv on next use. A current engine waits for the normal VISION_TTL."""
    due = server._own_reap_due
    assert due(61, stale=True) is True
    assert due(30, stale=True) is False
    assert due(61, stale=False) is False
    assert due(server.VISION_TTL + 1, stale=False) is True
    a = server._own_engine_args("/b/llama-server", "/m/w.gguf", None)
    b = a[:-1] + ["2048"]
    assert server._argv_digest(a) == server._argv_digest(list(a))
    assert server._argv_digest(a) != server._argv_digest(b)


# ---- RT-04 / T-2: a failed listing is "unknown", never "absent" -----------------------
def rt04_listing_failure_is_unknown_not_absent():
    """RT-04 (H4, FR-8): `lms ls` failing while LM Studio wakes up must not read as 'no
    local copy' — that started a futile 3.3 GB `lms get` after 8 boots."""
    rows = _fixture("lms_ls_vision.json")
    assert server._local_copy_state(None) is None
    assert server._local_copy_state(rows) is True
    assert server._local_copy_state([r for r in rows if r.get("deviceIdentifier")]) is False
    assert server._local_copy_state([]) is False
    assert sum(server.VISION_BOOT_RETRY_S) <= 300, "boot retries stay within 5 minutes"


def t2_should_download_only_on_confirmed_absence():
    """T-2 (FR-8)."""
    assert server._should_download(None) is False
    assert server._should_download(False) is True
    assert server._should_download(True) is False


# ---- T-3: budget arithmetic and the stage-naming error --------------------------------
def t3_budget_arithmetic_and_error_text():
    """T-3 (FR-6): the remaining budget never goes negative; the error names the stage
    and the elapsed seconds; a timed-out request is attributed to the right stage."""
    assert server._budget_left(100.0, 30, now=110.0) == 20.0
    assert server._budget_left(100.0, 30, now=500.0) == 0.0
    msg = server._budget_error("queue", 241.4, 240)
    assert msg.startswith("IGORLM ERROR"), msg
    assert "'queue'" in msg and "241 s" in msg and "240 s" in msg, msg
    assert server._timeout_stage(server.LMSTUDIO, queued=False) == "lmstudio"
    assert server._timeout_stage(server._own_base(), queued=True) == "queue"
    assert server._timeout_stage(server._own_base(), queued=False) == "inference"
    lane = server._VisionLane()
    first, second = lane.enter(), lane.enter()
    assert lane.queued(second) and not lane.queued(first)
    lane.leave(first)
    assert not lane.queued(second)


# ---- RT-09: input errors are ledgered -------------------------------------------------
def rt09_input_errors_are_ledgered():
    """RT-09 (FR-7): no-such-file and >8 MB returned IGORLM ERROR with no ledger row."""
    with isolated_state() as d:
        out = DESCRIBE(os.path.join(d, "missing.png"))
        assert out.startswith("IGORLM ERROR: no such file"), out
        big = os.path.join(d, "big.png")
        with open(big, "wb") as f:
            f.truncate(8_000_001)                        # sparse: no 8 MB write
        out = DESCRIBE(big)
        assert out.startswith("IGORLM ERROR: image is 8.0 MB"), out
        rows = _rows(server.LEDGER)
    assert len(rows) == 2, rows
    for r in rows:
        assert r["tool"] == "describe_image" and r["ok"] is False, r
        assert r["kind"] and isinstance(r["ms"], int) and r["ms"] >= 0, r
        assert r["detail"].startswith("IGORLM ERROR"), r


# ---- RTM-01: a cold call resolves before any POST -------------------------------------
def rtm01_cold_call_resolves_before_any_post():
    """RTM-01 (FR-2; mock APPROVED by user in chat 2026-10-12): `_vision_probe`,
    `_own_healthy`, `_post_chat` (a recorder) and `_ensure_own_vision` are stubbed, because
    the real cold path needs a full GPU and LM Studio (IT-01 covers it live). With the
    model not loaded locally and no own engine, nothing may be POSTed to LM Studio: the
    call resolves placement first, then posts to the engine the resolver started."""
    events, up = [], {"v": False}

    def probe():
        events.append("probe")
        return False, True

    def healthy(timeout=2):
        return up["v"]

    def ensure():
        events.append("ensure")
        up["v"] = True
        return True, "stub own engine"

    done = []

    def post(body, base=None, timeout=None):
        events.append(("post", base))
        done.append(time.time())
        return _reply("a red triangle")

    with isolated_state() as d, stubbed(_vision_probe=probe, _own_healthy=healthy,
                                        _ensure_own_vision=ensure, _post_chat=post):
        out = DESCRIBE(_image(d), "What is it?", 50)
        rows = _rows(server.LEDGER)
        last = server._own["last"]
    posts = [e for e in events if isinstance(e, tuple)]
    assert posts, events
    assert all(base != server.LMSTUDIO for _, base in posts), f"posted to LM Studio: {events}"
    assert "ensure" in events and events.index("ensure") < events.index(posts[0]), events
    assert "a red triangle" in out and out.startswith("(self-resolved"), out
    assert len(rows) == 1 and rows[0]["ok"] is True, rows
    assert last >= done[-1], "M1: the engine's idle clock restarts when the request ends"


# ---- RTM-02: a stale settled state does not skip the wait (7e8fd18) -------------------
def rtm02_stale_settled_state_does_not_skip_the_wait():
    """RTM-02 (H1, FR-4; mock APPROVED by user in chat 2026-10-12): `_resolve_vision` is
    stubbed with a 1 s sleeper that ends "failed", because the real one runs `lms`,
    downloads GBs or spawns llama-server. A kick on a state settled by an EARLIER
    resolution must wait for the new one; a second kick joins it (one resolver thread)."""
    def slow(load=True):
        time.sleep(1.0)
        server._set_vision_state("failed", "stub resolver")
        return "failed"

    with isolated_state(), stubbed(_resolve_vision=slow):
        server._vision_state.update(state="ready", detail="stale, from an earlier call")
        assert server._kick_vision_resolution(load=True) == "started"
        assert server._kick_vision_resolution(load=True) != "started", "one resolver thread"
        t = time.monotonic()
        ready = server._wait_vision(5)
        waited = time.monotonic() - t
    assert ready is False and waited >= 0.9, (ready, waited)


# ---- RTM-03: "vision model unavailable" is ledgered -----------------------------------
def _load_failure():
    body = json.dumps({"error": {"message": f'Failed to load model "{server.VISION_MODEL}"'}})
    return urllib.error.HTTPError(server.LMSTUDIO + "/chat/completions", 400, "Bad Request",
                                  {}, io.BytesIO(body.encode()))


def rtm03_unavailable_is_ledgered():
    """RTM-03 (FR-7; mock APPROVED by user in chat 2026-10-12): `_post_chat` (raises a 400
    load failure), `_resolve_vision` (ends "failed") and `_vision_fallback_model` (None) are
    stubbed, because reaching this branch for real needs a failed download. The loud
    'vision model unavailable' return must write exactly one ok:false ledger row."""
    def post(body, base=None, timeout=None):
        raise _load_failure()

    def resolve(load=True):
        server._set_vision_state("failed", "stub: nothing can serve it")
        return "failed"

    with isolated_state() as d, stubbed(_post_chat=post, _resolve_vision=resolve,
                                        _vision_fallback_model=lambda: None):
        out = DESCRIBE(_image(d), "What is it?", 50)
        rows = _rows(server.LEDGER)
    assert out.startswith("IGORLM ERROR: vision model unavailable"), out
    assert len(rows) == 1, rows
    assert rows[0]["ok"] is False and rows[0]["kind"] == "VisionUnavailable", rows
    assert isinstance(rows[0]["ms"], int) and rows[0]["ms"] >= 0, rows


# ---- RTM-04: _post_chat's cap is wall-clock -------------------------------------------
class TricklePeer:
    """A fake HTTP endpoint (RTM-04): answers any request with 200 headers announcing a
    100-byte body, then sends one byte per second for `seconds`, then closes."""

    def __init__(self, seconds):
        self.seconds, self.stop = seconds, threading.Event()
        self.sock = socket.socket()
        self.sock.bind(("127.0.0.1", 0))
        self.sock.listen(1)
        self.sock.settimeout(5)
        self.thread = threading.Thread(target=self._serve, daemon=True)

    def start(self):
        self.thread.start()
        return self.sock.getsockname()[1]

    def _serve(self):
        try:
            conn, _ = self.sock.accept()
        except OSError:
            return
        with conn:
            conn.settimeout(5)
            try:
                conn.recv(65536)
                conn.sendall(b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
                             b"Content-Length: 100\r\n\r\n{")
                for _ in range(self.seconds):
                    if self.stop.wait(1):
                        return
                    conn.sendall(b" ")
            except OSError:
                return                                   # the client cut the exchange

    def close(self):
        self.stop.set()
        self.thread.join(5)
        self.sock.close()


def rtm04_post_chat_cap_is_wall_clock():
    """RTM-04 (FR-6; mock APPROVED by user in chat 2026-10-12): a local socket peer trickles
    one body byte per second, because a real llama-server cannot be made to trickle
    deterministically. urllib's timeout restarts on every byte, and the old
    `with ThreadPoolExecutor` exit waited for the worker, so the call ran as long as the
    peer did (10 s) instead of stopping at its 2 s cap."""
    peer = TricklePeer(seconds=10)
    port = peer.start()
    err, t = None, time.monotonic()
    try:
        server._post_chat({"model": "m", "messages": []}, base=f"http://127.0.0.1:{port}/v1",
                          timeout=2)
    except Exception as e:                               # the type is asserted below
        err = e
    elapsed = time.monotonic() - t
    peer.close()
    assert isinstance(err, TimeoutError), f"{type(err).__name__}: {err} after {elapsed:.1f}s"
    # One second of slack on a workstation, times IGORLM_TEST_CPU_SCALE where a workflow
    # declares a slower machine (a hosted Windows runner took 3.0 s): far from the 10 s the
    # call took when the cap did not hold.
    slack = 1.0 * float(os.environ.get("IGORLM_TEST_CPU_SCALE") or 1)
    assert elapsed <= 2 + slack, f"cap was 2 s, call took {elapsed:.1f} s"
    assert "IGORLM ERROR" in server._err_text(err) and "2" in server._err_text(err)


# ---- gate follow-ups (quality report 2026-10-12: H1, M1, M2) ---------------------------
def h1_time_left_caps_the_whole_chat_call():
    """H1: _chat's remaining-time rule, extracted unchanged: no cap without a timeout; the
    seconds left of it; DeadlineExceeded (naming the cap) once none are left."""
    assert server._time_left(time.monotonic(), None) is None
    left = server._time_left(time.monotonic(), 5)
    assert 4 < left <= 5, left
    try:
        server._time_left(time.monotonic() - 7.1, 7)
    except server.DeadlineExceeded as e:
        assert e.seconds == 7 and "7s" in str(e), e
    else:
        raise AssertionError("no time left must raise DeadlineExceeded")


def m1_engine_idle_clock_counts_from_each_request_end():
    """M1: the reaper measured idle time from a request's START, so right after a deploy it
    could stop an old-flags engine 60-120 s into an answer. Each request to our engine now
    restarts the idle clock when it ends, however it ends, and the reaper never stops an
    engine with a request in flight. No double: the own port is a closed one, so the
    request fails at once (connection refused)."""
    with isolated_state():
        call = server._VisionCall(time.monotonic(), [{"role": "user", "content": "x"}], 5)
        t = time.time()
        for ep in ((server._own_base(), server.VISION_MODEL),
                   (server.LMSTUDIO, server.VISION_MODEL)):
            try:
                server._vision_post(call, ep)
            except OSError:
                pass
            else:
                raise AssertionError(f"{ep[0]} is a closed port; the post must fail")
            if ep[0] == server.LMSTUDIO:
                assert server._own["last"] == 0.0, "an LM Studio request is not our engine's"
            else:
                assert server._own["last"] >= t, "a failed request must restart the clock"
                server._own["last"] = 0.0
        assert not server._vision_lane.busy(), "every ticket is returned"
    due = server._own_reap_due
    assert due(server.VISION_TTL + 1, stale=True, busy=True) is False
    assert due(server.VISION_TTL + 1, stale=True, busy=False) is True


def m2_capped_command_is_killed_at_the_budget():
    """M2: describe_image's `lms` probes had fixed 60 s timeouts its budget did not bound.
    `_run_capped` (the subprocess runner behind `_lms`) cuts every command to what is left
    of this thread's _lms_deadline. No double: the command is this Python sleeping 10 s,
    passed in through the runner's argv; it does not pretend to be lms."""
    sleeper = [sys.executable, "-c", "import time; time.sleep(10)"]
    t = time.monotonic()
    with server._lms_deadline(t + 1.0):
        rc, out = server._run_capped(sleeper, 60)
    took = time.monotonic() - t
    assert rc == 124 and took <= 1.5, (rc, out, round(took, 2))
    t = time.monotonic()
    with server._lms_deadline(t - 1.0):                  # budget already spent
        rc, out = server._run_capped(sleeper, 60)
    assert rc == 124 and "not run" in out and time.monotonic() - t < 0.2, (rc, out)
    rc, out = server._run_capped([sys.executable, "-c", "print('ok')"], 60)
    assert (rc, out.strip()) == (0, "ok"), "outside a call, commands run normally"


def m2_lms_timeout_is_the_smaller_of_its_own_and_the_budget():
    """M2: the timeout each `lms` call gets is min(its own, the call's remaining budget);
    no deadline (outside describe_image) leaves it alone; <= 0 means 'do not start'."""
    cap = server._capped_timeout
    assert cap(60, None, 5.0) == 60
    assert cap(60, 100.0, 90.0) == 10.0
    assert cap(60, 200.0, 90.0) == 60
    assert cap(60, 100.0, 100.0) == 0.0
    assert cap(60, 100.0, 105.0) == -5.0


# ---- bug_vision_two_variants (2026-11-18): two variants of the vision model on disk ----------
# V-1 (laptop): with the Q4_K_M and Q8_0 files on disk LM Studio lists the local rows as
# `key@q4_k_m` / `key@q8_0`, and the LM Link peer's copy as a bare-key row with a
# `<devicehash>:` path prefix. Only the local @q4_k_m row may count as THE local copy.
TV_KEY = "qwen3-vl-4b-instruct"
TV_Q4 = f"{TV_KEY}@q4_k_m"
TV_Q8 = f"{TV_KEY}@q8_0"
TV_Q4_FILE = "lmstudio-community/Qwen3-VL-4B-Instruct-GGUF/Qwen3-VL-4B-Instruct-Q4_K_M.gguf"
TV_PEER = "a1b2c3d4e5f60718293a4b5c6d7e8f90"


def _two_variants():
    """The three V-1 rows: local @q4_k_m, local @q8_0, the peer's bare-key Q4_K_M copy."""
    return _fixture("lms_ls_vision_two_variants.json")["rows"]


def _jit_row(**changes):
    """The JIT-loaded local instance of E2 (identifier and modelKey `key@q4_k_m`)."""
    row = copy.deepcopy(_fixture("lms_ps_vision_jit_variant.json")["rows"][0])
    row.update(changes)
    return row


def _as_peer(row):
    """`row` as an LM Link peer lists it: device hash set, path prefixed with it."""
    return dict(row, deviceIdentifier=TV_PEER, path=f"{TV_PEER}:{row['path']}")


def _recorded_get_output():
    with open(os.path.join(FIXTURES, "lms_get_already_downloaded.txt"), encoding="utf-8") as f:
        return f.read()


def rt01_tv_two_local_variants_are_a_local_copy():
    """RT-01 (FR-1, blast radius #1): the incident. Two `key@quant` rows are a local copy."""
    assert server.VISION_MODEL == TV_KEY
    assert server._local_copy_state(_two_variants()) is True
    assert server._local_copy_state(_two_variants()[:2]) is True


def rt02_tv_one_bare_variant_unchanged_and_a_peer_copy_is_not_local():
    """RT-02 (NFR-4 guard): the recorded one-variant rows behave as before."""
    rows = _fixture("lms_ls_vision.json")
    assert server._local_copy_state(rows[:1]) is True
    assert server._local_copy_state(rows[1:]) is False
    assert server._local_copy_state(None) is None


def rt03_tv_peer_rows_never_count_and_the_local_variant_is_picked():
    """RT-03 (FR-5, EC-03, EC-04): both variants on a peer are no local copy; a local Q4 with
    a peer Q8 is, and the picked variant is the local one. V-1's three rows pick only the
    local @q4_k_m row (the peer's bare-key row is never local)."""
    q4, q8, peer = _two_variants()
    assert server._local_copy_state([_as_peer(q4), _as_peer(q8)]) is False
    assert server._vision_variant([_as_peer(q4), _as_peer(q8)]) is None
    assert server._local_copy_state([q4, _as_peer(q8)]) is True
    assert server._vision_variant([_as_peer(q8), q4])["modelKey"] == TV_Q4
    picked = server._vision_variant([peer, q8, q4])
    assert picked["modelKey"] == TV_Q4 and not picked["deviceIdentifier"], picked
    assert server._local_copy_state([peer]) is False


def rt04_tv_a_settled_local_instance_of_any_variant_is_loaded():
    """RT-04 (FR-3, blast radius #4, EC-05, EC-06): the JIT `key@q4_k_m` instance is loaded;
    on a peer it is not, and is listed as remote; a custom identifier with a family modelKey
    is loaded, and is the instance served."""
    jit = _jit_row()
    assert server._vision_loaded_locally([jit]) is True
    assert server._vision_instance([jit]) == TV_Q4
    remote = _jit_row(deviceIdentifier=TV_PEER)
    assert server._vision_loaded_locally([remote]) is False
    assert server._vision_remote_ids([remote]) == [TV_Q4]
    custom = _jit_row(identifier="spike-g3-key")
    assert server._vision_loaded_locally([custom]) is True
    assert server._vision_instance([custom]) == "spike-g3-key"
    assert server._vision_loaded_locally([_jit_row(status="loading")]) is False
    # EC-17: two variants loaded at once, the pinned one is served.
    q8 = _jit_row(identifier=TV_Q8, modelKey=TV_Q8, quantization={"name": "Q8_0", "bits": 8})
    assert server._vision_instance([q8, jit]) == TV_Q4
    # Prefix-similar keys never count (EC-08).
    other = _jit_row(identifier="x", modelKey="qwen3-vl-4b-instruct-abliterated@q4_k_m")
    assert server._vision_loaded_locally([other]) is False


def rt05b_tv_the_endpoint_posts_the_instance_identifier():
    """RT-05b (FR-3): LM Studio is posted the loaded instance's identifier, never the bare
    key that would JIT-load another copy; a bare-key instance still gets VISION_MODEL."""
    pick = server._pick_vision_endpoint
    assert pick(False, True, instance=TV_Q4) == (server.LMSTUDIO, TV_Q4)
    assert pick(False, True, instance=server.VISION_MODEL) == (server.LMSTUDIO,
                                                               server.VISION_MODEL)
    assert pick(False, True) == (server.LMSTUDIO, server.VISION_MODEL)
    assert pick(True, True, instance=TV_Q4) == (server._own_base(), server.VISION_MODEL)
    assert pick(False, False, instance=TV_Q4) is None


def rt08_tv_the_own_cpu_engine_gets_the_pinned_variants_weights():
    """RT-08 (blast radius #3, the approved CPU placement): the own engine's weights are the
    local Q4_K_M file, whatever order lms lists the rows in; the peer's copy is never used.
    A temp models folder, never ~/.lmstudio."""
    with tempfile.TemporaryDirectory() as models:
        weights = os.path.join(models, *TV_Q4_FILE.split("/"))
        os.makedirs(os.path.dirname(weights))
        mmproj = os.path.join(os.path.dirname(weights), "mmproj-Qwen3-VL-4B-Instruct-F16.gguf")
        for p in (weights, mmproj):
            open(p, "wb").close()
        q4, q8, peer = _two_variants()
        for rows in ([q4, q8, peer], [peer, q8, q4]):
            got = server._vision_model_files_from(rows, models)
            assert got == (weights, mmproj), got
        assert server._vision_model_files_from([peer], models) == (None, None)
        assert server._vision_model_files_from(None, models) == (None, None)
        # D-1 on the CPU path: only Q8_0 on disk, the own engine gets the Q8_0 file.
        q8_weights = os.path.join(models, *q8["path"].split("/"))
        open(q8_weights, "wb").close()
        assert server._vision_model_files_from([q8, peer], models) == (q8_weights, mmproj)


def rt09_tv_the_get_identifier_comes_from_any_devices_variant_row():
    """RT-09 (blast radius #2, FR-5): a peer-only @q8_0 copy gives the Q8_0 repo URL; V-1's
    rows still give the pinned Q4_K_M URL; nothing listed gives the fallback."""
    q4, q8, peer = _two_variants()
    url = "https://huggingface.co/lmstudio-community/Qwen3-VL-4B-Instruct-GGUF"
    assert server._vision_get_identifier_from([_as_peer(q8)]) == url + "@q8_0"
    assert server._vision_get_identifier_from([peer]) == url + "@q4_k_m"
    assert server._vision_get_identifier_from([q8, peer, q4]) == url + "@q4_k_m"
    assert server._vision_get_identifier_from([]) == server.VISION_GET_FALLBACK
    assert server._vision_get_identifier_from(None) == server.VISION_GET_FALLBACK


def rt10_tv_the_download_outcome_says_what_lms_said():
    """RT-10 (FR-6, EC-12, EC-13): never "download failed" unless lms reported a failure;
    no ANSI residue and no word cut in half."""
    text = server._download_outcome(0, _recorded_get_output(), [], server.VISION_GET_FALLBACK)
    assert "already downloaded" in text and "no local copy IgorLM recognizes" in text, text
    assert "download failed" not in text and "\x1b" not in text and "lving" not in text, text
    assert server.VISION_GET_FALLBACK in text and "(local rows: none)" in text, text
    keyed = server._download_outcome(0, _recorded_get_output(), ["a", "b"], "x")
    assert "(local rows: a, b)" in keyed, keyed
    failed = server._download_outcome(1, "\x1b[?25lResolving...\x1b[0K\nError: x\n\n", [], "x")
    assert failed == "lms get failed (rc=1): Error: x", failed
    done = server._download_outcome(0, "done", [], "x")
    assert done == (f"lms get finished (rc=0), but lms ls still lists no local copy of "
                    f"{server.VISION_MODEL}"), done
    assert "download failed" not in done


class _ReplayLms:
    """RTM-01/RTM-02's approved `server._lms` stand-in: replays recorded `lms ps/ls --json`
    text (and, for `get`, a recorded reply), recording every argv."""

    def __init__(self, ps, ls, get=(0, "")):
        self.ps, self.ls, self.get, self.calls = ps, ls, get, []

    def __call__(self, *args, timeout=120, **_kw):
        self.calls.append(args)
        if args[:1] == ("ps",):
            return 0, json.dumps(self.ps)
        if args[:1] == ("ls",):
            return 0, json.dumps(self.ls)
        if args[:1] == ("get",):
            return self.get
        return 1, "not replayed"

    def verbs(self):
        return [a[0] for a in self.calls]


def rtm01_tv_two_variants_resolve_without_any_get():
    """RTM-01 (blast radius #1 end to end, NFR-2; mock APPROVED by user in chat 2026-11-18).
    The one double: `server._lms`, replaying the V-1 `lms ls` rows and an empty `lms ps`.
    The resolver ends "downloaded" with one `ps`, one `ls` and NO `get`."""
    lms = _ReplayLms([], _two_variants())
    with isolated_state(), stubbed(_lms=lms):
        server._vision_get_memo.clear()
        assert server._resolve_vision(load=False) == "downloaded", dict(server._vision_state)
    assert lms.verbs() == ["ps", "ls"], lms.calls


def rtm02_tv_already_downloaded_is_reported_and_not_retried():
    """RTM-02 (FR-6, FR-7, EC-12; mock APPROVED by user in chat 2026-11-18). The one double:
    `server._lms`, replaying listings with no recognizable row (the recorded chat row only)
    and the recorded "Model already downloaded" reply to `lms get`. The state is "failed"
    with FR-6(b)'s text; a second resolution in the same process runs no second `get`."""
    unrelated = [r for r in _fixture("lms_ps_idle_remote.json") if not r.get("deviceIdentifier")]
    lms = _ReplayLms([], unrelated, get=(0, _recorded_get_output()))
    with isolated_state(), stubbed(_lms=lms):
        server._vision_get_memo.clear()
        try:
            assert server._resolve_vision(load=False) == "failed"
            first = server._vision_state["detail"]
            assert "already downloaded" in first and "download failed" not in first, first
            assert "qwen3.6-35b-a3b" in first, f"the local rows are named: {first}"
            assert lms.verbs().count("get") == 1, lms.calls
            assert server._resolve_vision(load=False) == "failed"
            again = server._vision_state["detail"]
            assert "already downloaded" in again and "not run again" in again, again
            assert lms.verbs().count("get") == 1, f"no second lms get: {lms.calls}"
            # A changed listing (the user renamed or added a file) allows one more try.
            lms.ls = unrelated + [dict(unrelated[0], modelKey="something-new")]
            assert server._resolve_vision(load=False) == "failed"
            assert lms.verbs().count("get") == 2, lms.calls
        finally:
            server._vision_get_memo.clear()


def t_d1_tv_doctor_names_the_variant_used_when_the_pin_is_absent():
    """D-1 / EC-07: the pinned Q4_K_M absent, the local Q8_0 is the copy (no download) and
    doctor says which variant is used; with the pinned one present, no such note (NFR-4)."""
    q4, q8, _peer = _two_variants()
    note = server._vision_variant_note(server._vision_variant([q8]))
    assert TV_Q8 in note and "q4_k_m" in note, note
    assert server._vision_variant_note(server._vision_variant([q4, q8])) == ""
    assert server._vision_variant_note(None) == ""
    bare = _fixture("lms_ls_vision.json")[0]
    assert server._vision_variant_note(server._vision_variant([bare])) == ""
    # doctor's copy text (pure): the note follows "local copy on disk"; texts unchanged else.
    where = server._vision_copy_where(server._VisionProbe(False, True, (), variant=q8))
    assert where.startswith("local copy on disk") and TV_Q8 in where, where
    assert server._vision_copy_where(server._VisionProbe(False, True, (), variant=q4)) == \
        "local copy on disk"
    assert server._vision_copy_where(server._VisionProbe(False, False)) == "NO local copy"
    assert server._vision_copy_where((False, None)) == "local copy unknown: lms ls failed"
    # The READY line names a `key@quant` instance and the D-1 note; a bare one reads as before.
    line = server._vision_loaded_line(server._VisionProbe(True, True, (), variant=q8,
                                                          instance=TV_Q8))
    assert TV_Q8 in line and "pinned q4_k_m" in line and "READY" in line, line
    line = server._vision_loaded_line(server._VisionProbe(True, True, (), variant=q4,
                                                          instance=TV_Q4))
    assert TV_Q4 in line and "pinned" not in line, line
    assert server._vision_loaded_line((True, True)) == \
        f"vision     : READY — {server.VISION_MODEL} loaded in LM Studio"


def t_tv_fallback_and_listing_signature_rules():
    """M1/L2 of the quality gate: the stand-in is never the vision model on this machine, nor
    an instance named by a vision key (that name could JIT-load the local file once two
    variants are on disk); a peer instance under another identifier still stands in. FR-7's
    listing signature ignores LM Link rows."""
    other = _jit_row(identifier="peer-qwen3-vl-8b", modelKey="qwen3-vl-8b-instruct",
                     deviceIdentifier=TV_PEER)
    rows = [_jit_row(), _jit_row(deviceIdentifier=TV_PEER),
            _jit_row(identifier="spike-g3-key"), other]
    assert server._vision_fallback_from(rows) == "peer-qwen3-vl-8b"
    peer_custom = _jit_row(identifier="peer-vl", deviceIdentifier=TV_PEER)
    assert server._vision_fallback_from(rows[:3] + [peer_custom]) == "peer-vl"
    assert server._vision_fallback_from(rows[:3]) is None
    assert server._vision_fallback_from(None) is None
    q4, q8, peer = _two_variants()
    assert server._listing_signature([q4, q8, peer]) == server._listing_signature([q8, q4])
    assert server._listing_signature([q4]) != server._listing_signature([q4, q8])


TESTS = [rt01_probe_counts_only_local_settled_instances,
         rt02_healthy_own_engine_is_routed_without_a_pid,
         rt03_own_engine_argv_has_capacity_flags,
         t1_engine_argv_and_budget_honour_their_env_knobs,
         ec10_stale_adopted_engine_is_restarted_when_idle,
         rt04_listing_failure_is_unknown_not_absent,
         t2_should_download_only_on_confirmed_absence,
         t3_budget_arithmetic_and_error_text,
         rt09_input_errors_are_ledgered,
         rtm01_cold_call_resolves_before_any_post,
         rtm02_stale_settled_state_does_not_skip_the_wait,
         rtm03_unavailable_is_ledgered,
         rtm04_post_chat_cap_is_wall_clock,
         h1_time_left_caps_the_whole_chat_call,
         m1_engine_idle_clock_counts_from_each_request_end,
         m2_capped_command_is_killed_at_the_budget,
         m2_lms_timeout_is_the_smaller_of_its_own_and_the_budget,
         rt01_tv_two_local_variants_are_a_local_copy,
         rt02_tv_one_bare_variant_unchanged_and_a_peer_copy_is_not_local,
         rt03_tv_peer_rows_never_count_and_the_local_variant_is_picked,
         rt04_tv_a_settled_local_instance_of_any_variant_is_loaded,
         rt05b_tv_the_endpoint_posts_the_instance_identifier,
         rt08_tv_the_own_cpu_engine_gets_the_pinned_variants_weights,
         rt09_tv_the_get_identifier_comes_from_any_devices_variant_row,
         rt10_tv_the_download_outcome_says_what_lms_said,
         rtm01_tv_two_variants_resolve_without_any_get,
         rtm02_tv_already_downloaded_is_reported_and_not_retried,
         t_d1_tv_doctor_names_the_variant_used_when_the_pin_is_absent,
         t_tv_fallback_and_listing_signature_rules]

if __name__ == "__main__":
    failed = 0
    for t in TESTS:
        try:
            t()
            print(f"PASS {t.__name__}")
        except Exception as e:                           # report every failure, keep going
            failed += 1
            print(f"FAIL {t.__name__}: {type(e).__name__}: {e}")
    print(f"{len(TESTS) - failed}/{len(TESTS)} passed")
    sys.exit(1 if failed else 0)
