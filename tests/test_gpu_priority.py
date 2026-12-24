#!/usr/bin/env python3
"""Tests for bug_lmstudio_autostart_vram_order, Bug B: the chat model comes first on the GPU.

Why this exists (2026-10-18 19:38:44): doctor(fix=True) started the chat-stack resolution and
the vision resolution as two independent threads. _place_vision read free VRAM after the chat
`lms load` had begun but before its 12,190.81 MiB weights buffer was allocated, saw plenty, and
loaded the vision model at gpu=max (5,010 MiB). The chat allocation then failed with `unable to
allocate CUDA0 buffer`. Nothing in the healer could take the GPU back: seven more chat loads and
three JIT loads failed the same way until vision was unloaded by hand.

HERMETIC: before server.py is imported, its documented env knobs point every external
dependency at something absent. IGORLM_LMS and IGORLM_NVIDIA_SMI name missing binaries;
IGORLM_LMSTUDIO, IGORLM_BALANCER and IGORLM_VISION_PORT name closed localhost ports;
IGORLM_LMSTUDIO_HOME is an empty temp dir, so no LM Studio install is detected and nothing
can be launched. That is configuration, not a test double. The only doubles are RTM-B1 and
RTM-B2, approved by the user in chat on 2026-10-18, and bug_vision_two_variants' RTM-03
(`server._lms` and `server._free_vram_mb`, approved by the user on 2026-11-18); each says so
in its docstring. EC-14c (added with the Windows port) stands a program that prints pids in
for `nvidia-smi`, for the reason its docstring gives; it is NOT yet approved by the user.

Fixtures are literal text from the incident: the `lms load` output journalled at 19:38:55,
LM Studio's own log line of the same second and the ledger's 400 body of 19:39:00 (all
verbatim), and the `lms ps` / `lms ls` row shapes in tests/fixtures/.

Run: .venv/bin/python tests/test_gpu_priority.py (from the repo root)
"""
import contextlib
import copy
import io
import json
import os
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIXTURES = os.path.join(ROOT, "tests", "fixtures")
sys.path.insert(0, ROOT)


def _closed_port():
    """A localhost port nothing listens on (bound once, then released)."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


_NOWHERE = os.path.join(tempfile.gettempdir(), "no-such-dir-igorlm-gpu-test")
_cfg = tempfile.NamedTemporaryFile("w", suffix=".toml", delete=False)
_cfg.write(f"""
[engine.local]
url = "http://127.0.0.1:{_closed_port()}"
model = "test-local-model"
context_budget = 8192
""")
_cfg.close()
_LMS_HOME = tempfile.mkdtemp(prefix="igorlm-lms-home-")
os.environ["IGORLM_BACKENDS"] = _cfg.name
os.environ["IGORLM_LMS"] = os.path.join(_NOWHERE, "lms")
os.environ["IGORLM_NVIDIA_SMI"] = os.path.join(_NOWHERE, "nvidia-smi")
os.environ["IGORLM_LMSTUDIO"] = f"http://127.0.0.1:{_closed_port()}/v1"
os.environ["IGORLM_BALANCER"] = f"http://127.0.0.1:{_closed_port()}/v1"
os.environ["IGORLM_VISION_PORT"] = str(_closed_port())
os.environ["IGORLM_DAEMON_PORT"] = str(_closed_port())     # doctor's bind probe: never :1236
os.environ["IGORLM_LMSTUDIO_HOME"] = _LMS_HOME
os.environ["IGORLM_VISION_VRAM_MB"] = "5000"
for _k in ("IGORLM_CHAT_MODEL", "IGORLM_CHAT_VRAM_HEADROOM_MB", "IGORLM_LMS_WAKE_GATE",
           "IGORLM_LMSTUDIO_AUTOSTART"):
    os.environ.pop(_k, None)
from igorlm import server  # noqa: E402
from igorlm.hostos import procs as hostprocs  # noqa: E402
sys.path.insert(0, os.path.join(ROOT, "tests"))
import standin  # noqa: E402  (stand-in programs both systems can start)

DOCTOR = getattr(server.doctor, "fn", server.doctor)

# `lms load qwen3.6-35b-a3b` as journalled at 2026-10-18 19:38:55 (the journal split the
# message into lines; joined back with the newlines lms printed). Verbatim, escapes included.
LMS_OOM_OUT = ("-a3b 66% ⠸\x1b[?25l\n"
               "Loading qwen3.6-35b-a3b 66% ⠸\x1b[?25l\n"
               "Loading qwen3.6-35b-a3b 66% ⠼\x1b[?25l\n"
               "Loading qwen3.6-35b-a3b 66% ⠴\x1b[?25l\n"
               "Loading qwen3.6-35b-a3b 66% ⠴\x1b[?25l\n"
               "Loading qwen3.6-35b-a3b 66% ⠦\n"
               "\x1b[K\x1b[?25hError: Failed to load model.\n"
               "   (X) CAUSE\n"
               "error loading model: unable to allocate CUDA0 buffer")
# LM Studio's own server log, same second (verbatim).
LMSTUDIO_LOG_OOM = ("[2026-10-18 19:38:55][DEBUG] 0.10.677.674 E "
                    "ggml_backend_cuda_buffer_type_alloc_buffer: allocating 12190.81 MiB on "
                    "device 0: cudaMalloc failed: out of memory")
# The ledger row of 2026-10-18 19:39:00: its detail after "HTTP 400: ", i.e. the balancer's
# relay of LM Studio's JIT-load failure, cut at 200 characters by the ledger (verbatim).
LEDGER_400_BODY = ('{"error": {"message": "{\\n    \\"error\\": {\\n        \\"message\\": '
                   '\\"Failed to load model \\\\\\"qwen3.6-35b-a3b\\\\\\". Error: Failed to load '
                   'model.\\",\\n        \\"type\\": \\"invalid_request_error\\",\\n        ')
OVERFLOW_400_BODY = ('{"error": {"message": "request (9000 tokens) exceeds the available '
                     'context size (8192 tokens), try increasing it"}}')


def _fixture(name):
    with open(os.path.join(FIXTURES, name)) as f:
        return json.load(f)


def _ps_row(identifier, model_key=None, device=None, status="idle", vision=False):
    """An `lms ps --json` row shaped like the captured local chat row."""
    row = copy.deepcopy(_fixture("lms_ps_idle_remote.json")[0])
    row.update(identifier=identifier, modelKey=model_key or identifier, deviceIdentifier=device,
               status=status, vision=vision)
    return row


REMOTE_HASH = "0123456789abcdef0123456789abcdef"


def _remote_rows():
    """The captured LM Link (remote) rows: never local, never unloaded."""
    return [r for r in _fixture("lms_ps_idle_remote.json") if r.get("deviceIdentifier")]


@contextlib.contextmanager
def isolated():
    """State files in a temp dir; stack, vision and hold-off state reset and restored; the
    settle and VRAM-release waits off (timing knobs, not doubles); any resolver thread a
    test started is joined before the next test."""
    names = ("LEDGER_DIR", "LEDGER", "_OWN_PIDFILE", "_OWN_ARGSFILE", "STACK_SETTLE_S",
             "VRAM_RELEASE_S")
    saved = {k: getattr(server, k) for k in names if hasattr(server, k)}
    saved_stack, saved_vision = dict(server._stack_state), dict(server._vision_state)
    hold = getattr(server, "_chat_hold", None)
    saved_hold = dict(hold) if hold is not None else None
    with tempfile.TemporaryDirectory() as d:
        server.LEDGER_DIR = d
        server.LEDGER = os.path.join(d, "ledger.jsonl")
        server._OWN_PIDFILE = os.path.join(d, "vision-server.pid")
        server._OWN_ARGSFILE = os.path.join(d, "vision-server.args")
        server.STACK_SETTLE_S = 0
        server.VRAM_RELEASE_S = 0
        server._stack_state.update(state="unknown", detail="", ts=0.0)
        server._vision_state.update(state="unknown", detail="", ts=0.0)
        if hold is not None:
            hold.update(until=0.0, why="")
        try:
            yield d
        finally:
            for th in (server._stack_thread, server._vision_thread):
                if th is not None:
                    th.join(15)
            for k, v in saved.items():
                setattr(server, k, v)
            server._stack_state.clear()
            server._stack_state.update(saved_stack)
            server._vision_state.clear()
            server._vision_state.update(saved_vision)
            if hold is not None:
                hold.clear()
                hold.update(saved_hold)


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


# ---- RT-B1..RT-B3: the placement gate ---------------------------------------------------
def rt_b1_vision_stays_off_the_gpu_while_the_chat_model_is_still_loading():
    """RT-B1 (FR-B1, the 19:38:44 race): 15,900 MiB looked free because the chat load had not
    allocated yet. With a local chat model required and not resident, vision goes to CPU."""
    assert server._vision_gpu_ok(free_mb=15900, chat_required=True, chat_resident=False,
                                 need_mb=5000, headroom_mb=1024) is False


def rt_b2_once_chat_is_resident_vision_needs_its_own_room_plus_headroom():
    """RT-B2 (FR-B1): 880 MiB free (this host now) gives CPU; 6,100 >= 5,000 + 1,024 gives GPU;
    6,000 leaves the chat model less than its headroom, so CPU."""
    ok = server._vision_gpu_ok
    assert ok(free_mb=880, chat_required=True, chat_resident=True, need_mb=5000,
              headroom_mb=1024) is False
    assert ok(free_mb=6100, chat_required=True, chat_resident=True, need_mb=5000,
              headroom_mb=1024) is True
    assert ok(free_mb=6000, chat_required=True, chat_resident=True, need_mb=5000,
              headroom_mb=1024) is False
    assert ok(free_mb=6024, chat_required=True, chat_resident=True, need_mb=5000,
              headroom_mb=1024) is True, "the boundary is inclusive"


def rt_b3_without_a_local_chat_model_todays_free_vram_rule_is_kept():
    """RT-B3 (FR-B1): a host with no local chat engine keeps the old rule, free >= need."""
    ok = server._vision_gpu_ok
    assert ok(free_mb=5000, chat_required=False, chat_resident=False, need_mb=5000,
              headroom_mb=1024) is True
    assert ok(free_mb=4999, chat_required=False, chat_resident=False, need_mb=5000,
              headroom_mb=1024) is False


def t_b1_resident_means_a_local_settled_row_and_the_headroom_knob_is_read_per_use():
    """FR-B1 inputs: a chat row counts as resident only when it is local and settled (an LM
    Link row, an unknown status or an in-flight status does not); EC-18: with no CHAT_MODEL
    the gate does not apply; IGORLM_CHAT_VRAM_HEADROOM_MB is read per use."""
    # feature_lmstudio_multi_engine Task 3.2 (deliberate edit): the import-time CHAT_MODEL is
    # gone; the model is read live through server._autoload_engine(), same value.
    m = server._autoload_engine()["model"]
    settled = server._is_local_settled_row
    assert settled(_ps_row(m), m) is True
    assert settled(_ps_row(m, status="generating"), m) is True
    assert settled(_ps_row(m, device=REMOTE_HASH), m) is False, "an LM Link instance"
    assert settled(_ps_row(m, status="loading"), m) is False, "an in-flight load"
    no_status = _ps_row(m)
    del no_status["status"]
    assert settled(no_status, m) is False, "format drift fails safe"
    assert settled(_ps_row("other-model"), m) is False
    assert server._chat_resident([_ps_row(m, device=REMOTE_HASH), _ps_row(m)]) is True
    assert server._chat_resident(_remote_rows()) is False
    assert server._chat_resident(None) is False, "a failed listing is not resident"
    assert server._chat_required() is True, "a loopback local engine with a chat model"
    # Task 3.2 (deliberate edit): stubbing the removed constant would no longer reach
    # _chat_required(), so EC-18 stubs the accessor that replaced it.
    with stubbed(_autoload_engine=lambda: None):
        assert server._chat_required() is False, "EC-18: no chat model, no gate"
    saved = os.environ.get("IGORLM_CHAT_VRAM_HEADROOM_MB")
    try:
        assert server._chat_vram_headroom_mb() == 1024
        os.environ["IGORLM_CHAT_VRAM_HEADROOM_MB"] = "2048"
        assert server._chat_vram_headroom_mb() == 2048
        os.environ["IGORLM_CHAT_VRAM_HEADROOM_MB"] = "lots"
        assert server._chat_vram_headroom_mb() == 1024
    finally:
        if saved is None:
            os.environ.pop("IGORLM_CHAT_VRAM_HEADROOM_MB", None)
        else:
            os.environ["IGORLM_CHAT_VRAM_HEADROOM_MB"] = saved


def ec14_no_nvidia_smi_means_no_free_vram_and_no_orphans():
    """EC-14: without nvidia-smi (here IGORLM_NVIDIA_SMI names nothing) free VRAM is 0, so
    vision goes to CPU, and the orphan reaper finds nothing to kill."""
    assert server._free_vram_mb() == 0
    assert server._orphan_engines() == []


# ---- the orphan rule (the healer's step 1), one rule on Linux and Windows ------------------
ENGINE_PATH = os.path.join("home", ".lmstudio", "extensions", "backends",
                           "llama.cpp-x86_64-avx2-9.9.9", "llama-server")
# Starts one sleeping process with the command line in argv[1:], holding none of this
# process's pipes, prints its pid and exits: the started process's starter is then gone.
LEAVES_ONE = ("import subprocess, sys; print(subprocess.Popen([sys.executable, *sys.argv[1:]], "
              "stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, "
              "stderr=subprocess.DEVNULL).pid, flush=True)")
FAKE_SMI_PY = '''
"""A stand-in for nvidia-smi: prints the pids in the file beside it, one per line."""
import os, sys
with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "pids")) as f:
    sys.stdout.write(f.read())
'''


def _left_behind(script, *args):
    """A sleeping process with `args` on its command line whose starter has exited."""
    r = subprocess.run([sys.executable, "-c", LEAVES_ONE, script, *args],
                       capture_output=True, text=True, timeout=30)
    assert r.returncode == 0, r.stderr
    return int(r.stdout)


def _foreign_adopter(pid):
    """The name of the process a Linux orphan was handed to when that is neither init nor
    systemd (a subreaper of the test environment: WSL's "Relay(n)"); None elsewhere. The
    orphan rule knows only init and systemd, so there an orphan does not read as one."""
    adopter = hostprocs.parent(pid)
    if not adopter or adopter == 1 or not os.path.isdir("/proc"):
        return None
    try:
        with open(f"/proc/{adopter}/comm") as f:
            name = f.read().strip()
    except OSError:
        return None
    return None if name == "systemd" else name


def ec14b_an_lmstudio_engine_is_told_by_its_command_line_on_both_systems():
    """The rule's first half, pure: an LM Studio llama-server engine is a command line naming
    llama-server under `.lmstudio/extensions/backends/`, whichever separator the system
    writes paths with (Linux and Windows command lines are read the same way)."""
    is_engine = server._is_lmstudio_engine
    posix = "/home/u/.lmstudio/extensions/backends/llama.cpp-linux-x86_64-avx2-2.73.0/llama-server"
    win = ("C:\\Users\\u\\.lmstudio\\extensions\\backends\\"
           "llama.cpp-win-x86_64-avx2-2.73.0\\llama-server.exe")
    assert is_engine([posix, "--model", "/m/w.gguf"]) and is_engine([win, "--port", "1"])
    assert not is_engine(["/usr/bin/llama-server", "--model", "/m/w.gguf"]), "not LM Studio's"
    assert not is_engine([posix.replace("llama-server", "node")]), "not an engine"
    assert not is_engine([]) and not is_engine(None)


def ec14c_only_an_orphaned_engine_of_this_user_is_reaped():
    """The healer's step 1 on real processes. Each is this interpreter, asleep, with the
    command line that makes it an engine or not (the rule reads the command line):
      * an engine whose starter has exited is an orphan and is stopped,
      * an engine whose starter (this test) lives is left running,
      * a process whose starter has exited but which is no engine is left running.
    The one double is `nvidia-smi` (server.NVIDIA_SMI names a stand-in that prints these
    pids): no test can put a real process on the GPU's compute list, and the reaper asks
    nvidia-smi only for that list of pids. Everything else is real: the command lines, the
    owner, the parent links and the stop (the 3 s the reaper then gives the driver is real
    time)."""
    saved = server.NVIDIA_SMI
    with isolated() as d:
        script = os.path.join(d, "sleeper.py")
        with open(script, "w") as f:
            f.write("import time\ntime.sleep(120)\n")
        tracked = subprocess.Popen([sys.executable, script, ENGINE_PATH])
        orphan = _left_behind(script, ENGINE_PATH, "--model", "w.gguf")
        bystander = _left_behind(script, "not-an-engine")
        pids = [tracked.pid, orphan, bystander]
        try:
            with open(os.path.join(d, "pids"), "w") as f:
                f.write("".join(f"{p}\n" for p in pids))
            server.NVIDIA_SMI = standin.program(d, "nvidia-smi", FAKE_SMI_PY)
            deadline = time.monotonic() + 10
            while (not all(hostprocs.cmdline(p) for p in pids)) and time.monotonic() < deadline:
                time.sleep(0.05)
            assert server._is_orphan_engine(tracked.pid) is False, "its starter lives"
            assert server._is_orphan_engine(bystander) is False, "no engine"
            home = _foreign_adopter(orphan)
            if home:
                assert server._orphan_engines() == []
                print(f"  SKIP (ec14c, the reaped case): this environment hands orphans to "
                      f"{home!r}, not to init or systemd")
                return
            assert server._is_orphan_engine(orphan) is True
            assert server._orphan_engines() == [orphan], server._orphan_engines()
            server._reap_orphans()
            deadline = time.monotonic() + 10
            while hostprocs.running_since(orphan) is not None and time.monotonic() < deadline:
                time.sleep(0.05)
            assert hostprocs.running_since(orphan) is None, "the orphaned engine still runs"
            assert tracked.poll() is None, "a tracked engine was stopped"
            assert hostprocs.running_since(bystander) is not None, "a bystander was stopped"
            assert server._orphan_engines() == []
        finally:
            server.NVIDIA_SMI = saved
            for pid in (orphan, bystander):
                hostprocs.end_group(pid, now=True)
            tracked.kill()
            tracked.wait(10)


# ---- RT-B4..RT-B6: classifying the failures --------------------------------------------
def rt_b4_a_cuda_out_of_memory_load_failure_is_recognised():
    """RT-B4 (FR-B3): the verbatim 19:38:55 lms output and LM Studio's cudaMalloc line read as
    gpu-oom; a missing lms (rc 127), the not-running gate and empty output read as other."""
    classify = server._classify_load_failure
    assert classify(LMS_OOM_OUT) == "gpu-oom"
    assert classify(LMSTUDIO_LOG_OOM) == "gpu-oom"
    assert classify("lms not found at /nowhere/lms") == "other"
    assert classify("LM Studio is not running") == "other"
    assert classify("") == "other"
    assert classify(None) == "other"


def rt_b5_recovery_unloads_only_local_instances_of_the_vision_model():
    """RT-B5 (FR-B3, FR-B4, EC-16): a local VISION_MODEL row is unloaded, every local instance
    of it (a hand-loaded second one too). An LM Link vision row is never touched, and another
    local model is never unloaded: it is named in the refusal instead."""
    v = server.VISION_MODEL
    plan = server._gpu_recovery_plan
    local_vision = _ps_row(v, vision=True)
    remote_vision = _ps_row("remote-" + v, model_key=v, device=REMOTE_HASH, vision=True)
    user_model = _ps_row("user-26b-model")
    assert plan([local_vision] + _remote_rows(), "gpu-oom") == ("unload-vision", [v])
    second = _ps_row(v + ":2", model_key=v, vision=True)
    assert plan([local_vision, second], "gpu-oom") == ("unload-vision", [v, v + ":2"])
    assert plan([local_vision, user_model], "gpu-oom") == ("unload-vision", [v])
    action, why = plan([remote_vision] + _remote_rows(), "gpu-oom")
    assert action == "refuse" and "none" in why and "remote-" not in why, why
    action, why = plan([user_model, remote_vision], "gpu-oom")
    assert action == "refuse" and "user-26b-model" in why, why
    action, why = plan([local_vision], "other")
    assert action == "refuse", "only a GPU out-of-memory failure is recovered"
    action, why = plan(None, "gpu-oom")
    assert action == "refuse" and "lms ps" in why, why


def rt_b6_a_400_failed_to_load_the_chat_model_counts_as_a_stack_failure():
    """RT-B6 (FR-B5): the verbatim 19:39:00 ledger body names the chat model inside two layers
    of JSON escaping. An overflow 400, another model's id, a longer id and another status are
    not this failure. Through _is_stack_failure the 400 now heals."""
    is400 = server._is_chat_load_400
    assert is400(400, LEDGER_400_BODY, model="qwen3.6-35b-a3b") is True
    assert is400(400, LEDGER_400_BODY, model="test-local-model") is False
    assert is400(400, OVERFLOW_400_BODY, model="qwen3.6-35b-a3b") is False
    assert is400(502, LEDGER_400_BODY, model="qwen3.6-35b-a3b") is False
    assert is400(400, 'Failed to load model "qwen3.6-35b-a3b-v2"', model="qwen3.6-35b-a3b") is False
    assert is400(400, LEDGER_400_BODY, model="") is False

    def http(code, body):
        return urllib.error.HTTPError("http://x/v1/chat/completions", code, "err", {},
                                      io.BytesIO(body.encode()))
    inner = json.dumps({"error": {"message": f'Failed to load model '
                                             f'"{server._autoload_engine()["model"]}". '
                                             "Error: Failed to load model."}}, indent=4)
    relayed = json.dumps({"error": {"message": inner}})
    assert server._is_stack_failure(http(400, relayed)) is True
    assert server._is_stack_failure(http(400, OVERFLOW_400_BODY)) is False
    assert server._is_stack_failure(http(404, relayed)) is False
    assert server._is_stack_failure(http(502, "bad gateway")) is True, "unchanged"


# ---- T-B7 / T-B8: the GPU-placement lock --------------------------------------------------
def t_b7_one_gpu_placement_at_a_time_across_threads():
    """T-B7 (FR-B2): while thread A holds the GPU-placement lock, thread B's non-blocking try
    reports busy at once and a blocking try gives up at its timeout; after A releases, B gets
    it. Real threads, a real flock on a file in the temp state dir."""
    with isolated() as d:
        held, release, got = threading.Event(), threading.Event(), {}

        def holder():
            with server._gpu_placement(blocking=True) as ok:
                got["a"] = ok
                held.set()
                release.wait(10)

        a = threading.Thread(target=holder)
        a.start()
        assert held.wait(5) and got["a"] is True

        def trier():
            t0 = time.monotonic()
            with server._gpu_placement(blocking=False) as ok:
                got["b"] = (ok, time.monotonic() - t0)
            t0 = time.monotonic()
            with server._gpu_placement(blocking=True, timeout=0.3) as ok:
                got["c"] = (ok, time.monotonic() - t0)

        b = threading.Thread(target=trier)
        b.start()
        b.join(5)
        assert got["b"][0] is False and got["b"][1] < 0.2, got
        assert got["c"][0] is False and got["c"][1] >= 0.25, got
        release.set()
        a.join(5)
        with server._gpu_placement(blocking=False) as ok:
            assert ok is True
        assert os.path.exists(os.path.join(d, "gpu-placement.lock"))


# The child takes the lock the way IgorLM does on this system (igorlm.hostos.locks: flock on
# Linux, a locked byte range on Windows), so the test holds on both.
CHILD_HOLDS_FLOCK = """
import sys, time
sys.path.insert(0, sys.argv[2])
from igorlm.hostos import locks
f = open(sys.argv[1], "a")
locks.acquire(f.fileno())
print("held", flush=True)
time.sleep(1.0)
"""


def t_b8_the_lock_holds_across_processes():
    """T-B8 (FR-B2): a real child process (the daemon / CLI --doctor case) holds the flock for
    1 s; the parent's non-blocking try is busy, and its blocking acquire succeeds once the
    child exits."""
    with isolated() as d:
        path = os.path.join(d, "gpu-placement.lock")
        child = subprocess.Popen([sys.executable, "-c", CHILD_HOLDS_FLOCK, path, ROOT],
                                 stdout=subprocess.PIPE, text=True)
        try:
            assert child.stdout.readline().strip() == "held"
            with server._gpu_placement(blocking=False) as ok:
                assert ok is False, "another process holds it"
            t0 = time.monotonic()
            with server._gpu_placement(blocking=True, timeout=10) as ok:
                waited = time.monotonic() - t0
                assert ok is True
            assert waited >= 0.3, waited
        finally:
            child.stdout.close()
            child.wait(5)


# ---- T-B9: doctor's vision detail ---------------------------------------------------------
def t_b9_doctor_shows_the_vision_detail_as_the_last_resolution_with_its_age():
    """T-B9 (FR-B6): after an external unload the resolver detail used to read as if vision
    were still loaded. It is now the LAST resolution, with its age; an eviction says so."""
    now = 1_000_000.0
    note = server._vision_resolution_note
    detail = "loaded in LM Studio (gpu=max, ctx=8192, ttl=7200s)"
    assert note({"state": "ready", "detail": detail, "ts": now - 180}, now) == \
        f"last resolution ready (3m ago): {detail}"
    assert note({"state": "evicted", "detail": "unloaded x", "ts": now - 12}, now) == \
        "last resolution evicted (12s ago): unloaded x"
    assert note({"state": "unknown", "detail": "", "ts": 0.0}, now) == "no resolution yet"
    assert note({"state": "loading", "detail": "lms load", "ts": now - 5}, now) == \
        "resolution loading for 5s: lms load"
    with isolated():
        server._vision_state.update(state="ready", detail=detail, ts=time.time() - 180)
        lines = server._doctor_vision_lines(False)   # hermetic: nothing serves vision here
        assert lines[0].startswith("vision     : NOT LOADED"), lines
        assert f"last resolution ready (3m ago): {detail}" in lines[0], lines


# ---- RTM-B1 / RTM-B2: the wiring ----------------------------------------------------------
class _StackOpener:
    """For RTM-B1's approved `_OPENER` stand-in: LM Studio's /models and the balancer's
    /status answer; nothing else (the own vision engine included) is reachable."""

    def __init__(self, chat_model):
        self.models = {"data": [{"id": chat_model}]}
        self.status = {"backends": [{"name": "local", "healthy": True, "limit": 1,
                                     "configured_context_budget": 8192}],
                       "policies": {"balanced-fast": {}, "balanced": {}}}

    def open(self, req, timeout=None):
        url = req.full_url
        if url == server.LMSTUDIO + "/models":
            return io.BytesIO(json.dumps(self.models).encode())
        if url == server._balancer_status_url():
            return io.BytesIO(json.dumps(self.status).encode())
        raise OSError(f"stubbed: {url} is not reachable from a test")


def rtm_b1_doctor_never_puts_vision_on_the_gpu_while_the_chat_model_loads():
    """RTM-B1 (FR-B1, FR-B2; mock APPROVED by user in chat 2026-10-18). Doubles, exactly the
    approved four: `server._lms` (records every call; the chat load sleeps 2 s, as a real one
    takes ~10 s to allocate), `server._free_vram_mb` (15,900 MiB until the chat model is
    resident, then 880), `server._ensure_own_vision` (records the CPU choice) and
    `server._OPENER` (LM Studio and the balancer answer). With the stack in `loading-chat`,
    doctor(fix=True) kicks vision: no `lms load <vision> --gpu max` may be issued while the
    chat load runs, and once chat is resident with 880 MiB free, the CPU engine is chosen.
    On the old code this reproduces the 19:38:44 order."""
    v, chat = server.VISION_MODEL, server._autoload_engine()["model"]   # Task 3.2 edit
    calls, guard, resident = [], threading.Lock(), threading.Event()
    ls_rows = _fixture("lms_ls_vision.json")

    def lms(*args, timeout=120, **_kw):
        with guard:
            calls.append((args, resident.is_set()))
        if args[:1] == ("ps",):
            return 0, json.dumps([_ps_row(chat)] if resident.is_set() else [])
        if args[:1] == ("ls",):
            return 0, json.dumps(ls_rows)
        if args[:2] == ("load", chat):
            time.sleep(2.0)
            resident.set()
            return 0, "Model loaded."
        return 0, ""

    own = []

    def ensure_own():
        own.append(resident.is_set())
        return True, "own llama-server (CPU, GPU hidden) — RTM-B1 stand-in"

    with isolated(), stubbed(_lms=lms, _free_vram_mb=lambda: 880 if resident.is_set() else 15900,
                             _ensure_own_vision=ensure_own, _OPENER=_StackOpener(chat)):
        assert server._kick_stack_resolution() == "started"
        deadline = time.monotonic() + 5
        while server._stack_state["state"] != "loading-chat" and time.monotonic() < deadline:
            time.sleep(0.02)
        assert server._stack_state["state"] == "loading-chat", dict(server._stack_state)
        DOCTOR(fix=True)                                # the 19:38:43 call
        server._vision_thread.join(15)
        server._stack_thread.join(15)
        assert server._stack_state["state"] == "ready", dict(server._stack_state)
        DOCTOR(fix=True)                                # chat resident now: places vision again
        server._vision_thread.join(15)
    gpu_loads = [(a, r) for a, r in calls if a[:2] == ("load", v)]
    assert not gpu_loads, f"vision was loaded into LM Studio: {gpu_loads}"
    assert own and own[0] is False, f"the first placement ran during the chat load: {own}"
    assert True in own, f"once chat is resident with 880 MiB free, CPU is chosen: {own}"


def _recovery_lms(state, events):
    """RTM-B2's approved `server._lms` stand-in: a GPU that cannot hold chat while anything
    else local is resident. Records loads and unloads in order."""
    v, chat = server.VISION_MODEL, server._autoload_engine()["model"]   # Task 3.2 edit

    def lms(*args, timeout=120, **_kw):
        if args[:1] == ("ps",):
            rows = [_ps_row(v, vision=True)] if state["vision"] else []
            rows += [_ps_row(m) for m in state["others"]]
            rows += [_ps_row(chat)] if state["chat"] else []
            rows += [_ps_row("remote-" + v, model_key=v, device=REMOTE_HASH, vision=True)]
            return 0, json.dumps(rows + _remote_rows())
        if args[:2] == ("load", chat):
            state["loads"] += 1
            events.append("load-chat")
            if state["loads"] > 1 and state.get("retry"):
                return state["retry"]
            if state["vision"] or state["others"]:
                return 1, LMS_OOM_OUT
            state["chat"] = True
            return 0, "Model loaded."
        if args[:1] == ("unload",):
            events.append(f"unload {args[1]}")
            if state.get("unload_rc"):
                return state["unload_rc"], "Error: no model found"
            if args[1] == v:
                state["vision"] = False
            return 0, ""
        events.append("other " + " ".join(args))
        return 0, ""
    return lms


def rtm_b2_a_chat_oom_unloads_vision_retries_chat_once_then_places_vision_again():
    """RTM-B2 (FR-B3, FR-B4; mock APPROVED by user in chat 2026-10-18). Doubles, exactly the
    approved four: `server._lms` (the first chat load returns the verbatim 19:38:55 OOM
    text), `server._url_ok` (LM Studio and the balancer up), `server._kick_vision_resolution`
    (records the order, whether the GPU lock was free and the vision state) and
    `server._orphan_engines` (none). With a local vision row: unload vision, retry chat, then
    kick vision after the lock is released. With only another local model: no unload, the
    FR-B4 message, and a 60 s hold-off with no further chat load."""
    v = server.VISION_MODEL
    events = []

    def kick(load=True):
        with server._gpu_placement(blocking=False) as free:
            events.append(("kick-vision", load, free, server._vision_state["state"]))
        return "started"

    state = {"vision": True, "others": [], "chat": False, "loads": 0}
    with isolated(), stubbed(_lms=_recovery_lms(state, events), _url_ok=lambda *a, **k: True,
                             _kick_vision_resolution=kick, _orphan_engines=lambda: []):
        assert server._resolve_stack() == "ready", dict(server._stack_state)
    assert events == ["load-chat", f"unload {v}", "load-chat",
                      ("kick-vision", True, True, "evicted")], events

    events.clear()
    state = {"vision": False, "others": ["user-26b-model"], "chat": False, "loads": 0}
    with isolated(), stubbed(_lms=_recovery_lms(state, events), _url_ok=lambda *a, **k: True,
                             _kick_vision_resolution=kick, _orphan_engines=lambda: []):
        assert server._resolve_stack() == "failed"
        detail = server._stack_state["detail"]
        assert "user-26b-model" in detail and "free VRAM" in detail and "MiB" in detail, detail
        assert server._resolve_stack() == "failed"
        again = server._stack_state["detail"]
        assert "60" in again and "user-26b-model" in again, again
    assert events == ["load-chat"], f"one load, no unload, no retry storm: {events}"
    assert state["loads"] == 1

    # A retry that fails for another reason is reported as that reason, without the GPU
    # hold-off; an unload that failed is named in the vision state.
    events.clear()
    state = {"vision": True, "others": [], "chat": False, "loads": 0, "unload_rc": 1,
             "retry": (124, "lms load test-local-model --yes timed out after 900s")}
    with isolated(), stubbed(_lms=_recovery_lms(state, events), _url_ok=lambda *a, **k: True,
                             _kick_vision_resolution=kick, _orphan_engines=lambda: []):
        assert server._resolve_stack() == "failed"
        detail = server._stack_state["detail"]
        assert "rc=124" in detail and "timed out" in detail, detail
        assert "out of memory" not in detail and server._chat_hold_left()[0] == 0, detail
        assert "unload" in server._vision_state["detail"] and \
            "failed" in server._vision_state["detail"], dict(server._vision_state)
    assert events[:3] == ["load-chat", f"unload {v}", "load-chat"], events
    assert events[3][0] == "kick-vision", "vision is placed again even after a failed retry"


# ---- bug_vision_two_variants (2026-11-18): the vision key with two variants on disk ----------
TV_Q4 = "qwen3-vl-4b-instruct@q4_k_m"


def _tv_jit_row(**changes):
    """E2's JIT-loaded local instance: identifier and modelKey `key@q4_k_m`."""
    row = copy.deepcopy(_fixture("lms_ps_vision_jit_variant.json")["rows"][0])
    row.update(changes)
    return row


def rt05_tv_recovery_unloads_every_local_variant_instance_and_no_peer_one():
    """RT-05 (blast radius #5, FR-4): a chat OOM may unload the local `key@quant` instance
    (it held the GPU); the peer's instance of the same family is never named."""
    v = server.VISION_MODEL
    rows = [_tv_jit_row(), _tv_jit_row(deviceIdentifier=REMOTE_HASH),
            _ps_row(server._autoload_engine()["model"])]
    assert server._gpu_recovery_plan(rows, "gpu-oom") == ("unload-vision", [TV_Q4])
    custom = _tv_jit_row(identifier="spike-g3-key")
    assert server._gpu_recovery_plan([custom, _tv_jit_row()], "gpu-oom") == \
        ("unload-vision", ["spike-g3-key", TV_Q4])
    assert server._gpu_recovery_plan([_ps_row(v, vision=True)], "gpu-oom") == \
        ("unload-vision", [v])                                        # one variant: as before
    verdict, why = server._gpu_recovery_plan([_tv_jit_row(deviceIdentifier=REMOTE_HASH)],
                                             "gpu-oom")
    assert verdict == "refuse", why


def rtm03_tv_the_gpu_load_targets_the_pinned_variant_and_its_reprobe_sees_it():
    """RTM-03 (blast radius #6, FR-2; mock APPROVED by user in chat 2026-11-18). Doubles,
    exactly the approved two, as in RTM-B1: `server._lms` (V-1's `lms ls` rows; `lms ps`
    lists the resident chat model, plus the `@q4_k_m` instance once it is loaded) and
    `server._free_vram_mb` (room for vision beside the chat model, so the existing GPU
    branch is taken; this test changes no placement rule). The load names the pinned
    variant's own key, not the bare key that loads "the first one", and the re-probe
    accepts the `@q4_k_m` instance."""
    chat = server._autoload_engine()["model"]
    ls_rows = _fixture("lms_ls_vision_two_variants.json")["rows"]
    calls, state = [], {"loaded": False}

    def lms(*args, timeout=120, **_kw):
        calls.append(args)
        if args[:1] == ("ps",):
            return 0, json.dumps([_ps_row(chat)] + ([_tv_jit_row()] if state["loaded"] else []))
        if args[:1] == ("ls",):
            return 0, json.dumps(ls_rows)
        if args[:1] == ("load",):
            state["loaded"] = True
            return 0, "Model loaded."
        return 1, "not replayed"

    with isolated(), stubbed(_lms=lms, _free_vram_mb=lambda: 15900):
        got = server._place_vision_on_gpu()
    loads = [a for a in calls if a[:1] == ("load",)]
    assert got == (True, ""), (got, calls)
    assert len(loads) == 1 and loads[0][:2] == ("load", TV_Q4), loads
    assert "--gpu" in loads[0] and "max" in loads[0], loads


TESTS = [rt_b1_vision_stays_off_the_gpu_while_the_chat_model_is_still_loading,
         rt_b2_once_chat_is_resident_vision_needs_its_own_room_plus_headroom,
         rt_b3_without_a_local_chat_model_todays_free_vram_rule_is_kept,
         t_b1_resident_means_a_local_settled_row_and_the_headroom_knob_is_read_per_use,
         ec14_no_nvidia_smi_means_no_free_vram_and_no_orphans,
         ec14b_an_lmstudio_engine_is_told_by_its_command_line_on_both_systems,
         ec14c_only_an_orphaned_engine_of_this_user_is_reaped,
         rt_b4_a_cuda_out_of_memory_load_failure_is_recognised,
         rt_b5_recovery_unloads_only_local_instances_of_the_vision_model,
         rt_b6_a_400_failed_to_load_the_chat_model_counts_as_a_stack_failure,
         t_b7_one_gpu_placement_at_a_time_across_threads,
         t_b8_the_lock_holds_across_processes,
         t_b9_doctor_shows_the_vision_detail_as_the_last_resolution_with_its_age,
         rtm_b1_doctor_never_puts_vision_on_the_gpu_while_the_chat_model_loads,
         rtm_b2_a_chat_oom_unloads_vision_retries_chat_once_then_places_vision_again,
         rt05_tv_recovery_unloads_every_local_variant_instance_and_no_peer_one,
         rtm03_tv_the_gpu_load_targets_the_pinned_variant_and_its_reprobe_sees_it]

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
