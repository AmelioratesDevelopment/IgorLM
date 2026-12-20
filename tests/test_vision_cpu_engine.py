#!/usr/bin/env python3
"""Tests for the own CPU vision engine's hold on the CPU (plan bug_vision_cpu_engine_vulkan).

Why this exists (2026-11-19, the laptop): IgorLM hid the GPU from its own vision
llama-server with CUDA_VISIBLE_DEVICES="" alone, and picked the newest backend of any
flavour, ties going by os.listdir order. The laptop's pick was the Vulkan build
llama.cpp-linux-x86_64-vulkan-avx2-2.73.0. Vulkan ignores the CUDA variable, so the vision
projector was loaded onto a GPU the chat model had filled, and the engine aborted (rc=-6)
with nothing in doctor to say why. V-2a proved `--device none --no-mmproj-offload
--no-op-offload` holds that binary on the CPU (one image in 3.0 s, VRAM unchanged).

HERMETIC: before server.py is imported, its documented env knobs point every external
dependency at something absent (the same set as tests/test_vision_resolution.py): no `lms`
binary, closed LM Studio and vision ports, and a VRAM need no GPU meets. That is
configuration, not a test double. RT-01..RT-12 and the EC tests use no double at all: the
builders under test are pure, and the file-reading ones read temp files.

The only doubles are the three the user approved on 2026-11-19 ("Yes, all of them", plan
D-4): RTM-01 and RTM-03, a fake `llama-server` program under a temp HOME's LM Studio
backends directory (a stand-in written in Python, installed by tests/standin.py so that
both Linux and Windows start it by path: it was a shell script while IgorLM was
Linux-only), and RTM-02, a fake engine process (a small HTTP server on the test's
vision port). Each says so in its docstring. The real llama-server is never run.

Linux and Windows: what differs between the two (the name of the library path variable, the
return code of an aborted program, how a program file is named) is read from the host layer
(igorlm/hostos), never written here, so every test asserts the same thing on both. The
Windows runtime names come from lmstudio_backends_win.json, a real listing.

bug_vision_cpu_host_ram (Phases 2-3): IT-01..IT-05 and RT-03 check the host-RAM gate at engine
start, describe_image's text choice and doctor's host RAM line with no double: the gate's
documented knob IGORLM_VISION_RAM_MB sets a need no host has, or one every host has, over
this host's real memory (/proc/meminfo on Linux, the system's memory status on Windows). TM-01 (approved by the user 2026-12-09) reuses RTM-02's fake
engine process to show a running engine is served, not stopped, when a start would be refused.

Fixtures (synthetic, in the shapes LM Studio and llama.cpp print; each `_source` note says
what it stands for): llama_server_help_vulkan_avx2_2.73.0.txt (the CPU-hold flags the
chosen binary's --help lists), lmstudio_backends.json (the backends directory listing
and the GPU libraries of each runtime), vision_server_vulkan_oom.log (V-2c: today's argv,
the abort) and vision_server_cpu_held.log (V-2a: the fixed argv, the answer).

Run: .venv/bin/python tests/test_vision_cpu_engine.py (from the repo root)
"""
import atexit
import contextlib
import json
import os
import socket
import subprocess
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIXTURES = os.path.join(ROOT, "tests", "fixtures")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))
import standin  # noqa: E402  (stand-in programs both systems can start)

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
atexit.register(os.unlink, _cfg.name)
os.environ["IGORLM_BACKENDS"] = _cfg.name
os.environ["IGORLM_LMS"] = os.path.join(tempfile.gettempdir(), "no-such-dir", "lms")
os.environ["IGORLM_LMSTUDIO"] = f"http://127.0.0.1:{_closed_port()}/v1"
os.environ["IGORLM_VISION_PORT"] = str(_closed_port())
os.environ["IGORLM_VISION_VRAM_MB"] = str(10 ** 9)
from igorlm import server  # noqa: E402
from igorlm.hostos import procs as hostprocs  # noqa: E402
from igorlm.hostos import tools as hosttools  # noqa: E402

HOLD_FLAGS = frozenset({"--device", "--no-mmproj-offload", "--no-op-offload"})
VK = "llama.cpp-linux-x86_64-vulkan-avx2-2.73.0"
CUDA12 = "llama.cpp-linux-x86_64-nvidia-cuda12-avx2-2.73.0"
CPU_OLD = "llama.cpp-linux-x86_64-avx2-2.27.1"
CPU_NEW = "llama.cpp-linux-x86_64-avx2-2.73.0"
HIDE_VARS = ("CUDA_VISIBLE_DEVICES", "GGML_VK_VISIBLE_DEVICES")
# What Popen reports for an engine that called abort(), and its name, on this system.
ABORTED = hostprocs.ABORTED_EXIT
ABORTED_NAME = hostprocs.died_of(ABORTED)
# The laptop's vision-server.log line from earlier spawns of CUDA builds with CUDA hidden
# (vision-20261119-130910.log:235): a CPU-only engine says it, and it is no GPU contact.
CUDA_HIDDEN_LINE = ("ggml_cuda_init: failed to initialize CUDA: no CUDA-capable device is "
                    "detected")


def _text_fixture(name):
    """A text fixture without its `_source` note line (the note is not data)."""
    with open(os.path.join(FIXTURES, name), encoding="utf-8") as f:
        return "".join(ln for ln in f if not ln.startswith("_source:"))


def _json_fixture(name):
    with open(os.path.join(FIXTURES, name), encoding="utf-8") as f:
        return json.load(f)


def _laptop_flags():
    """The CPU-hold flags the laptop's chosen Vulkan 2.73.0 binary lists in --help."""
    return server._help_flags(_text_fixture("llama_server_help_vulkan_avx2_2.73.0.txt"))


def _cand(name, files=(), flags=frozenset()):
    """A backend candidate as _backend_candidates builds one, for a directory name."""
    version = tuple(int(p) for p in name.rsplit("-", 1)[-1].split("."))
    return server._Backend(name, f"/b/{name}/llama-server", version,
                           server._backend_gpu_kinds(name, list(files)), frozenset(flags))


def _laptop_cands(hold_flags_for_vulkan=True):
    """Every llama.cpp runtime on the laptop, as candidates, from the V-1 listing fixture."""
    files = _json_fixture("lmstudio_backends.json")["files"]
    flags = _laptop_flags() if hold_flags_for_vulkan else frozenset()
    return [_cand(d, fs, flags if "vulkan" in d else frozenset()) for d, fs in files.items()]


@contextlib.contextmanager
def isolated_state():
    """Ledger dir, pidfile and engine record in a temp dir; own-engine state and the --help
    cache reset and restored."""
    names = ("LEDGER_DIR", "_OWN_PIDFILE", "_OWN_ARGSFILE")
    saved = {k: getattr(server, k) for k in names}
    saved_own, saved_state = dict(server._own), dict(server._vision_state)
    saved_cache = dict(getattr(server, "_help_cache", {}))
    with tempfile.TemporaryDirectory() as d:
        server.LEDGER_DIR = d
        server._OWN_PIDFILE = os.path.join(d, "vision-server.pid")
        server._OWN_ARGSFILE = os.path.join(d, "vision-server.args")
        server._own.update(pid=None, last=0.0, stale=False, reaper=True)
        getattr(server, "_help_cache", {}).clear()
        try:
            yield d
        finally:
            for k, v in saved.items():
                setattr(server, k, v)
            server._own.clear()
            server._own.update(saved_own)
            server._vision_state.update(saved_state)
            getattr(server, "_help_cache", {}).clear()
            getattr(server, "_help_cache", {}).update(saved_cache)


@contextlib.contextmanager
def temp_home():
    """The home directory pointed at a fresh temp dir (expanduser reads it per call: HOME on
    Linux, USERPROFILE on Windows, so both are set), restored after."""
    saved = {k: os.environ.get(k) for k in ("HOME", "USERPROFILE")}
    with tempfile.TemporaryDirectory() as d:
        os.environ.update(HOME=d, USERPROFILE=d)
        try:
            yield d
        finally:
            for k, v in saved.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v


# ---- RT-01 / RT-02: argv ---------------------------------------------------------------
def rt01_argv_gets_the_cpu_hold_flags_the_binary_lists():
    """RT-01 (FR-1, H1): with the flags listed, argv holds every buffer on the CPU, and
    keeps -ngl 0."""
    args = server._own_engine_args("/b/llama-server", "/m/w.gguf", "/m/mmproj-F16.gguf",
                                   flags=set(HOLD_FLAGS))
    assert args[args.index("--device") + 1] == "none", args
    assert "--no-mmproj-offload" in args and "--no-op-offload" in args, args
    assert args[args.index("-ngl") + 1] == "0", args
    # The laptop's own --help listing gives the same argv (V-2a's proven flags).
    assert server._own_engine_args("/b/llama-server", "/m/w.gguf", "/m/mmproj-F16.gguf",
                                   flags=_laptop_flags()) == args


def rt02_a_flag_the_binary_does_not_list_is_never_passed():
    """RT-02 (FR-1): no flags (unknown or empty) gives exactly today's argv; a partial
    listing gives only what is listed."""
    today = server._own_engine_args("/b/llama-server", "/m/w.gguf", "/m/mmproj-F16.gguf")
    assert server._own_engine_args("/b/llama-server", "/m/w.gguf", "/m/mmproj-F16.gguf",
                                   flags=frozenset()) == today
    assert server._own_engine_args("/b/llama-server", "/m/w.gguf", "/m/mmproj-F16.gguf",
                                   flags=None) == today
    assert not HOLD_FLAGS & set(today), today
    part = server._own_engine_args("/b/llama-server", "/m/w.gguf", None,
                                   flags={"--device", "--no-mmproj-offload"})
    assert "--device" in part and "--no-op-offload" not in part, part
    assert "--no-mmproj-offload" not in part, "EC-11: no projector, no projector flag"


# ---- RT-03: env ------------------------------------------------------------------------
def rt03_env_hides_cuda_and_vulkan_and_leaves_the_caller_alone():
    """RT-03 (FR-2, D-1 adopt): the loader looks in the binary's directory first (the host
    layer's library variable: LD_LIBRARY_PATH on Linux, the front of PATH on Windows), CUDA
    and Vulkan are both hidden, the caller's PATH entry is kept, and the caller's dict is not
    mutated."""
    base = {"PATH": "/x"}
    env = server._own_engine_env(base, "/b/d/llama-server")
    assert env[hosttools.LIBRARY_VAR].split(os.pathsep)[0] == "/b/d", env
    assert env["CUDA_VISIBLE_DEVICES"] == "" and env["GGML_VK_VISIBLE_DEVICES"] == "", env
    assert "/x" in env["PATH"].split(os.pathsep), env
    assert base == {"PATH": "/x"}, base


def ec07_argv_and_env_do_not_depend_on_free_vram():
    """EC-7: a full GPU and an empty one give byte-identical argv and env (the builders take
    no VRAM input; the placement rule alone looks at VRAM)."""
    a = server._own_engine_args("/b/llama-server", "/m/w.gguf", "/m/mm.gguf", HOLD_FLAGS)
    b = server._own_engine_args("/b/llama-server", "/m/w.gguf", "/m/mm.gguf", HOLD_FLAGS)
    assert a == b
    assert server._own_engine_env({}, "/b/llama-server") == \
        server._own_engine_env({}, "/b/llama-server")


# ---- RT-04: the --help parser and its cache key ------------------------------------------
def rt04_help_flags_parse_the_laptop_listing_and_both_forms():
    """RT-04 / EC-9 (FR-3): the laptop's listing parses to its four flags; the upstream forms
    `-dev, --device <…>`, `--mmproj-offload, --no-mmproj-offload`, a flag in prose and ANSI
    colour codes all parse; empty help is an empty set."""
    flags = _laptop_flags()
    assert {"--device", "--list-devices", "--no-mmproj-offload", "--no-op-offload"} <= flags
    new_form = ("-dev,   --device <dev1,dev2,..>        comma-separated list of devices\n"
                "--mmproj-offload, --no-mmproj-offload  whether to offload the projector\n"
                "\x1b[1m--image-max-tokens N\x1b[0m        max image tokens\n"
                "use --list-devices to see the devices; -nopo, --no-op-offload\n")
    got = server._help_flags(new_form)
    for f in ("-dev", "--device", "--mmproj-offload", "--no-mmproj-offload",
              "--image-max-tokens", "--list-devices", "-nopo", "--no-op-offload"):
        assert f in got, (f, got)
    assert "-linux" not in server._help_flags("x86_64-linux non-zero"), "inside words"
    assert server._help_flags("") == frozenset()


def rt04_help_cache_key_is_realpath_mtime_and_size():
    """RT-04 / NFR-2: the probe cache key is (realpath, st_mtime_ns, st_size), so a replaced
    binary is probed again and an unchanged one never is."""
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "llama-server")
        with open(p, "w") as f:
            f.write("#!/bin/sh\n")
        link = os.path.join(d, "link")
        os.symlink(p, link)
        st = os.stat(p)
        assert server._help_cache_key(link) == (os.path.realpath(p), st.st_mtime_ns,
                                                st.st_size)
        assert server._help_cache_key(os.path.join(d, "missing")) is None


# ---- RT-05 / RT-06: GPU kinds and the CPU hold --------------------------------------------
def rt05_gpu_kinds_come_from_the_name_and_the_libraries():
    """RT-05 (FR-4): the laptop's directories (V-1 fixture), and a CUDA directory carrying
    a Vulkan library (H1b, EC-4) and a ROCm one (EC-12)."""
    files = _json_fixture("lmstudio_backends.json")["files"]
    kinds = server._backend_gpu_kinds
    assert kinds(VK, files[VK]) == {"vulkan"}
    assert kinds(CUDA12, files[CUDA12]) == {"cuda"}
    assert kinds(CPU_OLD, files[CPU_OLD]) == set()
    assert kinds("llama.cpp-linux-x86_64-nvidia-cuda13-avx2-2.73.0", []) == {"cuda"}
    assert kinds(VK, ["llama-server", "libggml-vulkan.so"]) == {"vulkan"}
    assert kinds(CUDA12, ["libggml-cuda.so", "libggml-vulkan.so"]) == {"cuda", "vulkan"}
    assert kinds(CPU_OLD, ["libggml-base.so", "libggml-cpu-haswell.so"]) == set()
    assert kinds("llama.cpp-linux-x86_64-avx2-1.0.0", ["libggml-hip.so"]) == {"rocm"}
    assert kinds("llama.cpp-linux-x86_64-avx2-1.0.0", ["libggml-sycl.so"]) == {"other-gpu"}
    assert all(kinds(d, fs) == ({"cuda"} if "cuda" in d else {"vulkan"} if "vulkan" in d
                                else set()) for d, fs in files.items())


def rt05_gpu_kinds_of_windows_runtimes_read_the_same_way():
    """FR-4 on Windows names: a real listing of a Windows machine's backends directory
    (lmstudio_backends_win.json: llama.cpp-win-* directories, ggml-<kind>.dll libraries) gives
    the same kinds as the Linux names do, on either system (the reader is pure). A directory
    name without the kind is told by its library alone."""
    files = _json_fixture("lmstudio_backends_win.json")["files"]
    kinds = server._backend_gpu_kinds
    assert len(files) == 7 and all(d.startswith("llama.cpp-win-") for d in files), list(files)
    assert all(kinds(d, fs) == ({"cuda"} if "cuda" in d else {"vulkan"} if "vulkan" in d
                                else set()) for d, fs in files.items())
    plain = "llama.cpp-win-x86_64-avx2-1.104.2"
    assert kinds(plain, files[plain]) == set(), "ggml-base.dll and ggml-cpu.dll are no GPU"
    assert kinds(plain, ["ggml-base.dll", "ggml-vulkan.dll"]) == {"vulkan"}
    assert kinds(plain, ["ggml-cuda.dll", "GGML-HIP.DLL"]) == {"cuda", "rocm"}
    assert kinds(plain, ["ggml-sycl.dll", "ggml_llamacpp.dll", "llama.dll"]) == {"other-gpu"}
    # No runtime of that listing ships a llama-server, so none is a candidate: the names
    # alone never make one.
    assert not any(f.lower().startswith("llama-server") for fs in files.values() for f in fs)


def rt06_cpu_hold_needs_device_and_the_projector_flag_for_non_cuda():
    """RT-06 (FR-5): a non-CUDA backend is held only with --device (and, with a projector,
    --no-mmproj-offload); CUDA is held by the env; no GPU kind needs nothing."""
    ok, why = server._cpu_hold({"vulkan"}, set(), True)
    assert ok is False and "--device" in why, why
    ok, why = server._cpu_hold({"vulkan"}, {"--device"}, True)
    assert ok is False and "--no-mmproj-offload" in why, why
    assert server._cpu_hold({"vulkan"}, {"--device"}, False)[0] is True, "EC-11"
    assert server._cpu_hold({"cuda"}, set(), True)[0] is True
    assert server._cpu_hold(set(), set(), True)[0] is True
    assert server._cpu_hold({"cuda", "vulkan"}, set(), True)[0] is False, "EC-4"
    assert server._cpu_hold({"rocm"}, set(), True)[0] is False, "EC-12"
    assert server._cpu_hold({"vulkan"}, _laptop_flags(), True) == (True, "")


# ---- RT-07: deterministic pick -------------------------------------------------------------
def rt07_pick_is_deterministic_and_drops_what_cannot_be_held():
    """RT-07 / EC-1..EC-5 / EC-13 (FR-6, D-2(a)): the laptop shape picks the CUDA build in
    either list order; an unheld Vulkan build is passed over; nothing held gives the reasons."""
    shape = [_cand(VK, ["libggml-vulkan.so"], _laptop_flags()),
             _cand(CUDA12, ["libggml-cuda.so"]), _cand(CPU_OLD, ["libggml-cpu.so"])]
    for order in (shape, shape[::-1]):
        pick, _reasons = server._pick_backend(order, True)
        assert pick is not None and pick.name == CUDA12, pick
    unheld = [_cand(VK, ["libggml-vulkan.so"]), _cand(CPU_OLD, ["libggml-cpu.so"])]
    pick, reasons = server._pick_backend(unheld, True)
    assert pick.name == CPU_OLD, pick
    assert any(VK in r and "--device" in r for r in reasons), reasons
    pick, reasons = server._pick_backend([_cand(VK, ["libggml-vulkan.so"])], True)
    assert pick is None and len(reasons) == 1 and VK in reasons[0], reasons


def rt07_the_whole_laptop_listing_picks_the_cpu_build_at_the_top_version():
    """RT-07 / EC-5 / EC-13 on the laptop's real listing (V-1 fixture): at 2.73.0, five
    flavours tie and the CPU-only build wins, whatever the listing order; without the
    Vulkan flags the pick is the same, and the flags it carries come from flags_of."""
    cands = _laptop_cands()
    assert _json_fixture("lmstudio_backends.json")["pick_today"] == VK
    for order in (cands, cands[::-1], sorted(cands, key=lambda c: c.name)):
        pick, _r = server._pick_backend(order, True)
        assert pick.name == CPU_NEW, pick
    no_cpu = [c for c in cands if "nvidia" in c.name or "vulkan" in c.name]
    pick, _r = server._pick_backend(no_cpu, True)
    assert "nvidia-cuda" in pick.name and pick.version == (2, 73, 0), pick
    probed = server._pick_backend([_cand(VK, ["libggml-vulkan.so"])], True,
                                  flags_of=lambda c: _laptop_flags())[0]
    assert probed.name == VK and "--device" in probed.flags, probed


# ---- RT-08..RT-10: the exit detail and the GPU-contact classifier ----------------------------
def rt08_exit_detail_names_the_signal_the_lines_and_the_cause():
    """RT-08 (FR-8): an aborted engine's return code (rc=-6, SIGABRT, on Linux; the abort
    status on Windows: hostprocs.ABORTED_EXIT and its name) on the laptop's V-2c log is
    named, the ErrorOutOfDeviceMemory line is quoted and it says it reached a Vulkan GPU; at
    most 3 log lines."""
    log = _text_fixture("vision_server_vulkan_oom.log")
    detail = server._own_exit_detail(ABORTED, log)
    assert ABORTED_NAME and f"rc={ABORTED} ({ABORTED_NAME})" in detail, detail
    assert "ErrorOutOfDeviceMemory" in detail and "Vulkan GPU" in detail, detail
    assert "GGML_ASSERT(buffer) failed" in detail, detail
    assert "security: no API key" not in detail, "a W line that is not an error"
    assert detail.count(" | ") <= 2, detail
    plain = server._own_exit_detail(1, "")
    assert "rc=1" in plain and "(" not in plain and "GPU" not in plain, plain
    assert "/x/vision-server.log" in server._own_exit_detail(-9, "", "/x/vision-server.log")


def rt09_gpu_contact_is_seen_in_the_laptop_log():
    """RT-09 (FR-9): the V-2c log and the user's original excerpt both show GPU contact."""
    assert server._log_gpu_reached(_text_fixture("vision_server_vulkan_oom.log")) is True
    excerpt = ("E ggml_gallocr_reserve_n_impl: failed to allocate Vulkan1 buffer of size "
               "180420608\n")
    assert server._log_gpu_reached(excerpt) is True
    assert server._log_gpu_reached("I load_tensors: CUDA0 model buffer size = 2000 MiB\n")


def rt10_a_cpu_held_log_is_no_gpu_contact():
    """RT-10 (FR-9): the V-2a log (the fixed argv, it answered), the CUDA-hidden line and
    the CPU buffer lines show no GPU contact."""
    assert server._log_gpu_reached(_text_fixture("vision_server_cpu_held.log")) is False
    cpu = (f"{CUDA_HIDDEN_LINE}\nI load_tensors: CPU model buffer size = 2000 MiB\n"
           "I llama_kv_cache: CPU KV buffer size = 576 MiB\n"
           "I load_tensors: CUDA_Host model buffer size = 100 MiB\n")
    assert server._log_gpu_reached(cpu) is False
    assert server._log_gpu_reached("") is False


def ec14_the_log_segment_restarts_when_the_log_was_rotated():
    """EC-14 (FR-8): this spawn's segment is read from the recorded offset, and from 0 when
    the file is now shorter than that offset (it was rotated)."""
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "vision-server.log")
        with open(p, "w", newline="\n") as f:       # the engine writes bytes: offsets are bytes
            f.write("old engine line\nthis spawn\n")
        assert server._read_log_segment(p, len("old engine line\n")) == "this spawn\n"
        assert server._read_log_segment(p, 10 ** 6) == "old engine line\nthis spawn\n"
        assert server._read_log_segment(os.path.join(d, "missing"), 0) == ""
        assert server._read_log_segment(p, 0, limit=5) == "pawn\n", "a long segment's tail"


# ---- RT-11 / RT-12: one env path, and staleness covers it --------------------------------------
def rt11_spawn_uses_the_one_env_builder():
    """RT-11 (FR-2): _spawn_own builds its env with _own_engine_env and no longer sets
    CUDA_VISIBLE_DEVICES inline (the pin of test_lmstudio_power.py:225 still holds)."""
    with open(os.path.join(ROOT, "igorlm", "server.py")) as f:
        src = f.read()
    body = src[src.index("def _spawn_own("):src.index("def _await_own_healthy(")]
    assert "_own_engine_env(" in body, body[:400]
    assert "CUDA_VISIBLE_DEVICES" not in body, "a second, divergent env path"
    assert "subprocess.Popen(" in body


def rt12_the_staleness_digest_covers_the_hide_env():
    """RT-12 (FR-10): an engine adopted with the old env (no hide vars) has another digest,
    so the EC-10 reaper replaces it; other env vars do not count."""
    args = server._own_engine_args("/b/llama-server", "/m/w.gguf", None)
    env = server._own_engine_env({"PATH": "/x"}, "/b/llama-server")
    old = {k: v for k, v in env.items() if k not in HIDE_VARS}
    assert server._own_digest(args, env) != server._own_digest(args, old)
    assert server._own_digest(args, env) == server._own_digest(list(args), dict(env))
    assert server._own_digest(args, env) == server._own_digest(args, dict(env, PATH="/y"))
    # Pre-fix code recorded _argv_digest(argv) alone: that is the old-env digest, never
    # today's, so such an engine is stale.
    assert server._own_digest(args, old) == server._argv_digest(args)


def fr10_a_written_record_round_trips_and_a_legacy_one_is_stale():
    """FR-10 / FR-11 (added at the quality gate, M2; it passed when written): the record
    _own_ready writes reads back with the digest _adopted_engine_stale computes for the same
    launch; a pre-fix record (the bare argv digest) or an empty file does not match it."""
    backend = _cand(VK, ["libggml-vulkan.so"], _laptop_flags())
    launch = server._OwnLaunch(backend, server._own_engine_args(
        backend.binp, "/m/w.gguf", "/m/mm.gguf", backend.flags))
    today = server._own_digest(launch.args, server._own_engine_env(os.environ, backend.binp))
    with isolated_state() as state:
        server._write_own_files(4242, server._own_record(
            launch, server._own_engine_env(os.environ, backend.binp), 3.04))
        rec = server._read_own_record()
        assert rec["digest"] == today and rec["backend"] == VK and rec["smoke_s"] == 3.0, rec
        assert rec["hold"] == ["--device", "none", "--no-mmproj-offload", "--no-op-offload"]
        assert server._read_pidfile() == 4242
        assert not [f for f in os.listdir(state) if f.endswith(".tmp")], os.listdir(state)
        assert "READY" in server._doctor_own_line(rec) and VK in server._doctor_own_line(rec)
        for legacy in (server._argv_digest(launch.args), ""):
            with open(server._OWN_ARGSFILE, "w") as f:
                f.write(legacy)
            rec = server._read_own_record()
            assert rec.get("digest", "") != today, rec
            assert "UNVERIFIED" in server._doctor_own_line(rec)


# ---- _stop_own: only the recorded engine is ever signalled ------------------------------------
def _sleeper(state, *args):
    """A real, idle process of this user (this interpreter, sleeping), with `args` on its
    command line, and its start time once the system reports one."""
    script = os.path.join(state, "sleeper.py")
    with open(script, "w") as f:
        f.write("import time\ntime.sleep(120)\n")
    proc = subprocess.Popen([sys.executable, script, *args])
    deadline = time.monotonic() + 10
    while hostprocs.started(proc.pid) is None and time.monotonic() < deadline:
        time.sleep(0.02)
    return proc, hostprocs.started(proc.pid)


def _stopped_by_stop_own(proc):
    """Call _stop_own on a process's pid; True when the process ended because of it."""
    server._own.update(pid=proc.pid)
    server._stop_own(proc.pid)
    try:
        proc.wait(3)
        return True
    except subprocess.TimeoutExpired:
        return False


def fr_stop_own_stops_only_the_engine_the_record_names():
    """A pid read from the pidfile can belong to another process by the time it is used (the
    engine died, the number was given out again). _stop_own therefore stops a process only
    while it is the recorded engine: the start time the record holds is its own. Real
    processes, no double: an idle child plays the engine and, with a start time that is not
    its own in the record, the stranger that got its number. Either way the pid and record
    files are removed and the daemon forgets the pid."""
    with isolated_state() as state:
        proc, born = _sleeper(state)
        try:
            assert born is not None
            server._write_own_files(proc.pid, {"digest": "d", "started": born + 1})
            assert server._own_engine_runs(proc.pid) is False
            assert _stopped_by_stop_own(proc) is False, "a process that is not the engine died"
            assert server._own["pid"] is None
            assert not os.path.exists(server._OWN_PIDFILE)
            assert not os.path.exists(server._OWN_ARGSFILE)
            server._write_own_files(proc.pid, {"digest": "d", "started": born})
            assert server._own_engine_runs(proc.pid) is True
            assert _stopped_by_stop_own(proc) is True, "the recorded engine was not stopped"
            assert not os.path.exists(server._OWN_PIDFILE) and server._own["pid"] is None
            assert server._own_engine_runs(proc.pid) is False, "gone: nothing to stop"
            server._stop_own(proc.pid)                    # a dead pid: no error, no signal
        finally:
            _stop(proc)


def fr_stop_own_reads_a_record_without_a_start_time_by_the_command_line():
    """A record written by older code holds no start time. Then the process is the engine
    only when its command line carries `--port <our port>`; any other live process with that
    pid is left alone. Real processes, no double."""
    with isolated_state() as state:
        engine, _ = _sleeper(state, "--model", "w.gguf", "--port", str(server.VISION_OWN_PORT))
        stranger, _ = _sleeper(state, "--port", str(server.VISION_OWN_PORT + 1))
        try:
            for proc, is_engine in ((stranger, False), (engine, True)):
                server._write_own_files(proc.pid, {"digest": "legacy"})
                assert server._own_engine_runs(proc.pid) is is_engine, proc.args
                assert _stopped_by_stop_own(proc) is is_engine, proc.args
                assert not os.path.exists(server._OWN_PIDFILE)
        finally:
            _stop(engine)
            _stop(stranger)


# ---- RTM-01..RTM-03: the approved doubles --------------------------------------------------------
FAKE_SERVER_PY = '''
"""RTM-01 fake llama-server: canned --help, and a record of the argv and hide env it got."""
import os, sys
here, rec, help_rc = os.path.dirname(os.path.abspath(__file__)), {rec!r}, {help_rc}
if sys.argv[1:2] == ["--help"]:
    with open(os.path.join(rec, "help-" + os.path.basename(here)), "a") as f:
        f.write("probed\\n")
    with open(os.path.join(here, "help.txt"), encoding="utf-8") as f:
        sys.stdout.write(f.read())
    sys.exit(help_rc)
with open(os.path.join(rec, "argv"), "w", encoding="utf-8") as f:
    f.write("".join(arg + "\\n" for arg in sys.argv[1:]))
with open(os.path.join(rec, "env"), "w", encoding="utf-8") as f:
    f.write("".join(k + "=" + os.environ[k] + "\\n" for k in sorted({keys!r}) if k in os.environ))
'''


def _fake_backend(home, name, rec, help_text, libs=(), help_rc=0):
    """A fake LM Studio runtime directory under `home`, whose llama-server is FAKE_SERVER_PY
    (installed by standin.program: started by path on Linux and on Windows). Returns the
    program's path, the one _backend_candidates finds."""
    d = os.path.join(home, ".lmstudio", "extensions", "backends", name)
    os.makedirs(d)
    for lib in libs:
        open(os.path.join(d, lib), "w").close()
    with open(os.path.join(d, "help.txt"), "w", encoding="utf-8") as f:
        f.write(help_text)
    keys = (hosttools.LIBRARY_VAR, *HIDE_VARS)
    return standin.program(d, server.ENGINE_PROGRAM,
                           FAKE_SERVER_PY.format(rec=rec, help_rc=help_rc, keys=keys))


def rtm01_probe_and_spawn_use_what_the_selection_decided():
    """RTM-01 (FR-1, FR-2, FR-3, FR-6, NFR-2). APPROVED double (user, 2026-11-19, D-4): a
    fake `llama-server` program per runtime directory under a temp HOME, printing a
    canned --help (the laptop's listing) and recording its argv and hide env. The real
    _backend_llama_server, _probe_help and _spawn_own run against it."""
    help_text = _text_fixture("llama_server_help_vulkan_avx2_2.73.0.txt")
    with isolated_state() as state, temp_home() as home:
        rec = os.path.join(state, "rec")
        os.makedirs(rec)
        vk = _fake_backend(home, "llama.cpp-linux-x86_64-vulkan-avx2-9.9.9", rec, help_text,
                           ["libggml-vulkan.so"])
        cpu = _fake_backend(home, "llama.cpp-linux-x86_64-avx2-9.9.8", rec, "usage\n")
        assert server._backend_llama_server() == vk
        assert server._backend_llama_server() == vk
        env = server._own_engine_env(os.environ, vk)
        assert server._probe_help(vk, env) >= HOLD_FLAGS
        with open(os.path.join(rec, "help-llama.cpp-linux-x86_64-vulkan-avx2-9.9.9")) as f:
            assert f.read().count("probed") == 1, "NFR-2: one probe per binary per process"
        args = server._own_engine_args(vk, "/m/w.gguf", "/m/mm.gguf", server._probe_help(vk, env))
        spawn, why = server._spawn_own(vk, args)
        assert why is None, why
        assert spawn.proc.wait(20) == 0
        with open(os.path.join(rec, "argv")) as f:
            got = f.read().split("\n")
        assert got[got.index("--device") + 1] == "none" and "--no-mmproj-offload" in got, got
        with open(os.path.join(rec, "env"), encoding="utf-8") as f:
            got_env = dict(ln.split("=", 1) for ln in f.read().split("\n") if ln)
        assert got_env[hosttools.LIBRARY_VAR].split(os.pathsep)[0] == os.path.dirname(vk), \
            got_env
        assert got_env["CUDA_VISIBLE_DEVICES"] == "" == got_env["GGML_VK_VISIBLE_DEVICES"], \
            got_env
        # EC-2 / EC-8: the Vulkan build's --help fails (rc 1): flags unknown, it is refused
        # and the CPU build is picked; the refusal is named when nothing else is left.
        os.remove(vk)
        vk2 = _fake_backend(home, "llama.cpp-linux-x86_64-vulkan-avx2-9.9.10", rec,
                            help_text, ["libggml-vulkan.so"], help_rc=1)
        assert server._backend_llama_server() == cpu
        os.remove(cpu)
        launch, why = server._own_launch("/m/w.gguf", "/m/mm.gguf")
        assert launch is None and why.startswith(
            "no llama-server backend can be held to the CPU: "), why
        assert "vulkan-avx2-9.9.10" in why and "--device" in why, why
        assert os.path.exists(vk2)


FAKE_ENGINE_PY = r'''
"""RTM-02 fake engine: /health, /v1/models (the own engine's real reply, fixture), and
/v1/chat/completions that fails (mode "fail") or answers (mode "ok")."""
import http.server, json, sys
port, mode, models = int(sys.argv[1]), sys.argv[2], open(sys.argv[3], "rb").read()
class H(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass
    def _send(self, code, body):
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
    def do_GET(self):
        self._send(200, models if self.path == "/v1/models" else b'{"status":"ok"}')
    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        parts = req["messages"][0]["content"]
        has_image = any(p.get("type") == "image_url" and
                        p["image_url"]["url"].startswith("data:image/png;base64,")
                        for p in parts)
        if mode == "fail" or not has_image:
            self._send(500, b'{"error":{"message":"failed to process mtmd chunk"}}')
        else:
            self._send(200, json.dumps({"choices": [{"message": {"content": "Red"}}]}).encode())
http.server.ThreadingHTTPServer(("127.0.0.1", port), H).serve_forever()
'''


def _fake_engine(state, mode):
    """Start the RTM-02 fake engine process on the test's vision port."""
    script = os.path.join(state, "fake_engine.py")
    with open(script, "w") as f:
        f.write(FAKE_ENGINE_PY)
    return subprocess.Popen([sys.executable, script, str(server.VISION_OWN_PORT), mode,
                             os.path.join(FIXTURES, "llama_server_models.json")])


def _launch_for(state):
    backend = _cand(VK, ["libggml-vulkan.so"], _laptop_flags())
    args = server._own_engine_args(backend.binp, "/m/w.gguf", "/m/mm.gguf", backend.flags)
    env = server._own_engine_env({}, backend.binp)
    log = os.path.join(state, "vision-server.log")
    open(log, "w").close()
    return server._OwnLaunch(backend, args), env, log


def _stop(proc):
    if proc.poll() is None:
        proc.kill()
    proc.wait(10)


def rtm02_ready_only_after_an_image_answered():
    """RTM-02 (FR-7, FR-11, D-3(a)). APPROVED double (user, 2026-11-19, D-4): a fake engine
    process, a small HTTP server on the test's vision port, that answers /health and
    /v1/models and then fails, or answers, the smoke image. _await_own_healthy and doctor's
    vision line are asserted."""
    with isolated_state() as state:
        launch, env, log = _launch_for(state)
        proc = _fake_engine(state, "fail")
        try:
            ok, detail = server._await_own_healthy(server._OwnSpawn(proc, env, log, 0), launch)
            assert ok is False and "image" in detail, detail
            assert proc.wait(15) is not None, "a failed engine is stopped"
            assert not os.path.exists(server._OWN_ARGSFILE), "no record: it never was ready"
        finally:
            _stop(proc)
        proc = _fake_engine(state, "ok")
        try:
            ok, detail = server._await_own_healthy(server._OwnSpawn(proc, env, log, 0), launch)
            assert ok is True, detail
            assert VK in detail and "--device none" in detail, detail
            line = server._doctor_vision_lines(False)[0]
            assert "READY" in line and VK in line and "vulkan" in line, line
            assert "--device none" in line and "image check" in line, line
            # An engine whose record holds no image check (started by older code) is not
            # READY in doctor, though it answers /health.
            with open(server._OWN_ARGSFILE, "w") as f:
                f.write("0123456789abcdef")
            line = server._doctor_vision_lines(False)[0]
            assert "READY" not in line and "image check" in line, line
        finally:
            _stop(proc)


def rtm03_the_crash_detail_end_to_end():
    """RTM-03 (FR-8, FR-9). APPROVED double (user, 2026-11-19, D-4): a fake `llama-server`
    that writes the laptop's V-2c log lines and aborts (os.abort(): SIGABRT on Linux, the
    abort status on Windows). The failed detail names that return code and the Vulkan cause,
    from this spawn's log segment only."""
    with isolated_state() as state, temp_home() as home:
        crash_log = os.path.join(state, "v2-today.log")
        with open(crash_log, "w") as f:
            f.write(_text_fixture("vision_server_vulkan_oom.log"))
        d = os.path.join(home, ".lmstudio", "extensions", "backends", VK)
        os.makedirs(d)
        binp = standin.program(d, server.ENGINE_PROGRAM, (
            "import os, sys\n"
            f"with open({crash_log!r}, encoding='utf-8') as f:\n"
            "    sys.stdout.write(f.read())\n"
            "sys.stdout.flush()\n"
            "os.abort()\n"))
        with open(os.path.join(state, "vision-server.log"), "w") as f:
            f.write(f"{CUDA_HIDDEN_LINE}\nE previous spawn: GGML_ASSERT(old) failed\n")
        backend = _cand(VK, ["libggml-vulkan.so"], _laptop_flags())._replace(binp=binp)
        args = server._own_engine_args(binp, "/m/w.gguf", "/m/mm.gguf", backend.flags)
        spawn, why = server._spawn_own(binp, args)
        assert why is None, why
        try:
            ok, detail = server._await_own_healthy(spawn, server._OwnLaunch(backend, args))
        finally:
            _stop(spawn.proc)
        assert ok is False, detail
        assert f"rc={ABORTED} ({ABORTED_NAME})" in detail and "Vulkan GPU" in detail, detail
        assert "ErrorOutOfDeviceMemory" in detail, detail
        assert "previous spawn" not in detail, "only this spawn's log segment is quoted"


# ---- bug_vision_cpu_host_ram: the host-RAM gate at engine start ---------------------------
# IGORLM_VISION_RAM_MB is the gate's documented knob, read per check: a need no host has
# refuses on any machine, a need of 1 MiB fits on any machine. That is configuration over this
# host's real memory (hostprocs.meminfo), not a test double.
RAM_ENV = "IGORLM_VISION_RAM_MB"
NO_HOST_HAS = str(1024 ** 3)                     # MiB: 1 EiB
ANY_HOST_HAS = "1"


@contextlib.contextmanager
def ram_need(value):
    """IGORLM_VISION_RAM_MB set to `value` and the gate's record reset; both restored."""
    saved, saved_rec = os.environ.get(RAM_ENV), server._own_ram["rec"]
    os.environ[RAM_ENV] = value
    server._own_ram["rec"] = None
    try:
        yield
    finally:
        server._own_ram["rec"] = saved_rec
        if saved is None:
            os.environ.pop(RAM_ENV, None)
        else:
            os.environ[RAM_ENV] = saved


def it01_a_start_the_host_cannot_hold_is_refused_before_any_spawn():
    """IT-01 (FR-1, FR-10; Register 2.1). The hermetic env has no `lms`, so no weights path
    exists: the gate therefore sits right after the healthy check, before the weights lookup
    and _own_launch, and a refusal spawns nothing and costs no `lms ls` or --help probe."""
    with isolated_state() as state, ram_need(NO_HOST_HAS):
        ok, detail = server._ensure_own_vision()
        assert ok is False and detail.startswith("CPU vision engine not started: "), detail
        assert "\n" not in detail and "reserve" in detail, detail
        assert not os.path.exists(os.path.join(state, "vision-server.log")), "nothing spawned"
        assert server._own["pid"] is None
        rec = server._own_ram["rec"]
        assert rec is not None and rec["verdict"].code == server.vision_ram.SHORT, rec
        # FR-8: the dashboard's block stands while that failure is the resolution's latest
        server._set_vision_state("failed", detail)
        block = server._vision_ram_block()
        assert block is not None and block["refused"] is True and block["text"] == detail, block
        server._set_vision_state("ready", "loaded in LM Studio")
        assert server._vision_ram_block() is None, "vision is served: the refusal is over"


def it02_a_start_that_fits_passes_the_gate():
    """IT-02 (FR-1): with a need any host meets, the call goes past the gate to the next step
    (here the weights lookup, which finds none without `lms`)."""
    with isolated_state(), ram_need(ANY_HOST_HAS):
        ok, detail = server._ensure_own_vision()
        assert ok is False and "CPU vision engine not started" not in detail, detail
        assert detail.startswith("no local model weights on disk"), detail
        assert server._own_ram["rec"] is None


def it03_a_refusal_is_never_cached():
    """IT-03 (FR-4, EC-09): a refusal, then a start that fits, in one process: the second is
    checked afresh and clears the record."""
    with isolated_state():
        with ram_need(NO_HOST_HAS):
            refused = server._ensure_own_vision()
            assert refused[1].startswith("CPU vision engine not started: "), refused
            rec = server._own_ram["rec"]
        with ram_need(ANY_HOST_HAS):
            server._own_ram["rec"] = rec
            ok, detail = server._ensure_own_vision()
            assert "CPU vision engine not started" not in detail, detail
            assert server._own_ram["rec"] is None, "the passing gate cleared the refusal"


def it04_the_tool_text_for_a_refusal_and_for_any_other_failure():
    """IT-04 (FR-3, Task 2.2): the pure choice of _vision_recover's refusal and stand-in
    note. A standing host-RAM refusal gives HostMemoryLow and vision_ram's text; any other
    failure (or a refusal a later resolution replaced) keeps today's text, unchanged."""
    vr = server.vision_ram
    v = vr.verdict("MemTotal: 63928320 kB\nMemAvailable: 10240000 kB\n", 8192)
    rec = vr.record(v, 1.0)
    refused = {"state": "failed", "detail": vr.detail_text(v)}
    kind, text = server._vision_unavailable(refused, rec)
    assert kind == "HostMemoryLow" and text == vr.refusal_text(v), (kind, text)
    other = {"state": "failed", "detail": "no local model weights on disk"}
    for rec_now in (rec, None):
        kind, text = server._vision_unavailable(other, rec_now)
        assert kind == "VisionUnavailable", kind
        assert text == ("IGORLM ERROR: vision model unavailable; self-resolution failed: no "
                        "local model weights on disk — retry shortly, or do the work yourself "
                        "instead."), text
    note = server._vision_stand_in_note("fb-vl", refused, rec)
    assert note.startswith("(answered by fallback vision model fb-vl; ") and \
        vr.detail_text(v) in note and note.endswith(")\n"), note
    assert server._vision_stand_in_note("fb-vl", other, rec) == (
        f"(answered by fallback vision model fb-vl; {server.VISION_MODEL} resolution: "
        "failed)\n"), "today's note when no refusal stands"


def it05_doctor_shows_the_host_ram_line():
    """IT-05 (FR-7): in the hermetic env (no `lms`, closed ports) doctor's vision lines carry
    one host RAM line under the placement line. The format is asserted, not this host's
    numbers."""
    with isolated_state(), ram_need("off"):
        t0 = time.monotonic()
        lines = server._doctor_vision_lines(False)
        took = time.monotonic() - t0
        print(f"  (IT-05: doctor's vision lines in {took:.2f} s)")
        ram = [ln for ln in lines if ln.strip().startswith("host RAM")]
        assert len(ram) == 1, lines
        assert ram[0] == "             host RAM   : check off (IGORLM_VISION_RAM_MB=off): " \
                         "the CPU vision engine starts without it", ram
        assert lines.index(ram[0]) == lines.index(server._doctor_placement_line()) + 1, lines
    with isolated_state(), ram_need(ANY_HOST_HAS):
        line = next(ln for ln in server._doctor_vision_lines(False) if "host RAM" in ln)
        assert ("can start" in line or "not readable" in line) and \
            "IGORLM_VISION_RAM_MB=1" in line, line


def rt03_the_stale_size_claim_is_gone():
    """RT-03 (FR-11): server.py no longer says the CPU vision engine takes 3.3 GB of RAM
    (VSWAP-0 measured about 8.1 GB). The "3.3 GB" left in server.py is the model's DOWNLOAD
    size (2382 + 797 MiB of files), which is right; only the RAM claims were stale."""
    with open(os.path.join(ROOT, "igorlm", "server.py"), encoding="utf-8") as f:
        source = f.read()
    for stale in ("absorbs a 3.3 GB model", "3.3 GB of RAM"):
        assert stale not in source, f"a stale size claim is left: {stale!r}"
    assert "8.1 GB" in source, "the measured size is stated"


def tm01_a_running_engine_is_served_when_a_start_would_be_refused():
    """TM-01 (FR-4, EC-05). APPROVED double (user, 2026-12-09; a new use of RTM-02's fake
    engine process, approved 2026-11-19): with a need no host has, a healthy engine on the
    vision port is served, never checked, and keeps running."""
    with isolated_state() as state, ram_need(NO_HOST_HAS):
        proc = _fake_engine(state, "ok")
        try:
            deadline = time.monotonic() + 15
            while not server._own_healthy(0.5):
                assert proc.poll() is None and time.monotonic() < deadline, "fake engine up"
                time.sleep(0.1)
            server._own_ram["rec"] = {"verdict": None, "at": 0.0}     # an older refusal
            ok, detail = server._ensure_own_vision()
            assert ok is True and detail.startswith("own llama-server already up"), detail
            assert proc.poll() is None, "the running engine was not stopped"
            assert server._own_ram["rec"] is None, "a running engine ends any old refusal"
        finally:
            _stop(proc)


def fr_the_engine_and_the_weights_are_read_from_the_home_lmstudio_is_found_in():
    """The own engine's runtimes and weights come from LM Studio's home as lmstudio_locate
    finds it, not from a literal ~/.lmstudio. Measured 2026-12-20 (Windows 11, LM Studio
    0.4.32, home named by IGORLM_LMSTUDIO_HOME): the literal read "no llama-server backend
    installed" and "no local model weights on disk" with both on disk. A models folder moved
    in LM Studio's own settings is followed too."""
    with isolated_state() as state, temp_home() as home, tempfile.TemporaryDirectory() as far:
        rec = os.path.join(state, "rec")
        os.makedirs(rec)
        assert server._backend_candidates() == [], "an empty home has no runtime"
        saved = os.environ.get("IGORLM_LMSTUDIO_HOME")
        os.environ["IGORLM_LMSTUDIO_HOME"] = os.path.join(far, ".lmstudio")
        try:
            binp = _fake_backend(far, "llama.cpp-linux-x86_64-avx2-9.9.8", rec, "usage\n")
            assert [c.binp for c in server._backend_candidates()] == [binp]
            assert server._vision_models_dir() == os.path.join(far, ".lmstudio", "models")
            moved = os.path.join(far, "moved-models")
            os.makedirs(moved)
            with open(os.path.join(far, ".lmstudio", "settings.json"), "w",
                      encoding="utf-8") as f:
                json.dump({"downloadsFolder": moved}, f)
            assert server._vision_models_dir() == moved
        finally:
            if saved is None:
                os.environ.pop("IGORLM_LMSTUDIO_HOME", None)
            else:
                os.environ["IGORLM_LMSTUDIO_HOME"] = saved
        assert not os.listdir(home), "nothing was read from or written to the user's home"


TESTS = [rt01_argv_gets_the_cpu_hold_flags_the_binary_lists,
         rt02_a_flag_the_binary_does_not_list_is_never_passed,
         rt03_env_hides_cuda_and_vulkan_and_leaves_the_caller_alone,
         ec07_argv_and_env_do_not_depend_on_free_vram,
         rt04_help_flags_parse_the_laptop_listing_and_both_forms,
         rt04_help_cache_key_is_realpath_mtime_and_size,
         rt05_gpu_kinds_come_from_the_name_and_the_libraries,
         rt05_gpu_kinds_of_windows_runtimes_read_the_same_way,
         rt06_cpu_hold_needs_device_and_the_projector_flag_for_non_cuda,
         rt07_pick_is_deterministic_and_drops_what_cannot_be_held,
         rt07_the_whole_laptop_listing_picks_the_cpu_build_at_the_top_version,
         rt08_exit_detail_names_the_signal_the_lines_and_the_cause,
         rt09_gpu_contact_is_seen_in_the_laptop_log,
         rt10_a_cpu_held_log_is_no_gpu_contact,
         ec14_the_log_segment_restarts_when_the_log_was_rotated,
         rt11_spawn_uses_the_one_env_builder,
         rt12_the_staleness_digest_covers_the_hide_env,
         fr10_a_written_record_round_trips_and_a_legacy_one_is_stale,
         fr_stop_own_stops_only_the_engine_the_record_names,
         fr_stop_own_reads_a_record_without_a_start_time_by_the_command_line,
         rtm01_probe_and_spawn_use_what_the_selection_decided,
         rtm02_ready_only_after_an_image_answered,
         rtm03_the_crash_detail_end_to_end,
         it01_a_start_the_host_cannot_hold_is_refused_before_any_spawn,
         it02_a_start_that_fits_passes_the_gate,
         it03_a_refusal_is_never_cached,
         it04_the_tool_text_for_a_refusal_and_for_any_other_failure,
         it05_doctor_shows_the_host_ram_line,
         rt03_the_stale_size_claim_is_gone,
         tm01_a_running_engine_is_served_when_a_start_would_be_refused,
         fr_the_engine_and_the_weights_are_read_from_the_home_lmstudio_is_found_in]

if __name__ == "__main__":
    failed = 0
    for t in TESTS:
        start = time.monotonic()
        try:
            t()
            print(f"PASS {t.__name__} ({time.monotonic() - start:.1f}s)")
        except Exception as e:                           # report every failure, keep going
            failed += 1
            print(f"FAIL {t.__name__}: {type(e).__name__}: {e}")
    print(f"{len(TESTS) - failed}/{len(TESTS)} passed")
    sys.exit(1 if failed else 0)
