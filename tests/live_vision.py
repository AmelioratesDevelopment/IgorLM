#!/usr/bin/env python3
"""Manual integration tests for describe_image against the REAL stack
(plan bug_describe_image_failures: IT-01, IT-02, RT-05, RT-06, RT-07, RT-08).

Deliberately NOT named test_*.py — run-tests.sh must stay hermetic, and these need LM
Studio, a full local GPU for the cold-path preconditions, and a CPU llama-server that
holds ~3.3 GB of RAM and runs for minutes.

SAFETY: our engine runs on port 1239, never the daemon's :1237 (assigned here, not
inherited from the environment). Ledger, pidfile, argv sidecar and engine log go to a
throwaway directory, never ~/.local/state/igorlm, and every test stops the engine it
started; the directory is removed at the end. VISION_VRAM_NEED_MB is pinned out of reach,
so placement always picks the CPU engine under test and LM Studio is never asked to load
anything: these tests only ever READ from it (`lms ps`/`lms ls`, its server log).

Run: .venv/bin/python tests/live_vision.py [IT-01 RT-08 ...]   (default: all)
"""
import json
import os
import shutil
import signal
import struct
import sys
import tempfile
import threading
import time
import zlib

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
os.environ["IGORLM_VISION_PORT"] = "1239"
from igorlm import server  # noqa: E402

assert server.VISION_OWN_PORT == 1239, "never the daemon's engine port"
server.VISION_VRAM_NEED_MB = 10 ** 9          # never `lms load`: the CPU engine is under test

_STATE = tempfile.mkdtemp(prefix="igorlm-live-vision-")
server.LEDGER_DIR = _STATE
server.LEDGER = os.path.join(_STATE, "ledger.jsonl")
server._OWN_PIDFILE = os.path.join(_STATE, "vision-server.pid")
server._OWN_ARGSFILE = os.path.join(_STATE, "vision-server.args")
ENGINE_LOG = os.path.join(_STATE, "vision-server.log")
ICON = os.path.join(REPO, "assets", "warning.png")
DESCRIBE = getattr(server.describe_image, "fn", server.describe_image)


class Skip(Exception):
    """A precondition does not hold on this machine right now."""


def _png(path, width=1920, height=2112):
    """A synthetic RGB PNG (stdlib zlib only): coloured bands and a checkerboard, so the
    engine has detail to encode. Image tokens depend on the pixel size, not the content."""
    def chunk(kind, data):
        return (struct.pack(">I", len(data)) + kind + data
                + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF))

    def row(band, phase):
        return b"\x00" + b"".join(
            bytes((255 * (((x // 24) + phase) % 2), 120 * (band == 1), 255 * (band == 2)))
            for x in range(width))
    cache = {(b, p): row(b, p) for b in range(3) for p in range(2)}
    rows = b"".join(cache[((y // 64) % 3, (y // 24) % 2)] for y in range(height))
    with open(path, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n"
                + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
                + chunk(b"IDAT", zlib.compress(bytes(rows), 6)) + chunk(b"IEND", b""))
    return path


def _load_failures():
    """Lines in today's LM Studio server logs saying the vision model failed to load."""
    day = time.strftime("%Y-%m-%d")
    logdir = os.path.expanduser(f"~/.lmstudio/server-logs/{day[:7]}")
    needle = f'Failed to load model "{server.VISION_MODEL}"'
    n = 0
    for name in (os.listdir(logdir) if os.path.isdir(logdir) else []):
        if name.startswith(day):
            with open(os.path.join(logdir, name), errors="replace") as f:
                n += sum(needle in line for line in f)
    return n


def _engine_log():
    if not os.path.exists(ENGINE_LOG):
        return ""
    with open(ENGINE_LOG, errors="replace") as f:
        return f.read()


def _rows():
    if not os.path.exists(server.LEDGER):
        return []
    with open(server.LEDGER) as f:
        return [json.loads(line) for line in f]


def _stop_engine():
    """Stop the engine a test started on the test port, and forget all vision state."""
    pid = server._own["pid"]
    if pid:
        try:
            os.kill(pid, signal.SIGTERM)
        except OSError:
            pass
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline and server._own_healthy(timeout=1):
            time.sleep(0.5)
    server._own.update(pid=None, last=0.0, stale=False)
    server._vision_state.update(state="unknown", detail="", ts=0.0)


def _require_cold_engine():
    if server._own_healthy():
        raise Skip(f"something already serves :{server.VISION_OWN_PORT}")


def _ok(out):
    return not out.startswith("IGORLM ERROR"), out[:300]


def _timed(path, question, tokens, results, i):
    t = time.monotonic()
    out = DESCRIBE(path, question, tokens)
    results[i] = (time.monotonic() - t, out)


def _concurrent(paths, question, tokens, stagger=0.0):
    results, threads = [None] * len(paths), []
    for i, p in enumerate(paths):
        th = threading.Thread(target=_timed, args=(p, question, tokens, results, i))
        th.start()
        threads.append(th)
        time.sleep(stagger)
    for th in threads:
        th.join()
    return results


def it01_cold_call_never_triggers_a_jit_load():
    """IT-01 (FR-2, NFR-1, NFR-4): own engine down, GPU full: answer in <= 15 s and no
    new 'Failed to load model' line in LM Studio's log. Before the fix: ~20 s, one
    failure line and three SIGABRTs (E9)."""
    _require_cold_engine()
    before = _load_failures()
    (wall, out), = _concurrent([ICON], "What shape and colours is this icon? One sentence.", 100)
    ok, head = _ok(out)
    assert ok, head
    assert wall <= 15, f"{wall:.1f} s > 15 s"
    assert _load_failures() == before, "describe_image triggered an LM Studio load"
    print(f"   IT-01 wall {wall:.1f} s: {head[:120]}")


def rt08_two_cold_calls_two_seconds_apart():
    """RT-08 (H1/H3, EC-1): two cold calls 2 s apart both answer; LM Studio is never asked
    to load the vision model."""
    _require_cold_engine()
    before = _load_failures()
    res = _concurrent([ICON, ICON], "What colour is this icon? One word.", 30, stagger=2)
    for wall, out in res:
        ok, head = _ok(out)
        assert ok, head
    assert _load_failures() == before, "a cold call triggered an LM Studio load"
    print(f"   RT-08 walls {[round(w, 1) for w, _ in res]} s")


def _warm():
    """Start (or reuse) the CPU engine these tests measure, with one small call."""
    ok, head = _ok(DESCRIBE(ICON, "One word: what colour?", 10))
    assert ok, f"could not start the test engine: {head}"
    if not server._own_healthy():
        raise Skip("vision is served by LM Studio here, not by the CPU engine under test")


def rt07_corrupt_png_is_one_ledgered_error():
    """RT-07 (FR-7, EC-7): corrupt bytes named .png give a loud error and exactly one
    ok:false ledger row."""
    _warm()
    bad = os.path.join(_STATE, "corrupt.png")
    with open(bad, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n" + os.urandom(4096))
    n = len(_rows())
    out = DESCRIBE(bad, "What is this?", 50)
    new = _rows()[n:]
    assert out.startswith("IGORLM ERROR"), out[:300]
    assert len(new) == 1 and new[0]["ok"] is False, new


def rt06_budget_closes_the_request():
    """RT-06 (FR-6, EC-9): with IGORLM_VISION_BUDGET_S=30, a 1920x2112 image returns a
    loud stage error within 35 s, and the engine cancels the task within 5 s after."""
    _warm()
    big = _png(os.path.join(_STATE, "big.png"))
    os.environ["IGORLM_VISION_BUDGET_S"] = "30"
    try:
        (wall, out), = _concurrent([big], "Describe every detail of this image.", 1200)
    finally:
        os.environ.pop("IGORLM_VISION_BUDGET_S", None)
    if not out.startswith("IGORLM ERROR"):
        raise Skip(f"answered within 30 s ({wall:.1f} s): the budget never fired")
    assert "'inference'" in out or "'queue'" in out, out[:300]
    assert wall <= 35, f"{wall:.1f} s > 35 s"
    time.sleep(5)
    assert "cancel task" in _engine_log(), "engine log shows no cancelled task"


def rt05_three_concurrent_large_images():
    """RT-05 (H2, NFR-3): three concurrent 1920x2112 images each answer or fail loud
    within budget + 10 s, with no KV exhaustion in the engine log."""
    _warm()
    big = _png(os.path.join(_STATE, "big.png"))
    limit = server._vision_budget_s() + 10
    res = _concurrent([big] * 3, "What patterns and colours does this image show?", 300)
    for wall, out in res:
        assert wall <= limit, f"{wall:.1f} s > {limit} s: {out[:200]}"
        assert not out.startswith("IGORLM ERROR") or "budget" in out, out[:300]
    log = _engine_log()
    assert "Context size has been exceeded" not in log, "KV pool exhausted"
    assert "failed to process mtmd chunk" not in log, "image chunk found no KV space"
    print(f"   RT-05 walls {[round(w, 1) for w, _ in res]} s")


def it02_one_large_image_within_150s():
    """IT-02 (NFR-2, FR-5): one 1920x2112 image, max_answer_tokens=300, answers in
    <= 150 s. The engine log lines about the image are printed for a manual check
    against --image-max-tokens."""
    _warm()
    big = _png(os.path.join(_STATE, "big.png"))
    (wall, out), = _concurrent([big], "What patterns and colours does this image show?", 300)
    ok, head = _ok(out)
    assert ok, head
    assert wall <= 150, f"{wall:.1f} s > 150 s"
    for line in _engine_log().splitlines():
        if "image" in line.lower() and "token" in line.lower():
            print("   log:", line[:160])
    print(f"   IT-02 wall {wall:.1f} s: {head[:120]}")


_LOG_MARKS = ("n_slots", "n_threads", "image", "cancel task", "Context size has been exceeded",
              "failed to process mtmd chunk", "print_timing")


def _log_summary():
    """The engine-log lines worth keeping, printed before the state directory goes."""
    lines = [ln for ln in _engine_log().splitlines() if any(m in ln for m in _LOG_MARKS)]
    for ln in lines[-40:]:
        print("   log:", ln[:170])


ALL = {"IT-01": it01_cold_call_never_triggers_a_jit_load,
       "RT-08": rt08_two_cold_calls_two_seconds_apart,
       "RT-07": rt07_corrupt_png_is_one_ledgered_error,
       "RT-06": rt06_budget_closes_the_request,
       "RT-05": rt05_three_concurrent_large_images,
       "IT-02": it02_one_large_image_within_150s}

if __name__ == "__main__":
    picked = sys.argv[1:] or list(ALL)
    failed = 0
    print(f"state dir: {_STATE} (engine on :{server.VISION_OWN_PORT})")
    for tid in picked:
        try:
            ALL[tid]()
            print(f"PASS {tid}")
        except Skip as e:
            print(f"SKIP {tid}: {e}")
        except Exception as e:                        # report every failure, keep going
            failed += 1
            print(f"FAIL {tid}: {type(e).__name__}: {e}")
        finally:
            _stop_engine()
    _log_summary()
    shutil.rmtree(_STATE, ignore_errors=True)
    sys.exit(1 if failed else 0)
