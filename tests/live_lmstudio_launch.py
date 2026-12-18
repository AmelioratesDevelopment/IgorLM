#!/usr/bin/env python3
"""Live checks for bug_lmstudio_autostart_vram_order. Deliberately NOT named test_*.py, so
run-tests.sh (hermetic) never runs it. Stdlib only: system python3 is enough.

    python3 tests/live_lmstudio_launch.py rtm-a2     SAFE, automatic (below)
    python3 tests/live_lmstudio_launch.py it-a1      USER-RUN, guided: quits/relaunches LM Studio
    python3 tests/live_lmstudio_launch.py it-a2      USER-RUN, guided: restarts igorlm.service
    python3 tests/live_lmstudio_launch.py it-b1      USER-RUN, guided: unloads every model

rtm-a2 (RTM-A2; mock APPROVED by user in chat 2026-10-18): a STAND-IN app, a temp script that
kills itself with SIGSEGV, is started through the REAL `systemd-run --user` under a throwaway
unit name (igorlm-livetest-<random>, never igorlm-lmstudio), with the launcher's own argv
builder; the launcher's own outcome reader must say "signal SEGV" within 3 s. The stand-in
marks itself non-dumpable first, so the kernel writes no core and apport files no crash
report. The unit is stopped and reset in `finally`. It never touches LM Studio, never names
/opt/LM-Studio and never starts or stops an IgorLM unit.

it-a1, it-a2 and it-b1 change the live stack (they quit LM Studio, restart the daemon, unload
models), so they are for the USER, at a quiet time, after `igorlmctl update` has deployed
this fix. Each prints the step to do by hand, waits for Enter, then only READS state
(journal, systemctl, /proc, LM Studio's HTTP API and log) and prints PASS or FAIL. The
script itself never quits, starts, stops, loads or unloads anything in those three.
"""
import glob
import json
import os
import sys
import tempfile
import time
import urllib.request
import uuid

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from igorlm import lmstudio  # noqa: E402

LMSTUDIO_URL = os.environ.get("IGORLM_LMSTUDIO", "http://127.0.0.1:1234/v1")
LMS_BIN = os.environ.get("IGORLM_LMS", os.path.expanduser("~/.lmstudio/bin/lms"))
VISION_MODEL = os.environ.get("IGORLM_VISION_MODEL", "qwen3-vl-4b-instruct")
VISION_PORT = int(os.environ.get("IGORLM_VISION_PORT", "1237"))
STANDIN = """#!{python}
import ctypes, os, signal
ctypes.CDLL(None).prctl(4, 0, 0, 0, 0)    # PR_SET_DUMPABLE=0: no core, so no crash report
os.kill(os.getpid(), signal.SIGSEGV)
"""


def _run(argv, timeout=15):
    return lmstudio.run_cmd(argv, timeout)


def _api_up(url=LMSTUDIO_URL, timeout=3):
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(url + "/models", timeout=timeout) as r:
            return bool(json.load(r).get("data") is not None)
    except (OSError, ValueError):
        return False


def _lmstudio_pid():
    home = lmstudio.home(LMS_BIN)
    return lmstudio.process_pid(home, lmstudio.install(home))


def _step(text):
    print(f"\n>>> {text}")
    input("    Press Enter when done (Ctrl-C aborts)... ")


def _since_stamp():
    return time.strftime("%Y-%m-%d %H:%M:%S")


def _check(results, name, ok, detail=""):
    results.append(ok)
    print(f"{'PASS' if ok else 'FAIL'} {name}{': ' + detail if detail else ''}")


def _journal(unit, since, lines=40):
    rc, out = _run(["journalctl", "--user", "-u", unit, "--since", since, "--no-pager",
                    "-o", "cat", "-n", str(lines)], 15)
    return out if rc == 0 else ""


# ---- RTM-A2 (safe) ------------------------------------------------------------------------
def rtm_a2():
    """The real systemd outcome path: an early death through a real transient unit."""
    unit = f"igorlm-livetest-{uuid.uuid4().hex[:12]}"
    assert not unit.startswith(lmstudio.UNIT), unit
    service = unit + ".service"
    results = []
    with tempfile.TemporaryDirectory() as d:
        app = os.path.join(d, "standin-app")
        with open(app, "w") as f:
            f.write(STANDIN.format(python=sys.executable))
        os.chmod(app, 0o755)
        argv = lmstudio.launch_argv({"kind": "desktop-app", "path": app, "argv": [app],
                                     "cwd": d}, unit=unit)
        assert "/opt/LM-Studio" not in " ".join(argv) and f"--unit={unit}" in argv, argv
        try:
            rc, out = _run(argv, 15)
            _check(results, "systemd-run --user started the stand-in", rc == 0, out.strip())
            t0, seen = time.monotonic(), lmstudio.Outcome("unknown", "not read")
            while time.monotonic() - t0 < 3.0:
                seen = lmstudio.unit_outcome(lmstudio.unit_show(service), time.monotonic() - t0)
                if seen.state == "dead":
                    break
                time.sleep(0.1)
            _check(results, "unit_outcome reports the early death within 3 s",
                   seen.state == "dead" and seen.text.startswith("signal SEGV"), seen.text)
        finally:
            _run(["systemctl", "--user", "stop", service], 10)
            _run(["systemctl", "--user", "reset-failed", service], 10)
        gone = lmstudio.parse_env(lmstudio.unit_show(service)).get("LoadState")
        _check(results, "the throwaway unit is gone afterwards", gone == "not-found", str(gone))
    return all(results)


# ---- IT-A1 / IT-A2 / IT-B1 (user-run) -------------------------------------------------------
def it_a1():
    """IT-A1 (FR-A4..A7, H-A1): quit LM Studio, make one IgorLM call, see it relaunched."""
    print("IT-A1 quits LM Studio's desktop app and lets IgorLM bring it back. Run it at a "
          "quiet time, after `igorlmctl update` deployed this fix.")
    _step("Quit LM Studio from its tray icon (Quit, not just close the window).")
    results = []
    _check(results, "LM Studio's API is down", not _api_up())
    _check(results, "no LM Studio process is running", _lmstudio_pid() is None)
    since = _since_stamp()
    _step("In Claude Code, make ONE IgorLM call (e.g. mcp__igorlm__digest on any small "
          "file) and wait for its answer (cold start ~4 s plus the chat load ~10 s).")
    launch = [line for line in _journal("igorlm", since, 200).splitlines()
              if "lmstudio launch ->" in line]
    print("    journal:\n      " + ("\n      ".join(launch) or "(no 'lmstudio launch ->' line)"))
    _check(results, "the daemon journalled its launch", bool(launch))
    rc, active = _run(["systemctl", "--user", "is-active", lmstudio.UNIT], 10)
    _check(results, f"{lmstudio.UNIT} is active", active.strip() == "active", active.strip())
    _check(results, "LM Studio's API answers", _api_up())
    if not all(results):
        print("    LM Studio's own output for this attempt (the real reason, H-A1 vs H-A2):")
        print(_journal(lmstudio.UNIT, since, 60) or "    (nothing journalled)")
    return all(results)


def it_a2():
    """IT-A2 (FR-A8): an IgorLM restart leaves an IgorLM-launched LM Studio running."""
    print("IT-A2 restarts igorlm.service; LM Studio, started by IgorLM in its own unit, "
          "must keep running. Run IT-A1 first.")
    results = []
    rc, active = _run(["systemctl", "--user", "is-active", lmstudio.UNIT], 10)
    _check(results, f"{lmstudio.UNIT} is active (precondition)", active.strip() == "active")
    before = _lmstudio_pid()
    _check(results, "LM Studio's pid before", before is not None, str(before))
    _step("Run: systemctl --user restart igorlm")
    time.sleep(2)
    after = _lmstudio_pid()
    _check(results, "LM Studio's pid is unchanged", before is not None and after == before,
           f"{before} -> {after}")
    _check(results, "LM Studio's API still answers", _api_up())
    return all(results)


def _chat_model():
    """The chat model the healer loads: IGORLM_CHAT_MODEL, else [engine.local] model."""
    from igorlm import backends
    if os.environ.get("IGORLM_CHAT_MODEL"):
        return os.environ["IGORLM_CHAT_MODEL"]
    try:
        return next((e["model"] for e in backends.load() if e["name"] == "local"), "")
    except backends.ConfigError:
        return ""


def _lms_ps():
    """`lms ps --json` rows, or None. Never while LM Studio is down: lms would start it."""
    if not _api_up():
        return None
    rc, out = _run([LMS_BIN, "ps", "--json"], 60)
    try:
        return json.loads(out[out.index("["):out.rindex("]") + 1]) if rc == 0 else None
    except ValueError:
        return None


def _oom_lines_since(since_epoch):
    hits = []
    for path in glob.glob(os.path.expanduser("~/.lmstudio/server-logs/*/*.log")):
        try:
            if os.path.getmtime(path) < since_epoch:
                continue
            with open(path, errors="replace") as f:
                hits += [line.strip() for line in f if "unable to allocate" in line
                         and line[1:20] >= time.strftime("%Y-%m-%d %H:%M:%S",
                                                          time.localtime(since_epoch))]
        except OSError:
            continue
    return hits


def it_b1():
    """IT-B1 (FR-B1..B3): from nothing loaded, doctor puts the chat model first and vision
    on CPU, with no CUDA out-of-memory in LM Studio's log."""
    print("IT-B1 unloads every model from LM Studio and lets doctor place them again. Run "
          "it at a quiet time, after `igorlmctl update` deployed this fix.")
    since, since_epoch = _since_stamp(), time.time()
    _step(f"Run: {LMS_BIN} unload --all")
    _step("Run doctor(fix=True) twice, about a minute apart: `igorlmctl doctor` in a "
          "terminal, or mcp__igorlm__doctor from Claude Code. Wait until the second "
          "report shows chat READY.")
    results, chat = [], _chat_model()
    rows = _lms_ps() or []
    local = [r for r in rows if isinstance(r, dict) and not r.get("deviceIdentifier")]
    names = [r.get("identifier") for r in local]
    print(f"    local models in LM Studio: {names}; chat model: {chat or '(none configured)'}")
    _check(results, "the chat model is resident locally", bool(chat) and chat in names)
    _check(results, "the vision model is NOT in LM Studio (it went to CPU)",
           not any(VISION_MODEL in (r.get("identifier"), r.get("modelKey")) for r in local))
    rc, apps = _run(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory",
                     "--format=csv,noheader"], 10)
    print(f"    GPU compute apps:\n      {apps.strip() or '(none)'}")
    _check(results, "IgorLM's own vision engine answers (CPU)",
           _api_up(f"http://127.0.0.1:{VISION_PORT}/v1"))
    oom = _oom_lines_since(since_epoch)
    _check(results, "no 'unable to allocate' in LM Studio's log since the start", not oom,
           "; ".join(oom[:3]))
    placed = [line for line in _journal("igorlm", since, 200).splitlines()
              if "vision resolution ->" in line or "stack resolution ->" in line]
    print("    journal:\n      " + ("\n      ".join(placed[-12:]) or "(nothing)"))
    return all(results)


CHECKS = {"rtm-a2": rtm_a2, "it-a1": it_a1, "it-a2": it_a2, "it-b1": it_b1}

if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in CHECKS:
        print(__doc__)
        sys.exit(2)
    try:
        ok = CHECKS[sys.argv[1]]()
    except KeyboardInterrupt:
        print("\naborted")
        sys.exit(130)
    print(f"\n{sys.argv[1]}: {'PASSED' if ok else 'FAILED'}")
    sys.exit(0 if ok else 1)
