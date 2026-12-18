#!/usr/bin/env python3
"""bug_daemon_slow_stop RT-2 (FR-1, NFR-2): service_control.stop_self() run from INSIDE the
daemon unit stops the balancer unit too, on real systemd.

H1: the daemon's systemctl child is in the daemon unit's cgroup. Once systemd answers the daemon
unit's StopUnit, the unit's stop SIGTERMs that systemctl, and a unit it had not asked for yet is
never stopped. Only real systemd shows this (RT-6's RTM-1 stands in for the kill elsewhere).

Pinned:

  * RT-2: two transient scratch units, `igorlm-rt-<random>-bal` (a sleeper) and
    `igorlm-rt-<random>-dmn` (After= the bal unit, as igorlm.service is After= the
    balancer). The dmn unit runs `python -c` calling the real service_control.stop_self() with
    IGORLM_DAEMON_UNIT and IGORLM_BALANCER_UNIT naming the scratch units. Both are active
    before the stop, and both are inactive within 6 s (NFR-2).

OPT-IN (user decision D-2, 2026-11-19): it runs only with IGORLM_SYSTEMD_TESTS=1 and a
reachable systemd user manager; otherwise it says SKIP and passes. It creates, stops and resets
ONLY transient units whose names start with `igorlm-rt-` (checked before anything runs); it
never names igorlm.service, igorlm-balancer.service, lmstudio or any other unit, and writes
nothing under ~/.config/systemd (transient units live in the runtime directory). Cleanup stops
and reset-fails the two scratch names, whatever happened.

MOCKING (RULE 5): none. systemd, systemctl and service_control are the real ones.

Run: python3 tests/test_stop_self_systemd.py (from the repo root)
"""
import json
import os
import secrets
import shutil
import subprocess
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OPT_IN = "IGORLM_SYSTEMD_TESTS"
PREFIX = "igorlm-rt-"
TAG = PREFIX + secrets.token_hex(4)
BAL, DMN = TAG + "-bal.service", TAG + "-dmn.service"
INACTIVE_WITHIN_S = 6.0                         # NFR-2
DOWN = ("inactive", "failed")                   # is-active of a stopped (or collected) unit
CALL_TIMEOUT_S = 30
DMN_CODE = """
import json, os, sys, time
sys.path.insert(0, os.environ["RT2_ROOT"])
from igorlm import service_control as sc
out = sc.stop_self()
with open(os.environ["RT2_OUT"], "w") as f:
    json.dump({"ok": out.ok, "argv": out.argv, "message": out.message}, f)
time.sleep(60)
"""


def _systemctl(*args):
    """`systemctl --user <args>` on scratch units only; the finished process."""
    names = [a for a in args if a.endswith(".service")]
    assert names and all(n.startswith(PREFIX) for n in names), args
    return subprocess.run(["systemctl", "--user", *args], stdin=subprocess.DEVNULL,
                          capture_output=True, text=True, timeout=CALL_TIMEOUT_S)


def _state(unit):
    return _systemctl("is-active", unit).stdout.strip()


def _run(unit, *argv, props=(), setenv=()):
    assert unit.startswith(PREFIX), unit
    cmd = ["systemd-run", "--user", "--quiet", "--collect", f"--unit={unit}"]
    cmd += [f"--property={p}" for p in props] + [f"--setenv={e}" for e in setenv]
    r = subprocess.run(cmd + ["--", *argv], stdin=subprocess.DEVNULL, capture_output=True,
                       text=True, timeout=CALL_TIMEOUT_S)
    assert r.returncode == 0, (cmd, r.stderr)


def _wait(predicate, timeout):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.1)
    return predicate()


def _skip_reason():
    if os.environ.get(OPT_IN) != "1":
        return f"{OPT_IN}=1 not set (opt-in, user decision D-2)"
    if not (shutil.which("systemd-run") and shutil.which("systemctl")):
        return "no systemd-run / systemctl on PATH"
    r = subprocess.run(["systemctl", "--user", "is-system-running"], capture_output=True,
                       text=True, timeout=CALL_TIMEOUT_S, stdin=subprocess.DEVNULL)
    if r.stdout.strip() not in ("running", "degraded"):
        return f"no reachable systemd user manager ({(r.stdout or r.stderr).strip()})"
    return None


def cleanup():
    for unit in (DMN, BAL):
        _systemctl("stop", unit)
        _systemctl("reset-failed", unit)


# ---- RT-2 ------------------------------------------------------------------------------------
def rt2_stop_self_from_inside_the_daemon_unit_stops_the_balancer_too():
    work = tempfile.mkdtemp(prefix="igorlm-rt2-")
    try:
        _rt2(os.path.join(work, "outcome.json"))
    finally:
        shutil.rmtree(work, ignore_errors=True)


def _rt2(out):
    _run(BAL, shutil.which("sleep"), "600")
    assert _wait(lambda: _state(BAL) == "active", 10), _state(BAL)
    _run(DMN, sys.executable, "-c", DMN_CODE, props=[f"After={BAL}"],
         setenv=[f"IGORLM_DAEMON_UNIT={DMN}", f"IGORLM_BALANCER_UNIT={BAL}",
                 f"RT2_ROOT={ROOT}", f"RT2_OUT={out}"])
    began = time.monotonic()
    both_down = _wait(lambda: _state(BAL) in DOWN and _state(DMN) in DOWN, INACTIVE_WITHIN_S)
    took = time.monotonic() - began
    seen = {"bal": _state(BAL), "dmn": _state(DMN)}
    try:
        with open(out) as f:
            seen["stop_self"] = json.load(f)
    except (OSError, ValueError):
        seen["stop_self"] = "not written (the process was stopped first)"
    assert both_down, f"RT-2: not both inactive within {INACTIVE_WITHIN_S:g} s: {seen}"
    print(f"  both scratch units inactive {took:.1f} s after the dmn unit started: {seen}")


TESTS = [rt2_stop_self_from_inside_the_daemon_unit_stops_the_balancer_too]

if __name__ == "__main__":
    why = _skip_reason()
    if why:
        print(f"SKIP {TESTS[0].__name__}: {why}")
        print("0/0 passed (1 skipped)")
        sys.exit(0)
    assert BAL.startswith(PREFIX) and DMN.startswith(PREFIX), (BAL, DMN)
    failed = 0
    try:
        for t in TESTS:
            try:
                t()
                print(f"PASS {t.__name__}")
            except Exception as e:                           # report and go on
                failed += 1
                print(f"FAIL {t.__name__}: {type(e).__name__}: {e}")
    finally:
        cleanup()
    print(f"{len(TESTS) - failed}/{len(TESTS)} passed")
    sys.exit(1 if failed else 0)
