#!/usr/bin/env python3
"""feature_dashboard Phase 7 (FR-30..FR-33, NFR-30): the pure halves of Stop IgorLM, Unload
models and Quit LM Studio, and the static checks.

Pinned:

  * T-73: Unload's local-only selection over the recorded `lms ps --json` rows: every row with a
    null deviceIdentifier is unloaded by its identifier, an LM Link peer's row never is (it is
    counted as skipped), a model mid-generation is named (EC-40), and garbage never raises,
  * T-75: Quit's process selection: only this user's processes whose /proc/<pid>/exe is the
    app's executable (its realpath); Electron's helpers (`--type=...`) are not signalled first,
    but are with helpers=True (the SIGKILL fallback, EC-42),
  * EC-42's SIGKILL set: the SIGTERM'd pids still alive and all their descendants (an Electron
    renderer is the app's grandchild), the walk safe against a ppid cycle; never another uid's
    process or a new app at the same path; and when every target ended just before the
    SIGKILL, the answer is "quit" (it ended on its own), never "killed" with pids that got none,
  * bug_stop_everything_relaunch_race follow-up M2: "killed" (the SIGKILL after the wait, every
    0.4.x quit since Phase E) reads "LM Studio closed: force-quit ..."; pids still there after
    the SIGKILL are "still-running" with "left"; the Quit answer carries a failed unload
    ("failed") and one that could not run ("unload_error"), the facts Home warns on,
  * T-110 (FR-34): the SIGKILL set also holds the app's descendants whose /proc/<pid>/exe lies
    under LM Studio's <home>/extensions/backends/ (its llama-server engines, a grandchild of the
    app through `lm-studio --run-as-service`), this user's only; never a llama-server that does
    not descend from the app, such as IgorLM's own vision engine (the same backends binary,
    the daemon's child), and never a sibling directory that only starts like backends/,
  * FR-34's answer: the unload Quit runs first is named before the quit, an engine that
    outlived an app which ended on SIGTERM is named as SIGKILLed (state "quit"), and the GPU
    memory used before and after is read from `nvidia-smi --query-gpu=memory.used` output
    (summed over GPUs; unparsable is unknown) and reported only when it was read,
  * the Quit plan: view-only (IgorLM does not manage this LM Studio) refuses, a live app is
    ended by its process, a live llmster gets `lms daemon down`, else "not running" (EC-41),
    and Home's power.lmstudio block names the reason when the buttons are unavailable,
  * T-71 (pure half; rewritten by bug_daemon_slow_stop D-1): service_control's stop is one
    queued `systemctl --user --no-block stop` PER unit, the balancer first and the daemon's own
    unit last, because the daemon's own stop kills its systemctl child with the unit's cgroup,
  * FR-30: systemd's stop ends IgorLM's own CPU vision engine, because that engine is a child
    of the daemon in the daemon unit's cgroup and igorlm.service keeps systemd's default
    KillMode (control-group): a stop signals every process of the unit, not only the MainPID,
  * T-79 (NFR-30): an AST check that systemctl runs only from service_control.py (the earlier
    healer/launcher sites are listed explicitly, so no new one can appear), and that os.kill /
    os.killpg are called only from lmstudio_power.py and the listed existing sites (server.py's
    orphan reaping among them),
  * bug_free_until_needed_unloads_shared_chat RT-02: keep_loaded() keeps a refused identifier
    out of the unload and unload_text() names it; without a refusal both are unchanged, byte
    for byte; RT-04: an AST check that only the two runners call lms with "unload", and that
    every path into them asks the unload refusal (the server's runner, the keeper's reload,
    the bench restore; Power through its unload_refusal port, which _power_ports wires).

HERMETIC: pure functions over fixtures and the source tree; no `lms`, no systemctl, no process
is started or signalled, no port, no HOME. Stdlib only.

MOCKING (RULE 5): one, APPROVED by the user 2026-11-25 (feature_shared_lmstudio_keeper OD-K11):
TM-K2's Ports fake (a recorder `lms` and plain answers for the other ports) drives Power.quit
in the shared role, so no `lms daemon down` and no signal can ever run. The same approved
fake, its `lms ps` answering rows, drives RTM-01 (bug_free_until_needed_unloads_shared_chat,
APPROVED by the user 2026-11-30): Power.unload keeps the refused chat identifier. TM-K13
(feature_shared_lmstudio_keeper Phase 6, APPROVED by the user 2026-11-30) reuses the same fake
for a new purpose: its unload_refusal port is the REAL lmstudio_owner.unload_refusal over a real
window file in a temp state dir (no other double), so a protected identifier is kept until a
maintenance window opens. Everything else is pure.

Run: python3 tests/test_lmstudio_power.py (from the repo root)
"""
import ast
import glob
import json
import os
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIXTURES = os.path.join(ROOT, "tests", "fixtures")
sys.path.insert(0, ROOT)
from igorlm import lmstudio_jobs as lj  # noqa: E402
from igorlm import lmstudio_owner as lo  # noqa: E402
from igorlm import lmstudio_power as lp  # noqa: E402
from igorlm import service_control as sc  # noqa: E402
from igorlm.hostos import procs as hostprocs  # noqa: E402

APP = "/opt/LM-Studio/lm-studio"            # the app's path, as LM Studio's own file names it
# What the system says a process of the app runs: the resolved path, in this system's own
# spelling (on Linux the same text; on Windows a drive and its separators).
APP_RUNS = os.path.realpath(APP)
ME, OTHER = 1000, 1001
LMS_HOME = "/home/user/.lmstudio"
BACKENDS = os.path.join(LMS_HOME, "extensions", "backends")
ENGINE = os.path.join(BACKENDS, "llama.cpp-linux-x86_64-nvidia-cuda12-avx2-2.73.0",
                      "llama-server")


def _rows(name):
    with open(os.path.join(FIXTURES, name)) as f:
        doc = json.load(f)
    return doc["rows"] if isinstance(doc, dict) else doc


# ---- T-73: local-only selection ----------------------------------------------------------------
def t73_only_this_machines_rows_are_unloaded_and_the_peer_is_skipped():
    t = lp.local_targets(_rows("lms_ps_unload_mixed.json"))
    assert t.identifiers == ["qwen3.6-35b-a3b", "qwen3-vl-4b-instruct@q4_k_m"], t
    assert t.skipped_remote == 1, t
    assert t.generating == ["qwen3.6-35b-a3b"], t          # EC-40: named, not refused
    assert "remote-qwen3.6-35b-a3b" not in t.identifiers


def t73_the_recorded_idle_remote_listing_unloads_its_one_local_row():
    t = lp.local_targets(_rows("lms_ps_idle_remote.json"))
    assert t.identifiers == ["qwen3.6-35b-a3b"] and t.skipped_remote == 2, t
    assert t.generating == [], t                           # the generating row is the peer's


def t73_garbage_rows_never_raise_and_duplicates_unload_once():
    rows = [None, 7, "x", {}, {"identifier": ""}, {"identifier": "a", "deviceIdentifier": None},
            {"identifier": "a"}, {"modelKey": "b"}, {"identifier": "c", "deviceIdentifier": "ff"}]
    t = lp.local_targets(rows)
    assert t.identifiers == ["a", "b"], t                  # modelKey when no identifier
    assert t.skipped_remote == 1, t
    assert lp.local_targets(None) == lp.Targets([], [], 0)


def t73_parse_rows_reads_lms_json_and_refuses_anything_else():
    rows = _rows("lms_ps_unload_mixed.json")
    text = "some banner line\n" + json.dumps(rows) + "\n"
    assert lp.parse_rows(text) == rows
    assert lp.parse_rows("[]") == []
    for bad in ("", "no json here", "[1, 2", "{\"a\": 1}", "[}"):
        assert lp.parse_rows(bad) is None, bad


# ---- T-75: process selection -------------------------------------------------------------------
def _p(pid, uid=ME, exe=APP_RUNS, helper=False, ppid=1):
    return lp.Proc(pid=pid, uid=uid, exe=exe, helper=helper, ppid=ppid)


def t75_only_this_users_main_app_processes_are_selected():
    procs = [_p(10), _p(11, helper=True), _p(12, uid=OTHER), _p(13, exe="/tmp/x/lm-studio"),
             _p(14, exe="/opt/LM-Studio/lm-studio-helper"), _p(15), _p(16, exe="")]
    assert lp.app_processes(procs, APP, ME) == [10, 15]
    assert lp.app_processes(procs, APP, ME, helpers=True) == [10, 11, 15]
    assert lp.app_processes(procs, APP, OTHER) == [12]
    assert lp.app_processes([], APP, ME) == []
    assert lp.app_processes(procs, "", ME) == []           # no app path: nothing, never all


def t75_the_app_path_is_compared_by_its_realpath():
    real = os.path.realpath(ROOT)
    link_style = os.path.join(real, ".", "igorlm", "..")  # same directory, another spelling
    assert lp.app_processes([_p(20, exe=real)], link_style, ME) == [20]


def ec42_sigkill_reaches_only_the_signalled_app_and_its_own_children():
    procs = [_p(10), _p(11, helper=True, ppid=10), _p(12, helper=True, ppid=10, uid=OTHER),
             _p(13, exe="/usr/bin/sleep", ppid=10),            # its child, but another program
             _p(20), _p(21, helper=True, ppid=20)]             # a NEW app the healer started
    assert lp.kill_targets(procs, [10], APP, ME) == [10, 11]
    assert lp.kill_targets(procs, [], APP, ME) == []
    assert lp.kill_targets(procs, [99], APP, ME) == []


def ec42_sigkill_reaches_the_grandchildren_and_nothing_else():
    procs = [_p(10),                                           # the SIGTERM'd app, still alive
             _p(11, helper=True, ppid=10),                     # its helper (zygote)
             _p(12, helper=True, ppid=11),                     # the helper's child: a renderer
             _p(13, helper=True, ppid=12, uid=OTHER),          # a descendant, another uid
             _p(20), _p(21, helper=True, ppid=20),             # a NEW app at the same exe path
             _p(30, uid=OTHER),                                # another uid's app
             _p(40, exe="/bin/sh", ppid=12),                   # a descendant, another program
             _p(41, helper=True, ppid=40)]                     # ... whose child is the app's
    assert lp.kill_targets(procs, [10], APP, ME) == [10, 11, 12, 41]


def ec42_the_descendant_walk_survives_a_ppid_cycle():
    procs = [_p(50, ppid=52), _p(51, helper=True, ppid=50), _p(52, helper=True, ppid=51),
             _p(60, ppid=61), _p(61, helper=True, ppid=60)]  # a cycle nobody signalled
    assert lp.kill_targets(procs, [50], APP, ME) == [50, 51, 52]
    assert lp.kill_targets(procs, [], APP, ME) == []


def ec42_targets_that_end_before_the_sigkill_are_answered_as_quit_not_killed():
    gone = lp.kill_answer([10, 11], [], 15.0)                  # every target ended in between
    assert gone["state"] == lp.QUIT, gone
    assert "killed" not in gone["text"] and "SIGKILL to" not in gone["text"], gone
    assert "on its own" in gone["text"] and "15 s" in gone["text"], gone
    assert "10, 11" in gone["text"], gone                      # the SIGTERM pids, named as such
    some = lp.kill_answer([10], [10, 12], 1.0)
    assert some["state"] == lp.KILLED, some
    assert "SIGKILL to pid 10, 12" in some["text"] and "1 s" in some["text"], some


# ---- bug_stop_everything_relaunch_race follow-up M2: a force-quit is the normal end -------------
def rt_m2_a_force_quit_after_the_wait_reads_as_lmstudio_closed():
    """Since Phase E every LM Studio 0.4.x quit ends in the SIGKILL after QUIT_WAIT_S, so the
    "killed" answer says LM Studio closed, not that something went wrong (EC-42 as reworded).
    The state stays "killed" (the fact); it names the SIGTERM pid, the wait and the SIGKILL."""
    doc = lp.kill_answer([10], [10, 12], 3.0)
    assert doc == {"state": lp.KILLED,
                   "text": "LM Studio closed: force-quit 3 s after SIGTERM to pid 10 "
                           "(SIGKILL to pid 10, 12)"}, doc
    assert "did not end" not in doc["text"] and "left" not in doc, doc


def rt_m2_processes_left_after_the_sigkill_are_still_running():
    """What still went wrong is told apart: a pid that is still LM Studio's after the SIGKILL
    and KILL_SETTLE_S (or that the SIGKILL could not reach) makes the state "still-running",
    names the pids in "left" and in the text, and is never answered as "ended on its own"."""
    doc = lp.kill_answer([10], [10, 12], 3.0, left=[12])
    assert doc["state"] == lp.STILL_RUNNING == "still-running", doc
    assert doc["left"] == [12], doc
    assert doc["text"].endswith("these pids did not end: 12"), doc
    assert "closed" not in doc["text"], doc
    unreached = lp.kill_answer([10], [], 3.0, left=[10])    # the SIGKILL reached none of them
    assert unreached["state"] == lp.STILL_RUNNING and unreached["left"] == [10], unreached
    assert "on its own" not in unreached["text"], unreached
    engine = lp.kill_answer([10], [12], 3.0, app_ended=True, left=[12])
    assert engine["state"] == lp.STILL_RUNNING, engine
    assert lp.kill_answer([10], [10], 3.0, left=[]) == lp.kill_answer([10], [10], 3.0)


def rt_m2_the_quit_answer_carries_what_went_wrong_with_the_unload():
    """Home warns on a Quit whose unload failed or could not run, so quit_answer carries those
    facts as fields ("failed" as Unload's own answer names it, "unload_error"); a clean unload
    adds neither."""
    ended = lp.kill_answer([10], [10], 3.0)
    t = lp.Targets(["a", "b"], [], 1)
    some = lp.quit_answer(ended, lp.Unloaded(None, False, t, ["a"], ["b (rc=1)"]), None, None)
    assert some["failed"] == ["b (rc=1)"] and "unload_error" not in some, some
    err = lp.quit_answer(ended, lp.Unloaded("`lms ps` failed (rc=2): x", False,
                                            lp.Targets([], [], 0), [], []), None, None)
    assert err["unload_error"] == "`lms ps` failed (rc=2): x" and "failed" not in err, err
    clean = lp.quit_answer(ended, lp.Unloaded(None, False, t, ["a", "b"], []), None, None)
    assert "failed" not in clean and "unload_error" not in clean, clean
    assert clean["state"] == lp.KILLED, clean


# ---- T-110 (FR-34): LM Studio's engines join the SIGKILL set ------------------------------------
def t110_sigkill_reaches_the_backend_engine_grandchild_and_never_igorlm_own_engine():
    procs = [_p(10),                                           # the SIGTERM'd app, still alive
             _p(11, ppid=10),                                  # lm-studio --run-as-service
             _p(12, exe=ENGINE, ppid=11),                      # its engine: a backends/ grandchild
             _p(13, exe=ENGINE, ppid=11, uid=OTHER),           # a descendant engine, another uid
             _p(14, exe=BACKENDS + "-old/x/llama-server", ppid=11),  # only starts like backends/
             _p(15, exe="/opt/llama.cpp/llama-server", ppid=11),     # a llama-server elsewhere
             _p(50, exe="/usr/bin/python3"),                   # IgorLM's daemon
             _p(51, exe=ENGINE, ppid=50),                      # its own vision engine (:1237)
             _p(60, exe=ENGINE, uid=OTHER)]                    # another user's engine
    assert lp.kill_targets(procs, [10], APP, ME, backends=BACKENDS) == [10, 11, 12]
    assert lp.engine_processes(procs, [10], BACKENDS, ME) == [12]
    assert lp.engine_processes(procs, [], BACKENDS, ME) == []
    assert lp.engine_processes(procs, [50], BACKENDS, ME) == [51]   # only ever by descent
    assert lp.kill_targets(procs, [10], APP, ME) == [10, 11]        # no backends dir: as before
    assert lp.engine_processes(procs, [10], "", ME) == []


def t110_the_backends_dir_is_lmstudios_home_extensions_backends():
    assert lp.backends_dir(LMS_HOME) == BACKENDS
    assert lp.backends_dir("") == ""
    assert lp.is_backend_exe(ENGINE, BACKENDS)
    assert lp.is_backend_exe(ENGINE + " (deleted)", BACKENDS)      # replaced on disk, still ours
    for exe in ("", BACKENDS, BACKENDS + "-old/llama-server", "/opt/llama.cpp/llama-server"):
        assert not lp.is_backend_exe(exe, BACKENDS), exe
    assert not lp.is_backend_exe(ENGINE, "")


def fr34_an_engine_that_outlived_the_app_is_named_as_sigkilled():
    doc = lp.kill_answer([10], [12], 15.0, app_ended=True)
    assert doc["state"] == lp.QUIT, doc
    assert "SIGTERM to pid 10" in doc["text"] and "SIGKILL to pid 12" in doc["text"], doc
    assert "engine" in doc["text"] and "15 s" in doc["text"], doc
    assert lp.kill_answer([10], [], 15.0, app_ended=True)["state"] == lp.QUIT


def fr34_vram_used_is_read_from_nvidia_smi_and_summed():
    assert lp.parse_vram_used("15026 MiB\n") == 15026
    assert lp.parse_vram_used("1200 MiB\n300 MiB\n") == 1500           # two GPUs
    for bad in ("", "[N/A]", "No devices were found", "MiB", "12.5 MiB"):
        assert lp.parse_vram_used(bad) is None, bad
    assert lp.vram_text(15026, 412) == "GPU memory used: 15026 MiB before, 412 MiB after."
    assert lp.vram_text(15026, None) == "GPU memory used: 15026 MiB before, unknown after."
    assert lp.vram_text(None, None) is None


def fr34_the_quit_answer_names_the_unload_first_and_the_vram_last():
    t = lp.Targets(["a", "b"], [], 1)
    done = lp.Unloaded(None, False, t, ["a"], ["b (rc=1)"])
    ended = {"state": lp.QUIT, "text": "LM Studio quit: SIGTERM to pid 10, ended in 0.4 s"}
    doc = lp.quit_answer(ended, done, 15026, 300)
    assert doc["state"] == lp.QUIT and doc["unloaded"] == ["a"], doc
    assert doc["vram_mib"] == {"before": 15026, "after": 300}, doc
    text = doc["text"]
    assert text.index("Unloaded a") < text.index("SIGTERM") < text.index("15026 MiB"), text
    assert "lms unload failed for b (rc=1)" in text, text
    bare = lp.quit_answer(ended, lp.Unloaded(None, False, lp.Targets([], [], 0), [], []),
                          None, None)
    assert "vram_mib" not in bare and "GPU memory" not in bare["text"], bare
    assert bare["text"].startswith("LM Studio quit"), bare
    failed = lp.quit_answer(ended, lp.Unloaded("`lms ps` failed (rc=2): x", False,
                                               lp.Targets([], [], 0), [], []), None, None)
    assert failed["text"].startswith("Unloading first failed (`lms ps` failed (rc=2): x)"), failed
    assert failed["unloaded"] == [], failed


def ppid_is_read_after_the_command_name():
    """The parser moved to igorlm/hostos/procs.py with the rest of the /proc reading."""
    assert hostprocs.stat_parent("4242 (lm-studio) S 4100 4242 4242 0 -1") == 4100
    assert hostprocs.stat_parent("77 (a) b) c) R 9 1 1") == 9      # ")" inside the name
    for bad in ("", "garbage", "1 (x)", "1 (x) S notanumber", "1 (x) S 0", None):
        assert hostprocs.stat_parent(bad) is None, bad


def starttime_is_read_after_the_command_name():
    stat = "4242 (llama server) S 4100 4242 4242 0 -1 4194560 1 0 0 0 5 6 0 0 20 0 9 0 987654 1"
    assert hostprocs.stat_started(stat) == 987654                 # field 22: the start tick
    for bad in ("", "1 (x) S 2", "1 (x) S 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 x",
                None):
        assert hostprocs.stat_started(bad) is None, bad

def unload_text_names_only_what_was_cut_and_what_failed():
    t = lp.Targets(["a", "b"], ["a", "b"], 2)
    text = lp.unload_text(["a"], ["b (rc=1)"], t, "stopped IgorLM's own vision engine (pid 9)")
    assert "a was generating" in text and "b was generating" not in text, text
    assert "lms unload failed for b (rc=1)" in text, text
    assert "left 2 LM Link instances on another machine alone" in text, text
    assert "stopped IgorLM's own vision engine (pid 9)" in text, text
    none = lp.unload_text([], [], lp.Targets([], [], 0), None)
    assert none.startswith("No model of this machine's LM Studio was unloaded"), none


# ---- the Quit plan and Home's block ------------------------------------------------------------
def quit_plan_refuses_view_only_and_picks_the_running_kind():
    assert lp.quit_plan(False, [10], True) == lp.PLAN_VIEW_ONLY
    assert lp.quit_plan(True, [10], True) == lp.PLAN_APP      # the app first
    assert lp.quit_plan(True, [], True) == lp.PLAN_DAEMON
    assert lp.quit_plan(True, [], False) == lp.PLAN_NOT_RUNNING


def status_names_the_reason_when_unavailable():
    assert lp.status_block(True, "desktop-app", True) == {
        "available": True, "reason": None, "kind": "desktop-app", "running": True}
    view = lp.status_block(False, "desktop-app", True)
    assert view["available"] is False and view["reason"] == lp.VIEW_ONLY, view
    gone = lp.status_block(True, None, False)
    assert gone == {"available": False, "reason": lp.NOT_INSTALLED, "kind": None,
                    "running": False}, gone
    down = lp.status_block(True, "llmster", False)
    assert down["available"] is False and down["reason"] == lp.NOT_RUNNING, down
    for block in (view, gone, down):
        assert "token" not in (block["reason"] or "").lower()   # only the token refusal says it


# ---- T-71 (pure half): the stop argvs, one per unit, the caller's own unit last ----------------
def t71_stop_is_one_queued_stop_per_unit_with_the_daemon_unit_last():
    old = {k: os.environ.pop(k, None) for k in (sc.DAEMON_UNIT_ENV, sc.BALANCER_UNIT_ENV)}
    try:
        assert sc.stop_unit_argv("a.service") == [
            "systemctl", "--user", "--no-block", "stop", "a.service"]
        assert sc.stop_self_units() == ("igorlm-balancer.service", "igorlm.service")
        # whatever order the caller names them in, the daemon's own unit is stopped last
        assert sc.stop_units_argvs(["igorlm.service", "a.service", "b.service"]) == [
            sc.stop_unit_argv("a.service"), sc.stop_unit_argv("b.service"),
            sc.stop_unit_argv("igorlm.service")]
        os.environ[sc.DAEMON_UNIT_ENV] = "d-staged.service"
        os.environ[sc.BALANCER_UNIT_ENV] = "b-staged.service"
        assert sc.stop_self_units() == ("b-staged.service", "d-staged.service")
        assert sc.stop_units_argvs(sc.stop_self_units()) == [
            sc.stop_unit_argv("b-staged.service"), sc.stop_unit_argv("d-staged.service")]
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    out = sc.stop_units(["a.service"], platform="darwin")   # off Linux: nothing runs
    assert not out.ok and out.message.startswith("unsupported"), out
    assert out.argv == ("systemctl", "--user", "--no-block", "stop", "a.service"), out
    assert not sc.stop_units([], platform="linux").ok        # no unit: nothing runs


# ---- FR-30: the daemon unit's stop ends its own vision engine -----------------------------------
def fr30_the_daemon_unit_keeps_the_control_group_kill_mode():
    with open(os.path.join(ROOT, "systemd", "igorlm.service")) as f:
        lines = [ln.strip() for ln in f if not ln.lstrip().startswith("#")]
    modes = [ln.split("=", 1)[1].strip() for ln in lines if ln.startswith("KillMode=")]
    # systemd's default is control-group: every process in the unit's cgroup (the CPU vision
    # llama-server the daemon spawns, start_new_session or not) gets the stop's SIGTERM.
    assert modes in ([], ["control-group"]), modes
    assert not any(ln.startswith(("Delegate=", "Slice=")) for ln in lines), lines
    with open(os.path.join(ROOT, "igorlm", "server.py")) as f:
        src = f.read()
    spawn = src[src.index("def _spawn_own("):src.index("def _await_own_healthy(")]
    assert "subprocess.Popen(" in spawn and "systemd-run" not in spawn, \
        "the vision engine is the daemon's child, in the daemon unit's cgroup"


# ---- T-79 (NFR-30): who runs systemctl and who signals ----------------------------------------
# The sites that ran systemctl before NFR-5/NFR-30, each named: the healer's read-only unit show,
# its launcher's show-environment and reset-failed, and the balancer start of the stack
# resolver. A new site anywhere fails this test; service_control.py is the place for it.
# feature_shared_lmstudio_keeper FR-K5 adds lmstudio_owner's two argv builders (run through the
# healer's _launcher_cmd): the owner unit's read-only `show -p ActiveState`, and a USER unit
# owner's `systemctl --user start` (never stop, restart or kill; never a system unit). Its Phase 3
# adds the keeper's read-only `is-active` of a conflicting unit (unit_active_argv).
# The Windows port moved the first four behind service_control (kept_properties,
# show_environment, run_transient(collect=False) with its reset-failed, and start), where
# Task Scheduler answers the same calls: lmstudio.py's unit_show and server.py's
# _ensure_balancer, _ensure_lmstudio_locked and _launch_app name systemctl no more.
SYSTEMCTL_SITES = {("lmstudio_owner.py", "owner_start_argv"),
                   ("lmstudio_owner.py", "owner_state_argv"),
                   ("lmstudio_owner.py", "unit_active_argv")}
# os.kill / os.killpg: lmstudio_power.py signals LM Studio (Quit); the rest signal IgorLM's
# own children: its CPU vision engine (_stop_own), orphaned LM Studio GPU engines reparented
# to systemd (_reap_orphans, the healer's step 1), a clew build's process tree
# (_signal_process), clew's probe (_stop_probe) and a timed-out Check for updates fetch's
# process group, git with its ssh or remote helper (_kill_group; feature_dashboard Phase 9).
# The bench signals only its own children: a timed-out bench worker's process group (kill,
# EC-6), the CPU vision engine a staged bench worker started, named by the STAGED pidfile
# (_stop_own_vision), and at teardown any process still carrying that stage's
# IGORLM_BENCH_STAGE mark (_stop_stage_processes; feature_igorlm_bench Tasks 2.1-2.4).
# igorlm/hostos/procs.py is where a signal is actually sent on Linux (and a process ended on
# Windows): its terminate, kill, kill_group, end_group and stop_tree are the only functions
# other modules may call to end a process by pid, and a call of one of them is listed here
# like os.kill itself. end_group is the clew stop's "the process, with the group it leads"
# (_signal_process); stop_tree ends a start_tree() child with everything it started.
# The Windows port added two server sites, both IgorLM's own children: run_and_digest's
# timed-out script with its whole tree (_run_to_file; until then only its bash was killed)
# and a search engine past its timeout (_kill_engine; a kill through the host layer so its
# return code reads as a kill on both systems).
# lmstudio_jobs.py's _kill_group (a long verb's own tree) now stops it through the host
# layer's end_tree (SIGTERM to the group, then SIGKILL to whoever is left: what _kill_group
# did itself with os.killpg; _group_left is its signal-0 "is any member left").
# The bench's lost-lease stop (_interrupt_main) signals this process itself through
# hostprocs.signal_self, which is where that os.kill now is (Windows raises the signal in the
# process instead: os.kill there would end it on the spot).
KILL_SITES = {("hostos/procs.py", "terminate"), ("hostos/procs.py", "kill"),
              ("hostos/procs.py", "kill_group"), ("hostos/procs.py", "end_group"),
              ("hostos/procs.py", "end_tree"), ("hostos/procs.py", "_group_left"),
              ("hostos/procs.py", "signal_self"),
              ("lmstudio_power.py", "_signal"), ("server.py", "_stop_own"),
              ("server.py", "_reap_orphans"), ("server.py", "_signal_process"),
              ("server.py", "_run_to_file"), ("server.py", "_kill_engine"),
              ("clew_state.py", "_stop_probe"), ("dashboard_state.py", "_kill_group"),
              ("lmstudio_jobs.py", "_kill_group"),   # feature_lmstudio_management NFR-4
              ("bench_run.py", "kill"), ("bench_stage.py", "_stop_own_vision"),
              ("bench_stage.py", "_stop_stage_processes"),
              # feature_igorlm_bench EC-C13: a lost session lease stops the bench CLI's own
              # run (SIGTERM to its own pid, which bench_cli._interruptible() catches)
              ("bench_session_client.py", "_interrupt_main"),
              # the history scan's own child, at its time limit and at stop(): through the host
              # layer so that its return code says "killed" on Windows too (hostprocs.killed)
              ("history_scan.py", "_kill")}


SIGNAL_CALLS = {"kill", "killpg", "send_signal", "pthread_kill"}
# igorlm.hostos.procs, imported as hostprocs: every function of it that ends a process, and
# the one that signals this process itself (signal_self)
HOST_STOPS = {"terminate", "kill", "kill_group", "end_group", "stop_tree", "end_tree",
              "signal_self"}


def _is_systemctl(node):
    """A literal naming systemctl ("systemctl", "/usr/bin/systemctl"), or a use of
    service_control's SYSTEMCTL constant."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value == "systemctl" or node.value.endswith("/systemctl")
    return isinstance(node, ast.Attribute) and node.attr == "SYSTEMCTL"


def _is_signal_call(node):
    """os.kill / os.killpg / Popen.send_signal / signal.pthread_kill, or a bare kill() imported
    from os."""
    if not isinstance(node, ast.Call):
        return False
    f = node.func
    if isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name) and f.value.id == "hostprocs":
        return f.attr in HOST_STOPS
    if isinstance(f, ast.Attribute):
        return f.attr in SIGNAL_CALLS and not (f.attr == "kill" and not (
            isinstance(f.value, ast.Name) and f.value.id == "os"))
    return False


def _sites():
    """({(file, function) naming systemctl}, {(file, function) sending a signal by pid},
    {file importing kill/killpg from os}) over every module under igorlm/; docstrings hold
    no exact "systemctl" literal. Popen.kill()/terminate() of a child the code holds are not
    pid signals and are not listed."""
    systemctl, kills, imports = set(), set(), set()
    pattern = os.path.join(ROOT, "igorlm", "**", "*.py")
    for path in sorted(glob.glob(pattern, recursive=True)):
        name = os.path.relpath(path, os.path.join(ROOT, "igorlm")).replace(os.sep, "/")
        with open(path, encoding="utf-8") as f:
            tree = ast.parse(f.read(), path)

        def visit(node, fn):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                fn = node.name
            if _is_systemctl(node):
                systemctl.add((name, fn))
            if _is_signal_call(node):
                kills.add((name, fn))
            if isinstance(node, ast.ImportFrom) and node.module == "os" and any(
                    a.name in SIGNAL_CALLS for a in node.names):
                imports.add(name)
            for child in ast.iter_child_nodes(node):
                visit(child, fn)
        visit(tree, None)
    return systemctl, kills, imports


def t79_only_service_control_runs_systemctl():
    systemctl, _kills, _imports = _sites()
    ours = {s for s in systemctl if s[0] == "service_control.py"}
    assert ("service_control.py", None) in ours, ours        # the one SYSTEMCTL constant
    assert systemctl - ours == SYSTEMCTL_SITES, sorted(systemctl - ours)
    assert not any(s[0] in ("lmstudio_power.py", "dashboard_api.py", "settings_page.py")
                   for s in systemctl), systemctl


def t79_only_the_power_module_and_the_listed_sites_send_signals():
    _systemctl, kills, imports = _sites()
    assert kills == KILL_SITES, sorted(kills ^ KILL_SITES)
    assert imports == set(), imports                         # no bare kill() from os
    assert {s for s in kills if s[0] == "lmstudio_power.py"} == {("lmstudio_power.py",
                                                                   "_signal")}


# ---- feature_shared_lmstudio_keeper (FR-K4, FR-K10) ---------------------------------------------
def t_k10_the_shared_selection_unloads_only_owned_identifiers():
    rows = [{"identifier": "srv-chat", "deviceIdentifier": None},
            {"identifier": "srv-other-embed", "deviceIdentifier": None},
            {"identifier": "srv-chat", "deviceIdentifier": "ff00ff00ff00ff00"}]
    t = lp.local_targets(rows, frozenset({"srv-chat", "vision-x"}))
    assert t.identifiers == ["srv-chat"] and t.skipped_foreign == ("srv-other-embed",), t
    assert t.skipped_remote == 1, t
    assert lp.local_targets(rows).identifiers == ["srv-chat", "srv-other-embed"], \
        "own role (owned None): every local row, as before"
    text = lp.unload_text(["srv-chat"], [], t, None)
    assert "left srv-other-embed loaded" in text, text


def _ports(refusal, ps_rows=None):
    """TM-K2 (approved): the Power ports with a recording `lms`; nothing real runs. With
    `ps_rows` (RTM-01, the same approved double), `lms ps` answers them as JSON."""
    calls = []

    def lms(*args, timeout):
        calls.append(args)
        if ps_rows is not None and args[:1] == ("ps",):
            return 0, json.dumps(ps_rows)
        return 0, ""
    return calls, lp.Ports(lms=lms, gate_rc=69, found=lambda: ("", []), applies=lambda: True,
                           api_up=lambda: False, stop_own_vision=lambda: None,
                           lifecycle_refusal=lambda action: refusal and f"{refusal} ({action})")


def tm_k2_quit_refuses_in_the_shared_role_and_is_unchanged_in_the_own_role():
    calls, ports = _ports("LM Studio here is owned by lmstudio.service")
    status, body = lp.Power(ports).quit()
    assert status == 409 and "owned by lmstudio.service" in body["error"], (status, body)
    assert "Quit LM Studio" in body["error"] and calls == [], calls
    calls, ports = _ports(None)
    status, body = lp.Power(ports).quit()
    assert (status, body["state"]) == (200, lp.NOT_RUNNING_STATE), (status, body)
    plain = lp.Ports(lms=ports.lms, gate_rc=69, found=ports.found, applies=ports.applies,
                     api_up=ports.api_up, stop_own_vision=ports.stop_own_vision)
    assert plain.lifecycle_refusal("x") is None and plain.owned([]) is None, "the defaults"


# ---- bug_free_until_needed_unloads_shared_chat --------------------------------------------------
SHARED_CHAT = "srv-chat"
KEPT_WHY = (f"kept {SHARED_CHAT} loaded: LM Studio here is owned by another system "
            "(lmstudio.service), and other callers use the chat model")


def _refuse_chat(ident):
    """The unload_refusal port as server wires it in the shared role: the chat refused."""
    return KEPT_WHY if ident == SHARED_CHAT else None


def rt02_refused_identifiers_are_kept_and_named_and_the_own_text_is_unchanged():
    """RT-02: keep_loaded moves a refused identifier out of the unload (and out of the
    generating list) into `kept`, with its reason; unload_text names it. Without a refusal the
    selection and the text are what they were, byte for byte."""
    rows = [{"identifier": SHARED_CHAT, "deviceIdentifier": None, "status": "generating"},
            {"identifier": "vision-x", "deviceIdentifier": None},
            {"identifier": "srv-other-embed", "deviceIdentifier": None}]
    owned = frozenset({SHARED_CHAT, "vision-x"})
    t = lp.keep_loaded(lp.local_targets(rows, owned), _refuse_chat)
    assert t.identifiers == ["vision-x"] and t.generating == [], t
    assert t.kept == (SHARED_CHAT,) and t.kept_why == (KEPT_WHY,), t
    assert t.skipped_foreign == ("srv-other-embed",), t
    text = lp.unload_text(["vision-x"], [], t, None)
    assert f"kept {SHARED_CHAT} loaded" in text and "another system" in text, text
    plain = lp.local_targets(rows)
    assert lp.keep_loaded(plain, lambda _i: None) == plain, "nothing refused: unchanged"
    fixed = lp.Targets(["a", "b"], ["a"], 1, ("e",))
    assert lp.unload_text(["a"], ["b (rc=1)"], fixed, "stopped IgorLM's own vision engine") == (
        "Unloaded a from this machine's LM Studio; a was generating: lms ended that answer; "
        "lms unload failed for b (rc=1); left 1 LM Link instance on another machine alone; "
        "left e loaded (not IgorLM's: another system owns LM Studio here); stopped "
        "IgorLM's own vision engine. The next call that needs a model loads it again.")


def _function(tree, name):
    """The first (async) function definition named `name` in `tree`."""
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name:
            return node
    raise AssertionError(f"no function {name}")


def _names(node):
    """Every Name id and Attribute attr under `node` (calls, reads and keywords alike)."""
    found = set()
    for n in ast.walk(node):
        if isinstance(n, ast.Name):
            found.add(n.id)
        elif isinstance(n, ast.Attribute):
            found.add(n.attr)
        elif isinstance(n, ast.keyword) and n.arg:
            found.add(n.arg)
    return found


def _parse(name):
    path = os.path.join(ROOT, "igorlm", name)
    with open(path) as f:
        return ast.parse(f.read(), path)


def _is_lms_unload(node):
    """A call of `_lms(...)` or `<x>.lms(...)` whose first argument is the literal "unload"."""
    if not (isinstance(node, ast.Call) and node.args and isinstance(node.args[0], ast.Constant)
            and node.args[0].value == "unload"):
        return False
    f = node.func
    return (isinstance(f, ast.Name) and f.id == "_lms") or (
        isinstance(f, ast.Attribute) and f.attr == "lms")


def rt04_every_lms_unload_runs_behind_the_unload_refusal():
    """RT-04 (the early form of T-K43): the functions that call lms with "unload" first are
    exactly the two runners; the server's runner, the keeper's reload and the bench restore ask
    _unload_refusal; Power's local unload reads its unload_refusal port, which _power_ports
    wires."""
    sites = set()
    for path in sorted(glob.glob(os.path.join(ROOT, "igorlm", "**", "*.py"), recursive=True)):
        name = os.path.relpath(path, os.path.join(ROOT, "igorlm")).replace(os.sep, "/")
        with open(path, encoding="utf-8") as f:
            tree = ast.parse(f.read(), path)

        def visit(node, fn, name=name):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                fn = node.name
            if _is_lms_unload(node):
                sites.add((name, fn))
            for child in ast.iter_child_nodes(node):
                visit(child, fn)
        visit(tree, None)
    assert sites == {("server.py", "_lms_unload_each"), ("lmstudio_power.py", "_unload_each")}, \
        sorted(sites)
    server_tree, power_tree = _parse("server.py"), _parse("lmstudio_power.py")
    for fn in ("_lms_unload_each", "_unload_chat_for_reload", "_bench_restore"):
        assert "_unload_refusal" in _names(_function(server_tree, fn)), fn
    assert "unload_refusal" in _names(_function(server_tree, "_power_ports"))
    assert "unload_refusal" in _names(_function(power_tree, "_unload_local"))


def rtm01_free_until_needed_keeps_a_refused_identifier():
    """RTM-01 (TM-K2's approved Ports fake, its `lms ps` answering rows): in the shared role
    Power.unload runs no `lms unload` for the refused chat identifier, answers 200 naming it
    as kept; with the default ports (the own role) every local row is unloaded and the body
    has no "kept" key."""
    rows = [{"identifier": SHARED_CHAT, "deviceIdentifier": None},
            {"identifier": "v", "deviceIdentifier": None},
            {"identifier": "srv-other-embed", "deviceIdentifier": None}]
    calls, ports = _ports(None, ps_rows=rows)
    shared = ports._replace(owned=lambda _rows: frozenset({SHARED_CHAT, "v"}),
                            unload_refusal=_refuse_chat)
    status, body = lp.Power(shared).unload()
    assert status == 200, body
    assert [c for c in calls if c[:1] == ("unload",)] == [("unload", "v")], calls
    assert body["unloaded"] == ["v"] and body["kept"] == [SHARED_CHAT], body
    assert f"kept {SHARED_CHAT} loaded" in body["text"], body
    calls, ports = _ports(None, ps_rows=rows)
    assert ports.unload_refusal(SHARED_CHAT) is None, "the default port refuses nothing"
    status, body = lp.Power(ports).unload()
    assert status == 200 and "kept" not in body, body
    assert [c for c in calls if c[:1] == ("unload",)] == [
        ("unload", SHARED_CHAT), ("unload", "v"), ("unload", "srv-other-embed")], calls


def tm_k13_free_until_needed_keeps_a_protected_identifier_until_a_window_opens():
    """TM-K13 (FR-K29; TM-K2's approved Ports fake, its `lms ps` answering rows): with `kept-x`
    listed in protected_identifiers and vision `v` loaded, Free until needed unloads only `v`
    and its reply names the kept identifier and the window command; inside a window both are
    unloaded and the body is the own role's again (no "kept")."""
    rows = [{"identifier": "kept-x", "deviceIdentifier": None},
            {"identifier": "v", "deviceIdentifier": None}]
    own = lo.Role(lo.OWN, lo.OWNER_IGORLM, "own")
    with tempfile.TemporaryDirectory() as state:
        def refuse(ident):            # as server._unload_refusal wires it: the real helper
            now = time.time()
            return lo.unload_refusal(ident, own, None, now, ("kept-x",), lj.window_span(state, now))
        calls, ports = _ports(None, ps_rows=rows)
        journal = []                  # gate M3: the kept line, once per kept identifier
        kept_ports = ports._replace(unload_refusal=refuse,
                                    journal_kept=lambda i, w: journal.append(lo.kept_line(i, w)))
        status, body = lp.Power(kept_ports).unload()
        assert status == 200, body
        assert [c for c in calls if c[:1] == ("unload",)] == [("unload", "v")], calls
        assert body["unloaded"] == ["v"] and body["kept"] == ["kept-x"], body
        assert journal == ["igorlm: kept kept-x loaded (protected): open a maintenance window "
                           "with `igorlmctl lmstudio window`"], journal
        # gate L-3: the loop's own guard keeps (never fails) an identifier refused after the
        # selection, e.g. a window that closed while earlier unloads ran
        done, failed, late = lp.Power(kept_ports)._unload_each(["kept-x", "v"])
        assert (done, failed) == (["v"], []) and [i for i, _w in late] == ["kept-x"], late
        assert ("kept kept-x loaded: protected; open a maintenance window with `igorlmctl "
                "lmstudio window`") in body["text"], body
        lj.open_window(state, time.time(), 3600, "maintainer OK for a repair")
        calls, ports = _ports(None, ps_rows=rows)
        status, body = lp.Power(ports._replace(unload_refusal=refuse)).unload()
        assert status == 200 and "kept" not in body, body
        assert [c for c in calls if c[:1] == ("unload",)] == [("unload", "kept-x"),
                                                               ("unload", "v")], calls


TESTS = [t_k10_the_shared_selection_unloads_only_owned_identifiers,
         tm_k2_quit_refuses_in_the_shared_role_and_is_unchanged_in_the_own_role,
         rt02_refused_identifiers_are_kept_and_named_and_the_own_text_is_unchanged,
         rt04_every_lms_unload_runs_behind_the_unload_refusal,
         rtm01_free_until_needed_keeps_a_refused_identifier,
         tm_k13_free_until_needed_keeps_a_protected_identifier_until_a_window_opens,
         t73_only_this_machines_rows_are_unloaded_and_the_peer_is_skipped,
         t73_the_recorded_idle_remote_listing_unloads_its_one_local_row,
         t73_garbage_rows_never_raise_and_duplicates_unload_once,
         t73_parse_rows_reads_lms_json_and_refuses_anything_else,
         t75_only_this_users_main_app_processes_are_selected,
         t75_the_app_path_is_compared_by_its_realpath,
         ec42_sigkill_reaches_only_the_signalled_app_and_its_own_children,
         ec42_sigkill_reaches_the_grandchildren_and_nothing_else,
         ec42_the_descendant_walk_survives_a_ppid_cycle,
         ec42_targets_that_end_before_the_sigkill_are_answered_as_quit_not_killed,
         rt_m2_a_force_quit_after_the_wait_reads_as_lmstudio_closed,
         rt_m2_processes_left_after_the_sigkill_are_still_running,
         rt_m2_the_quit_answer_carries_what_went_wrong_with_the_unload,
         t110_sigkill_reaches_the_backend_engine_grandchild_and_never_igorlm_own_engine,
         t110_the_backends_dir_is_lmstudios_home_extensions_backends,
         fr34_an_engine_that_outlived_the_app_is_named_as_sigkilled,
         fr34_vram_used_is_read_from_nvidia_smi_and_summed,
         fr34_the_quit_answer_names_the_unload_first_and_the_vram_last,
         ppid_is_read_after_the_command_name,
         starttime_is_read_after_the_command_name,
         unload_text_names_only_what_was_cut_and_what_failed,
         quit_plan_refuses_view_only_and_picks_the_running_kind,
         status_names_the_reason_when_unavailable,
         t71_stop_is_one_queued_stop_per_unit_with_the_daemon_unit_last,
         fr30_the_daemon_unit_keeps_the_control_group_kill_mode,
         t79_only_service_control_runs_systemctl,
         t79_only_the_power_module_and_the_listed_sites_send_signals]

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
