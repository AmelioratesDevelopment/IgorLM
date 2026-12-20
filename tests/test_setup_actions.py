#!/usr/bin/env python3
"""feature_lmstudio_setup_assistant Phase 3: the confirmed-action runner (setup_actions).

Covers T-S11 (A1-A3's will_run and undo, and the confirmation fingerprint: stable for equal
facts, changed by the target check's facts or by what would run, and NOT changed by an
unrelated check, which settles the Phase 2 evaluator's L4), T-S12 (run() refuses an unknown
action, a view-only host, a stale fingerprint and a check that is already ok, and journals each
refusal as refused:<why>, with no port called: the action ports are None, so a call would
raise), EC-S5 (both installs: the launch preview picks llmster's `daemon up`), EC-S7
(IGORLM_LMSTUDIO_AUTOSTART=0: A1 is refused with plan_detail's text), EC-S8 (a launch in
progress: "already starting", nothing run), EC-S10 (a second POST of the same confirmation),
EC-S11 (the lms port times out: journaled, re-evaluated), NFR-S4 (the journal line's fields),
the live view-only gate right before an action runs, A3 being offered only after IgorLM
turned LM Link off, and the wiring in server.py (one launcher, `_ensure_lmstudio(force=True)`).

TM-S1 runs A2 then A3 end to end: a real Panel, the real server._lms and the real discovery,
over the fake `lms` below.

NOT covered, on purpose: parsing `lms link status`. Its output is unrecorded (spike step S-13),
so A2 and A3 parse nothing: they run the verb, then re-read the existing LM Link fact (the
discovery rows). The fake therefore implements no `link status` and no `server status`.

HERMETIC: `balancer_stage.stage()` points HOME (so the state directory), IGORLM_BACKENDS,
IGORLM_MODELS_FILE and the mode file into a throwaway directory before anything is imported.
IGORLM_LMS is the fake `lms` in a temp dir, IGORLM_NVIDIA_SMI names a missing file, and
IGORLM_LMSTUDIO, IGORLM_BALANCER and the one engine URL name closed loopback ports.
IGORLM_LMSTUDIO_HOME is a temp tree per test. The wake gate is off (IGORLM_LMS_WAKE_GATE=0)
so the real server._lms runs the fake without an LM Studio. Nothing here can start a process
other than the fake: the only launcher port is the TM-S3 stub, and every real ensure port is
left out.

MOCKING (RULE 5), APPROVED by the user on 2026-11-16 (the plan's "User Decisions": "TM-S1,
TM-S2, TM-S3 and TM-S4 are approved"):
  TM-S1  the fake `lms` (TM-2's pattern: a python script that prints fixture JSON for
         `ps --json` / `ls --json` and logs its argv), extended with `link disable` and
         `link enable`, which toggle a state file; while LM Link is off `ps` leaves out the
         rows another device serves. It can sleep before a link verb (EC-S11).
  TM-S3  LauncherStub, a recording stand-in for the `ensure_lmstudio` port: it returns a
         scripted (ok, detail) and records each call.
TM-S2 and TM-S5 do not apply here, and TM-S4 (the runtime select) is not used: A4 is not built.
  RTM-01 (bug_setup_runtime_and_link_rules, APPROVED by the user on 2026-11-23): TM-S1's fake
         reused unchanged in one more scenario: its fixture's LM Link peer row is an engine
         IgorLM has enabled, so A2 must be refused (link-in-use) and never reach the fake.
RT-12 (same plan) drives run() over plain fact dicts with the None ports, as T-S12 does.
Every fact dict below is plain data passed to the real setup_check.evaluate().

Run: .venv/bin/python tests/test_setup_actions.py (from the repo root; it imports the daemon)
"""
import ast
import contextlib
import json
import os
import shutil
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIXTURES = os.path.join(ROOT, "tests", "fixtures")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))
import balancer_stage as st  # noqa: E402
import setup_tables  # noqa: E402
import standin  # noqa: E402

FILES = st.stage("igorlm-setup-actions-")
if "USERPROFILE" in os.environ:        # Windows: `~` reads this; stage() moved HOME
    os.environ["USERPROFILE"] = os.environ["HOME"]
ENGINE_URL = st.closed_url()
FILES.write_toml(st.toml_engine("local", ENGINE_URL, "qwen3.6-35b-a3b", budget=65536))
_TMP = tempfile.mkdtemp(prefix="igorlm-setup-actions-")
_NOWHERE = os.path.join(_TMP, "no-such-dir")
FAKE_DIR = os.path.join(_TMP, "fake-lms")
FAKE_SOURCE = '''
"""TM-S1 (APPROVED 2026-11-16): a fake `lms` on TM-2's pattern. Not LM Studio's output format:
nothing parses the link verbs' text."""
import json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
STATE = os.path.join(HERE, "state.json")
args = sys.argv[1:]


def nap(seconds):
    """Sleep, as a slow `lms` would, for as long as what started this program lives. A
    caller that gives up kills the program it started: on Linux that is this process; on
    Windows it is the shim tests/standin.py puts in front of it (and a virtual
    environment's python.exe stands between the shim and this process), and this process
    would sleep on, hold the caller's pipes open and flip the state seconds after the caller
    was told the verb did not run. So the sleep ends when its parent or grandparent does."""
    if not seconds:
        return
    sys.path.insert(0, {root!r})
    from igorlm.hostos import procs
    parent = os.getppid()
    above = [pid for pid in (parent, procs.parent(parent)) if pid]
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if not all(procs.alive(pid) for pid in above):
            sys.exit(1)
        time.sleep(0.05)


with open(os.path.join(HERE, "argv.log"), "a") as f:
    f.write(json.dumps(args) + "\\n")
try:
    with open(STATE) as f:
        state = json.load(f)
except (OSError, ValueError):
    state = {{"link": "on", "sleep": 0}}
if args[:1] == ["link"] and args[1:2] in (["disable"], ["enable"]):
    nap(state.get("sleep", 0))
    state["link"] = "on" if args[1] == "enable" else "off"
    with open(STATE, "w") as f:
        json.dump(state, f)
    print("fake lms: LM Link " + args[1] + "d")
    sys.exit(0)
if args == ["ps", "--json"]:
    with open({fixture!r}) as f:
        rows = json.load(f)
    if state["link"] != "on":
        rows = [r for r in rows if not r.get("deviceIdentifier")]
    print(json.dumps(rows))
    sys.exit(0)
if args == ["ls", "--json"]:
    print("[]")
    sys.exit(0)
print("fake lms: not scripted: " + " ".join(args), file=sys.stderr)
sys.exit(2)
'''
os.makedirs(FAKE_DIR)
# tests/standin.py: a program either system starts by its path (IGORLM_LMS is that path)
FAKE_LMS = standin.program(FAKE_DIR, "lms", FAKE_SOURCE.format(
    root=ROOT, fixture=os.path.join(FIXTURES, "lms_ps_idle_remote.json")))
os.environ.update({
    "IGORLM_LMS": FAKE_LMS,
    "IGORLM_NVIDIA_SMI": os.path.join(_NOWHERE, "nvidia-smi"),
    "IGORLM_LMSTUDIO": st.closed_url() + "/v1",
    "IGORLM_BALANCER": st.closed_url() + "/v1",
    "IGORLM_VISION_PORT": st.closed_url().rsplit(":", 1)[1],
    "IGORLM_LMSTUDIO_HOME": os.path.join(_TMP, "default-lms-home"),
    "IGORLM_BALANCER_UNIT": "igorlm-test-no-such-unit.service",
    "IGORLM_LMS_WAKE_GATE": "0",
    "IGORLM_AUTORESOLVE": "0",
    "IGORLM_EVIDENCE_HOLDOUT": "0",
})
for _k in ("IGORLM_CHAT_MODEL", "IGORLM_CHAT_CTX", "IGORLM_CHAT_PARALLEL",
           "IGORLM_BALANCER_PORT", "IGORLM_CATALOG_FILE", "IGORLM_CATALOG_CANDIDATES",
           "IGORLM_LMSTUDIO_AUTOSTART"):
    os.environ.pop(_k, None)
from igorlm import catalog_panel as cp  # noqa: E402
from igorlm import lmstudio  # noqa: E402
from igorlm import model_select as ms  # noqa: E402
from igorlm import server  # noqa: E402
from igorlm import service_control  # noqa: E402
from igorlm import setup_check as sc  # noqa: E402
try:
    from igorlm import setup_actions as sa  # noqa: E402
except ImportError as _exc:                    # the red phase: every test fails on its own
    print(f"setup_actions not importable: {_exc}")
    sa = None

LOOP = "http://127.0.0.1:1234"           # never contacted: the fact dicts only name it
LMS = "/u/.lmstudio/bin/lms"
APP = "/u/LM-Studio.AppImage"
SERVER_PY = os.path.join(ROOT, "igorlm", "server.py")
ACTIONS_PY = os.path.join(ROOT, "igorlm", "setup_actions.py")


# ---- TM-S3 ----------------------------------------------------------------------------------
class LauncherStub:
    """TM-S3 (APPROVED 2026-11-16): the `ensure_lmstudio` port. Returns `answer` and records
    every call; it starts nothing."""

    def __init__(self, answer=(True, "up after 2.0 s")):
        self.answer, self.calls = answer, 0

    def __call__(self):
        self.calls += 1
        return self.answer


# ---- fact dicts (plain data) ----------------------------------------------------------------
def engine_row(api_up=False, url=LOOP):
    return {"name": "local", "label": "local engine", "url": url,
            "loopback": lmstudio.is_loopback_url(url), "api_up": api_up,
            "compat_api_up": None if api_up else False}


def launch(plan="server-start", in_progress=False, detail=None):
    return {"plan": plan, "detail": detail or plan, "in_progress": in_progress}


def facts(applies=True, api_up=False, plan="server-start", link="unknown", link_last=None,
          kind="desktop-app", url=LOOP, in_progress=False, detail=None, **setup_over):
    """A managed host whose one loopback engine is down (S6 fails) unless `api_up`."""
    lm = {"supported": True, "found": True, "lms": LMS, "home": "/u/.lmstudio", "kind": kind,
          "app": APP, "installs": [{"kind": kind, "path": APP}], "models_dir": None,
          "running": False, "runtime": None, "guidance": None, "api": url, "api_up": api_up,
          "machine": {"os": "linux", "accelerator": {"kind": "unknown"}}}
    setup = {"cli_on_path": None, "disk_free_mib": None, "compat_api_up": None,
             "link": {"state": link, "peers_seen": link == "on", "reason": "the test says so"},
             "engines": [engine_row(api_up, url)],
             "launch": launch(plan, in_progress, detail) if plan else None,
             "link_last": link_last}
    setup.update(setup_over)
    return {"applies": applies, "engines": {"count": 1, "problem": None},
            "machine": {"os": "linux", "runtime": None, "accelerator": {"kind": "unknown"}},
            "rows": [], "v1_models": [], "models_dir": None, "hash_cache": {}, "listed": set(),
            "actions": {"ok": True, "reason": ""}, "lmstudio": lm, "setup": setup,
            "approved_chat": None}


def evaluate(f):
    return sc.evaluate(f, "Linux")


def by_id(result):
    return {c["id"]: c for c in result["checks"]}


def act_fix(result, action_id):
    return next((c["fix"] for c in result["checks"]
                 if c["fix"] and c["fix"].get("action") == action_id), None)


def none_ports(state_dir):
    """Ports whose action ports are None: any call to one raises."""
    return sa.Ports(ensure_lmstudio=None, lms=None, applies=None, state_dir=lambda: state_dir)


def journal(state_dir):
    path = os.path.join(state_dir, sa.JOURNAL_FILE)
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


@contextlib.contextmanager
def state_tree():
    d = tempfile.mkdtemp(prefix="igorlm-setup-actions-state-")
    try:
        yield d
    finally:
        shutil.rmtree(d, ignore_errors=True)


@contextlib.contextmanager
def env(**changes):
    saved = {k: os.environ.get(k) for k in changes}
    for k, v in changes.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v
    try:
        yield
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


@contextlib.contextmanager
def lmstudio_home(**installs):
    """A temp IGORLM_LMSTUDIO_HOME whose .internal/ names each `kind=True` install (a dummy
    file that nothing here runs)."""
    names = {"llmster": "llmster-install-location.json",
             "app": "app-install-location.json"}
    with tempfile.TemporaryDirectory() as home:
        os.makedirs(os.path.join(home, ".internal"))
        for kind, wanted in installs.items():
            if not wanted:
                continue
            program = os.path.join(home, f"{kind}-program")
            with open(program, "w") as f:
                f.write("#!/bin/sh\nexit 1\n")           # never run by anything here
            with open(os.path.join(home, ".internal", names[kind]), "w") as f:
                json.dump({"path": program}, f)
        with env(IGORLM_LMSTUDIO_HOME=home):
            yield home


# ---- T-S11: will_run, undo and the fingerprint (L4 settled) ---------------------------------
def t_s11_a1_says_what_the_launcher_would_run_and_how_to_undo_it():
    # launch-app: the service manager's own words for the run (`systemd-run --user
    # --unit=igorlm-lmstudio` under systemd, a supervised run of that name on Windows)
    transient = service_control.transient_text("igorlm-lmstudio")
    assert transient == service_control.transient_text(lmstudio.UNIT)
    assert service_control.transient_text("igorlm-lmstudio", platform="linux") == \
        "systemd-run --user --unit=igorlm-lmstudio"
    for plan, want in (("server-start", f"{LMS} server start"),
                       ("daemon-up", f"{LMS} daemon up"),
                       ("launch-app", transient)):
        f = facts(plan=plan, kind="llmster" if plan == "daemon-up" else "desktop-app")
        fix = act_fix(evaluate(f), sa.START_SERVER)
        assert fix and want in fix["will_run"], (plan, fix)
        assert fix["enabled"] is True and fix["reason"] is None, (plan, fix)
        assert fix["label"] == "Start LM Studio's server", fix
    assert APP in act_fix(evaluate(facts(plan="launch-app")), "A1")["will_run"]
    desktop = act_fix(evaluate(facts(plan="launch-app")), "A1")["undo"]
    assert "quit LM Studio" in desktop and "daemon down" not in desktop, desktop
    llmster = act_fix(evaluate(facts(plan="daemon-up", kind="llmster")), "A1")["undo"]
    assert f"{LMS} daemon down" in llmster, llmster


def t_s11_a2_and_a3_say_the_link_verb_and_undo_each_other():
    on = act_fix(evaluate(facts(link="on")), sa.LINK_OFF)
    assert on["will_run"].count(f"{LMS} link disable") == 1 and on["enabled"], on
    assert "link enable" in on["undo"], on
    off = act_fix(evaluate(facts(link="unknown", link_last={"action": "A2", "t": "x"})),
                  sa.LINK_ON)
    assert off and f"{LMS} link enable" in off["will_run"] and off["enabled"], off
    assert "link disable" in off["undo"], off


def t_s11_the_fingerprint_covers_the_target_check_and_what_runs_and_nothing_else():
    base = evaluate(facts())
    fp = act_fix(base, "A1")["fingerprint"]
    assert len(fp) == 64 and act_fix(evaluate(facts()), "A1")["fingerprint"] == fp, \
        "stable for equal facts"
    by = by_id(base)
    assert by["S5"]["fix"]["action"] == by["S6"]["fix"]["action"] == "A1"
    assert by["S5"]["fix"]["fingerprint"] == by["S6"]["fix"]["fingerprint"], \
        "one fingerprint per action: A1's target is S6 wherever it is shown"
    other_url = act_fix(evaluate(facts(url="http://127.0.0.1:1299")), "A1")["fingerprint"]
    assert other_url != fp, "S6's facts (its detail) are in it"
    other_plan = act_fix(evaluate(facts(plan="launch-app")), "A1")["fingerprint"]
    assert other_plan != fp, "what would run is in it"
    unrelated = evaluate(facts(cli_on_path="/usr/local/bin/lms", disk_free_mib=12345))
    assert unrelated["fingerprint"] != base["fingerprint"], "the checklist's own marker moved"
    assert act_fix(unrelated, "A1")["fingerprint"] == fp, "an unrelated check does not"
    assert sa.fingerprint("A1", by["S6"], act_fix(base, "A1")["will_run"],
                          act_fix(base, "A1")["undo"]) == fp, "the one definition"


def l4_the_checklist_fingerprint_is_not_what_a_confirmation_compares():
    with open(os.path.join(ROOT, "igorlm", "setup_check.py"), encoding="utf-8") as f:
        text = f.read()
    assert "setup_actions.offer(" in text, "an act fix's fingerprint comes from setup_actions"
    doc = sc.fingerprint.__doc__ or ""
    assert "not" in doc and "confirm" in doc, doc
    assert "target check" in (sa.fingerprint.__doc__ or ""), sa.fingerprint.__doc__


# ---- T-S12 and EC-S10: refusals, with no port called ----------------------------------------
def t_s12_run_refuses_and_journals_without_calling_a_port():
    with state_tree() as d:
        ports = none_ports(d)
        cases = [
            ("A9", "anything", facts(), "unknown-action"),
            ("A4", "anything", facts(), "unknown-action"),   # not built: waits for S-14
            ("A2", None, facts(applies=False, link="on", url="http://10.50.0.20:1234"),
             "view-only"),
            ("A1", "0" * 64, facts(), "stale"),
            ("A1", None, facts(api_up=True), "already-ok"),
            ("A2", "anything", facts(link="unknown"), "not-offered"),
        ]
        for action, fp, f, why in cases:
            result = evaluate(f)
            if fp is None:
                fix = act_fix(result, action)
                fp = fix["fingerprint"] if fix else "none"
            out = sa.run(action, fp, ports, sa.SETTINGS, lambda r=result: r)
            assert out["outcome"] == sa.REFUSED and out["why"] == why, (action, why, out)
            assert out["setup"] is not None or why == "unknown-action", out
        lines = journal(d)
        assert [ln["outcome"] for ln in lines] == [f"refused:{c[3]}" for c in cases], lines
        assert all(ln["confirmed_by"] == "settings" for ln in lines), lines
        assert not [ln for ln in lines if ln["outcome"] in ("ran", "failed")], lines


def ec_s10_a_second_post_of_the_same_confirmation_runs_nothing():
    with state_tree() as d:
        stub = LauncherStub()
        ports = sa.Ports(ensure_lmstudio=stub, lms=None, applies=lambda: True,
                         state_dir=lambda: d)
        first = evaluate(facts())
        fp = act_fix(first, "A1")["fingerprint"]
        out = sa.run("A1", fp, ports, sa.SETTINGS, lambda: first)
        assert out["outcome"] == sa.RAN and stub.calls == 1, out
        # The double POST: the facts are fresh now. Either the check is ok (a no-op) ...
        again = sa.run("A1", fp, none_ports(d), sa.SETTINGS,
                       lambda: evaluate(facts(api_up=True)))
        assert again["why"] == "already-ok", again
        # ... or what would run has changed, so the old confirmation is stale.
        again = sa.run("A1", fp, none_ports(d), sa.SETTINGS,
                       lambda: evaluate(facts(plan="launch-app")))
        assert again["why"] == "stale", again
        assert stub.calls == 1 and [ln["outcome"] for ln in journal(d)] == [
            "ran", "refused:already-ok", "refused:stale"]


def view_only_is_rechecked_live_right_before_an_action_runs():
    with state_tree() as d:
        stub = LauncherStub()
        result = evaluate(facts())                    # the checklist said "managed" ...
        ports = sa.Ports(ensure_lmstudio=stub, lms=None, applies=lambda: False,
                         state_dir=lambda: d)          # ... the gate says view-only now
        out = sa.run("A1", act_fix(result, "A1")["fingerprint"], ports, sa.CLI,
                     lambda: result)
        assert out["outcome"] == sa.REFUSED and out["why"] == "view-only", out
        assert stub.calls == 0, "the hard limit: nothing runs on a view-only host"
        assert journal(d)[-1]["outcome"] == "refused:view-only"


def view_only_hosts_show_no_enabled_action():
    for f in (facts(applies=False, link="on", url="http://172.17.0.1:1234"),
              facts(applies=False, link="unknown", link_last={"action": "A2", "t": "x"},
                    url="http://10.50.0.20:1234")):
        result = evaluate(f)
        acts = [c["fix"] for c in result["checks"] if c["fix"] and c["fix"]["kind"] == "act"]
        assert all(fix["enabled"] is False and fix["reason"] for fix in acts), acts
        assert not [fix for fix in acts if fix["action"] == "A1"], acts


# ---- EC-S5, EC-S7, EC-S8: the launch preview and A1's refusals ------------------------------
def ec_s5_both_installs_preview_llmster_and_a1_names_daemon_up():
    with lmstudio_home(llmster=True, app=True):
        preview = server._launch_preview()
        assert preview["plan"] == "daemon-up" and preview["in_progress"] is False, preview
        f = facts(kind="llmster", plan=None)
        f["setup"]["launch"] = preview
        fix = act_fix(evaluate(f), "A1")
        assert "daemon up" in fix["will_run"] and "daemon down" in fix["undo"], fix


def ec_s7_autostart_off_refuses_a1_with_plan_details_text():
    with lmstudio_home(app=True) as home, env(IGORLM_LMSTUDIO_AUTOSTART="0"):
        preview = server._launch_preview()
        want = lmstudio.plan_detail("refuse:disabled", {}, time.time(), home)
        assert preview["plan"] == "refuse:disabled" and preview["detail"] == want, preview
    f = facts(plan=None)
    f["setup"]["launch"] = preview
    result = evaluate(f)
    fix = act_fix(result, "A1")
    assert fix["enabled"] is False and fix["reason"] == want, fix
    with state_tree() as d:
        stub = LauncherStub()
        out = sa.run("A1", fix["fingerprint"], sa.Ports(stub, None, lambda: True, lambda: d),
                     sa.CLI, lambda: result)
        assert out["why"] == "disabled" and out["detail"] == want and stub.calls == 0, out
        # TM-S3: should the launcher itself refuse (the opt-out set between the dialog and the
        # click), its plan_detail text comes back unchanged.
        refused = (False, want)
        stub = LauncherStub(refused)
        ready = evaluate(facts())
        out = sa.run("A1", act_fix(ready, "A1")["fingerprint"],
                     sa.Ports(stub, None, lambda: True, lambda: d), sa.CLI, lambda: ready)
        assert out["outcome"] == sa.FAILED and out["detail"] == want and stub.calls == 1, out


def ec_s8_a_launch_in_progress_is_already_starting_and_runs_nothing():
    with lmstudio_home(app=True):
        server._save_launch_state({"schema": 1, "in_progress": {
            "since": time.time(), "method": "test", "pid": os.getpid()}})
        try:
            preview = server._launch_preview()
        finally:
            os.unlink(server._launch_state_path())
    assert preview["in_progress"] is True, preview
    f = facts(plan=None)
    f["setup"]["launch"] = preview
    result = evaluate(f)
    fix = act_fix(result, "A1")
    assert fix["enabled"] is False and "already starting" in fix["reason"], fix
    with state_tree() as d:
        stub = LauncherStub()
        out = sa.run("A1", fix["fingerprint"], sa.Ports(stub, None, lambda: True, lambda: d),
                     sa.SETTINGS, lambda: result)
        assert out["why"] == "disabled" and "already starting" in out["detail"], out
        assert stub.calls == 0


def a1_without_a_launch_preview_is_disabled_and_says_why():
    fix = act_fix(evaluate(facts(plan=None)), "A1")
    assert fix["enabled"] is False and fix["reason"], fix
    fix = act_fix(evaluate(facts(plan="none")), "A1")
    assert fix["enabled"] is False and "already answers" in fix["reason"], fix


# ---- TM-S3: A1 runs the one launcher, once ---------------------------------------------------
def tm_s3_start_calls_the_launcher_port_exactly_once_and_journals_it():
    with state_tree() as d:
        stub = LauncherStub((True, "up after 3.5 s"))
        before = evaluate(facts(plan="launch-app"))
        after = evaluate(facts(api_up=True, plan="none"))
        answers = iter([before, after])
        out = sa.run("A1", act_fix(before, "A1")["fingerprint"],
                     sa.Ports(stub, None, lambda: True, lambda: d), sa.SETTINGS,
                     lambda: next(answers))
        assert out["outcome"] == sa.RAN and out["rc"] == 0 and stub.calls == 1, out
        assert out["detail"] == "up after 3.5 s" and out["setup"] is after, out
        line = journal(d)[-1]
        for key in ("t", "action", "check", "confirmed_by", "outcome", "rc", "detail",
                    "will_run", "undo", "plan", "before", "after"):
            assert key in line, (key, line)
        assert line["action"] == "A1" and line["check"] == "S6" and line["plan"] == "launch-app"
        assert line["before"]["status"] == "fail" and line["after"]["status"] == "ok", line
        assert line["confirmed_by"] == "settings" and line["outcome"] == "ran", line
        stub = LauncherStub((False, "systemd-run --user: rc=1"))
        out = sa.run("A1", act_fix(before, "A1")["fingerprint"],
                     sa.Ports(stub, None, lambda: True, lambda: d), sa.CLI, lambda: before)
        assert out["outcome"] == sa.FAILED and out["rc"] == 1 and stub.calls == 1, out
        assert journal(d)[-1]["outcome"] == "failed" and journal(d)[-1]["confirmed_by"] == "cli"


def tm_s3_the_daemon_wires_the_healers_launcher_with_force():
    with open(SERVER_PY, encoding="utf-8") as f:
        text = f.read()
    start = text.index("def _setup_ports(")
    body = text[start:text.index("\n\n\n", start)]
    assert "_ensure_lmstudio(force=True)" in body and "_lms(" in body, body
    assert "_setup_ports()" in text.split("settings_page.register(")[1].split("\n\n")[0]
    ports = server._setup_ports()
    assert isinstance(ports, sa.Ports) and callable(ports.ensure_lmstudio), ports
    assert "setup_actions.local_ports" not in text, "the daemon passes its own functions"


# ---- TM-S1: LM Link off, then on, end to end -------------------------------------------------
class FakeLms:
    """The TM-S1 fake's state and argv log (see FAKE_SOURCE)."""

    def reset(self, link="on", sleep=0):
        with open(os.path.join(FAKE_DIR, "state.json"), "w") as f:
            json.dump({"link": link, "sleep": sleep}, f)
        log = os.path.join(FAKE_DIR, "argv.log")
        if os.path.exists(log):
            os.unlink(log)

    @staticmethod
    def argv():
        path = os.path.join(FAKE_DIR, "argv.log")
        if not os.path.exists(path):
            return []
        with open(path) as f:
            return [json.loads(line) for line in f]


def _link_panel(state_dir):
    """A real Panel over the real server._lms, on this managed test host."""
    ms.clear_discovery()
    return cp.Panel(lambda *a: server._lms(*a, timeout=30), lambda: True,
                    state_dir=lambda: state_dir)


def _fresh(panel):
    """`fresh` for setup_actions.run(): the Panel's own fresh checklist, with every fix row
    shown (tests/setup_tables.py). The LM Link actions are S9's fix, and on a system whose
    S9 row is still a draft the Panel's own checklist offers none: there the first read
    also says so (`_no_link_action_where_s9_is_a_draft`)."""
    return setup_tables.EveryFix(panel).fresh_checklist


def _no_link_action_where_s9_is_a_draft(panel):
    """On the system's own table: S9 warns either way; where its row is a draft no action is
    shown, and a confirmation of A2 is refused `not-offered` with no port called (the ports
    are None), journaled in a state directory of its own."""
    native = panel.fresh_checklist(write=False)
    s9 = by_id(native)["S9"]
    assert s9["status"] == "warn", s9
    if setup_tables.shows(native, "S9"):
        assert s9["fix"]["action"] == "A2", s9
        return
    assert s9["fix"] is None, "a draft row is never shown"
    with state_tree() as apart:
        out = sa.run("A2", "anything", none_ports(apart), sa.CLI,
                     lambda: panel.fresh_checklist(write=False))
        assert out["outcome"] == sa.REFUSED and out["why"] == "not-offered", out
        assert [ln["outcome"] for ln in journal(apart)] == ["refused:not-offered"]


def _link_ports(state_dir, timeout_s=sa.LINK_TIMEOUT_S if sa else 30):
    return sa.Ports(ensure_lmstudio=None, lms=lambda *a, timeout: server._lms(*a,
                                                                             timeout=timeout),
                    applies=lambda: True, state_dir=lambda: state_dir, timeout_s=timeout_s)


def tm_s1_link_off_then_on_through_run_flips_the_re_read_fact():
    fake = FakeLms()
    fake.reset("on")
    with state_tree() as d:
        panel = _link_panel(d)
        _no_link_action_where_s9_is_a_draft(panel)
        fresh = lambda: _fresh(panel)(write=False)   # noqa: E731
        before = fresh()
        s9 = by_id(before)["S9"]
        assert s9["status"] == "warn" and s9["fix"]["action"] == "A2", s9
        assert s9["fix"]["enabled"] is True, s9["fix"]
        out = sa.run("A2", s9["fix"]["fingerprint"], _link_ports(d), sa.CLI, fresh)
        assert out["outcome"] == sa.RAN and out["rc"] == 0, out
        assert ["link", "disable"] in fake.argv(), fake.argv()
        s9 = by_id(out["setup"])["S9"]
        # Re-read, not parsed (S-13 pending): no peer is seen any more, and the journal says
        # IgorLM turned LM Link off, so A3 is offered.
        assert s9["status"] == "unknown" and s9["fix"]["action"] == "A3", s9
        assert s9["fix"]["enabled"] is True and "turned LM Link off" in s9["detail"], s9
        line = journal(d)[-1]
        assert line["argv"] == [FAKE_LMS, "link", "disable"], line
        assert line["before"]["status"] == "warn" and line["after"]["status"] == "unknown"
        assert "link enable" in line["undo"], line
        out = sa.run("A3", s9["fix"]["fingerprint"], _link_ports(d), sa.SETTINGS, fresh)
        assert out["outcome"] == sa.RAN, out
        assert ["link", "enable"] in fake.argv(), fake.argv()
        s9 = by_id(out["setup"])["S9"]
        assert s9["status"] == "warn" and s9["fix"]["action"] == "A2", s9
        assert [ln["action"] for ln in journal(d)] == ["A2", "A3"], journal(d)
        assert sa.last_link_change(d)["action"] == "A3"


def ec_s11_the_lms_port_timing_out_is_journaled_and_re_evaluated():
    fake = FakeLms()
    fake.reset("on", sleep=5)
    with state_tree() as d:
        panel = _link_panel(d)
        fresh = lambda: _fresh(panel)(write=False)   # noqa: E731
        fix = by_id(fresh())["S9"]["fix"]
        t0 = time.monotonic()
        out = sa.run("A2", fix["fingerprint"], _link_ports(d, timeout_s=1), sa.CLI, fresh)
        assert time.monotonic() - t0 < 4, "bounded by the port's timeout"
        assert out["outcome"] == sa.FAILED and out["rc"] == 124, out
        assert "timed out after 1s" in out["detail"], out
        assert by_id(out["setup"])["S9"]["status"] == "warn", "re-evaluated: still on"
        assert journal(d)[-1]["outcome"] == "failed", journal(d)
    fake.reset("on")


# ---- bug_setup_runtime_and_link_rules: A2 refused while an engine uses LM Link (FR-6) -------
PEER_DEVICE = "0123456789abcdef0123456789abcdef"   # lms_ps_idle_remote.json's LM Link peer


def _link_engine_facts():
    """A managed host whose LM Studio answers, LM Link on, and engine 2 (Home box)
    reached over it at the same address (the laptop's shape)."""
    peer1 = dict(engine_row(api_up=True), name="remote", label="Home box",
               location="link:peer1")
    return facts(api_up=True, link="on",
                 engines=[dict(engine_row(api_up=True), location="local"), peer1])


def rt12_a2_is_refused_while_an_enabled_engine_uses_lm_link():
    """RT-12 (FR-6, EC-15): from Settings and from the CLI, A2 is refused `link-in-use`,
    journaled, with the engine named and never the false "already off"; no port is called
    (the ports are None). A confirmation taken while S9 still warned is refused the same way
    once an LM Link engine is enabled. `--fix S9` still resolves to A2, which is then refused."""
    result = evaluate(_link_engine_facts())
    assert by_id(result)["S9"]["status"] == "ok", by_id(result)["S9"]
    assert sa.resolve(result, "S9") == "A2"
    earlier = act_fix(evaluate(facts(api_up=True, link="on")), sa.LINK_OFF)
    with state_tree() as d:
        for who, fp in ((sa.SETTINGS, "anything"), (sa.CLI, "anything"),
                        (sa.SETTINGS, earlier["fingerprint"])):
            out = sa.run("A2", fp, none_ports(d), who, lambda: result)
            assert out["outcome"] == sa.REFUSED and out["why"] == "link-in-use", (who, out)
            assert "Home box" in out["detail"], out
            assert "already off" not in out["detail"], out
        lines = journal(d)
        assert [ln["outcome"] for ln in lines] == ["refused:link-in-use"] * 3, lines
        assert [ln["confirmed_by"] for ln in lines] == ["settings", "cli", "settings"], lines
        assert not [ln for ln in lines if ln["outcome"] in ("ran", "failed")], lines


def rtm01_an_lm_link_engine_keeps_s9_ok_and_a2_refused_end_to_end():
    """RTM-01 (TM-S1's fake `lms`, reuse APPROVED by the user 2026-11-23): a real Panel, the
    real server._lms and the real discovery over the fake. Its `ps --json` fixture already
    holds an LM Link peer's row (remote-qwen3.6-35b-a3b, a non-null deviceIdentifier), and
    models.json enables that instance as Home box with its stored location "unknown".
    Discovery's `link:<device>` wins, S9 is ok, and A2 is refused before anything runs: the
    fake's argv log has no `link disable`."""
    fake = FakeLms()
    fake.reset("on")
    peer = dict(st.discovered("peer1", "remote-qwen3.6-35b-a3b", ENGINE_URL),
                label="Home box", location="unknown")
    FILES.write_models(st.selection(st.ref("local", location="local"), peer))
    try:
        with state_tree() as d:
            panel = _link_panel(d)
            rows = {r["name"]: r for r in panel.facts()["setup"]["engines"]}
            assert rows["peer1"]["location"] == f"link:{PEER_DEVICE}", rows
            assert rows["local"]["location"] == "local", rows
            fresh = lambda: _fresh(panel)(write=False)   # noqa: E731
            s9 = by_id(fresh())["S9"]
            assert s9["status"] == "ok" and s9["fix"] is None, s9
            assert s9["detail"] == "LM Link is on: IgorLM uses it for Home box", s9
            out = sa.run("A2", "anything", _link_ports(d), sa.CLI, fresh)
            assert out["outcome"] == sa.REFUSED and out["why"] == "link-in-use", out
            assert ["link", "disable"] not in fake.argv(), fake.argv()
            assert journal(d)[-1]["outcome"] == "refused:link-in-use", journal(d)
    finally:
        FILES.remove_models()
        fake.reset("on")


def last_link_change_reads_only_actions_that_ran():
    with state_tree() as d:
        path = os.path.join(d, sa.JOURNAL_FILE)
        rows = [{"action": "A2", "outcome": "ran", "rc": 0, "t": "1"},
                {"action": "A3", "outcome": "failed", "rc": 1, "t": "2"},
                {"action": "A3", "outcome": "refused:stale", "t": "3"},
                {"action": "A1", "outcome": "ran", "rc": 0, "t": "4"}]
        with open(path, "w") as f:
            f.write("\n".join(json.dumps(r) for r in rows) + "\n{not json\n")
        assert sa.last_link_change(d) == {"action": "A2", "t": "1"}
        assert sa.last_link_change(os.path.join(d, "absent")) is None


def m1_actions_name_and_check_the_runners_own_lms():
    """Evaluator M1: H1 may find an lms the daemon's runner does not run (a fallback path);
    what the user confirms names the binary that runs, and a missing one blocks A2/A3."""
    other = "/opt/runner/lms"
    f = facts(link="on")
    f["setup"]["launch"] = dict(launch(), lms=other, lms_found=True)
    fix = act_fix(evaluate(f), "A2")
    assert f"{other} link disable" in fix["will_run"] and LMS not in fix["will_run"], fix
    assert fix["runs"]["argv"][0] == other and fix["enabled"], fix
    f["setup"]["launch"] = dict(launch(), lms=other, lms_found=False)
    fix = act_fix(evaluate(f), "A2")
    assert fix["enabled"] is False and other in fix["reason"], fix
    preview = server._launch_preview()
    assert preview["lms"] == server.LMS_BIN and preview["lms_found"] is True, preview


# ---- structure ------------------------------------------------------------------------------
def fr_s10_setup_actions_has_no_os_branch_and_runs_nothing_itself():
    with open(ACTIONS_PY, encoding="utf-8") as f:
        source = f.read()
    tree = ast.parse(source)
    imported = {a.name for node in ast.walk(tree) if isinstance(node, ast.Import)
                for a in node.names}
    imported |= {node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)}
    assert not imported & {"subprocess", "platform"}, imported
    for banned in ("sys.platform", "os.name", "platform.system"):
        assert banned not in source, banned
    # A4 waits for spike step S-14; A5 is S14's Verify now (bug_release_install_fresh_findings
    # D3, tested in test_setup_verify_chat.py).
    assert set(sa.ACTIONS) == {"A1", "A2", "A3", "A5"}, "A4 waits for spike step S-14"


TESTS = [t_s11_a1_says_what_the_launcher_would_run_and_how_to_undo_it,
         t_s11_a2_and_a3_say_the_link_verb_and_undo_each_other,
         t_s11_the_fingerprint_covers_the_target_check_and_what_runs_and_nothing_else,
         l4_the_checklist_fingerprint_is_not_what_a_confirmation_compares,
         t_s12_run_refuses_and_journals_without_calling_a_port,
         ec_s10_a_second_post_of_the_same_confirmation_runs_nothing,
         view_only_is_rechecked_live_right_before_an_action_runs,
         view_only_hosts_show_no_enabled_action,
         ec_s5_both_installs_preview_llmster_and_a1_names_daemon_up,
         ec_s7_autostart_off_refuses_a1_with_plan_details_text,
         ec_s8_a_launch_in_progress_is_already_starting_and_runs_nothing,
         a1_without_a_launch_preview_is_disabled_and_says_why,
         tm_s3_start_calls_the_launcher_port_exactly_once_and_journals_it,
         tm_s3_the_daemon_wires_the_healers_launcher_with_force,
         tm_s1_link_off_then_on_through_run_flips_the_re_read_fact,
         ec_s11_the_lms_port_timing_out_is_journaled_and_re_evaluated,
         rt12_a2_is_refused_while_an_enabled_engine_uses_lm_link,
         rtm01_an_lm_link_engine_keeps_s9_ok_and_a2_refused_end_to_end,
         last_link_change_reads_only_actions_that_ran,
         fr_s10_setup_actions_has_no_os_branch_and_runs_nothing_itself,
         m1_actions_name_and_check_the_runners_own_lms]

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
        shutil.rmtree(_TMP, ignore_errors=True)
    print(f"{len(TESTS) - failed}/{len(TESTS)} passed")
    sys.exit(1 if failed else 0)
