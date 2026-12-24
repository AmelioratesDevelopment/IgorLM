#!/usr/bin/env python3
"""feature_shared_lmstudio_keeper Phase 3: the keeper (M1, M7) and the user hold.

Why this exists: on a host whose LM Studio another system owns, nothing kept IgorLM's chat
model loaded at its context and parallel except that other system's watchdog. The keeper is a
call-independent thread that does it, safely: it never starts, wakes or signals LM Studio, it
stands down for every hold, a conflicting keeper unit, a busy owner, "Free until needed" and a
game on the GPU, and its loads go through the healer's one load path under the GPU placement
lock with a backoff and an hourly cap that survive restarts.

Pinned:
  * T-K13: keeper.decide()'s first-match rule table, and that the facts an early stand-down
    does not need (lms ps, nvidia-smi) are never read (missing()),
  * T-K14, EC-K3, EC-K7, EC-K10: every stand-down reason, with "would:" when the verdict is known,
  * T-K15: "GPU busy" only while the chat instance is ABSENT,
  * T-K16: other_vram_mib(): total used minus LM Studio's own processes,
  * T-K17, EC-K5: the backoff schedule 1/2/5/15/30 min, reset on success,
  * T-K18, NFR-K5, EC-K8: the rolling-hour cap over stamps a previous daemon persisted,
  * T-K19: one journal line per verdict change,
  * T-K20: the freed marker (set, read, cleared),
  * T-K22: doctor/Home's keeper lines, and the role line's wording on a view-only host,
  * T-K27: the conflicting-unit predicate over `systemctl is-active` answers,
  * T-K23's wiring half (Phase 5): server._setup_owner_facts() over a real temp
    backends.toml and state file, judged by S17/S18, and the Panel's owner port,
  * RT-K6: keeper = "auto" on an own host starts no keeper thread and prints nothing,
  * bug_keeper_status_silent_own_host: RT-S1 and RT-S2, `igorlmctl lmstudio keeper`'s GET
    names the off state on an own or a view-only host without an [lmstudio] table; RT-S3,
    doctor and Home stay quiet there (OD-1 (a)),
  * TM-K9 (NFR-K1, NFR-K4): the driver over the REAL server.py ports,
  * TM-K10's call half: an IgorLM call under a user hold fails loud with the hold text,
  * the user hold's file rules and `igorlmctl lmstudio` (role, duration parsing),
  * bug_cli_help_keeper_tick_lows BUG B: RT-B1 keeper.loading() (the record saved before a
    load, and record() over it), RT-B2 status_lines' "loading ... since HH:MM:SS" and its stale
    wording, RTM-B1 the loading record on disk (and in the CLI's GET) while `lms load` runs,
  * bug_keeper_tick_not_recorded (D1: the surfaces inferred the keeper's state): RT-01 Home
    and RT-09 the CLI route say no keeper runs where no thread started (never "checks every
    60 s"), RT-02 a live start record reads "started HH:MM:SS, first check by HH:MM:SS",
    RT-03/RT-04 the stand-down records and prints the configured ref (OD-1 (b)), RT-05 a dead
    keeper's pid, RT-06 a failed tick recorded and shown, RT-07 the start record is additive;
    RTM-01 start() and the first conflicting tick over the real ports, RTM-02 the thread
    records a failed tick,
  * bug_keeper_lease_laptop_lows L-K8c: RT-C1 a window that starts later is journaled and
    replied "scheduled", RT-C2 replacing a window says so in the journal and the reply, RT-C3
    the immediate window's line and reply are unchanged, RT-C4 a refusal or an ended window
    replaces nothing; L-K8d: RT-D1 the journal start line and status print the configured
    owner ref, RT-D2 so does the api-down detail. All over the real route and ports, no double.

HERMETIC: the staging is test_lmstudio_owner.py's (imported, so it runs first): IGORLM_LMS and
IGORLM_NVIDIA_SMI name missing binaries, IGORLM_LMSTUDIO / IGORLM_BALANCER /
IGORLM_VISION_PORT closed localhost ports, IGORLM_BACKENDS a temp file, a temp LM Studio
home, and each host() block a temp state dir (server.LEDGER_DIR). No real `lms`, systemctl,
nvidia-smi, LM Studio or service is touched; nothing is started, stopped or signalled.

MOCKING (RULE 5), all APPROVED by the user 2026-11-25 (OD-K11, TM-K1..TM-K11):
  * TM-K9: tests/catalog_fakes.FakeLms (the catalog plan's approved TM-2) as server.LMS_BIN, a
    server._url_ok stub ("LM Studio's API answers"), and a fake clock (the Driver's clock port).
    The keeper also reads the owner unit's ActiveState through server._launcher_cmd, so TM-K1's
    approved recorder answers it (no real systemctl), and TM-K3's server._orphan_engines stub
    keeps the healer's reaper off this machine's /proc in the freed-marker and hold tests.
    The Driver's `log` port is captured (journal.append) beside the fake clock. The unwritable
    state file test points the state path at a real path under a plain file (fault injection
    through the real filesystem, no double). The gate's M3 case (a load port that raises counts
    as a failed attempt) uses the TM-K9 extension "raising load port", APPROVED by the user
    2026-11-26: tm_k9_a_load_port_that_raises_counts_as_a_failed_attempt.
  * RTM-B1 (bug_cli_help_keeper_tick_lows, APPROVED by the user 2026-11-27): the TM-K9
    harness with the FakeLms `load` step's existing "block" option (keeper_host(load_block=
    True)): the load waits until fake.release(), so the test reads the state file and
    server._keeper_status() while `lms load` runs.
  * RTM-01 and RTM-02 (bug_keeper_tick_not_recorded, APPROVED by the user 2026-11-30): RTM-01
    reuses the TM-K9 harness (FakeLms, the _url_ok stub, the fake clock) and TM-K1's launcher
    recorder answering "active" for the conflicting timer and the owner unit; RTM-02 a raising
    eligibility port, the same kind as the TM-K9 raising load port. No other double.
  * TM-K10's call half: the same FakeLms and _url_ok stub; its Settings-API half is in
    test_settings_api.py.
  * RT-K6 and the role tests stub server._detected_owner (TM-K1's approved "role() facts
    injected", as test_lmstudio_owner.py's RT-K2 does), so their answer never depends on the
    cgroup of the process running the tests.
feature_shared_lmstudio_keeper Phase 6: T-K38 (protected-drift, pure) and the window verbs
through the real route (T-K40's route half, real files) and the CLI use no double. TM-K9's
drift case now expects protected-drift (FR-K30 replaces 2509c9e's Skip): no unload, no
"reloading" record, no attempt spent; and tm_k9_drift_of_an_unprotected_identifier_reloads
(L8) re-adds the end-to-end reload on an own host that opted in, on the same approved TM-K9
doubles and TM-K1's _detected_owner stub.
feature_shared_lmstudio_keeper Phase 8 (FR-K36): a shared host's tick reads its chat verdict
from LM Studio's REST listing, not `lms ps`. keeper_host() therefore wires TM-K12's REST reader
on the keeper's Ports (RestReader: fixture /api/v1/models documents, APPROVED by the user
2026-11-30 as TM-K12's "a shared-role tick calls the REST reader"), by default one listing what
the first `ps` answer lists, so each TM-K9 test's tick sees through REST what its first
`lms ps` showed; that `ps` answer now goes to the action-time confirm under the GPU lock. Three
TM-K9 tests whose ticks see different listings pass the REST sequence explicitly
(tm_k9_absent_loads_once_through_the_healers_path, tm_k9_a_stale_now_never_passes_the_cap_later,
tm_k9_freed_marker_wiring; the last also drops the `ps` answer its tick no longer takes).
T-K13..T-K22 and T-K27 use no double: plain data, pure functions and temp files. Nor do
RT-S1..RT-S3: the real ot.host staging, where nothing runs the temp install, so nothing is
detected. The CLI tests run the real CLI in its own process (against a closed port where it
asks the daemon).

THE WINDOWS PORT. RT-05, RT-05b and RTM-01 read this test's own process through the host
layer on both systems (keeper.keeper_alive: /proc on Linux, the process API on Windows);
rt_port_the_start_record_names_the_unit_its_ticks_are_in pins how a state file of one system
is never read as the other's, and that a file a build before the port wrote still reads. The
CLI tests run the CLI in Python's UTF-8 mode (-X utf8: -I drops PYTHONUTF8), and the role
check asserts what the CLI's own process sees: where this system has no systemd it refuses
the unit owner by name and reads "external". No double is added here.

Run: .venv/bin/python tests/test_keeper.py (from the repo root)
"""
import contextlib
import io
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))
import test_lmstudio_owner as ot  # noqa: E402  the staging (env before server's import)
from catalog_fakes import fake_lms  # noqa: E402  TM-2 of the catalog plan (approved)
from igorlm import catalog  # noqa: E402
from igorlm import catalog_panel  # noqa: E402
from igorlm import lmstudio_jobs  # noqa: E402
from igorlm import lmstudio_owner as lo  # noqa: E402
from igorlm import lms_variants  # noqa: E402
from igorlm import model_select  # noqa: E402
from igorlm import server  # noqa: E402
from igorlm import setup_check  # noqa: E402
from igorlm import setup_facts  # noqa: E402
try:
    from igorlm import keeper as kp  # noqa: E402
except ImportError:                  # red phase: the module does not exist yet
    kp = None
try:
    from igorlm import lmstudio_cli  # noqa: E402
except ImportError:
    lmstudio_cli = None

server_stub = ot.stubbed
# igorlmctl runs the CLI on the system python3 (stdlib only); -I keeps site-packages out, and
# with it the environment's PYTHONUTF8, so UTF-8 mode is asked for by option: every IgorLM
# launcher runs Python that way on Windows, whose pipes otherwise use a legacy code page.
SYSTEM_PY = shutil.which("python3", path="/usr/bin:/bin") or sys.executable
CLI_PY = (SYSTEM_PY, "-I", "-X", "utf8")
CLI = os.path.join(ROOT, "igorlm", "lmstudio_cli.py")    # -I: no cwd on sys.path, so a path
NOW = 1_800_000_000.0
IDENT = "owner-test-chat"
KEY = "qwen-key"
KEYED = f'model_key = "{KEY}"\ngpu = "max"\n'


def target(ident=IDENT, ctx=172032, par=1):
    return kp.Target(ident, ctx, par, f"lms load {KEY} --identifier {ident}")


def ok_verdict(ident=IDENT):
    return lms_variants.ChatVerdict(lms_variants.CHAT_OK, "", {"identifier": ident})


def absent(ident=IDENT):
    return lms_variants.ChatVerdict(lms_variants.CHAT_ABSENT,
                                    f"{ident} is not loaded on this machine", None)


def drift():
    return lms_variants.ChatVerdict(lms_variants.CHAT_DRIFT, "context 98304, not 172032",
                                    {"identifier": IDENT})


def unknown():
    return lms_variants.ChatVerdict(lms_variants.CHAT_UNKNOWN, "lms ps could not be read", None)


def facts(**kw):
    """A fully read facts snapshot of a healthy shared host, with `kw` changed."""
    base = dict(now=NOW, eligible=True, why_off="", owner="system:lmstudio.service",
                target=target(), freed=False, backoff_until=0.0, loads=(), force=False,
                api_up=True, owner_state="active", hold=None, resolving=False,
                conflicting=None, verdict=ok_verdict(), other_vram=200)
    base.update(kw)
    return kp.KeeperFacts(**base)


# ---- T-K13: the rule table, first match, lazy facts -----------------------------------------
def t_k13_every_rule_and_first_match_wins():
    cases = [
        (dict(eligible=False, why_off="own host"), kp.OFF, "ineligible"),
        (dict(target=None), kp.OFF, "no-target"),
        (dict(api_up=False), kp.STAND_DOWN, "api-down"),
        (dict(owner_state="activating"), kp.STAND_DOWN, "owner-busy"),
        (dict(hold="LM Studio is held by the user (gaming) until 21:30"), kp.STAND_DOWN, "held"),
        (dict(resolving=True), kp.STAND_DOWN, "resolving"),
        (dict(conflicting="system:lmstudio-health.timer"), kp.STAND_DOWN, "conflicting"),
        (dict(verdict=unknown()), kp.STAND_DOWN, "unknown"),
        (dict(), kp.HEALTHY, "ok"),
        (dict(verdict=absent(), freed=True), kp.STAND_DOWN, "freed"),
        (dict(verdict=absent(), backoff_until=NOW + 60), kp.BACKOFF, "backoff"),
        (dict(verdict=absent(), loads=(NOW - 10, NOW - 20, NOW - 30)), kp.FAULT, "cap"),
        (dict(verdict=absent(), other_vram=2000), kp.STAND_DOWN, "gpu-busy"),
        (dict(verdict=absent()), kp.LOAD, "load"),
        (dict(verdict=drift()), kp.RELOAD, "reload"),
    ]
    for change, verdict, rule in cases:
        d = kp.decide(facts(**change))
        assert (d.verdict, d.rule) == (verdict, rule), (change, d)
    # first match wins: the API being down beats a hold and a conflicting unit
    d = kp.decide(facts(api_up=False, hold="x", conflicting="system:a.timer"))
    assert d.rule == "api-down", d
    d = kp.decide(facts(hold="x", conflicting="system:a.timer"))
    assert d.rule == "held", d
    # --now (force) lets one attempt through the backoff and the cap, never the GPU-busy rule
    d = kp.decide(facts(verdict=absent(), backoff_until=NOW + 60, force=True))
    assert d.verdict == kp.LOAD, d
    d = kp.decide(facts(verdict=absent(), loads=(NOW - 1,) * 3, force=True))
    assert d.verdict == kp.LOAD, d
    d = kp.decide(facts(verdict=absent(), other_vram=5000, force=True))
    assert d.rule == "gpu-busy", d


def t_k13_early_stand_downs_need_no_lms_and_no_nvidia_smi():
    unread = kp.KeeperFacts(now=NOW, eligible=True, owner="system:lmstudio.service",
                            target=target())
    assert kp.missing(unread) == ("api_up",), kp.missing(unread)
    down = unread._replace(api_up=False)
    assert kp.missing(down) == (), "API down: nothing else is read"
    assert kp.decide(down).rule == "api-down"
    held = unread._replace(api_up=True, owner_state="active", hold="held")
    assert kp.missing(held) == ()
    healthy = held._replace(hold=None, resolving=False, conflicting=None)
    assert kp.missing(healthy) == ("verdict",), "lms ps is read only past every stand-down"
    ok_ = healthy._replace(verdict=ok_verdict())
    assert kp.missing(ok_) == (), "ok: nvidia-smi is never read"
    gone = healthy._replace(verdict=absent())
    assert kp.missing(gone) == ("other_vram",), "absent: the GPU is read for the busy rule"
    drifted = healthy._replace(verdict=drift())
    assert kp.missing(drifted) == (), "drift: no nvidia-smi (GPU busy is absent-only)"
    off = kp.KeeperFacts(now=NOW, eligible=False, why_off="own host")
    assert kp.missing(off) == () and kp.decide(off).verdict == kp.OFF
    try:
        kp.decide(unread)
        raise AssertionError("decide() over unread facts must refuse")
    except ValueError as e:
        assert "api_up" in str(e), e


# ---- T-K14: the stand-down reasons and "would:" ---------------------------------------------
def t_k14_stand_down_reasons_and_would():
    d = kp.decide(facts(api_up=False))
    assert "not answering" in d.detail and "lmstudio.service" in d.detail and d.would == "", d
    d = kp.decide(facts(owner_state="deactivating"))
    assert "lmstudio.service is deactivating" in d.detail, d
    hold = "LM Studio is held by the user (gaming) until 21:30"
    assert kp.decide(facts(hold=hold)).detail == hold
    d = kp.decide(facts(hold="benchmark session: x, ends by 22:00"))       # EC-K10
    assert d.rule == "held" and "benchmark" in d.detail, d
    d = kp.decide(facts(conflicting="system:lmstudio-health.timer"))
    assert (d.detail, d.would) == ("system:lmstudio-health.timer is active", "healthy"), d
    d = kp.decide(facts(conflicting="user:lmstudio-model-pin.timer", verdict=absent()))
    assert d.detail == "user:lmstudio-model-pin.timer is active", d   # OD-1 (b): the ref
    assert d.would == f"load {IDENT}", d
    d = kp.decide(facts(conflicting="system:a.timer", verdict=drift()))
    assert d.would == f"reload {IDENT} (context 98304, not 172032)", d
    d = kp.decide(facts(conflicting="system:a.timer", verdict=unknown()))
    assert d.would == "", "an unknown verdict says nothing it would do"
    d = kp.decide(facts(verdict=absent(), freed=True))
    assert "Free until needed" in d.detail and d.would == f"load {IDENT}", d
    d = kp.decide(facts(resolving=True))
    assert "healer" in d.detail, d
    line = kp.journal_text(d)
    assert line.startswith("igorlm: keeper -> stand-down: "), line


def t_k14_a_freed_marker_only_stands_down_while_the_model_is_absent():
    assert kp.decide(facts(freed=True)).verdict == kp.HEALTHY
    assert kp.decide(facts(freed=True, verdict=drift())).verdict == kp.RELOAD
    assert kp.clears_freed(facts(freed=True)) is True
    assert kp.clears_freed(facts(freed=True, verdict=drift())) is True
    assert kp.clears_freed(facts(freed=True, verdict=absent())) is False
    assert kp.clears_freed(facts(freed=False)) is False


# ---- T-K15: GPU busy only when absent --------------------------------------------------------
def t_k15_gpu_busy_only_when_the_chat_instance_is_absent():
    d = kp.decide(facts(verdict=absent(), other_vram=2000))
    assert d.rule == "gpu-busy" and "2000 MiB" in d.detail and d.would == f"load {IDENT}", d
    assert kp.decide(facts(verdict=drift(), other_vram=2000)).verdict == kp.RELOAD
    assert kp.decide(facts(verdict=absent(), other_vram=1024)).verdict == kp.LOAD, \
        "at the threshold is not over it"
    assert kp.decide(facts(verdict=absent(), other_vram=None)).verdict == kp.LOAD, \
        "unknown other VRAM never blocks"


# ---- T-K16: other VRAM -----------------------------------------------------------------------
def t_k16_other_vram_is_total_minus_lm_studio_processes():
    from igorlm import bench_probe as bp
    apps = bp.parse_compute_apps(
        "4076500, /home/u/.lmstudio/extensions/backends/llama.cpp-x/llama-server, 14806\n"
        "4076501, /home/u/.lmstudio/extensions/backends/llama.cpp-x/llama-server, 308\n"
        "4076377, /home/u/.lmstudio/llmster/node, 15\n")
    # the embed engine (308) is LM Studio's; 6,000 MiB of game graphics is not in compute-apps
    assert kp.other_vram_mib(15129 + 6000, apps) == 6000
    assert kp.other_vram_mib(15129, apps) == 0
    assert kp.other_vram_mib(100, apps) == 0, "never negative"
    assert kp.other_vram_mib(None, apps) is None
    assert kp.other_vram_mib(5000, None) is None
    na = bp.parse_compute_apps("1, /x/.lmstudio/b/llama-server, [N/A]\n")
    assert kp.other_vram_mib(5000, na) is None, "an engine at [N/A] cannot be attributed"
    assert kp.other_vram_mib(700, bp.parse_compute_apps("")) == 700, "nothing of LM Studio's"


# ---- T-K17: backoff --------------------------------------------------------------------------
def t_k17_backoff_schedule_and_reset():
    state = kp.fresh_state()
    deadlines = []
    t = NOW
    for _ in range(6):
        state = kp.after_attempt(state, False, t)
        deadlines.append(state["backoff_until"] - t)
        t += 10
    assert deadlines == [60, 120, 300, 900, 1800, 1800], deadlines
    assert state["failures"] == 6
    state = kp.after_attempt(state, True, t)
    assert (state["failures"], state["backoff_until"]) == (0, 0), state
    assert len(state["loads"]) == 7, "every attempt counts toward the hourly cap"


def t_k17_identifier_already_exists_is_a_failed_load():
    """EC-K5: a race with another loader fails the load -> backoff; the next tick sees ok."""
    state = kp.after_attempt(kp.fresh_state(), False, NOW)
    assert kp.decide(facts(verdict=absent(), backoff_until=state["backoff_until"])).verdict \
        == kp.BACKOFF
    assert kp.decide(facts(backoff_until=state["backoff_until"])).verdict == kp.HEALTHY


# ---- T-K18: the hourly cap, persisted --------------------------------------------------------
def t_k18_the_rolling_hour_cap_survives_a_restart():
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, kp.STATE_FILE)
        prev = kp.fresh_state()
        for stamp in (NOW - 3000, NOW - 2000, NOW - 1000):        # a previous daemon's loads
            prev = kp.after_attempt(prev, True, stamp)
        kp.save_state(path, prev)
        state = kp.read_state(path)                                # the new daemon reads them
        assert kp.loads_in_hour(state["loads"], NOW) == 3
        d1 = kp.decide(facts(verdict=absent(), loads=tuple(state["loads"])))
        assert d1.verdict == kp.FAULT and "3 loads in the last hour" in d1.detail, d1
        assert "--now" in d1.detail, d1
        later = NOW - 3000 + kp.HOUR_S + 1                         # the oldest stamp aged out
        assert kp.loads_in_hour(state["loads"], later) == 2
        assert kp.decide(facts(now=later, verdict=absent(),
                               loads=tuple(state["loads"]))).verdict == kp.LOAD
        # a corrupt file is a fresh state, never an exception
        with open(path, "w") as f:
            f.write("{not json")
        assert kp.read_state(path) == kp.fresh_state()
        assert kp.read_state(os.path.join(d, "absent.json")) == kp.fresh_state()
        # an odd streak too (setup's S18 reads it: a bad file must not fail the checklist)
        kp.save_state(path, dict(kp.fresh_state(), tick=later, streak="x"))
        assert kp.read_state(path) == kp.fresh_state()


# ---- T-K19: journal on change ----------------------------------------------------------------
def t_k19_one_journal_line_per_verdict_change():
    state, lines = kp.fresh_state(), []
    sd = kp.decide(facts(conflicting="system:lmstudio-health.timer"))
    for i in range(5):
        state, line = kp.record(state, sd, NOW + i * 60, "shared", "system:lmstudio.service",
                                "lms load x")
        if line:
            lines.append(line)
    assert lines == ["igorlm: keeper -> stand-down: system:lmstudio-health.timer is active; "
                     "would: healthy"], lines
    assert state["since"] == NOW and state["tick"] == NOW + 240, state
    state, line = kp.record(state, kp.decide(facts()), NOW + 300, "shared", "o", "")
    assert line and "keeper -> healthy" in line and state["since"] == NOW + 300, line
    load = kp.decide(facts(verdict=absent()))
    _s, l1 = kp.record(state, load, NOW + 360, "shared", "o", "")
    _s, l2 = kp.record(_s, load, NOW + 420, "shared", "o", "")
    assert l1 and l2, "a load is an action: journaled every time"


# ---- T-K20: the freed marker -----------------------------------------------------------------
def t_k20_the_freed_marker_lifecycle():
    with tempfile.TemporaryDirectory() as d:
        assert kp.is_freed(d) is False
        kp.mark_freed(d, NOW)
        assert kp.is_freed(d) is True
        assert kp.decide(facts(verdict=absent(), freed=kp.is_freed(d))).rule == "freed"
        kp.clear_freed(d)
        assert kp.is_freed(d) is False
        kp.clear_freed(d)                                      # idempotent
        assert kp.decide(facts(verdict=absent(), freed=kp.is_freed(d))).verdict == kp.LOAD


# ---- T-K22: the doctor / Home lines ----------------------------------------------------------
def _state(**kw):
    s = kp.fresh_state()
    s.update(kw)
    return s


def t_k22_doctor_and_home_lines():
    owner = "system:lmstudio.service"
    st = _state(verdict="stand-down", rule="conflicting",
                detail="lmstudio-health.timer is active", would="healthy", tick=NOW - 40)
    load = (f"lms load {KEY} --identifier {IDENT} --gpu max --local --yes "
            "--context-length 172032 --parallel 1")
    lines = kp.status_lines(st, role="shared", owner=owner, eligible=True, why="auto: shared",
                            now=NOW, load=load)
    assert lines == [
        "keeper     : stand-down: lmstudio-health.timer is active; would: healthy "
        "(40 s ago; shared, owner system:lmstudio.service)",
        f"keeper load: {load}"], lines
    st = _state(verdict="healthy", rule="ok", detail="x loaded", tick=NOW - 40)
    lines = kp.status_lines(st, role="shared", owner=owner, eligible=True, why="", now=NOW,
                            load="")
    assert lines == ["keeper     : healthy (40 s ago; shared, owner system:lmstudio.service)"], \
        lines
    lines = kp.status_lines(kp.fresh_state(), role="own", owner="igorlm", eligible=False,
                            why='own host: set [lmstudio] keeper = "on" to opt in', now=NOW,
                            load="")
    assert lines == ['keeper     : off — own host: set [lmstudio] keeper = "on" to opt in'], lines
    lines = kp.status_lines(kp.fresh_state(), role="shared", owner=owner, eligible=True, why="",
                            now=NOW, load="lms load x")
    assert lines[0].startswith("keeper     : on, but no keeper runs in the daemon"), lines
    assert "checks every" not in lines[0], "D1: never claimed without a start record"
    st = _state(verdict="stand-down", rule="gpu-busy", detail="the GPU is busy", tick=NOW - 400,
                streak=31)
    lines = kp.status_lines(st, role="shared", owner=owner, eligible=True, why="", now=NOW,
                            load="")
    assert "6 min ago, stale" in lines[0], lines
    assert lines[-1].startswith("  WARN: the keeper has stood down 31 ticks in a row"), lines


def t_k22_view_only_without_a_table_names_no_owner():
    r = lo.role(False, lo.Config(), None)
    lines = lo.doctor_lines(r, lo.Config())
    assert lines and lines[0].startswith("lm studio role: view-only (no owner configured)"), lines
    assert "owner igorlm" not in lines[0], lines
    assert '[lmstudio] owner = "system:<unit>"' in lines[0], lines
    cfg = lo.parse({"owner": "system:lmstudio.service"})
    lines = lo.doctor_lines(lo.role(False, cfg, None), cfg)
    assert lines[0].startswith("lm studio role: view-only (owner system:lmstudio.service)"), \
        lines


# ---- T-K27: the conflicting-unit predicate ---------------------------------------------------
def t_k27_first_active_conflicting_unit():
    answers = {"lmstudio-health.timer": (3, "inactive\n"),
               "lmstudio-model-pin.timer": (0, "active\n")}
    asked = []

    def run(argv):
        asked.append(argv)
        return answers[argv[-1]]
    refs = ("system:lmstudio-health.timer", "user:lmstudio-model-pin.timer")
    assert lo.first_active(refs, run) == "user:lmstudio-model-pin.timer"
    assert asked == [["systemctl", "is-active", "lmstudio-health.timer"],
                     ["systemctl", "--user", "is-active", "lmstudio-model-pin.timer"]], asked
    assert lo.first_active((), run) is None
    assert lo.first_active(("system:x.timer",), lambda argv: (1, "")) is None, \
        "no answer is not active"
    assert lo.unit_active("activating\n") and lo.unit_active("reloading")
    assert not lo.unit_active("failed") and not lo.unit_active("")


def t_external_hold_files():
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "lmstudio-hold")
        assert lo.external_hold((path,)) is None
        open(path, "w").close()
        assert lo.external_hold((path,)) == f"{path} exists (an external hold)"


# ---- the user hold ---------------------------------------------------------------------------
def t_user_hold_rules():
    with tempfile.TemporaryDirectory() as d:
        status, body = kp.user_hold(d, NOW, 3600, "gaming")
        assert status == 200 and "until" in body["text"], (status, body)
        doc = lmstudio_jobs.active_user_hold(d, NOW + 1)
        assert doc["kind"] == lmstudio_jobs.USER_HOLD and doc["until"] == NOW + 3600, doc
        assert lmstudio_jobs.hold_text(doc).startswith("LM Studio is held by the user (gaming)")
        assert lmstudio_jobs.active_hold(d, NOW + 1) is None, "the job hold file is not touched"
        assert kp.user_hold(d, NOW, 600, "")[0] == 200, "a user hold may be renewed"
        lines = lmstudio_jobs.hold_doctor_lines(d, NOW + 1)
        assert lines and "HELD by the user" in lines[0], lines
        assert kp.user_release(d)[0] == 200 and lmstudio_jobs.active_user_hold(d, NOW) is None
        assert "no user hold" in kp.user_release(d)[1]["text"]
        for bad in (0, -5, kp.USER_HOLD_MAX_S + 1, "3600", None, True):
            assert kp.user_hold(d, NOW, bad, "")[0] == 400, bad
        assert kp.user_hold(d, NOW, 60, "x" * 500)[0] == 400


def t_a_job_hold_and_the_user_hold_never_erase_each_other():
    """M4 of the Phase 3 gate: a management job or bench session writes and removes the job
    hold file; the user's hold is its own file, so it survives the job, and the reverse."""
    with tempfile.TemporaryDirectory() as d:
        kp.user_hold(d, NOW, 3600, "gaming")
        lmstudio_jobs.write_hold(d, "updating LM Studio", "mgmt-1", NOW + 600)
        lmstudio_jobs.release_hold(d, "mgmt-1")                    # the job ends
        assert lmstudio_jobs.active_user_hold(d, NOW + 1) is not None, "the user hold survives"
        lmstudio_jobs.write_hold(d, "updating LM Studio", "mgmt-2", NOW + 600)
        kp.user_release(d)
        assert lmstudio_jobs.active_hold(d, NOW) is not None, "release never drops a job's hold"
        lines = lmstudio_jobs.hold_doctor_lines(d, NOW)
        assert len(lines) == 1 and "HELD by IgorLM" in lines[0], lines


def t_cli_duration_parsing():
    assert lmstudio_cli is not None, "igorlm/lmstudio_cli.py"
    parse = lmstudio_cli.parse_duration
    assert parse("90m") == 5400 and parse("2h") == 7200 and parse("45s") == 45
    assert parse("1h30m") == 5400 and parse("600") == 600
    for bad in ("", "h", "1x", "-5m", "1.5h"):
        try:
            parse(bad)
            raise AssertionError(bad)
        except ValueError:
            pass


def t_cli_role_dry_check():
    """`igorlmctl lmstudio role --url URL`: the role a URL would get, read-only (IT-K2's
    dry hand-off check), run as the CLI runs it (system python, its own process)."""
    ot.write_cfg(ot.SYSTEM_OWNER, url="http://172.17.0.1:1234")
    try:
        env = dict(os.environ)
        env.pop("IGORLM_LMSTUDIO", None)

        def run(*args):
            return subprocess.run([*CLI_PY, CLI, *args],
                                  cwd=ROOT, env=env, capture_output=True, text=True, timeout=60)
        r = run("role", "--url", "http://127.0.0.1:1234")
        assert r.returncode == 0, r.stderr
        owner = "system:lmstudio.service"
        if not ot.REAL_UNIT_HOST():
            # The CLI is a process of its own, so it sees this system as it is: one without
            # systemd (Windows). It refuses the unit owner by name, fails safe, and says what
            # to write instead; with that owner the rest reads as on Linux.
            owner = "external"
            assert r.stdout.startswith("lm studio role: shared (owner external)"), r.stdout
            assert 'owner = "system:lmstudio.service" names a systemd unit, and this system ' \
                'has no systemd: write owner = "external"' in r.stdout, r.stdout
            assert "keeper: off (the [lmstudio] table in backends.toml is invalid" in r.stdout
            ot.write_cfg('owner = "external"', url="http://172.17.0.1:1234")
            r = run("role", "--url", "http://127.0.0.1:1234")
            assert r.returncode == 0, r.stderr
        assert r.stdout.startswith(f"lm studio role: shared (owner {owner})"), r.stdout
        assert "keeper: on (auto: a shared host)" in r.stdout, r.stdout
        r = run("role")
        assert r.stdout.startswith(f"lm studio role: view-only (owner {owner})"), r.stdout
        r = run("nonsense")
        assert r.returncode == 2, (r.returncode, r.stdout, r.stderr)
    finally:
        ot.write_cfg()


def t_cli_says_igorlm_is_not_answering():
    """H1 of the Phase 3 gate: with no daemon (IGORLM_DAEMON_PORT is a closed port here) the
    client verbs exit 1 naming the address, never a traceback."""
    env = dict(os.environ, IGORLM_DAEMON_PORT=str(ot._closed_port()))
    for args in (("hold", "--for", "1m"), ("release",), ("keeper",), ("keeper", "--now")):
        r = subprocess.run([*CLI_PY, CLI, *args], cwd=ROOT,
                           env=env, capture_output=True, text=True, timeout=60)
        assert r.returncode == 1, (args, r.returncode, r.stderr)
        assert "IgorLM is not answering" in r.stderr and "127.0.0.1:" in r.stderr, \
            (args, r.stderr)
        assert "Traceback" not in r.stderr, r.stderr
    r = subprocess.run([*CLI_PY, CLI, "hold", "--for", "1x"],
                       cwd=ROOT, env=env, capture_output=True, text=True, timeout=60)
    assert r.returncode == 2 and "not a duration" in r.stderr, (r.returncode, r.stderr)


# ---- RT-K6: an own host with keeper = "auto" runs no keeper ----------------------------------
def rt_k6_auto_on_an_own_host_starts_no_keeper():
    with ot.host(None) as _h, server_stub(_detected_owner=lambda: None):
        assert server._lmstudio_role().name == lo.OWN
        assert server._keeper_wanted() is False
        assert server._start_keeper() is False
        assert not any(t.name == kp.THREAD_NAME for t in threading.enumerate())
        assert server._keeper_doctor_lines() == [], "nothing printed: as before"
        assert server._keeper_home() is None
    with ot.host('keeper = "on"') as _h, server_stub(_detected_owner=lambda: None):
        assert server._lmstudio_role().name == lo.OWN
        assert server._keeper_wanted() is True, "the laptop opts in"
    with ot.host(ot.SYSTEM_OWNER) as _h:
        assert server._keeper_wanted() is True, "auto: on for a shared host"
    with ot.host(ot.SYSTEM_OWNER + '\nkeeper = "off"') as _h:
        assert server._keeper_wanted() is False
    with ot.host('keeper = "sometimes"') as _h:            # an invalid table: shared, no keeper
        assert server._lmstudio_role().name == lo.SHARED
        assert server._keeper_wanted() is False
        assert "invalid" in server._keeper_doctor_lines()[0]


# ---- bug_keeper_status_silent_own_host: the explicit status route always says something -----
# No double: no process runs the temp install, so nothing is detected (as in t_k23), and the
# view-only staging only drops IGORLM_LMSTUDIO from the URLs this host would serve.
VIEW_ONLY_URL = "http://172.17.0.1:1234"


@contextlib.contextmanager
def _own_host_without_a_table():
    """An own host (loopback engine) with no [lmstudio] table; asserts the staged role."""
    with ot.host(None):
        assert server._lmstudio_role().name == lo.OWN, "staging: an own host"
        yield


@contextlib.contextmanager
def _view_only_host_without_a_table():
    """A view-only host (no engine URL names this machine) with no [lmstudio] table."""
    with ot.host(None, url=VIEW_ONLY_URL), ot.env(IGORLM_LMSTUDIO=None):
        assert server._lmstudio_role().name == lo.VIEW_ONLY, "staging: a view-only host"
        yield


def rt_s1_the_keeper_status_route_speaks_on_an_own_host():
    """RT-S1 (FR-1, FR-3): `igorlmctl lmstudio keeper`'s GET body names the off state, in
    keeper.eligible's own wording, where doctor and Home stay quiet."""
    with _own_host_without_a_table():
        status = server._keeper_status()
        why = kp.eligible(lo.OWN, "auto", ())[1]
        assert status["lines"] == [f"{kp.LABEL} off — {why}"], status
        assert status["lines"] == \
            ['keeper     : off — own host: set [lmstudio] keeper = "on" to opt in'], status
        assert status["running"] is False, status


def rt_s2_the_keeper_status_route_speaks_on_a_view_only_host():
    """RT-S2 (FR-2, EC-1): the same on a view-only host without a table."""
    with _view_only_host_without_a_table():
        lines = server._keeper_status()["lines"]
        assert lines and lines[0].startswith("keeper     : off — view-only:"), lines


def rt_s3_doctor_and_home_stay_quiet_without_a_table():
    """RT-S3 (NFR-1, OD-1 (a)): the passive surfaces keep the quiet rule in both stagings."""
    for staging in (_own_host_without_a_table, _view_only_host_without_a_table):
        with staging():
            assert server._keeper_doctor_lines() == [], staging.__name__
            assert server._keeper_home() is None, staging.__name__


# ---- TM-K9: the driver over the real ports (FakeLms, _url_ok stub, fake clock: approved) -----
class Clock:
    def __init__(self, t=NOW):
        self.t = t

    def __call__(self):
        return self.t


class RestReader:
    """TM-K12's REST reader on the keeper's Ports (APPROVED 2026-11-30, the handshake/REST
    part): it answers the fixture /api/v1/models documents in turn (the last repeats; None is
    a failed read) and counts its calls, in place of server._keeper_rest_doc's GET."""

    def __init__(self, docs):
        self.docs, self.calls = list(docs), 0

    def __call__(self):
        doc = self.docs[min(self.calls, len(self.docs) - 1)]
        self.calls += 1
        return doc


def models_doc(rows):
    """The /api/v1/models document LM Studio answers for these `lms ps` rows: one model per
    instance, its id the identifier, with no device marker (REST has none: A.11 Q5)."""
    return {"models": [{"type": r.get("type", "llm"), "key": r.get("modelKey"),
                        "loaded_instances": [{"id": r["identifier"], "config": {
                            "context_length": r.get("contextLength"),
                            **({"parallel": r["parallel"]} if "parallel" in r else {})}}]}
                       for r in rows]}


@contextlib.contextmanager
def keeper_host(table=ot.SYSTEM_OWNER, ps=None, api=True, load_rc=0, load_block=False,
                rest=None, loads=None):
    """A shared host (`table`), a keyed engine, FakeLms answering `ps` per call, the API stub,
    a launcher recorder answering ActiveState "active", and a Driver on a fake clock.
    `load_block` (RTM-B1, APPROVED 2026-11-27): the fake's `load` waits until fake.release(),
    so a test can read the keeper's state file while `lms load` runs. `rest` (TM-K12's REST
    reader, APPROVED 2026-11-30): the /api/v1/models documents a shared-role tick reads
    (FR-K36); by default one that lists what the first `ps` answer lists, so a TM-K9 test's
    tick sees through REST what its first `lms ps` used to show (that `lms ps` answer now
    goes to the action-time confirm under the GPU lock). `loads`: FakeLms's own per-call
    `load` answers (its existing scenario list), in place of the one `load_rc` answer."""
    rec = ot.Recorder(lambda argv: (0, "active\n"))
    reader = RestReader(rest if rest is not None else [models_doc((ps or [[]])[0] or [])])
    with ot.host(table, alive=True) as (_inst, _pid):
        ot.write_cfg(table, extra_engine=KEYED)
        server._autoload_last["stale"] = True          # re-read [engine.local] (its keys)
        with fake_lms({"ps": ps or [[]],
                       "load": loads or [{"rc": load_rc, "out": "loaded",
                                          "block": load_block}]}) as fake, \
                server_stub(LMS_BIN=fake.exe, _url_ok=lambda url, timeout=3: api,
                            _launcher_cmd=rec._launch, _orphan_engines=lambda: [],
                            VRAM_RELEASE_S=0):
            journal = []
            clock = Clock()
            driver = kp.Driver(server._keeper_ports()._replace(clock=clock, log=journal.append,
                                                               rest_doc=reader))
            try:
                yield driver, fake, rec, journal, clock
            finally:
                server._chat_hold.update(until=0.0, why="")
                server._set_stack_state("unknown", "")
                server._autoload_last["stale"] = True  # the next reader sees host()'s config


def _row(ctx=8192):
    return {"type": "llm", "identifier": IDENT, "modelKey": KEY, "deviceIdentifier": None,
            "status": "idle", "contextLength": ctx, "parallel": 1}


def _keyed_argv(ctx, par):
    return (["load", KEY, "--identifier", IDENT, "--gpu", "max"]
            + (["--local"] if catalog.LMS_CAPS.get("local_flag") is True else [])
            + ["--yes", "--context-length", str(ctx), "--parallel", str(par)])


def tm_k9_api_down_runs_nothing_over_ten_ticks():
    with keeper_host(api=False) as (driver, fake, rec, journal, clock):
        for _ in range(10):
            d = driver.tick()
            clock.t += 60
        assert d.rule == "api-down", d
        assert fake.argv() == [] and rec.launcher == [], (fake.argv(), rec.launcher)
        assert len(journal) == 1, journal                      # EC-K2: one line, not ten


def tm_k9_absent_loads_once_through_the_healers_path():
    # FR-K36: the shared host's ticks read REST (absent, then loaded)
    with keeper_host(ps=[[], [], [_row()]], rest=[models_doc([]), models_doc([_row()])]) as \
            (driver, fake, rec, journal, clock):
        ctx, par = server._chat_load_settings()
        d = driver.tick()
        assert d.verdict == kp.LOAD and "loaded" in d.detail, d
        assert fake.loads() == [_keyed_argv(ctx, par)], fake.loads()
        assert all("show" in a for a in rec.launcher), rec.launcher     # read-only systemctl
        assert ot.forbidden(rec) == []
        clock.t += 60
        assert driver.tick().verdict == kp.HEALTHY
        state = kp.read_state(os.path.join(server.LEDGER_DIR, kp.STATE_FILE))
        assert len(state["loads"]) == 1 and state["load"].startswith(f"lms load {KEY}"), state
        # a stack resolution running: the tick stands down, runs no lms
        before = len(fake.argv())
        gate = threading.Event()
        busy = threading.Thread(target=gate.wait, name="test-stack", daemon=True)
        busy.start()
        saved = server._stack_thread
        server._stack_thread = busy
        try:
            clock.t += 60
            assert driver.tick().rule == "resolving"
        finally:
            server._stack_thread = saved
            gate.set()
        assert len(fake.argv()) == before
        assert any("keeper -> load" in line for line in journal), journal


def tm_k9_a_keeper_load_publishes_nothing_to_the_resolver():
    """C1 of the Phase 3 gate: a keeper load (success and failure) leaves the resolver's
    _stack_state exactly as it was, so its waiters, the busy rule and doctor's fix line never
    read a load that is not the resolver's."""
    for rc, ps in ((0, [[], [], [_row()]]), (1, [[]])):
        with keeper_host(ps=ps, load_rc=rc) as (driver, fake, rec, journal, clock):
            server._set_stack_state("ready", "chat stack healthy")
            before = dict(server._stack_state)
            d = driver.tick()
            assert d.verdict == kp.LOAD and len(fake.loads()) == 1, d
            assert dict(server._stack_state) == before, (rc, dict(server._stack_state))
            if rc:
                assert "chat load failed (rc=1)" in d.detail, d


def tm_k9_a_stale_now_never_passes_the_cap_later():
    """M1: --now lasts one tick; one that met a healthy tick does not let a load through the
    hourly cap later."""
    with keeper_host(ps=[[_row()], [_row()], []],
                     rest=[models_doc([_row()]), models_doc([_row()]), models_doc([])]) as \
            (driver, fake, rec, journal, clock):
        driver.run_now()
        assert driver.tick().verdict == kp.HEALTHY
        path = os.path.join(server.LEDGER_DIR, kp.STATE_FILE)
        state = kp.read_state(path)
        state["loads"] = [clock.t - 30, clock.t - 20, clock.t - 10]
        kp.save_state(path, state)
        driver._state = None                                     # as after a restart
        clock.t += 60
        assert driver.tick().verdict == kp.HEALTHY
        clock.t += 60
        assert driver.tick().verdict == kp.FAULT and fake.loads() == []


def tm_k9_the_cap_holds_when_the_state_file_cannot_be_written():
    """M2: with the state file unwritable the attempts and the backoff this process counted
    still hold, and the failed save is journaled once."""
    with keeper_host(ps=[[]], load_rc=1) as (driver, fake, rec, journal, clock):
        blocker = os.path.join(server.LEDGER_DIR, "not-a-dir")
        open(blocker, "w").close()
        bad = driver.ports._replace(state_path=lambda: os.path.join(blocker, kp.STATE_FILE))
        driver.ports = bad
        assert driver.tick().verdict == kp.LOAD
        for _ in range(3):                                       # inside the 60 s backoff
            clock.t += 15
            assert driver.tick().verdict == kp.BACKOFF
        assert len(fake.loads()) == 1, fake.loads()
        assert sum("keeper state not saved" in line for line in journal) == 1, journal


def tm_k9_drift_reloads_the_owned_identifier():
    """bug_free_until_needed_unloads_shared_chat (Fix 3), then feature_shared_lmstudio_keeper
    Phase 6 (FR-K30, which replaces that fix's Skip): on this shared host the chat model is
    protected (other callers use it), so drift is the pure `protected-drift` stand-down, decided
    before the GPU lock: no `lms unload`, no `lms load`, no "reloading" record written (L2/L9),
    no attempt spent (L7). An open maintenance window changes nothing here (OD-K15). The name
    is kept from when this host reloaded."""
    with keeper_host(ps=[[_row(ctx=4096)]]) as (driver, fake, rec, journal, clock):
        ctx, _par = server._chat_load_settings()
        assert ctx != 4096
        d = driver.tick()
        assert (d.verdict, d.rule) == (kp.STAND_DOWN, "protected-drift"), d
        assert IDENT in d.detail and "igorlmctl lmstudio window" in d.detail, d
        cmds = [a for a in fake.argv() if a[:1] in (["unload"], ["load"])]
        assert cmds == [], cmds
        state = kp.read_state(os.path.join(server.LEDGER_DIR, kp.STATE_FILE))
        assert "started" not in state, "no loading/reloading record was ever written"
        assert state["loads"] == [] and state["failures"] == 0, state     # L7: no attempt
        assert not any("reload" in line for line in journal), journal
        lmstudio_jobs.open_window(server.LEDGER_DIR, clock.t, 3600, "maintainer OK")
        clock.t += 60
        assert driver.tick().rule == "protected-drift", "a window never lets the keeper unload"
        assert [a for a in fake.argv() if a[:1] in (["unload"], ["load"])] == []
        lines = server._keeper_doctor_lines()
        assert any(line.strip().startswith("WARN:") and "protected" in line for line in lines), \
            lines


def tm_k9_drift_of_an_unprotected_identifier_reloads():
    """L8 of 2509c9e's gate: end-to-end reload coverage, on an own host that opted in
    (keeper = "on") where nothing protects the chat model: drift unloads and reloads it at the
    healer's context through the real ports (the TM-K9 doubles, and TM-K1's role stub)."""
    with keeper_host(table='keeper = "on"', ps=[[_row(ctx=4096)], [_row()]]) as \
            (driver, fake, rec, journal, clock), server_stub(_detected_owner=lambda: None):
        assert server._lmstudio_role().name == lo.OWN
        ctx, par = server._chat_load_settings()
        assert ctx != 4096
        d = driver.tick()
        assert d.verdict == kp.RELOAD and "reloaded" in d.detail, d
        cmds = [a for a in fake.argv() if a[:1] in (["unload"], ["load"])]
        assert cmds == [["unload", IDENT], _keyed_argv(ctx, par)], cmds
        state = kp.read_state(os.path.join(server.LEDGER_DIR, kp.STATE_FILE))
        assert len(state["loads"]) == 1, state


def t_k38_protected_drift_is_report_only():
    """T-K38 (FR-K30, EC-K19): drift on a protected identifier stands down `protected-drift`
    (never RELOAD), before the backoff and the cap so the reason is the protection; absent
    and protected is still LOAD (a load is not an unload); drift and not protected is RELOAD,
    as before. The detail never says "unload" (a monitor greps for it), and doctor WARNs."""
    prot = target()._replace(protected=True)
    d = kp.decide(facts(target=prot, verdict=drift()))
    assert (d.verdict, d.rule) == (kp.STAND_DOWN, "protected-drift"), d
    assert IDENT in d.detail and "context 98304, not 172032" in d.detail, d
    assert "maintenance window" in d.detail and "igorlmctl lmstudio window" in d.detail, d
    assert "unload" not in d.detail, d
    assert kp.decide(facts(target=prot, verdict=drift(), backoff_until=NOW + 60)).rule == \
        "protected-drift"
    assert kp.decide(facts(target=prot, verdict=drift(), loads=(NOW - 1,) * 3)).rule == \
        "protected-drift"
    assert kp.decide(facts(target=prot, verdict=absent())).verdict == kp.LOAD
    assert kp.decide(facts(target=prot)).verdict == kp.HEALTHY
    assert kp.decide(facts(verdict=drift())).rule == "reload", "not protected: unchanged"
    assert target().protected is False, "a Target protects nothing by default (NFR-K9)"
    held = kp.decide(facts(target=prot, verdict=drift(), conflicting="system:a.timer"))
    assert held.rule == "conflicting" and held.would.startswith("stand-down"), held
    state, _line = kp.record(kp.fresh_state(), d, NOW, "shared", OWNER, LOAD_TEXT)
    lines = kp.status_lines(state, role="shared", owner=OWNER, eligible=True, why="", now=NOW,
                            load=LOAD_TEXT, alive=True)
    warn = [line for line in lines if line.strip().startswith("WARN:")]
    assert warn and "protected" in warn[0] and "unload" not in warn[0], lines


def t_k40_the_window_verbs_through_the_settings_route():
    """T-K40's route half (FR-K31): the keeper route opens, shows and closes the window as it
    does the user hold; the limits answer 400; opening and closing are journaled; the window
    starts and stops nothing (no lms: none is reachable here). Real files in a temp state dir."""
    with ot.host(None) as _h:
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            status, body = server._keeper_act({"action": "window", "seconds": 7200,
                                               "reason": "maintainer OK"})
        assert status == 200 and "maintenance window" in body["text"], (status, body)
        assert lmstudio_jobs.active_window(server.LEDGER_DIR, time.time()) is not None
        assert "maintainer OK" in (server._keeper_status().get("window") or ""), \
            server._keeper_status()
        for bad in ({"seconds": 13 * 3600, "reason": "x"}, {"seconds": 3600, "reason": ""},
                    {"seconds": 3600}, {"seconds": 3600, "reason": "x",
                                        "at": time.time() + 25 * 3600},
                    {"seconds": 10 ** 400, "reason": "x"},                # coordinator M-1
                    {"seconds": 3600, "reason": "x", "at": 10 ** 400}):
            status, body = server._keeper_act({"action": "window", **bad})
            assert status == 400 and body.get("error"), (bad, status, body)
        with contextlib.redirect_stderr(err):
            status, body = server._keeper_act({"action": "window-close"})
        assert status == 200 and lmstudio_jobs.read_window(server.LEDGER_DIR) is None, body
        assert server._keeper_status().get("window") is None
        assert server._keeper_act({"action": "window-close"})[0] == 200, "closing none is fine"
        lines = err.getvalue().splitlines()
        assert len(lines) == 2 and lines[0].startswith("igorlm: maintenance window opened"), \
            lines
        assert lines[1].startswith("igorlm: maintenance window closed"), lines


def t_cli_window_parsing_and_usage():
    """`igorlmctl lmstudio window`: --at HH:MM is the next such local time (today, or
    tomorrow once it has passed); a missing reason, --at without --for and a bad clock time
    are usage errors (2); with no daemon the verbs exit 1 naming the address."""
    at = lmstudio_cli.at_epoch
    base = time.mktime((2027, 3, 10, 14, 30, 20, 0, 0, -1))
    assert at("15:00", base) == time.mktime((2027, 3, 10, 15, 0, 0, 0, 0, -1))
    assert at("14:30", base) == time.mktime((2027, 3, 10, 14, 30, 0, 0, 0, -1)), \
        "the current minute is now, not tomorrow"
    assert at("09:00", base) == time.mktime((2027, 3, 11, 9, 0, 0, 0, 0, -1))
    for bad in ("25:00", "9", "12:60", "ab:cd", ""):
        try:
            at(bad, base)
            raise AssertionError(bad)
        except ValueError:
            pass
    env = dict(os.environ, IGORLM_DAEMON_PORT=str(ot._closed_port()))

    def run(*args):
        return subprocess.run([*CLI_PY, CLI, "window", *args], cwd=ROOT, env=env,
                              capture_output=True, text=True, timeout=60)
    for args in (("--for", "2h"), ("--for", "2h", "--reason", " "), ("--at", "10:00"),
                 ("--for", "2h", "--at", "25:00", "--reason", "x"), ("--for", "1x", "--reason",
                                                                       "x"),
                 ("--close", "--for", "2h", "--reason", "x")):
        r = run(*args)
        assert r.returncode == 2, (args, r.returncode, r.stderr)
    for args in ((), ("--close",), ("--for", "2h", "--reason", "bench"),
                 ("--for", "2h", "--at", "10:00", "--reason", "bench")):
        r = run(*args)
        assert r.returncode == 1 and "IgorLM is not answering" in r.stderr, (args, r.stderr)
        assert "Traceback" not in r.stderr, r.stderr


def tm_k9_a_load_port_that_raises_counts_as_a_failed_attempt():
    """M3 of the Phase 3 gate. APPROVED TEST DOUBLE (user, 2026-11-26): the TM-K9 extension
    "raising load port", a keeper load port that raises instead of returning (ok, detail).
    The tick must not crash; the attempt counts toward the persisted 3-loads-per-hour cap and
    the backoff advances 1 -> 2 -> 5 min; past the cap the verdict is fault and the port is
    not called again. No real lms load runs (FakeLms records none)."""
    with keeper_host(ps=[[]]) as (driver, fake, rec, journal, clock):
        calls = []

        def raising_load(reload, recheck):    # the APPROVED TM-K9 raising-load-port extension
            calls.append(reload)
            raise RuntimeError("lms load crashed")
        raiser = kp.Driver(driver.ports._replace(load=raising_load))
        path = os.path.join(server.LEDGER_DIR, kp.STATE_FILE)
        stamps = []
        for n, wait in enumerate(kp.BACKOFF_S[:kp.MAX_LOADS_PER_HOUR], start=1):
            d = raiser.tick()                              # never raises
            assert d.verdict == kp.LOAD, d
            assert "RuntimeError: lms load crashed" in d.detail and "failed" in d.detail, d
            stamps.append(clock.t)
            state = kp.read_state(path)
            assert state["failures"] == n and state["loads"] == stamps, state
            assert state["backoff_until"] == clock.t + wait, (state, wait)
            clock.t += 1
            assert raiser.tick().verdict == kp.BACKOFF, "the backoff holds the next try"
            clock.t = state["backoff_until"] + 1
        d = raiser.tick()
        assert d.verdict == kp.FAULT and d.rule == "cap", d
        assert len(calls) == kp.MAX_LOADS_PER_HOUR, calls
        assert fake.loads() == [], fake.loads()
        assert any("keeper -> load" in line and "lms load crashed" in line for line in journal)


def tm_k9_a_failed_load_backs_off_and_now_lets_one_through():
    with keeper_host(ps=[[]], load_rc=1) as (driver, fake, rec, journal, clock):
        d = driver.tick()
        assert d.verdict == kp.LOAD and "failed" in d.detail, d
        clock.t += 30
        assert driver.tick().verdict == kp.BACKOFF
        assert len(fake.loads()) == 1
        driver.run_now()                                       # igorlmctl lmstudio keeper --now
        assert driver.tick().verdict == kp.LOAD and len(fake.loads()) == 2
        assert driver.tick().verdict == kp.BACKOFF, "--now lets ONE attempt through"


def tm_k9_the_hold_is_rechecked_under_the_lock_before_lms_load():
    """The keeper's load port runs the driver's recheck INSIDE the GPU placement lock, right
    before `lms load`: a hold written while the keeper waited for the lock skips the load. The
    recheck is the production argument of server._keeper_load (no double)."""
    with keeper_host(ps=[[]]) as (driver, fake, rec, journal, clock):
        inside = []

        def recheck():
            inside.append(server._gpu_thread_lock.locked())
            kp.user_hold(server.LEDGER_DIR, time.time(), 600, "gaming")
            driver.recheck()
        try:
            server._keeper_load(False, recheck)
            raise AssertionError("the hold must skip the load")
        except kp.Skip as e:
            assert "held by the user" in str(e), e
        finally:
            kp.user_release(server.LEDGER_DIR)
        assert inside == [True] and fake.loads() == [], (inside, fake.loads())
        assert server._gpu_thread_lock.locked() is False, "the lock is released on a skip"


def tm_k9_the_gpu_hold_off_is_a_stand_down_not_an_attempt():
    """After an out-of-memory chat load the healer holds loads off (FR-B4); a keeper load then
    would fail at once and spend one of the hour's attempts, so the keeper stands down."""
    with keeper_host(ps=[[]]) as (driver, fake, rec, journal, clock):
        server._chat_hold.update(until=time.monotonic() + 60, why="chat load ran out of GPU "
                                                                 "memory")
        d = driver.tick()
        assert d.rule == "held" and "ran out of GPU memory" in d.detail, d
        assert fake.loads() == []
        state = kp.read_state(os.path.join(server.LEDGER_DIR, kp.STATE_FILE))
        assert state["loads"] == [] and state["failures"] == 0, state


def tm_k9_freed_marker_wiring():
    """T-K20's wiring: Free until needed writes the marker, the keeper stands down while the
    model is absent, and the call-driven healer's successful load clears it."""
    # FR-K36: the tick's verdict is REST's (absent), so it takes no `lms ps` answer
    with keeper_host(ps=[[_row()], [], [], [_row()]], rest=[models_doc([])]) as \
            (driver, fake, rec, journal, clock):
        status, body = server._POWER.unload()
        assert status == 200 and kp.is_freed(server.LEDGER_DIR), body
        assert driver.tick().rule == "freed"
        assert fake.loads() == []
        assert server._chat_step() is True, dict(server._stack_state)   # the healer's step 3
        assert kp.is_freed(server.LEDGER_DIR) is False


def t_a_bench_session_does_not_begin_under_the_user_hold():
    """Gate round 2, L1: bench begin's hold fact includes the user's hold, and its refusal
    names it (a session would load a model the user hold says IgorLM will not load)."""
    import types
    from igorlm import bench_session
    with tempfile.TemporaryDirectory() as d:
        kp.user_hold(d, NOW, 600, "gaming")
        doc = lmstudio_jobs.active_user_hold(d, NOW)
        why = bench_session._hold_problem(types.SimpleNamespace(hold=doc))
        assert why.startswith("LM Studio is held by the user (gaming)"), why
        assert "igorlmctl lmstudio release" in why, why
    with ot.host(None) as _h:
        kp.user_hold(server.LEDGER_DIR, time.time(), 600, "gaming")
        try:                       # the daemon's begin facts, its real `lms ps` reader (refuses:
            facts = server._bench_facts("no-such-entry", server._lms_rows)   # no lms here)
            assert facts.hold and facts.hold["kind"] == lmstudio_jobs.USER_HOLD, facts.hold
        finally:
            kp.user_release(server.LEDGER_DIR)


def t_a_user_hold_reads_as_the_users_not_as_an_update():
    """Gate round 2, M1: with LM Studio down under the user's hold the launch plan's text is
    the hold's own sentence, never "being updated by IgorLM"."""
    from igorlm import lmstudio
    text = "LM Studio is held by the user (gaming) until 21:30"
    assert lmstudio.held_text(text) == text
    assert lmstudio.held_text("updating LM Studio").startswith("LM Studio is being updated")
    with ot.host(None) as _h, server_stub(_detected_owner=lambda: None):
        kp.user_hold(server.LEDGER_DIR, time.time(), 600, "gaming")
        try:
            preview = server._launch_preview()
            assert preview["plan"] == "held", preview
            assert preview["detail"].startswith("LM Studio is held by the user (gaming)"), preview
        finally:
            kp.user_release(server.LEDGER_DIR)


def tm_k10_a_call_under_a_user_hold_fails_loud_with_the_hold_text():
    with keeper_host(ps=[[]]) as (driver, fake, rec, journal, clock):
        kp.user_hold(server.LEDGER_DIR, time.time(), 600, "gaming")
        try:
            assert server._chat_load_applies() is False
            assert server._resolve_stack_steps(False) == "failed"
            st = dict(server._stack_state)
            assert "held by the user (gaming)" in st["detail"] and st["cause"], st
            failure = server._heal_failure()
            assert isinstance(failure, server.StackDown) and "held by the user" in str(failure)
            assert fake.loads() == []
            assert driver.tick().rule == "held"
        finally:
            kp.user_release(server.LEDGER_DIR)


def t_keeper_lines_on_a_shared_host_after_a_tick():
    with keeper_host(ps=[[_row()]]) as (driver, fake, rec, journal, clock):
        ctx, par = server._chat_load_settings()
        driver.tick()
        lines = server._keeper_doctor_lines()
        assert lines[0].startswith("keeper     : healthy ("), lines
        assert lines[1] == "keeper load: lms " + " ".join(_keyed_argv(ctx, par)), lines
        assert server._keeper_home() == {"lines": lines}


# ---- T-K23's wiring half: setup's owner facts from the real server functions (Phase 5) ------
def t_k23_setup_owner_facts_over_the_real_config_and_state_file():
    """server._setup_owner_facts() over a temp backends.toml and the keeper's real state file,
    judged by the real S17/S18, and carried into facts["setup"] by the Panel's owner port.
    No double: no LM Studio process runs the temp install, so nothing is detected, and neither
    table names a unit, so no systemctl runs."""
    judge = {c.id: c.judge for c in setup_check.CHECKS}

    def statuses(fact):
        facts = {"setup": {"owner": fact}}
        return judge["S17"](facts).status, judge["S18"](facts).status

    with ot.host(None) as _h:
        fact = server._setup_owner_facts()
        assert (fact["role"], fact["configured"], fact["owner_state"]) == (lo.OWN, False, None)
        assert fact["keeper"]["eligible"] is False and fact["detected"] is None, fact
        assert statuses(fact) == ("n/a", "n/a"), "an own host without a table: as before"
    with ot.host('owner = "external"') as _h:
        fact = server._setup_owner_facts()
        assert (fact["role"], fact["owner"], fact["owner_state"]) == \
            (lo.SHARED, lo.OWNER_EXTERNAL, None), fact
        assert fact["keeper"]["eligible"] is True and fact["keeper"]["verdict"] is None, fact
        assert statuses(fact) == ("ok", "unknown"), "the keeper has not ticked yet"
        kp.save_state(server._keeper_state_path(), dict(
            kp.fresh_state(), verdict=kp.HEALTHY, rule="ok", detail="x is loaded",
            tick=time.time(), since=time.time()))
        fact = server._setup_owner_facts()
        assert fact["keeper"]["verdict"] == kp.HEALTHY and statuses(fact) == ("ok", "ok"), fact
        model_select.clear_discovery()
        panel = catalog_panel.Panel(setup_facts.gated_runner(None, lambda: False),
                                    lambda: False, state_dir=lambda: server.LEDGER_DIR,
                                    owner=server._setup_owner_facts)
        carried = panel.facts()["setup"]
        assert carried["owner"]["role"] == lo.SHARED, carried["owner"]
        assert "interfaces" in carried, "S8's interface facts ride along"
    no_port = catalog_panel.Panel(setup_facts.gated_runner(None, lambda: False), lambda: False)
    assert no_port.facts()["setup"]["owner"] is None, "no port: S17/S18 say not read"


# ---- bug_cli_help_keeper_tick_lows BUG B: the loading record --------------------------------
OWNER = "system:lmstudio.service"
LOAD_TEXT = f"lms load {KEY} --identifier {IDENT}"


def _healthy_before():
    """The state file after a healthy tick a minute ago, with an older attempt in the hour."""
    return dict(kp.fresh_state(), verdict=kp.HEALTHY, rule="ok", detail="", tick=NOW - 60,
                since=NOW - 3600, loads=[NOW - 1200], backoff_until=0.0, failures=0, streak=0,
                role="shared", owner=OWNER, load=LOAD_TEXT)


def _hhmmss(epoch):
    return time.strftime("%H:%M:%S", time.localtime(epoch))


def rt_b1_the_loading_record_and_the_result_after_it():
    """FR-5: loading() is pure, writes verdict loading, rule, detail, started == tick == now,
    and keeps the attempts, backoff, failures and streak; record() over it gives the result."""
    before = _healthy_before()
    f = facts(verdict=absent())
    d = kp.decide(f)
    assert d.verdict == kp.LOAD, d
    st = kp.loading(before, d, f, NOW)
    assert st["verdict"] == kp.LOADING == "loading" and st["rule"] == "load", st
    assert st["started"] == st["tick"] == NOW, st
    assert st["detail"] == f"loading {IDENT} (context 172032, parallel 1)", st["detail"]
    for key in ("loads", "backoff_until", "failures", "streak"):
        assert st[key] == before[key], (key, st[key], before[key])
    assert before["verdict"] == kp.HEALTHY and "started" not in before, "the input is untouched"
    assert kp._valid(st), "an older reader's validity check still accepts it"
    fr = facts(verdict=drift())
    dr = kp.decide(fr)
    assert dr.verdict == kp.RELOAD, dr
    sr = kp.loading(before, dr, fr, NOW)
    assert sr["rule"] == "reload" and sr["detail"] == \
        f"reloading {IDENT} (context 172032, parallel 1)", sr      # EC-9
    done = d._replace(detail=f"loaded {IDENT} (context 172032, parallel 1)")
    got, line = kp.record(st, done, NOW, "shared", OWNER, LOAD_TEXT)
    today, today_line = kp.record(before, done, NOW, "shared", OWNER, LOAD_TEXT)
    assert got["verdict"] == kp.LOAD and got["since"] == NOW, got
    assert {k: v for k, v in got.items() if k != "started"} == today, (got, today)
    assert line == today_line, (line, today_line)


def rt_b2_status_lines_say_loading_since():
    """FR-6: doctor, Home and the CLI say the load is running, since when, and call it stale
    after STALE_TICKS ticks (EC-7k: the daemon died during the load)."""
    f = facts(verdict=absent())
    st = kp.loading(_healthy_before(), kp.decide(f), f, NOW)
    lines = kp.status_lines(st, role="shared", owner=OWNER, eligible=True, why="", now=NOW + 6,
                            load=LOAD_TEXT)
    assert lines == [f"keeper     : loading {IDENT} (context 172032, parallel 1) since "
                     f"{_hhmmss(NOW)} (6 s; shared, owner {OWNER})",
                     f"keeper load: {LOAD_TEXT}"], lines
    stale = kp.status_lines(st, role="shared", owner=OWNER, eligible=True, why="",
                            now=NOW + 200, load=LOAD_TEXT)
    assert stale[0] == (f"keeper     : loading {IDENT} (context 172032, parallel 1) since "
                        f"{_hhmmss(NOW)} (3 min, stale: the load has not finished and the "
                        f"keeper has not checked since; shared, owner {OWNER})"), stale
    # a long involuntary streak before the load is not a WARN while the load runs
    streaky = dict(st, streak=kp.STREAK_WARN + 5)
    assert len(kp.status_lines(streaky, role="shared", owner=OWNER, eligible=True, why="",
                               now=NOW + 6, load=LOAD_TEXT)) == 2


def rtm_b1_the_loading_record_is_on_disk_while_lms_load_runs():
    """RTM-B1 (APPROVED 2026-11-27, the TM-K9 harness with a blocking fake `load`): while
    `lms load` runs, the state file says loading since the tick and the CLI's GET says so;
    when it returns, the result replaces it. NFR-3: one extra write per attempt."""
    with keeper_host(ps=[[], [], [_row()]], load_block=True) as (driver, fake, rec, journal,
                                                                 clock):
        path = os.path.join(server.LEDGER_DIR, kp.STATE_FILE)
        out = {}
        worker = threading.Thread(target=lambda: out.update(d=driver.tick()),
                                  name="test-keeper-tick", daemon=True)
        worker.start()
        try:
            assert fake.wait_load_started(), "the fake lms load never started"
            during = kp.read_state(path)
            lines = server._keeper_status()["lines"]
        finally:
            fake.release()
            worker.join(60)
        assert not worker.is_alive(), "the tick did not finish after the load returned"
        assert during["verdict"] == kp.LOADING and during["started"] == during["tick"] == NOW, \
            during
        assert during["detail"].startswith(f"loading {IDENT} (context "), during
        assert lines and lines[0].startswith(f"keeper     : loading {IDENT}") and \
            f"since {_hhmmss(NOW)}" in lines[0], lines
        after = kp.read_state(path)
        assert out["d"].verdict == kp.LOAD and after["verdict"] == kp.LOAD, (out, after)
        assert after["detail"].startswith(f"loaded {IDENT}") and "started" not in after, after
        assert len(after["loads"]) == 1, after
        assert sum("keeper -> load" in line for line in journal) == 1, journal  # FR-K14
        assert not any("loading" in line for line in journal), journal


# ---- bug_keeper_tick_not_recorded: the keeper's own lifecycle, recorded and verified --------
TIMER = "system:lmstudio-health.timer"
CONFLICTING_TABLE = f'{ot.SYSTEM_OWNER}\nconflicting_units = ["{TIMER}"]'
STAND_DOWN_TEXT = f"stand-down: {TIMER} is active; would: healthy"     # OD-1 (b)
_IMPORTED = time.time()            # this process started before this module was imported


_REAPED = []           # see _exited_pid()


def _exited_pid():
    """The pid of a child that has exited and been reaped (its /proc entry is gone). The
    Popen is kept: on Windows its handle keeps the number from being given to a new process
    while a test still asks about it (Windows reuses a free number at once)."""
    child = subprocess.Popen([sys.executable, "-c", "pass"])
    child.wait(30)
    _REAPED.append(child)
    return child.pid


def rt_01_home_says_no_keeper_runs_instead_of_claiming_it_checks():
    """RT-01 (D1, the symptom): a shared host with a conflicting unit, no state file and no
    keeper thread. Home (files only: no lms, no HTTP) must say no keeper runs, never that the
    daemon's keeper checks every 60 s."""
    with ot.host(CONFLICTING_TABLE):
        assert not server._KEEPER.running(), "staging: no keeper thread in this process"
        line = server._keeper_home()["lines"][0]
        assert "checks every" not in line, line
        assert line.startswith("keeper     : on, but no keeper runs in the daemon"), line
        assert "igorlmctl restart" in line, line


def rt_02_home_names_the_start_and_the_first_check_while_waiting():
    """RT-02 (D1, waiting for the first tick): a start record of a live keeper (this test
    process, started before keeper_started) and no tick: Home names both times."""
    with ot.host(CONFLICTING_TABLE):
        now = time.time()
        started, first_by = max(now - 10, _IMPORTED), now + 50
        kp.save_state(server._keeper_state_path(), dict(
            kp.fresh_state(), keeper_pid=os.getpid(), keeper_started=started, first_by=first_by))
        line = server._keeper_home()["lines"][0]
        assert line.startswith(f"keeper     : on — started {_hhmmss(started)}, first check by "
                               f"{_hhmmss(first_by)} ("), line
        assert "checks every" not in line, line


def rt_03_the_stand_down_records_its_unit():
    """RT-03: the decision and the record name the configured ref verbatim (OD-1 (b))."""
    d = kp.decide(facts(conflicting=TIMER))
    assert (d.rule, d.unit, d.detail, d.would) == \
        ("conflicting", TIMER, f"{TIMER} is active", "healthy"), d
    assert kp.record(kp.fresh_state(), d, NOW, "shared", OWNER, "")[0]["unit"] == TIMER
    busy = kp.decide(facts(owner_state="activating"))
    assert (busy.rule, busy.unit) == ("owner-busy", OWNER), busy
    for change in (dict(), dict(api_up=False), dict(hold="held"), dict(resolving=True),
                   dict(verdict=absent()), dict(verdict=drift()), dict(verdict=unknown())):
        assert kp.decide(facts(**change)).unit == "", change
    assert "unit" in kp.fresh_state() and kp.fresh_state()["unit"] == ""


def rt_04_the_requested_stand_down_line():
    """RT-04: doctor's and Home's head line for the conflicting stand-down (OD-1 (b))."""
    st, _line = kp.record(kp.fresh_state(), kp.decide(facts(conflicting=TIMER)), NOW,
                          "shared", OWNER, "")
    lines = kp.status_lines(st, role="shared", owner="lmstudio.service", eligible=True,
                            why="auto: a shared host", now=NOW + 40, load="", alive=True)
    assert STAND_DOWN_TEXT in lines[0], lines
    assert lines[0] == (f"keeper     : {STAND_DOWN_TEXT} (40 s ago; shared, owner "
                        "lmstudio.service)"), lines


def rt_05_a_dead_keeper_is_named_with_its_pid():
    """RT-05: a stale tick whose keeper pid has exited reads "not running (pid N gone)"."""
    pid, now = _exited_pid(), time.time()
    st = kp.started(kp.fresh_state(), pid, now - 1000, now - 940)
    st, _line = kp.record(st, kp.decide(facts(conflicting=TIMER)), now - 400, "shared", OWNER,
                          "")
    alive = kp.keeper_alive(st)
    assert alive is False, alive
    lines = kp.status_lines(st, role="shared", owner=OWNER, eligible=True, why="", now=now,
                            load="", alive=alive)
    assert f"stale: the daemon's keeper is not running (pid {pid} gone)" in lines[0], lines
    assert kp.keeper_alive(dict(st, keeper_pid=os.getpid(), keeper_started=time.time())) is True
    assert kp.keeper_alive(kp.fresh_state()) is False, "no start record: nothing runs"
    # OD-3 (a)'s pid-reuse guard: a live pid whose process began after the recorded start is
    # another process, not the keeper that wrote the record
    reused = dict(kp.fresh_state(), keeper_pid=os.getpid(), keeper_started=_IMPORTED - 3600)
    assert kp.keeper_alive(reused) is False, "a reused pid is not the keeper"


def rt_05b_the_start_ticks_outlast_a_clock_step():
    """RT-05b (gate M1, orchestrator decision 2026-11-30): the start record carries the
    process's own /proc start ticks (field 22), and keeper_alive compares them exactly, so a
    wall-clock step after the keeper started (an NTP sync after boot) never makes a live keeper
    read as dead, and a reused pid (other ticks) still reads as dead. Real /proc reads of this
    test's own pid; no double."""
    mine = kp.process_start_ticks(os.getpid())
    assert isinstance(mine, int) and mine > 0, mine
    stepped = _IMPORTED - 3600         # recorded before a one-hour forward step of the clock
    st = kp.started(kp.fresh_state(), os.getpid(), stepped, stepped + 60, start_ticks=mine)
    assert st["keeper_start_ticks"] == mine, st
    assert kp.keeper_alive(st) is True, "same pid, same ticks: alive whatever the wall clock"
    assert kp.keeper_alive(dict(st, keeper_started=time.time() + 3600)) is True
    assert kp.keeper_alive(dict(st, keeper_start_ticks=mine + 1)) is False, "a reused pid"
    assert kp.process_start_ticks(_exited_pid()) is None, "a gone pid has no ticks"
    # a record from an older build (no ticks) keeps the wall-clock comparison
    assert kp.fresh_state()["keeper_start_ticks"] == 0
    old = dict(st, keeper_start_ticks=0)
    assert kp.keeper_alive(old) is False, "older record: the wall-clock rule (reused pid)"
    assert kp.keeper_alive(dict(old, keeper_started=time.time())) is True


def rt_port_the_start_record_names_the_unit_its_ticks_are_in():
    """The Windows port. `keeper_start_ticks` is the keeper process's start as its system
    counts it, and the two systems count in different units (clock ticks since boot on Linux,
    100 ns since 1601 on Windows), so the record names the unit (`keeper_start_unit`) and
    keeper_alive() never reads one system's value as the other's:

      * a start record carries this system's unit, and its own process reads alive;
      * the very same record under the OTHER system's unit is not about a process of this
        machine: None (cannot tell), although the pid is alive and the ticks are equal;
      * a record with ticks and no unit is from a build before the unit was recorded, which
        ran on Linux only: it is read as Linux's. On Linux it keeps working as it did, with
        nothing to migrate (a state file 0.10.0 wrote, read back through read_state); on
        Windows it is another system's record;
      * a record with no ticks and no unit carries no system's value: the wall-clock rule.

    Real reads of this test's own process through the host layer; no double."""
    from igorlm.hostos import procs as hostprocs
    mine = kp.process_start_ticks(os.getpid())
    assert mine == hostprocs.started(os.getpid()) and mine > 0, mine
    now = time.time()
    st = kp.started(kp.fresh_state(), os.getpid(), now, now + 60, start_ticks=mine)
    assert st["keeper_start_unit"] == hostprocs.STARTED_UNIT, st
    assert kp.start_unit(st) == hostprocs.STARTED_UNIT and kp.keeper_alive(st) is True
    other = ({hostprocs.BOOT_TICKS, hostprocs.FILETIME} - {hostprocs.STARTED_UNIT}).pop()
    assert kp.keeper_alive(dict(st, keeper_start_unit=other)) is None, \
        "another system's record: its pid and ticks say nothing here"
    assert kp.keeper_alive(dict(st, keeper_start_unit=other, keeper_start_ticks=0)) is None
    # the state file of a build before the port: every key but the unit
    legacy = {k: v for k, v in st.items() if k != "keeper_start_unit"}
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, kp.STATE_FILE)
        kp.save_state(path, legacy)
        got = kp.read_state(path)
    assert got["keeper_start_unit"] == "" and got["keeper_start_ticks"] == mine, got
    assert kp.start_unit(got) == kp.LEGACY_START_UNIT == hostprocs.BOOT_TICKS, kp.start_unit(got)
    linux = hostprocs.STARTED_UNIT == hostprocs.BOOT_TICKS
    assert kp.keeper_alive(got) is (True if linux else None), kp.keeper_alive(got)
    if linux:
        assert kp.keeper_alive(dict(got, keeper_start_ticks=mine + 1)) is False, "a reused pid"
    bare = dict(kp.fresh_state(), keeper_pid=os.getpid(), keeper_started=now)
    assert kp.start_unit(bare) == "" and kp.keeper_alive(bare) is True, "the wall-clock rule"
    assert kp.fresh_state()["keeper_start_unit"] == ""
    # what a Linux build before the port makes of a record written after it: the extra key
    # is ignored and the ticks are the ones it always compared
    assert {k: v for k, v in st.items() if k != "keeper_start_unit"} == legacy


def rt_06_a_failed_tick_is_recorded_and_shown():
    """RT-06: failed() records the error; status_lines warns; a later record() clears it."""
    st, _line = kp.record(kp.fresh_state(), kp.decide(facts()), NOW - 60, "shared", OWNER, "")
    bad = kp.failed(st, "RuntimeError: x", NOW)
    assert (bad["error"], bad["error_at"]) == ("RuntimeError: x", NOW), bad
    assert st.get("error", "") == "", "the input is untouched"
    lines = kp.status_lines(bad, role="shared", owner=OWNER, eligible=True, why="", now=NOW + 5,
                            load="", alive=True)
    assert f"  WARN: the last check failed at {_hhmmss(NOW)}: RuntimeError: x" in lines, lines
    good, _line = kp.record(bad, kp.decide(facts()), NOW + 60, "shared", OWNER, "")
    assert not good.get("error"), good
    assert not any("WARN" in x for x in kp.status_lines(
        good, role="shared", owner=OWNER, eligible=True, why="", now=NOW + 65, load="",
        alive=True)), good


def rt_07_the_start_record_is_pure_and_additive():
    """RT-07: started() adds the three keys and keeps the verdict and tick; a pre-fix file
    still validates and reads the new keys as their defaults."""
    fresh = kp.fresh_state()
    st = kp.started(fresh, 4242, NOW, NOW + 60)
    assert st["verdict"] is None and st["tick"] == 0.0, st
    assert (st["keeper_pid"], st["keeper_started"], st["first_by"]) == (4242, NOW, NOW + 60), st
    assert fresh["keeper_pid"] == 0, "the input is untouched"
    old = {"schema": 1, "verdict": "healthy", "rule": "ok", "detail": "", "would": "",
           "until": None, "since": NOW, "tick": NOW, "failures": 0, "backoff_until": 0.0,
           "loads": [], "streak": 0, "role": "shared", "owner": OWNER, "load": ""}
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, kp.STATE_FILE)
        kp.save_state(path, old)
        got = kp.read_state(path)
    assert got["verdict"] == "healthy" and got["tick"] == NOW, got
    assert (got["unit"], got["keeper_pid"]) == ("", 0), got


def rt_09_the_cli_route_says_no_keeper_runs():
    """RT-09: `igorlmctl lmstudio keeper`'s GET (the real route) under RT-01's staging:
    its lines agree with `running` False."""
    with ot.host(CONFLICTING_TABLE):
        status = server._keeper_status()
        assert status["running"] is False, status
        assert status["lines"][0].startswith("keeper     : on, but no keeper runs"), status
        assert not any("checks every" in x for x in status["lines"]), status


def rtm_01_the_start_record_and_the_first_conflicting_tick():
    """RTM-01 (APPROVED by the user 2026-11-30): the TM-K9 doubles (FakeLms, the _url_ok
    stub, the fake clock) and TM-K1's launcher recorder answering "active" (so the
    conflicting timer is active and the owner unit is active). start() writes the start
    record at once; one tick records the conflicting stand-down with its unit."""
    with keeper_host(table=CONFLICTING_TABLE, ps=[[_row()]]) as (driver, fake, rec, journal,
                                                                 clock):
        path = os.path.join(server.LEDGER_DIR, kp.STATE_FILE)
        try:
            assert driver.start() is True
            st = kp.read_state(path)
        finally:
            driver.stop()
        assert (st["keeper_pid"], st["keeper_started"]) == (os.getpid(), NOW), st
        assert st["keeper_start_ticks"] == kp.process_start_ticks(os.getpid()) > 0, st
        assert kp.keeper_alive(st) is True, "the fake clock's start does not matter (M1)"
        low, high = kp.KEEP_TICK_S * (1 - kp.JITTER), kp.KEEP_TICK_S * (1 + kp.JITTER)
        assert NOW + low <= st["first_by"] <= NOW + high, st
        assert st["verdict"] is None and st["tick"] == 0.0, "no check yet"
        assert any(x.startswith("igorlm: keeper started (shared, owner ") and
                   f"first check by {_hhmmss(st['first_by'])}" in x for x in journal), journal
        clock.t += 60
        d = driver.tick()
        st = kp.read_state(path)
        assert (d.rule, d.unit, d.would) == ("conflicting", TIMER, "healthy"), d
        assert (st["rule"], st["unit"], st["would"]) == ("conflicting", TIMER, "healthy"), st
        assert st["keeper_pid"] == os.getpid(), "the tick keeps the start record"
        assert f"igorlm: keeper -> {STAND_DOWN_TEXT}" in journal, journal
        assert ot.forbidden(rec) == []


def rtm_02_the_loop_records_a_failed_tick():
    """RTM-02 (APPROVED by the user 2026-11-30): a keeper whose eligibility port raises (the
    same kind of double as the approved TM-K9 raising load port). The real thread runs one
    tick (run_now) and the state file records the failure."""
    with keeper_host() as (driver, fake, rec, journal, clock):
        def raising_eligibility():          # the APPROVED RTM-02 raising eligibility port
            raise RuntimeError("eligibility exploded")
        raiser = kp.Driver(driver.ports._replace(eligibility=raising_eligibility))
        path = os.path.join(server.LEDGER_DIR, kp.STATE_FILE)
        try:
            raiser.start()
            raiser.run_now()
            deadline = time.monotonic() + 20
            while time.monotonic() < deadline and not kp.read_state(path).get("error"):
                time.sleep(0.05)
        finally:
            raiser.stop()
        st = kp.read_state(path)
        assert st["keeper_pid"] == os.getpid(), "the start record is saved before the role read"
        assert st["error"] == "RuntimeError: eligibility exploded", st
        assert st["error_at"] == NOW, st
        assert any("keeper tick failed: RuntimeError: eligibility exploded" in x
                   for x in journal), journal


# ---- bug_keeper_lease_laptop_lows L-K8c: scheduled and replaced windows (real route, no double)
WINDOW_EFFECT_TEXT = ("a protected model may be unloaded by a bench session, Free until needed "
                      "or a management job you start; the keeper still never unloads one")
WINDOW_JOURNAL = "igorlm: maintenance window "


def _window_post(err, **body):
    """One window POST through the real keeper route, its journal captured in `err`."""
    with contextlib.redirect_stderr(err):
        return server._keeper_act({"action": "window", **body})


def _span(line, event):
    """The "<start>-<until> (<reason>)" part of a window journal line for `event`."""
    head = f"{WINDOW_JOURNAL}{event}: "
    assert line.startswith(head), (line, event)
    return line[len(head):]


def rt_c1_a_window_that_starts_later_is_scheduled():
    """RT-C1 (FR-6, FR-7): a window whose start is after now is journaled "scheduled", and the
    reply says it is scheduled and what it allows once it opens; the status field is
    unchanged. Catches: a future window journaled and replied as if open."""
    with ot.host(None):
        err = io.StringIO()
        status, body = _window_post(err, seconds=600, reason="x", at=time.time() + 3600)
        assert status == 200, (status, body)
        lines = err.getvalue().splitlines()
        assert len(lines) == 1 and lines[0].startswith(f"{WINDOW_JOURNAL}scheduled: ") and \
            lines[0].endswith(" (x)"), lines
        assert body["window"].startswith("maintenance window from "), body
        assert body["text"] == f"{body['window']}: scheduled; once it opens, " \
                               f"{WINDOW_EFFECT_TEXT}", body["text"]


def rt_c2_replacing_a_window_is_journaled_and_replied():
    """RT-C2 (FR-8): opening a window while another is still to come journals "replaced"
    naming the old window, before the new window's line, and the reply's last line names it;
    replacing an open window names it as open. Catches: a silent replacement."""
    with ot.host(None):
        err = io.StringIO()
        _s, first = _window_post(err, seconds=600, reason="x", at=time.time() + 3600)
        status, body = _window_post(err, seconds=600, reason="IT window")
        assert status == 200, (status, body)
        lines = err.getvalue().splitlines()
        assert len(lines) == 3, lines
        assert _span(lines[1], "replaced") == _span(lines[0], "scheduled"), lines
        assert _span(lines[2], "opened").endswith(" (IT window)"), lines
        assert body["text"].splitlines()[-1] == f"replaced: {first['window']}", body["text"]
        assert body["text"].splitlines()[0] == f"{body['window']}: {WINDOW_EFFECT_TEXT}"
        _s, again = _window_post(err, seconds=600, reason="third")
        lines = err.getvalue().splitlines()
        assert len(lines) == 5 and _span(lines[3], "replaced").endswith(" (IT window)"), lines
        assert _span(lines[4], "opened").endswith(" (third)"), lines
        last = again["text"].splitlines()[-1]
        assert last.startswith("replaced: maintenance window open until ") and \
            last.endswith(" (IT window)"), again["text"]


def rt_c3_an_immediate_window_reads_as_before():
    """RT-C3 (FR-9, a guard): with no window before it, an immediate window is one journal
    line in today's exact form and today's exact reply."""
    with ot.host(None):
        err = io.StringIO()
        status, body = _window_post(err, seconds=600, reason="maintainer OK")
        assert status == 200, (status, body)
        lines = err.getvalue().splitlines()
        assert len(lines) == 1 and re.fullmatch(
            r"igorlm: maintenance window opened: \d\d:\d\d-(\d{4}-\d\d-\d\d )?\d\d:\d\d "
            r"\(maintainer OK\)", lines[0]), lines
        assert body["text"] == f"{body['window']}: {WINDOW_EFFECT_TEXT}", body["text"]
        assert body["window"].startswith("maintenance window open until "), body


def rt_c4_a_refusal_and_an_ended_window_replace_nothing():
    """RT-C4 (FR-10, guards): (a) a refused open journals nothing and leaves the scheduled
    window as it was; (b) a window that already ended is not "replaced"."""
    with ot.host(None):
        err = io.StringIO()
        _window_post(err, seconds=600, reason="x", at=time.time() + 3600)
        before, said = lmstudio_jobs.read_window(server.LEDGER_DIR), err.getvalue()
        status, body = _window_post(err, seconds=13 * 3600, reason="too long")
        assert status == 400 and body.get("error"), (status, body)
        assert err.getvalue() == said, "a refusal journals nothing"
        assert lmstudio_jobs.read_window(server.LEDGER_DIR) == before, "and replaces nothing"
    with ot.host(None):
        lmstudio_jobs.open_window(server.LEDGER_DIR, time.time() - 7200, 600, "old")
        err = io.StringIO()
        status, body = _window_post(err, seconds=600, reason="fresh")
        lines = err.getvalue().splitlines()
        assert status == 200 and len(lines) == 1 and \
            lines[0].startswith(f"{WINDOW_JOURNAL}opened: "), lines
        assert "replaced" not in body["text"], body["text"]


# ---- bug_keeper_lease_laptop_lows L-K8d: one owner label (no double) -------------------------
def rt_d1_the_journal_start_line_prints_the_configured_owner():
    """RT-D1 (FR-11, OD-4): the journal's "keeper started (<role>, owner <X>)" names the owner
    exactly as keeper status and doctor do: the configured ref. The real server ports; the
    thread waits at least 54 s before its first check and stop() wakes it, so no check runs.
    Catches: the journal's "owner lmstudio.service" / "owner IgorLM" beside status's ref."""
    for table, expected in ((ot.SYSTEM_OWNER, "system:lmstudio.service"),
                            ('keeper = "on"', "igorlm")):
        with ot.host(table):
            err = io.StringIO()
            driver = kp.Driver(server._keeper_ports())
            with contextlib.redirect_stderr(err):
                try:
                    assert driver.start() is True
                finally:
                    driver.stop()
            _ok, _why, role, owner = server._keeper_eligibility()
            assert owner == expected, (table, owner)
            started = [x for x in err.getvalue().splitlines()
                       if x.startswith("igorlm: keeper started (")]
            assert len(started) == 1 and f"({role}, owner {owner})" in started[0], started
            status = kp.status_lines(kp.fresh_state(), role=role, owner=owner, eligible=True,
                                     why="", now=time.time(), load="")[0]
            assert f"{role}, owner {owner}" in status, status


def rt_d2_the_api_down_detail_prints_the_configured_owner():
    """RT-D2 (FR-12, OD-3): the api-down stand-down's "(owner …)" is the same label. Pure."""
    for owner in ("system:lmstudio.service", "igorlm", "user:x.service", "external"):
        d = kp.decide(facts(api_up=False, owner=owner))
        assert d.detail == f"LM Studio is not answering (owner {owner}); the keeper never " \
                           "starts it", d.detail


TESTS = [t_k13_every_rule_and_first_match_wins,
         t_k13_early_stand_downs_need_no_lms_and_no_nvidia_smi,
         t_k14_stand_down_reasons_and_would,
         t_k14_a_freed_marker_only_stands_down_while_the_model_is_absent,
         t_k15_gpu_busy_only_when_the_chat_instance_is_absent,
         t_k16_other_vram_is_total_minus_lm_studio_processes,
         t_k17_backoff_schedule_and_reset,
         t_k17_identifier_already_exists_is_a_failed_load,
         t_k18_the_rolling_hour_cap_survives_a_restart,
         t_k19_one_journal_line_per_verdict_change,
         t_k20_the_freed_marker_lifecycle,
         t_k22_doctor_and_home_lines,
         t_k22_view_only_without_a_table_names_no_owner,
         t_k27_first_active_conflicting_unit,
         t_external_hold_files,
         t_user_hold_rules,
         t_a_job_hold_and_the_user_hold_never_erase_each_other,
         t_cli_duration_parsing,
         t_cli_role_dry_check,
         t_cli_says_igorlm_is_not_answering,
         rt_k6_auto_on_an_own_host_starts_no_keeper,
         rt_s1_the_keeper_status_route_speaks_on_an_own_host,
         rt_s2_the_keeper_status_route_speaks_on_a_view_only_host,
         rt_s3_doctor_and_home_stay_quiet_without_a_table,
         tm_k9_api_down_runs_nothing_over_ten_ticks,
         tm_k9_absent_loads_once_through_the_healers_path,
         tm_k9_a_keeper_load_publishes_nothing_to_the_resolver,
         tm_k9_a_stale_now_never_passes_the_cap_later,
         tm_k9_the_cap_holds_when_the_state_file_cannot_be_written,
         tm_k9_drift_reloads_the_owned_identifier,
         tm_k9_drift_of_an_unprotected_identifier_reloads,
         t_k38_protected_drift_is_report_only,
         t_k40_the_window_verbs_through_the_settings_route,
         t_cli_window_parsing_and_usage,
         tm_k9_a_failed_load_backs_off_and_now_lets_one_through,
         tm_k9_a_load_port_that_raises_counts_as_a_failed_attempt,
         tm_k9_the_hold_is_rechecked_under_the_lock_before_lms_load,
         tm_k9_the_gpu_hold_off_is_a_stand_down_not_an_attempt,
         tm_k9_freed_marker_wiring,
         t_a_bench_session_does_not_begin_under_the_user_hold,
         t_a_user_hold_reads_as_the_users_not_as_an_update,
         tm_k10_a_call_under_a_user_hold_fails_loud_with_the_hold_text,
         t_keeper_lines_on_a_shared_host_after_a_tick,
         t_k23_setup_owner_facts_over_the_real_config_and_state_file,
         rt_b1_the_loading_record_and_the_result_after_it,
         rt_b2_status_lines_say_loading_since,
         rtm_b1_the_loading_record_is_on_disk_while_lms_load_runs,
         rt_01_home_says_no_keeper_runs_instead_of_claiming_it_checks,
         rt_02_home_names_the_start_and_the_first_check_while_waiting,
         rt_03_the_stand_down_records_its_unit,
         rt_04_the_requested_stand_down_line,
         rt_05_a_dead_keeper_is_named_with_its_pid,
         rt_05b_the_start_ticks_outlast_a_clock_step,
         rt_port_the_start_record_names_the_unit_its_ticks_are_in,
         rt_06_a_failed_tick_is_recorded_and_shown,
         rt_07_the_start_record_is_pure_and_additive,
         rt_09_the_cli_route_says_no_keeper_runs,
         rtm_01_the_start_record_and_the_first_conflicting_tick,
         rtm_02_the_loop_records_a_failed_tick,
         rt_c1_a_window_that_starts_later_is_scheduled,
         rt_c2_replacing_a_window_is_journaled_and_replied,
         rt_c3_an_immediate_window_reads_as_before,
         rt_c4_a_refusal_and_an_ended_window_replace_nothing,
         rt_d1_the_journal_start_line_prints_the_configured_owner,
         rt_d2_the_api_down_detail_prints_the_configured_owner]

if __name__ == "__main__":
    ot.write_cfg()
    failed = 0
    for t in TESTS:
        t0 = time.monotonic()
        try:
            if kp is None:
                raise ImportError("igorlm/keeper.py does not exist yet")
            t()
            print(f"PASS {t.__name__} ({time.monotonic() - t0:.1f}s)")
        except Exception as e:                           # report every failure, keep going
            failed += 1
            print(f"FAIL {t.__name__}: {type(e).__name__}: {e}")
    print(f"{len(TESTS) - failed}/{len(TESTS)} passed")
    sys.exit(1 if failed else 0)
