#!/usr/bin/env python3
"""feature_shared_lmstudio_keeper Phases 1-2: who owns this machine's LM Studio, and what IgorLM
may do to it.

Why this exists: a machine's LM Studio can be started by another system (a system unit with
Delegate=yes) and shared with other callers. Before this suite's code, the only question was
"is an engine URL loopback?", so a loopback URL to such a host would have let Quit LM Studio
run `lms daemon down` on the other system's daemon, and every `lms` call could wake llmster
inside IgorLM's own cgroup (the 2026-10-08 class: an 8 h outage).

Pinned:
  * T-K1, T-K2: one "this host" predicate; lmstudio.applies() and model_select.is_this_host()
    give the same answer over one table of URLs (the implicit [engine.local] rule is gone),
  * T-K3, T-K4: the [lmstudio] table's variants; an invalid table fails safe to "external",
  * T-K5, T-K6, EC-K1, EC-K11: the role truth table and the cgroup classifier,
  * T-K7: the owner rows of the launch plan (owner-start / owner-down / owner-busy),
  * T-K8: the strict lms gate of the shared role,
  * TM-K1, TM-K3 (RT-K4), TM-K4, TM-K5, TM-K7 on the REAL server.py, and RT-K2's own-role half.
  * T-K37 (Phase 8, FR-K26, EC-K15, EC-K18): undeferred(), the one conflicting predicate,
    over plain data; without [lmstudio.lease] it answers what first_active answers (RT-K7).
  * bug_keeper_lease_laptop_lows RT-D3 (L-K8d, a guard): the sentences keep owner_text()'s
    wording while role_line prints the configured ref (pure, no double).

HERMETIC: before server.py is imported, IGORLM_LMS and IGORLM_NVIDIA_SMI name missing
binaries; IGORLM_LMSTUDIO, IGORLM_BALANCER and IGORLM_VISION_PORT name closed localhost
ports; IGORLM_BACKENDS is a temp file each test rewrites; IGORLM_LMSTUDIO_HOME is a temp dir
each test fills. A "live LM Studio" is a child python process (sleeping) whose exe the install
file names; it is killed at the end of the test. No real `lms`, systemctl, LM Studio or service
is touched; nothing is started, stopped or signalled.

MOCKING (RULE 5), all APPROVED by the user 2026-11-25 (OD-K11, TM-K1..TM-K11):
  * TM-K1, TM-K3, TM-K4: recorders replace server._run_capped (every `lms` argv),
    server._launcher_cmd (every systemctl / systemd-run argv) and os.kill (every signal);
  * TM-K5, TM-K7: tests/catalog_fakes.FakeLms (the catalog plan's approved TM-2, reused) as
    server.LMS_BIN, and a server._url_ok stub for "LM Studio's API answers".
  The same approved doubles are reused for their approved purpose elsewhere in this file: the
  _url_ok stub in TM-K4 ("the owner unit came up"); a server._detected_owner stub (the cgroup
  read of TM-K1's facts, answering "no foreign unit") in RT-K2, the own-role halves of TM-K5 and
  TM-K7 and the doctor test, so their own-role answer never depends on the runner's cgroup; and
  a plain `lms` recorder (TM-K1's) for Setup's LM Link toggle. TM-K7 lives here, not in
  test_lmstudio_power.py as the plan lists it: it needs the real server.py ports.
T-K1..T-K8 use no double: plain data and pure functions.

A SYSTEM WITHOUT SYSTEMD (the Windows port). There lmstudio_owner.read_config() refuses a
table that names a systemd unit (on_host(); pinned here by t_port_a_table_that_names_units_
is_refused_where_there_is_no_systemd, on both systems, and by the real read_config() where
this system is such a one). Every shared host this suite, test_keeper.py,
test_keeper_lease.py, test_bench_shared.py and test_setup_check_keeper.py stage names a unit
owner, and their systemd is TM-K1's approved recorder at server._launcher_cmd, not the
machine's. So where this system has no systemd, the staging below also answers "this host has
units" (lmstudio_owner.unit_host) for the whole run: the one stand-in the port adds, with the
same purpose as TM-K1's recorder (a simulated systemd), so that every case of these suites
runs on both systems instead of only where systemd is installed. It is not set where the
system has systemd, and REAL_UNIT_HOST keeps the real answer for the tests that pin it.

bug_free_until_needed_unloads_shared_chat: RT-01 (lmstudio_owner.unload_refusal, pure) and
RTM-03, the server's one `lms unload` runner and the keeper's reload in the shared role, on the
approved FakeLms + _url_ok stub above (TM-K13's purpose, RTM-03 APPROVED by the user
2026-11-30). TM-K7's shared half now expects the chat model kept, not unloaded.

feature_shared_lmstudio_keeper Phase 6: T-K35 (protected_identifiers), T-K39 (unload_refusal
with the window, and the kept journal line that never reads as an unload) and T-K43 (an AST scan
of igorlm/: every unload spelling, argv lists and REST paths included, sits in one of the two
runners, which ask unload_refusal) use no double. TM-K13's server half (APPROVED by the user
2026-11-30) reuses the approved FakeLms + _url_ok stub (and TM-K1's _detected_owner stub for
the own role) over a real backends.toml and a real window file. RT-01's expected text now ends
with the window command (the plan's wording change, FR-K29).

Run: .venv/bin/python tests/test_lmstudio_owner.py (from the repo root)
"""
import ast
import contextlib
import glob
import io
import json
import os
import re
import socket
import subprocess
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))


def _closed_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


_NOWHERE = os.path.join(tempfile.gettempdir(), "no-such-dir-igorlm-owner-test")
_CFG_DIR = tempfile.mkdtemp(prefix="igorlm-owner-cfg-")
_CFG = os.path.join(_CFG_DIR, "backends.toml")
ENGINE_URL = f"http://127.0.0.1:{_closed_port()}"
with open(_CFG, "w") as _f:
    _f.write(f'[engine.local]\nurl = "{ENGINE_URL}"\nmodel = "owner-test-chat"\n'
             "context_budget = 8192\n")
os.environ["IGORLM_BACKENDS"] = _CFG
os.environ["IGORLM_MODELS_FILE"] = os.path.join(_CFG_DIR, "no-models.json")
os.environ["IGORLM_LMS"] = os.path.join(_NOWHERE, "lms")
os.environ["IGORLM_NVIDIA_SMI"] = os.path.join(_NOWHERE, "nvidia-smi")
os.environ["IGORLM_LMSTUDIO"] = f"http://127.0.0.1:{_closed_port()}/v1"
os.environ["IGORLM_BALANCER"] = f"http://127.0.0.1:{_closed_port()}/v1"
os.environ["IGORLM_VISION_PORT"] = str(_closed_port())
os.environ["IGORLM_LMSTUDIO_HOME"] = tempfile.mkdtemp(prefix="igorlm-owner-home-")
os.environ["IGORLM_AUTORESOLVE"] = "0"
for _k in ("IGORLM_CHAT_MODEL", "IGORLM_LMS_WAKE_GATE", "IGORLM_LMSTUDIO_AUTOSTART",
           "IGORLM_LMSTUDIO_CLEAR_STALE_LOCK", "IGORLM_CHAT_CTX", "IGORLM_CHAT_PARALLEL"):
    os.environ.pop(_k, None)
from catalog_fakes import fake_lms  # noqa: E402  TM-2 of the catalog plan (approved), TM-K5/K7
from igorlm import keeper  # noqa: E402
from igorlm import lmstudio  # noqa: E402
from igorlm import lmstudio_jobs  # noqa: E402
from igorlm import model_select  # noqa: E402
from igorlm import server  # noqa: E402
from igorlm import service_control as sc  # noqa: E402
try:
    from igorlm import lmstudio_owner as lo  # noqa: E402
except ImportError:                  # red phase: the module does not exist yet
    lo = None

REAL_UNIT_HOST = lo.unit_host if lo is not None else None
if lo is not None and not lo.unit_host():
    lo.unit_host = lambda: True      # a simulated systemd host: see the docstring above


def host_abs(path):
    """`path`, written the POSIX way ("/run/x"), as an absolute path of this system that can
    stand in a TOML string: itself on Linux; on Windows on the current drive, with forward
    slashes ("C:/run/x": a path without a drive is not absolute there)."""
    return os.path.abspath(path).replace(os.sep, "/")


SYSTEM_OWNER = 'owner = "system:lmstudio.service"'
USER_OWNER = 'owner = "user:lmstudio.service"'
OWNED_BY = "owned by lmstudio.service"


# ---- staging ------------------------------------------------------------------------------------
def write_cfg(table=None, url=ENGINE_URL, extra_engine=""):
    """backends.toml: one engine at `url` (default loopback, closed), and `table` as the body
    of an [lmstudio] table when given."""
    text = (f'[engine.local]\nurl = "{url}"\nmodel = "owner-test-chat"\ncontext_budget = 8192\n'
            f"{extra_engine}")
    if table is not None:
        text += f"\n[lmstudio]\n{table}\n"
    with open(_CFG, "w") as f:
        f.write(text)


@contextlib.contextmanager
def stubbed(**stubs):
    saved = {k: getattr(server, k) for k in stubs}
    for k, v in stubs.items():
        setattr(server, k, v)
    try:
        yield
    finally:
        for k, v in saved.items():
            setattr(server, k, v)


@contextlib.contextmanager
def env(**values):
    saved = {k: os.environ.get(k) for k in values}
    for k, v in values.items():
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
def host(table=None, alive=False, kind="llmster", url=ENGINE_URL):
    """backends.toml with the loopback engine and `table`; a temp LM Studio home with one
    install of `kind`. `alive`: a live child process whose /proc/<pid>/exe is the install
    (the pid lock names it), else the install is a plain file nothing runs. Yields
    (install dict, child pid or None); state files in a temp LEDGER_DIR."""
    write_cfg(table, url=url)
    child = None
    saved = {k: getattr(server, k) for k in ("LEDGER_DIR", "LEDGER", "STACK_SETTLE_S")}
    saved_stack = dict(server._stack_state)
    with tempfile.TemporaryDirectory() as home, tempfile.TemporaryDirectory() as state:
        if alive:
            exe = os.path.realpath(sys.executable)
            child = subprocess.Popen([exe, "-c", "import time; time.sleep(120)"])
        else:
            exe = os.path.join(home, "stand-in-llmster")
            with open(exe, "w") as f:
                f.write("not a program\n")
        os.makedirs(os.path.join(home, ".internal"))
        name = ("llmster-install-location.json" if kind == "llmster"
                else "app-install-location.json")
        with open(os.path.join(home, ".internal", name), "w") as f:
            json.dump({"path": exe, "argv": [exe]}, f)
        if child is not None:
            with open(os.path.join(home, ".internal", "llmster-pid.lock"), "w") as f:
                f.write(str(child.pid))
        server.LEDGER_DIR, server.LEDGER = state, os.path.join(state, "ledger.jsonl")
        server.STACK_SETTLE_S = 0
        try:
            with env(IGORLM_LMSTUDIO_HOME=home):
                yield {"kind": kind, "path": exe, "argv": [exe], "cwd": home}, \
                    (child.pid if child else None)
        finally:
            if child is not None:
                child.kill()
                child.wait(10)
            for k, v in saved.items():
                setattr(server, k, v)
            server._stack_state.clear()
            server._stack_state.update(saved_stack)
            write_cfg()


class Recorder:
    """TM-K1/TM-K3/TM-K4 (approved): every argv server._run_capped and server._launcher_cmd
    were asked to run, and every os.kill, none of them run."""

    def __init__(self, launcher_answer=None):
        self.run, self.launcher, self.kills = [], [], []
        self.launcher_answer = launcher_answer or (lambda argv: (0, ""))

    def _run(self, argv, timeout):
        self.run.append([os.path.basename(argv[0]), *argv[1:]])
        return 0, "[]"

    def _launch(self, argv, timeout):
        self.launcher.append(list(argv))
        return self.launcher_answer(list(argv))

    def _kill(self, pid, sig):
        self.kills.append((pid, sig))


@contextlib.contextmanager
def recording(launcher_answer=None):
    rec = Recorder(launcher_answer)
    real_kill = os.kill
    os.kill = rec._kill
    try:
        with stubbed(_run_capped=rec._run, _launcher_cmd=rec._launch):
            yield rec
    finally:
        os.kill = real_kill


_FORBIDDEN_LMS = (("daemon", "up"), ("daemon", "down"), ("daemon", "update"),
                  ("server", "start"), ("server", "stop"))


def forbidden(rec):
    """NFR-K2: every recorded action the shared role must never take."""
    bad = [a for a in rec.run if a[:1] == ["lms"] and tuple(a[1:3]) in _FORBIDDEN_LMS]
    for a in rec.launcher:
        if a[:1] == ["systemd-run"]:
            bad.append(a)
        if a[:1] != ["systemctl"]:
            continue
        user = "--user" in a
        verbs = {"start", "stop", "restart", "kill", "reset-failed"} & set(a)
        if verbs and not user:
            bad.append(a)
        if user and verbs & {"stop", "restart", "kill"}:
            bad.append(a)
    return bad + [("kill",) + k for k in rec.kills]


# ---- T-K1 / T-K2: one "this host" predicate ----------------------------------------------------
URLS = ("http://127.0.0.1:1234", "http://127.0.0.2:9", "http://localhost:1234", "http://[::1]:9",
        "http://172.17.0.1:1234", "http://10.20.30.40:1234", "http://10.7.7.7:1234",
        "not a url", "", None)


def t_k1_this_host_is_loopback_or_the_explicit_lmstudio_host():
    for url in URLS[:4]:
        assert lmstudio.this_host(url), url
    for url in URLS[4:]:
        assert not lmstudio.this_host(url, lmstudio=None, env={}), url
    explicit = {"IGORLM_LMSTUDIO": "http://172.17.0.1:1234/v1"}
    assert lmstudio.this_host("http://172.17.0.1:1234", env=explicit), "the explicit host"
    assert not lmstudio.this_host("http://10.20.30.40:1234", env=explicit)
    assert lmstudio.this_host("http://10.7.7.7:1234", lmstudio="http://10.7.7.7:1234/v1")


def t_k2_applies_and_is_this_host_agree_row_by_row():
    for explicit in (None, "http://172.17.0.1:1234/v1"):
        with env(IGORLM_LMSTUDIO=explicit):
            for url in URLS:
                one = lmstudio.this_host(url)
                assert lmstudio.applies([url]) == one, (explicit, url)
                assert model_select.is_this_host(url) == one, (explicit, url)
    # H2-13 is gone: a docker-bridge [engine.local] alone no longer makes a URL "this host".
    with env(IGORLM_LMSTUDIO=None):
        assert not model_select.is_this_host("http://172.17.0.1:1234")


# ---- T-K3 / T-K4: the [lmstudio] table ----------------------------------------------------------
def t_k3_the_table_variants():
    assert lo.parse(None) == lo.Config(), "absent: the defaults"
    assert lo.parse(None).owner == "igorlm" and not lo.parse(None).present
    for owner in ("igorlm", "external", "system:lmstudio.service", "user:lmstudio.service"):
        c = lo.parse({"owner": owner})
        assert c.owner == owner and not c.problems and c.present, c
    c = lo.parse({"owner": "system:lmstudio.service", "keeper": "on",
                  "conflicting_units": ["system:lmstudio-health.timer",
                                        "user:lmstudio-model-pin.timer"],
                  "external_hold_files": [host_abs("/run/lmstudio-hold")],
                  "recovery": "ask the admin"})
    assert c.keeper == "on" and c.conflicting_units == ("system:lmstudio-health.timer",
                                                        "user:lmstudio-model-pin.timer"), c
    assert c.external_hold_files == (host_abs("/run/lmstudio-hold"),)
    assert c.recovery == "ask the admin"
    assert host_abs("/run/lmstudio-hold") == "/run/lmstudio-hold" or os.name == "nt", \
        "on Linux the staged path is the literal one"
    bad = {"owner": "root", "keeper": "always", "conflicting_units": ["lmstudio-health.timer"],
           "external_hold_files": ["relative/path"], "recovery": 7, "colour": "blue"}
    for key, value in bad.items():
        c = lo.parse({key: value})
        assert c.problems and c.owner == "external", (key, c)
        assert key in " ".join(c.problems), (key, c.problems)
    for unit in ("system:--now", "system:", "user:a b", "group:x.service"):
        assert lo.parse({"owner": unit}).problems, unit
    assert lo.parse(["not", "a", "table"]).problems


def t_k4_an_invalid_table_fails_safe_to_external_and_the_shared_role():
    write_cfg('owner = "root"')
    try:
        cfg = lo.read_config()
        assert cfg.owner == "external" and cfg.problems, cfg
        r = lo.role(True, cfg, None)
        assert r.name == lo.SHARED and "invalid" in r.why, r
        lines = lo.doctor_lines(r, cfg)
        assert lines and "shared" in lines[0] and "invalid" in lines[0], lines
        with open(_CFG, "w") as f:
            f.write("[engine.local\nbroken")
        assert lo.read_config().owner == "external", "unreadable TOML fails safe too"
    finally:
        write_cfg()
    assert lo.read_config() == lo.Config(), "a file without the table: the defaults"
    with env(IGORLM_BACKENDS=os.path.join(_CFG_DIR, "absent.toml")):
        assert lo.read_config() == lo.Config(), "no file: the defaults"


# ---- T-K5 / T-K6: the role -----------------------------------------------------------------------
def t_k5_the_role_truth_table():
    none, system = lo.Config(), lo.parse({"owner": "system:lmstudio.service"})
    detected = "system:lmstudio.service"
    assert lo.role(False, none, None).name == lo.VIEW_ONLY
    assert lo.role(False, system, detected).name == lo.VIEW_ONLY
    assert lo.role(True, none, None).name == lo.OWN
    r = lo.role(True, system, None)
    assert (r.name, r.owner) == (lo.SHARED, "system:lmstudio.service") and "configured" in r.why
    r = lo.role(True, none, detected)                                  # EC-K1 / EC-K11
    assert (r.name, r.owner, r.detected) == (lo.SHARED, detected, detected), r
    assert "detected" in r.why
    assert any("configure" in line for line in lo.doctor_lines(r, none)), "doctor says why"
    r = lo.role(True, lo.parse({"owner": "igorlm"}), detected)       # EC-K11: config igorlm
    assert r.name == lo.SHARED, "detection downgrades own to shared"
    assert lo.doctor_lines(lo.role(True, none, None), none) == [], "own, no table: no new line"
    assert lo.lifecycle_refusal(lo.role(True, none, None), "x") is None
    assert OWNED_BY in lo.lifecycle_refusal(lo.role(True, system, None), "Quit LM Studio")
    assert lo.lifecycle_refusal(lo.role(False, none, None), "x") is None, "view-only, no table"
    assert lo.lifecycle_refusal(lo.role(False, system, None), "x"), "view-only with an owner"


def t_k6_the_cgroup_classifier():
    c = lo.classify_cgroup
    assert c("0::/system.slice/lmstudio.service\n") == ("foreign", "system:lmstudio.service")
    assert c("0::/user.slice/user-1000.slice/user@1000.service/app.slice/"
             "igorlm-lmstudio.service") == ("own", None)
    assert c("0::/user.slice/user-1000.slice/user@1000.service/app.slice/igorlm.service")[0] \
        == "own", "woken from IgorLM's daemon: today's own instance"
    assert c("0::/user.slice/user-1000.slice/session-294087.scope") == ("session", None)
    assert c("0::/user.slice/user-1000.slice/user@1000.service/app.slice/"
             "app-gnome-lm\\x2dstudio-1.scope") == ("session", None)
    assert c("0::/user.slice/user-1000.slice/user@1000.service/app.slice/lmstudio.service") == \
        ("foreign", "user:lmstudio.service")
    assert c("") == ("unknown", None) and c("0::/") == ("unknown", None)
    assert c("0::/system.slice") == ("unknown", None)
    assert c("12:pids:/x\n1:name=systemd:/system.slice/lmstudio.service\n") == \
        ("foreign", "system:lmstudio.service"), "cgroup v1"
    user = "0::/user.slice/user-1000.slice/user@1000.service/app.slice/"
    assert c(user + "app-lm\\x2dstudio@autostart.service") == ("session", None), \
        "an xdg autostart of the desktop app is a desktop launch"
    assert c(user + "app-org.kde.konsole@0a1b.service") == ("session", None), "a terminal"
    runner = "0::/system.slice/ci-runner.service"
    assert c(runner) == ("foreign", "system:ci-runner.service")
    assert c(runner, own_text=runner + "\n") == ("own", None), \
        "an LM Studio in IgorLM's own cgroup was started by IgorLM"
    assert lo.detect_owner(None) is None and lo.detect_owner(-3) is None
    session = "0::/user.slice/user-1000.slice/session-2.scope"

    def proc(pid_text, self_text=session):
        return lambda p: self_text if p == "/proc/self/cgroup" else pid_text
    assert lo.detect_owner(42, read=proc("0::/system.slice/lmstudio.service")) == \
        "system:lmstudio.service"
    assert lo.detect_owner(42, read=proc(runner, runner)) is None, "IgorLM's own cgroup"

    def unreadable(path):
        raise OSError("gone")
    assert lo.detect_owner(42, read=unreadable) is None
    assert lo.detect_owner(42, read=proc(session, runner)) is None


# ---- T-K7: the owner rows of the launch plan ----------------------------------------------------
def t_k7_the_owner_down_plan():
    F = lmstudio.LaunchFacts
    base = F(kind="llmster", applies=True, running=False, api_up=False, autostart=True, due=True,
             next_at=0.0, shared=True, owner="user:lmstudio.service", owner_state="inactive")
    plan = lmstudio.launch_plan
    assert plan(base) == "owner-start"
    assert plan(base._replace(running=True)) == "owner-down", "a process is alive: no start"
    assert plan(base._replace(owner="system:lmstudio.service")) == "owner-down"
    assert plan(base._replace(owner="external")) == "owner-down"
    for state in ("activating", "deactivating"):
        assert plan(base._replace(owner_state=state)) == "owner-busy"
        assert plan(base._replace(owner="system:lmstudio.service", owner_state=state)) == \
            "owner-busy"
    assert plan(base._replace(due=False, next_at=99.0)) == "backoff:99"
    assert plan(base._replace(autostart=False)) == "refuse:disabled"
    assert plan(base._replace(api_up=True)) == "none"
    assert plan(base._replace(held="maintenance")) == "held"
    assert plan(base._replace(kind=None)) == "owner-start", "the owner unit starts it"
    own = base._replace(shared=False, owner=None, owner_state=None)
    assert plan(own) == "daemon-up", "own role: today's plan"
    text = lo.owner_text_for("owner-down", "system:lmstudio.service", None)
    assert "lmstudio.service" in text and "sudo" in text, text
    assert "ask the admin" in lo.owner_text_for("owner-down", "system:x.service", None,
                                                "ask the admin")
    assert "activating" in lo.owner_text_for("owner-busy", "system:x.service", "activating")
    assert lo.owner_start_argv("user:lmstudio.service") == \
        ["systemctl", "--user", "start", "lmstudio.service"]
    assert lo.owner_start_argv("system:lmstudio.service") is None
    assert lo.owner_start_argv("external") is None
    assert lo.owner_state_argv("system:lmstudio.service") == \
        ["systemctl", "show", "-p", "ActiveState", "--value", "lmstudio.service"]


# ---- T-K8: the strict gate ----------------------------------------------------------------------
def t_k8_the_shared_role_runs_lms_only_while_the_api_answers():
    assert lo.shared_lms_allowed(api_up=False, wake=False) is False, "a live pid is not enough"
    assert lo.shared_lms_allowed(api_up=True, wake=True) is False, "never a wake"
    assert lo.shared_lms_allowed(api_up=True, wake=False) is True


# ---- TM-K1: the launcher refuses every plan (recorders, approved) ------------------------------
def tm_k1_the_launcher_refuses_every_plan_in_the_shared_role():
    with host(SYSTEM_OWNER) as (inst, _pid), recording(
            lambda argv: (0, "active\n")) as rec:
        for plan, method in (("launch-app", "systemd-run"), ("launch-app", "direct"),
                             ("daemon-up", ""), ("server-start", "")):
            ok, why = server._run_launch(plan, inst, method)
            assert ok is False and OWNED_BY in why, (plan, why)
        server._nudge_server(30.0, False, 90.0)                   # nothing alive: no nudge
        assert server._launch_daemon_up()[0] is False
        ok, detail = server._ensure_lmstudio(force=True)
        assert ok is False and "does not start or restart" in detail, detail
        assert rec.run == [] and rec.kills == [], (rec.run, rec.kills)
        assert forbidden(rec) == [], forbidden(rec)
        assert all("show" in a for a in rec.launcher), rec.launcher   # read-only only
        preview = server._launch_preview()
        assert preview["plan"] == "owner-down", preview


# ---- TM-K3 / RT-K4: the allow-list over every runner seam (recorders, approved) ----------------
def tm_k3_the_shared_role_never_starts_stops_or_signals_lm_studio():
    with host(SYSTEM_OWNER, alive=True) as (inst, pid), recording(
            lambda argv: (0, "active\n")) as rec:
        assert server._lmstudio_role().name == lo.SHARED
        assert server._resolve_stack_steps(True) == "failed"           # the healer
        with stubbed(_orphan_engines=lambda: [pid]):
            server._reap_orphans()                                      # the reaper
        status, body = server._POWER.quit()                             # Quit LM Studio
        assert status == 409 and OWNED_BY in body["error"], (status, body)
        server._POWER.unload()                                          # Free until needed
        for spec in (lmstudio_jobs.Spec("M6", "Restart LM Studio", restart=True),
                     lmstudio_jobs.Spec("M5", "Update LM Studio",
                                        argv=("lms", "daemon", "update"), long=True,
                                        disruptive=False)):
            try:
                server._LMSTUDIO_JOBS.start(spec, lmstudio_jobs.NOW)
                raise AssertionError(f"{spec.label} must be refused")
            except lmstudio_jobs.Refused as e:
                assert OWNED_BY in str(e), e
        assert server._lms("daemon", "up", "--json", wake=True)[0] == server.LMS_GATE_RC
        assert server._nudge_server(30.0, False, 90.0) is True
        assert forbidden(rec) == [], forbidden(rec)
        assert rec.kills == [] and rec.run == [], (rec.kills, rec.run)


def rt_k2_the_own_role_launcher_is_unchanged():
    with host(None) as (inst, _pid), recording(lambda argv: (1, "no")) as rec, \
            stubbed(_detected_owner=lambda: None):
        assert server._lmstudio_role().name == lo.OWN
        assert server._lifecycle_refusal("Quit LM Studio") is None
        if sc.manager() != "systemd":
            # Where the service manager is not systemd the launch is a real supervised run
            # (igorlm/hostos/services.py), which a recorder cannot stand in for and which this
            # case must not start. The launcher's argv and outcome there are pinned with
            # throwaway units by tests/test_lmstudio_launch.py (t_a12, WL-1).
            print("  NOTE: the systemd-run half ran nowhere: this host's services are not systemd's")
            return
        ok, why = server._run_launch("launch-app", inst, "systemd-run")
        assert ok is False and "systemd-run failed" in why, why
        assert any(a[:1] == ["systemd-run"] for a in rec.launcher), rec.launcher


# ---- TM-K4: a user-unit owner may be started, nothing else (recorder, approved) ----------------
def tm_k4_a_user_unit_owner_gets_only_systemctl_user_start():
    up = {"on": False}

    def answer(argv):
        if argv[:3] == ["systemctl", "--user", "start"]:
            up["on"] = True
        return 0, "inactive\n" if "show" in argv else ""

    with host(USER_OWNER) as (_inst, _pid), recording(answer) as rec, \
            stubbed(_url_ok=lambda url, timeout=3: up["on"]):
        ok, detail = server._ensure_lmstudio(force=True)
        assert ok is True, detail
        starts = [a for a in rec.launcher if "show" not in a]
        assert starts == [["systemctl", "--user", "start", "lmstudio.service"]], rec.launcher
        assert rec.run == [] and forbidden(rec) == [], (rec.run, forbidden(rec))
    with host(USER_OWNER, alive=True) as (_inst, _pid), recording(answer) as rec:
        up["on"] = False
        ok, detail = server._ensure_lmstudio(force=True)
        assert ok is False and "does not start or restart" in detail, detail
        assert [a for a in rec.launcher if "show" not in a] == [], "a process is alive: no start"
    with host(USER_OWNER) as (_inst, _pid), recording(lambda a: (0, "activating\n")) as rec:
        ok, detail = server._ensure_lmstudio(force=True)
        assert ok is False and "owner busy" in detail, detail
        assert [a for a in rec.launcher if "show" not in a] == [] and rec.run == []
    with host(USER_OWNER) as (_inst, _pid), recording(
            lambda a: (0, "inactive\n") if "show" in a else (1, "Unit not found")) as rec:
        ok, detail = server._ensure_lmstudio(force=True)
        assert ok is False and "rc=1" in detail, detail
        ok, detail = server._ensure_lmstudio()                       # the backoff holds
        assert ok is False and "backing off" in detail, detail
        assert len([a for a in rec.launcher if "start" in a]) == 1, rec.launcher


# ---- TM-K5: the strict lms gate (FakeLms + _url_ok stub, approved) ------------------------------
def tm_k5_shared_lms_needs_the_api_and_never_wakes():
    with host(SYSTEM_OWNER, alive=True) as (_inst, _pid), fake_lms({"ps": [[]]}) as fake, \
            stubbed(LMS_BIN=fake.exe):
        rc, out = server._lms("ps", "--json")
        assert rc == server.LMS_GATE_RC and fake.argv() == [], (rc, out, fake.argv())
        with env(IGORLM_LMS_WAKE_GATE="0"):
            assert server._lms("ps", "--json")[0] == server.LMS_GATE_RC, "no opt-out when shared"
        with stubbed(_url_ok=lambda url, timeout=3: True):
            assert server._lms("ps", "--json")[0] == 0
            assert fake.argv() == [["ps", "--json"]], fake.argv()
            assert server._lms("daemon", "up", wake=True)[0] == server.LMS_GATE_RC
            assert fake.argv() == [["ps", "--json"]], "the wake was refused"
    with host(None, alive=True) as (_inst, _pid), fake_lms({"ps": [[]]}) as fake, \
            stubbed(LMS_BIN=fake.exe, _detected_owner=lambda: None):
        assert server._lms("ps", "--json")[0] == 0, "own role: a live pid suffices (today)"
    # The hand-off window: the table written, the engine url not yet this machine (view-only
    # with an owner). The gate is strict there too (lmstudio_owner.foreign_owned).
    with host(SYSTEM_OWNER, alive=True, url="http://172.17.0.1:1234") as (_inst, _pid), \
            env(IGORLM_LMSTUDIO=None), fake_lms({"ps": [[]]}) as fake, \
            stubbed(LMS_BIN=fake.exe):
        assert server._lmstudio_role().name == lo.VIEW_ONLY
        assert server._lms("ps", "--json")[0] == server.LMS_GATE_RC and fake.argv() == []
        assert server._lifecycle_refusal("Quit LM Studio"), "view-only with an owner refuses"
    with host(None, alive=True, url="http://172.17.0.1:1234") as (_inst, _pid), \
            env(IGORLM_LMSTUDIO=None), fake_lms({"ps": [[]]}) as fake, \
            stubbed(LMS_BIN=fake.exe):
        assert server._lms("ps", "--json")[0] == 0, "view-only, no table: today's gate"


# ---- TM-K7: Free until needed unloads only owned instances when shared (FakeLms, approved) -----
def _row(ident, device=None):
    return {"type": "llm", "identifier": ident, "modelKey": ident, "deviceIdentifier": device,
            "status": "idle", "contextLength": 8192, "parallel": 1}


def tm_k7_free_until_needed_leaves_foreign_instances_when_shared():
    rows = [_row("owner-test-chat"), _row("srv-other-embed"),
            _row("owner-test-chat", device="a1b2c3d4e5f60718293a")]
    with host(SYSTEM_OWNER, alive=True) as (_inst, _pid), fake_lms({"ps": [rows]}) as fake, \
            stubbed(LMS_BIN=fake.exe, _url_ok=lambda url, timeout=3: True):
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            status, body = server._POWER.unload()
        assert status == 200, body
        # Phase 6 (coordinator L-iv): _power_ports wires journal_kept to the kept line
        assert err.getvalue().splitlines() == [
            "igorlm: kept owner-test-chat loaded (protected): LM Studio here is owned by "
            "another system (lmstudio.service), and other callers use the chat model; "
            f"{WINDOW_HINT}"], err.getvalue()
        unloads = [a for a in fake.argv() if a[:1] == ["unload"]]
        # bug_free_until_needed_unloads_shared_chat: the chat model is IgorLM's (FR-K10) but
        # other callers use it, so it is kept and named, never unloaded.
        assert unloads == [], unloads
        assert body["unloaded"] == [] and body["kept"] == ["owner-test-chat"], body
        assert "kept owner-test-chat loaded" in body["text"], body
        assert "srv-other-embed" not in body["text"] or "left" in body["text"], body
    with host(None, alive=True) as (_inst, _pid), fake_lms({"ps": [rows]}) as fake, \
            stubbed(LMS_BIN=fake.exe, _url_ok=lambda url, timeout=3: True,
                    _detected_owner=lambda: None):
        status, body = server._POWER.unload()
        unloads = [a for a in fake.argv() if a[:1] == ["unload"]]
        assert unloads == [["unload", "owner-test-chat"], ["unload", "srv-other-embed"]], \
            "own role: every local row, as today"
        assert "kept" not in body, "own role: the reply body is unchanged"


def t_link_toggles_are_refused_where_another_system_owns_lm_studio():
    """M5 of the Phase 1-2 gate: Setup's LM Link toggles change the owner's pairing, so they
    are refused through the same lifecycle port (a plain lms recorder: TM-K1's double)."""
    from igorlm import setup_actions as sa
    calls = []

    def lms(*args, timeout):
        calls.append(args)
        return 0, "ok"
    ports = sa.Ports(ensure_lmstudio=None, lms=lms, applies=lambda: True, state_dir=lambda: "",
                     lifecycle_refusal=lambda action: f"owned by x.service ({action} refused)")
    ran = sa._link_verb("disable")(ports, {})
    assert ran.ok is False and "lms link disable" in ran.detail and calls == [], (ran, calls)
    ran = sa._link_verb("disable")(ports._replace(lifecycle_refusal=lambda a: None), {})
    assert ran.ok is True and calls == [("link", "disable")], (ran, calls)


def t_k10_owned_identifiers():
    assert lo.owned_identifiers("chat", ["v1", ""], None) == frozenset({"chat", "v1"})
    assert lo.owned_identifiers(None, (), "x") == frozenset({"x"})
    assert lo.owned_identifiers("", (), "") == frozenset()


# ---- bug_free_until_needed_unloads_shared_chat --------------------------------------------------
CHAT = "owner-test-chat"                       # the [engine.local] model: _chat_model()


def rt01_unload_refusal_keeps_the_chat_model_where_another_system_owns_lm_studio():
    """RT-01: "may IgorLM unload this identifier here" is a pure answer. Only the chat
    identifier, and only where another system owns LM Studio (lmstudio_owner.foreign_owned:
    the shared role and the view-only hand-off window, OD-1); the own role never refuses."""
    owner = "system:lmstudio.service"
    shared = lo.Role(lo.SHARED, owner, "configured")
    why = lo.unload_refusal(CHAT, shared, CHAT)
    # feature_shared_lmstudio_keeper Phase 6 (FR-K29): the same refusal now names the way out,
    # the maintenance window that lifts it (the plan's wording change; the rule is unchanged).
    assert why == (f"kept {CHAT} loaded: LM Studio here is owned by another system "
                   "(lmstudio.service), and other callers use the chat model; open a "
                   "maintenance window with `igorlmctl lmstudio window`"), why
    external = lo.Role(lo.SHARED, lo.OWNER_EXTERNAL, "the table is invalid: fail safe")
    assert lo.unload_refusal(CHAT, external, CHAT) == (
        f"kept {CHAT} loaded: LM Studio here is owned by another system, and other callers use "
        "the chat model; open a maintenance window with `igorlmctl lmstudio window`"), \
        "an owner that is no unit is not named"
    assert lo.unload_refusal("vision-x", shared, CHAT) is None, "IgorLM's vision instance"
    assert lo.unload_refusal(CHAT, shared, "") is None, "no chat model configured"
    assert lo.unload_refusal(CHAT, shared, None) is None
    assert lo.unload_refusal(CHAT, lo.Role(lo.OWN, lo.OWNER_IGORLM, "own"), CHAT) is None
    view_ours = lo.Role(lo.VIEW_ONLY, lo.OWNER_IGORLM, "no engine URL names this machine")
    assert lo.unload_refusal(CHAT, view_ours, CHAT) is None
    hand_off = lo.Role(lo.VIEW_ONLY, owner, "no engine URL names this machine")
    assert "(lmstudio.service)" in (lo.unload_refusal(CHAT, hand_off, CHAT) or ""), \
        "OD-1: the hand-off window is foreign-owned too"


# ---- RTM-03: the server's one `lms unload` runner and the keeper's reload (FakeLms, approved) ---
def rtm03_the_runner_and_the_reload_keep_the_chat_model_when_shared():
    """RTM-03 (TM-K13's approved FakeLms + the _url_ok stub, reused): in the shared role
    _lms_unload_each runs no `lms unload` for the chat identifier and names it as failed with
    the refusal; the keeper's reload stands down (keeper.Skip) before any lms. The own role
    runs lms for both, as today."""
    with host(SYSTEM_OWNER, alive=True) as (_inst, _pid), fake_lms({"ps": [[]]}) as fake, \
            stubbed(LMS_BIN=fake.exe, _url_ok=lambda url, timeout=3: True, VRAM_RELEASE_S=0):
        done, failed = server._lms_unload_each([CHAT, "v"])
        assert done == ["v"], (done, failed)
        assert len(failed) == 1 and failed[0].startswith(f"{CHAT} (kept {CHAT} loaded: "), failed
        assert "another system (lmstudio.service)" in failed[0], failed
        try:
            server._unload_chat_for_reload(CHAT)
            raise AssertionError("the shared role's reload must stand down")
        except keeper.Skip as e:
            assert f"kept {CHAT} loaded" in str(e), e
        unloads = [a for a in fake.argv() if a[:1] == ["unload"]]
        assert unloads == [["unload", "v"]], unloads
    with host(None, alive=True) as (_inst, _pid), fake_lms({"ps": [[]]}) as fake, \
            stubbed(LMS_BIN=fake.exe, _url_ok=lambda url, timeout=3: True,
                    _detected_owner=lambda: None, VRAM_RELEASE_S=0):
        assert server._lms_unload_each([CHAT, "v"]) == ([CHAT, "v"], []), "own role: as today"
        assert server._unload_chat_for_reload(CHAT) == ""
        unloads = [a for a in fake.argv() if a[:1] == ["unload"]]
        assert unloads == [["unload", CHAT], ["unload", "v"], ["unload", CHAT]], unloads


# ---- feature_shared_lmstudio_keeper Phase 6: protected identifiers and the window -------------
WINDOW_HINT = "open a maintenance window with `igorlmctl lmstudio window`"
LISTED_TABLE = 'protected_identifiers = ["kept-x"]'
T0 = 1_800_000_000.0


def t_k35_protected_identifiers_are_parsed_or_fail_safe():
    """T-K35 (the protected part, FR-K28): a list of at most 16 printable identifiers without
    whitespace; anything else takes the existing fail safe; absent means none, as today."""
    cfg = lo.parse({"protected_identifiers": ["kept-x", "srv-embed"]})
    assert cfg.protected_identifiers == ("kept-x", "srv-embed"), cfg
    assert cfg.owner == lo.OWNER_IGORLM and cfg.problems == () and cfg.present, cfg
    full = lo.parse({"protected_identifiers": [f"m{i}" for i in range(16)]})
    assert full.problems == () and len(full.protected_identifiers) == 16, full
    for bad in (["has space"], "kept-x", [1], [""], [f"m{i}" for i in range(17)], ["tab\tx"],
                ["ok", None], ["bell\x07"], {"a": 1}):
        cfg = lo.parse({"protected_identifiers": bad})
        assert cfg.owner == lo.OWNER_EXTERNAL and cfg.problems, (bad, cfg)
        assert "protected_identifiers" in cfg.problems[0], cfg.problems
    assert lo.parse({"owner": "igorlm"}).protected_identifiers == ()
    assert lo.parse(None) == lo.Config() and lo.Config().protected_identifiers == ()


def t_k39_unload_refusal_protects_until_a_window_is_open():
    """T-K39 (FR-K29): one helper. A listed identifier is refused with the text naming the
    window command, unless a window is open now; a window that ended 1 s ago or has not begun
    is no window; an identifier nobody protects is never refused. The foreign-owned chat model
    (2509c9e's guard, no config) is in the same protected set and the same window lifts it."""
    own = lo.Role(lo.OWN, lo.OWNER_IGORLM, "own")
    listed = ("kept-x",)
    why = lo.unload_refusal("kept-x", own, CHAT, T0, listed)
    assert why == f"kept kept-x loaded: protected; {WINDOW_HINT}", why
    assert lo.unload_refusal("kept-x", own, CHAT, T0, listed, (T0 - 60, T0 + 3600)) is None
    assert lo.unload_refusal("kept-x", own, CHAT, T0, listed, (T0 - 3600, T0 - 1)) == why
    assert lo.unload_refusal("kept-x", own, CHAT, T0, listed, (T0 - 3600, T0)) == why, \
        "until is the end: the window is over at that second"
    assert lo.unload_refusal("kept-x", own, CHAT, T0, listed, (T0 + 60, T0 + 3600)) == why, \
        "a window that has not begun lifts nothing yet"
    assert lo.unload_refusal("v", own, CHAT, T0, listed) is None, "not protected"
    assert lo.unload_refusal(CHAT, own, CHAT, T0, listed) is None, "own role: the chat is ours"
    shared = lo.Role(lo.SHARED, "system:lmstudio.service", "configured")
    assert "(lmstudio.service)" in lo.unload_refusal(CHAT, shared, CHAT, T0)
    assert lo.unload_refusal(CHAT, shared, CHAT, T0, (), (T0 - 1, T0 + 1)) is None, \
        "one window lifts the shared-host guard too"
    assert lo.protected_ids(listed, shared, CHAT) == frozenset({"kept-x", CHAT})
    assert lo.protected_ids((), own, CHAT) == frozenset(), "NFR-K9: nothing protected"
    assert lo.is_protected(CHAT, shared, CHAT) and not lo.is_protected("v", shared, CHAT)
    assert lo.window_covers((T0, T0 + 3600), T0, T0 + 3600)
    assert not lo.window_covers((T0, T0 + 3600), T0, T0 + 3601)
    assert not lo.window_covers((T0 + 1, T0 + 3600), T0, T0 + 60)
    assert not lo.window_covers(None, T0, T0)


def t_k39_the_kept_line_never_reads_as_an_unload():
    """Task 6.3's wording (A.11): a monitor greps the journal for unloads, so the line of a
    refusal never starts with `lms unload` and never says "unload"."""
    listed = lo.unload_refusal("kept-x", lo.Role(lo.OWN, lo.OWNER_IGORLM, "own"), None, T0,
                               ("kept-x",))
    line = lo.kept_line("kept-x", listed)
    assert line == f"igorlm: kept kept-x loaded (protected): {WINDOW_HINT}", line
    shared = lo.Role(lo.SHARED, "system:lmstudio.service", "configured")
    line = lo.kept_line(CHAT, lo.unload_refusal(CHAT, shared, CHAT, T0))
    assert line == (f"igorlm: kept {CHAT} loaded (protected): LM Studio here is owned by "
                    "another system (lmstudio.service), and other callers use the chat model; "
                    f"{WINDOW_HINT}"), line
    for text in (line, lo.kept_line("kept-x", listed)):
        assert "unload" not in text, text


# ---- T-K43: every `lms unload` runs behind unload_refusal (AST; argv lists and REST too) -------
_REST_UNLOAD = re.compile(r"models/unload\b")   # LM Studio REST, not a Settings route


def _lms_ish(node):
    name = node.id if isinstance(node, ast.Name) else (
        node.attr if isinstance(node, ast.Attribute) else "")
    return "lms" in name.lower()


def _is_unload(node):
    """An `lms` unload in the spellings IgorLM's code can take: a call passing "unload" as
    any positional argument where the callee or another argument is named *lms* (`_lms(...)`,
    `ports.lms(...)`, `run(LMS_BIN, "unload", x)`); an argv list or tuple holding "unload"
    (subprocess, _run_capped); an LM Studio REST path ending in models/unload (the Settings
    route /settings/api/lmstudio/unload is the daemon's own, which reaches Power). A shell
    string or a computed verb is not seen: IgorLM runs lms only with argv lists."""
    if isinstance(node, ast.Call) and any(isinstance(a, ast.Constant) and a.value == "unload"
                                          for a in node.args) \
            and (_lms_ish(node.func) or any(_lms_ish(a) for a in node.args)):
        return True
    if isinstance(node, (ast.List, ast.Tuple)):
        return any(isinstance(e, ast.Constant) and e.value == "unload" for e in node.elts)
    return isinstance(node, ast.Constant) and isinstance(node.value, str) \
        and bool(_REST_UNLOAD.search(node.value))


def _unload_sites(tree, name):
    """{(file, Class.function or function): node} of every unload spelling in `tree`."""
    sites = {}

    def visit(node, qual):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            qual = f"{qual}.{node.name}" if qual else node.name
        if _is_unload(node):
            sites.setdefault((name, qual), node)
        for child in ast.iter_child_nodes(node):
            visit(child, qual)
    visit(tree, "")
    return sites


def _function_node(tree, qual):
    node = tree
    for part in qual.split("."):
        node = next(n for n in ast.iter_child_nodes(node)
                    if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
                    and n.name == part)
    return node


def t_k43_every_lms_unload_runs_behind_the_unload_refusal():
    """T-K43 (FR-K29; L6 of 2509c9e's gate): the functions holding any unload spelling in
    igorlm/ (an lms call, an argv list, a REST path) are exactly the two runners, and each
    asks unload_refusal itself. The scanner is proven on argv lists and a REST path first."""
    probe = ast.parse("def a(x):\n    subprocess.run([LMS, 'unload', x])\n"
                      "def b():\n    _run_capped(('lms', 'unload', '--all'), 5)\n"
                      "def c(base):\n    post(base + '/api/v1/models/unload')\n"
                      "class K:\n    def d(self):\n        self.ports.lms('unload', 'y')\n"
                      "def e(job):\n    return job.get('unload')\n"
                      "def f(x):\n    _run(LMS_BIN, 'unload', x)\n")
    assert set(_unload_sites(probe, "p.py")) == {("p.py", "a"), ("p.py", "b"), ("p.py", "c"),
                                                 ("p.py", "K.d"), ("p.py", "f")}, \
        _unload_sites(probe, "p.py")
    sites, trees = {}, {}
    pkg = os.path.join(ROOT, "igorlm")
    for path in sorted(glob.glob(os.path.join(pkg, "**", "*.py"), recursive=True)):
        name = os.path.relpath(path, pkg)
        with open(path, encoding="utf-8") as f:
            trees[name] = ast.parse(f.read(), path)
        sites.update(_unload_sites(trees[name], name))
    assert set(sites) == {("server.py", "_lms_unload_each"),
                          ("lmstudio_power.py", "Power._unload_each")}, sorted(sites)
    asks = {"unload_refusal", "_unload_refusal"}
    for (name, qual), site in sites.items():
        fn = _function_node(trees[name], qual)
        refusals = [n.lineno for n in ast.walk(fn) if isinstance(n, ast.Call)
                    and (getattr(n.func, "id", None) in asks or getattr(n.func, "attr", None)
                         in asks)]
        assert refusals and min(refusals) < site.lineno, \
            f"{name}:{qual} must ask unload_refusal before its unload"


# ---- TM-K13 (APPROVED 2026-11-30): the server's runner over FakeLms and the _url_ok stub -------
def tm_k13_the_runner_keeps_a_protected_identifier_until_a_window_opens():
    """TM-K13's server half (FakeLms + the _url_ok stub, as RTM-03): `_lms_unload_each` runs no
    lms for a listed identifier, fails it with the refusal and journals the kept line (never an
    unload line); inside a window it unloads. The shared host's chat model takes the same
    window. L1: the bench's chat unload answers the refusal, not "lms unload ..."."""
    with host(LISTED_TABLE, alive=True) as _h, fake_lms({"ps": [[]]}) as fake, \
            stubbed(LMS_BIN=fake.exe, _url_ok=lambda url, timeout=3: True,
                    _detected_owner=lambda: None, VRAM_RELEASE_S=0):
        assert server._lmstudio_role().name == lo.OWN
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            done, failed = server._lms_unload_each(["kept-x", "v"])
        assert done == ["v"], (done, failed)
        assert failed == [f"kept-x (kept kept-x loaded: protected; {WINDOW_HINT})"], failed
        assert err.getvalue().splitlines() == [
            f"igorlm: kept kept-x loaded (protected): {WINDOW_HINT}"], err.getvalue()
        lmstudio_jobs.open_window(server.LEDGER_DIR, time.time(), 3600, "maintainer OK")
        assert server._lms_unload_each(["kept-x"]) == (["kept-x"], [])
        unloads = [a for a in fake.argv() if a[:1] == ["unload"]]
        assert unloads == [["unload", "v"], ["unload", "kept-x"]], unloads
    with host(SYSTEM_OWNER, alive=True) as _h, fake_lms({"ps": [[]]}) as fake, \
            stubbed(LMS_BIN=fake.exe, _url_ok=lambda url, timeout=3: True, VRAM_RELEASE_S=0):
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            ok, why = server._bench_unload_chat({"chat": CHAT})
        assert ok is False and why.startswith(f"kept {CHAT} loaded: "), why
        assert WINDOW_HINT in why and "lms unload" not in why, why
        assert "unload" not in err.getvalue(), err.getvalue()
        assert server._bench_window_facts(3600.0)["protected"] == frozenset({CHAT})
        lmstudio_jobs.open_window(server.LEDGER_DIR, time.time(), 7200, "maintainer OK")
        facts = server._bench_window_facts(3600.0)
        assert facts["window"] and facts["max_s"] == 3600.0 and facts["now"] > 0, facts
        assert server._bench_unload_chat({"chat": CHAT}) == (True, f"unloaded {CHAT}")
        assert [a for a in fake.argv() if a[:1] == ["unload"]] == [["unload", CHAT]]


def t_doctor_shows_the_role_only_when_there_is_something_to_say():
    with host(SYSTEM_OWNER) as _h:
        lines = server._lmstudio_role_doctor_lines()
        assert lines and lines[0].startswith("lm studio role: shared (owner system:"), lines
    with host(None) as _h, stubbed(_detected_owner=lambda: None):
        assert server._lmstudio_role_doctor_lines() == []


# ---- T-K37 (Phase 8, FR-K26): the one conflicting predicate behind the handshake -------------
PARTNER = "system:lmstudio-health.timer"
STRANGER = "user:lmstudio-model-pin.timer"
NOT_ACKED = "has not acknowledged the keeper lease"


def _lease_table(**lease):
    """A parsed [lmstudio] table whose lease names PARTNER (both units conflicting)."""
    sub = {"ack_file": host_abs("/run/test-keeper-ack.json"), "partners": [PARTNER], **lease}
    return lo.parse({"owner": "system:lmstudio.service",
                     "conflicting_units": [PARTNER, STRANGER], "lease": sub})


def t_k37_undeferred():
    """T-K37, EC-K15, EC-K18: a partner with a live handshake is not conflicting; without one
    it is, naming why; a non-partner always is; without [lmstudio.lease] the answer is the
    first active ref, as first_active gives it (RT-K7)."""
    cfg = _lease_table()
    assert cfg.lease is not None and not cfg.problems, cfg
    live = (True, "")
    assert lo.undeferred([PARTNER], cfg, live) is None, "deferring partner: not conflicting"
    assert lo.undeferred([], cfg, live) is None
    for why in (NOT_ACKED, "acknowledgement 400 s old",
                "acknowledged another claim",                     # EC-K15: the old claim
                "says it is not deferring: malformed: no claim"):  # EC-K18
        assert lo.undeferred([PARTNER], cfg, (False, why)) == (PARTNER, why), why
    assert lo.undeferred([STRANGER], cfg, live) == (STRANGER, ""), "never deferred"
    assert lo.undeferred([PARTNER, STRANGER], cfg, live) == (STRANGER, ""), \
        "a deferring partner does not hide a non-partner behind it"
    assert lo.undeferred([PARTNER], cfg, None) == (PARTNER, NOT_ACKED), "no handshake read"
    plain = lo.parse({"owner": "system:lmstudio.service",
                      "conflicting_units": [PARTNER, STRANGER]})
    assert plain.lease is None
    for active in ([PARTNER], [STRANGER, PARTNER], [PARTNER, STRANGER]):
        assert lo.undeferred(active, plain, live) == (active[0], ""), active   # RT-K7
    assert lo.undeferred([], plain, None) is None


def t_n1_an_unreadable_partner_fails_closed():
    """Gate N1: with [lmstudio.lease], a partner whose is-active state could not be read
    counts as active and not deferring, even beside a live handshake; a readable answer is
    judged as before. unit_state() reads systemctl's word: True, False or None (unreadable)."""
    for word in ("active", "activating\n", "reloading", "refreshing"):
        assert lo.unit_state(word) is True, word
    for word in ("inactive", "failed\n", "deactivating", "maintenance"):
        assert lo.unit_state(word) is False, word
    for word in ("", "Failed to connect to bus: No such file", "timeout", None):
        assert lo.unit_state(word) is None, word
    cfg = _lease_table()
    assert lo.undeferred([PARTNER], cfg, (True, ""), unreadable={PARTNER}) == \
        (PARTNER, lo.UNREADABLE), "unreadable: never deferring"
    assert lo.undeferred([PARTNER], cfg, (True, ""), unreadable=set()) is None


def rt_d3_sentences_keep_the_owner_text_and_labels_keep_the_ref():
    """RT-D3 (bug_keeper_lease_laptop_lows L-K8d, FR-13): only the label `owner <X>` prints the
    configured ref (keeper.where_text); every sentence keeps owner_text()'s wording. A guard:
    the fix must not reach into the prose. Pure, no double."""
    owner = "system:lmstudio.service"
    down = lo.owner_text_for("owner-down", owner, None)
    assert "lmstudio.service" in down and "system:" not in down, down
    busy = lo.owner_text_for("owner-busy", owner, "activating")
    assert busy.startswith("LM Studio's owner lmstudio.service is activating"), busy
    shared = lo.Role(lo.SHARED, owner, "configured")
    assert OWNED_BY in (lo.lifecycle_refusal(shared, "quit") or ""), "the sentence form"
    assert lo.role_line(shared).startswith(f"lm studio role: shared (owner {owner})"), \
        lo.role_line(shared)


# ---- the Windows port: a system without systemd, and what it records about a process ----------
UNIT_TABLE = {"owner": "system:lmstudio.service", "keeper": "on",
              "conflicting_units": [PARTNER, STRANGER],
              "protected_identifiers": ["kept-x"]}


def t_port_a_table_that_names_units_is_refused_where_there_is_no_systemd():
    """A "system:<unit>" / "user:<unit>" ref names a systemd unit. On a system without
    systemd (Windows) on_host() refuses a table that names one, as every invalid table is
    refused: owner "external", the keeper off, nothing else of the table used, and one
    problem per key, each saying what to write instead. A table that names no unit is used
    as it is: owner "external" with the keeper, the hold files and the protected identifiers.
    Where the system has systemd nothing changes. Pure, over both answers, on both systems;
    then the real read_config() and this system's own answer (REAL_UNIT_HOST: the staging's
    stand-in is set aside for these lines)."""
    units = lo.parse(UNIT_TABLE)
    assert not units.problems, "a valid table as such: the grammar is one on both systems"
    assert lo.on_host(units, True) == units, "systemd: used as written"
    refused = lo.on_host(units, False)
    assert (refused.owner, refused.keeper, refused.conflicting_units) == \
        (lo.OWNER_EXTERNAL, "auto", ()), refused
    assert refused.protected_identifiers == () and refused.lease is None and refused.present
    owner_line, units_line = refused.problems
    assert owner_line == ('[lmstudio] owner = "system:lmstudio.service" names a systemd unit, '
                          'and this system has no systemd: write owner = "external" for an LM '
                          "Studio that another program starts (IgorLM then never starts or "
                          "stops it)"), owner_line
    assert units_line.startswith("[lmstudio] conflicting_units names systemd units "
                                 f"({PARTNER}, {STRANGER}), and this system has no systemd: "
                                 "remove the key"), units_line
    leased = lo.on_host(_lease_table(), False)
    assert len(leased.problems) == 3 and leased.lease is None, leased
    assert leased.problems[2] == ("[lmstudio] lease: its partners are systemd units, and this "
                                  "system has no systemd: remove the [lmstudio.lease] table")
    r = lo.role(True, refused, None)
    assert r.name == lo.SHARED and r.owner == lo.OWNER_EXTERNAL and "no systemd" in r.why, r
    assert keeper.eligible(r.name, refused.keeper, refused.problems)[0] is False
    assert any("no systemd" in line for line in lo.doctor_lines(r, refused)), "doctor says it"
    for owner in ("user:lmstudio.service", "system:x.service"):
        assert lo.on_host(lo.parse({"owner": owner}), False).problems, owner
    # what such a system's own tables look like: no unit, so nothing to refuse
    for table in ({"owner": "external", "keeper": "on", "protected_identifiers": ["kept-x"],
                   "external_hold_files": [host_abs("/run/lmstudio-hold")],
                   "recovery": "start LM Studio from the Start menu"},
                  {"owner": "igorlm", "keeper": "on"}, {}):
        cfg = lo.parse(table)
        assert not cfg.problems and lo.on_host(cfg, False) == cfg, table
    assert lo.on_host(lo.Config(), False) == lo.Config(), "no table"
    bad = lo.parse({"owner": "root"})
    assert lo.on_host(bad, False) == bad, "an invalid table keeps its own problems"
    shared = lo.role(True, lo.on_host(lo.parse({"owner": "external"}), False), None)
    assert shared.name == lo.SHARED and keeper.eligible(shared.name, "auto")[0] is True, \
        "the shared role and its keeper, with the owner such a system has"
    # the real reader, with this system's own answer
    stand_in, lo.unit_host = lo.unit_host, REAL_UNIT_HOST
    try:
        write_cfg(SYSTEM_OWNER)
        got = lo.read_config()
        if lo.unit_host():
            assert got == lo.parse({"owner": "system:lmstudio.service"}), got
            assert 'owner = "system:<unit>"' in lo.owner_hint()
        else:
            assert got.owner == lo.OWNER_EXTERNAL and got.problems == (owner_line,), got
            assert lo.owner_hint() == 'owner = "external"', lo.owner_hint()
            view_only = lo.role_line(lo.role(False, lo.Config(), None))
            assert 'name it with [lmstudio] owner = "external" in backends.toml' in view_only
        write_cfg('owner = "external"\nkeeper = "on"')
        got = lo.read_config()
        assert (got.owner, got.keeper, got.problems) == ("external", "on", ()), got
    finally:
        lo.unit_host = stand_in
        write_cfg()


def t_port_a_path_in_the_table_names_one_place():
    """`external_hold_files`, and the lease's `ack_file` and `file`, must be absolute paths.
    "Absolute" is the host layer's one rule (hostpaths.absolute), not this Python's own
    os.path.isabs, which changed between versions: on Windows a path with no drive ("/run/x",
    "\\x") or with a drive and no root ("C:x") depends on where the daemon stands, so it is
    refused on Python 3.11 and 3.13 alike; with its drive it is accepted, in either slash. On
    Linux the rule is what it was. Pure."""
    from igorlm.hostos import WINDOWS
    base = {"owner": "system:lmstudio.service", "conflicting_units": [PARTNER]}

    def refused(path):
        hold = lo.parse({"external_hold_files": [path]}).problems
        lease = lo.parse({**base, "lease": {"ack_file": path, "partners": [PARTNER]}}).problems
        named = lo.parse({**base, "lease": {"ack_file": host_abs("/run/a.json"), "file": path,
                                            "partners": [PARTNER]}}).problems
        assert bool(hold) == bool(lease) == bool(named), (path, hold, lease, named)
        return bool(hold)
    for relative in ("hold", "run/hold", "./hold", ""):
        assert refused(relative), relative
    assert not refused(host_abs("/run/lmstudio-hold"))
    if WINDOWS:
        for loose in ("/run/lmstudio-hold", "\\run\\hold", "C:hold", "C:"):
            assert refused(loose), f"{loose!r} has no drive or no root: not absolute here"
        for whole in ("C:\\run\\hold", "c:/run/hold", "\\\\server\\share\\hold"):
            assert not refused(whole), whole
    else:
        assert not refused("/run/lmstudio-hold") and refused("C:\\run\\hold")


def _a_services_process():
    """(pid, the owner detection must name) of a real process that the system itself records
    as a service's and not IgorLM's, or None when this machine shows none. Windows: the
    System process (pid 4), always in the services' session. Linux: the first process whose
    cgroup is a service under system.slice (a machine without systemd has none)."""
    from igorlm.hostos import procs as hostprocs
    if hostprocs.cgroup(os.getpid()) is None:
        return (4, lo.OWNER_EXTERNAL) if hostprocs.service_session(4) else None
    for pid in hostprocs.pids():
        text = hostprocs.cgroup(pid) or ""
        leaf = text.strip().splitlines()[0].rsplit("/", 1)[-1] if text.strip() else ""
        if "/system.slice/" in text and leaf.endswith(".service") and len(text.split()) == 1 \
                and text.startswith("0::/system.slice/" + leaf):
            return pid, "system:" + leaf
    return None


def t_port_detection_reads_what_this_system_records():
    """detect_owner() over real processes, through the host layer: a process the system
    records as a service's (Linux: its cgroup is a service that is not IgorLM's; Windows,
    which has no cgroups: it runs in the services' session and this process does not) is
    detected, with the owner this system can name for it (the unit ref; "external" where
    there are no units). This test's own process and a child it starts are never detected,
    nor is a pid that names no process. No double; where the machine shows no service's
    process (Linux without systemd) only the negative half runs, and the test says so."""
    from igorlm.hostos import procs as hostprocs
    assert lo.detect_owner(os.getpid()) is None, "this process is no service's"
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])
    try:
        assert lo.detect_owner(child.pid) is None, "what this process started is its own"
    finally:
        child.kill()
        child.wait(10)
    assert lo.detect_owner(2 ** 30 + 1) is None, "no such process"
    found = _a_services_process()
    if hostprocs.service_session(os.getpid()) is True:
        print("NOTE t_port_detection: this suite runs in the services' session itself, where "
              "nothing is detected (IgorLM there could have started it)")
        assert found is None or lo.detect_owner(found[0]) is None
    elif found is None:
        print("NOTE t_port_detection: this machine shows no service's process, so only the "
              "negative half ran")
    else:
        pid, owner = found
        assert lo.detect_owner(pid) == owner, (pid, owner, lo.detect_owner(pid))
    # the role and its sentence for an owner the system could not name a unit for
    r = lo.role(True, lo.Config(), lo.OWNER_EXTERNAL)
    assert (r.name, r.owner, r.detected) == (lo.SHARED, "external", "external"), r
    assert r.why == ("detected: LM Studio runs as a service of this system that IgorLM did "
                     'not start; set [lmstudio] owner = "external" in backends.toml to say so')
    assert lo.doctor_lines(r, lo.Config())[1] == \
        '  WARN: configure [lmstudio] owner = "external" in backends.toml'
    assert lo.lifecycle_refusal(r, "Quit LM Studio"), "detected: IgorLM does not stop it"


TESTS = [t_k1_this_host_is_loopback_or_the_explicit_lmstudio_host,
         t_k2_applies_and_is_this_host_agree_row_by_row,
         t_k3_the_table_variants,
         t_k4_an_invalid_table_fails_safe_to_external_and_the_shared_role,
         t_k5_the_role_truth_table,
         t_k6_the_cgroup_classifier,
         t_k7_the_owner_down_plan,
         t_k8_the_shared_role_runs_lms_only_while_the_api_answers,
         tm_k1_the_launcher_refuses_every_plan_in_the_shared_role,
         tm_k3_the_shared_role_never_starts_stops_or_signals_lm_studio,
         rt_k2_the_own_role_launcher_is_unchanged,
         tm_k4_a_user_unit_owner_gets_only_systemctl_user_start,
         tm_k5_shared_lms_needs_the_api_and_never_wakes,
         tm_k7_free_until_needed_leaves_foreign_instances_when_shared,
         t_link_toggles_are_refused_where_another_system_owns_lm_studio,
         t_k10_owned_identifiers,
         rt01_unload_refusal_keeps_the_chat_model_where_another_system_owns_lm_studio,
         rtm03_the_runner_and_the_reload_keep_the_chat_model_when_shared,
         t_k35_protected_identifiers_are_parsed_or_fail_safe,
         t_k39_unload_refusal_protects_until_a_window_is_open,
         t_k39_the_kept_line_never_reads_as_an_unload,
         t_k43_every_lms_unload_runs_behind_the_unload_refusal,
         tm_k13_the_runner_keeps_a_protected_identifier_until_a_window_opens,
         t_doctor_shows_the_role_only_when_there_is_something_to_say,
         t_k37_undeferred,
         t_n1_an_unreadable_partner_fails_closed,
         rt_d3_sentences_keep_the_owner_text_and_labels_keep_the_ref,
         t_port_a_table_that_names_units_is_refused_where_there_is_no_systemd,
         t_port_a_path_in_the_table_names_one_place,
         t_port_detection_reads_what_this_system_records]

if __name__ == "__main__":
    write_cfg()
    failed = 0
    for t in TESTS:
        t0 = time.monotonic()
        try:
            t()
            print(f"PASS {t.__name__} ({time.monotonic() - t0:.1f}s)")
        except Exception as e:                           # report every failure, keep going
            failed += 1
            print(f"FAIL {t.__name__}: {type(e).__name__}: {e}")
    print(f"{len(TESTS) - failed}/{len(TESTS)} passed")
    sys.exit(1 if failed else 0)
