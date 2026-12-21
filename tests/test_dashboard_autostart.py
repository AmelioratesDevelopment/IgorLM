#!/usr/bin/env python3
"""feature_dashboard Phase 6 FR-23: "Start IgorLM at login" on the REAL daemon app (TM-5;
T-65, EC-32).

Pinned:

  * T-65: POST /settings/api/autostart is in settings_page.ROUTES and behind the guard: a
    foreign Host, a forwarded request, a cross-site request, a foreign Origin, a missing token
    and a non-JSON body are refused, and none of them runs `enable` or `disable`; a body that is
    not {"enabled": bool} is 400 and runs nothing,
  * TM-5 round trip: Home's payload carries {"autostart": {"available", "reason", "enabled",
    "units"}} read with `systemctl --user is-enabled`; POST {"enabled": true} runs exactly
    `systemctl --user enable <balancer unit>` then `enable <daemon unit>` and answers 200 with
    the Home payload, now on; {"enabled": false} runs `disable` on both. No call carries --now
    and nothing is started, stopped or restarted: the same daemon (boot_id) answers after,
  * EC-32: an enable (or disable) that fails, as for a masked unit, answers 503 with
    systemctl's error, and the unit it had already changed is changed back, so the state is
    unchanged; when that undo fails too, the answer names the unit left changed,
  * a daemon systemd did not start (another MainPID), or units whose state cannot be read (no
    user manager), shows the switch unavailable with the reason, and the POST is 409 and runs
    nothing.

MOCKING (RULE 5): TM-5, APPROVED by the user 2026-11-18 (the plan's Phase 6 addendum): a fake
`systemctl` executable first on PATH, recording its argv for `is-enabled`, `enable` and
`disable`. It also answers `show` for the staged daemon unit with the MainPID the test names
(this process, which runs the daemon app in process, or another one), as TM-1's does. It keeps
each staged unit's enabled state in a staged file, fails `enable`/`disable` for a unit the test
marks (a masked unit; or `disable` alone, for a change that cannot be undone), and refuses
(exit 64) every other call, including any with --now.
Nothing else is doubled: the daemon is igorlm/server.py's own app, and the route, the guard
and service_control are the real code. Why a fake: the real call would enable or disable the
live user units, which the hard rules forbid in tests. The test checks that PATH resolves
`systemctl` to the fake before anything runs.

On Windows the units are real and nothing stands in for the manager (tests/unit_fixture.py).
Both units are real scheduled tasks under names of this suite's own; "starts at login" is each
task's real logon trigger, read back from Task Scheduler. The unit-managed daemon is the real
igorlm/server.py, started through the daemon unit's task (`schtasks /Run`) under its real
supervisor, in this suite's staged environment (tests/unit_env.py); the balancer's task runs a
stand-in that only sleeps and is never started. Each case above has a twin (`...w`) that reads
what happened: the two triggers, and that the daemon's supervisor was asked nothing, still
runs the same process, and the balancer's unit was not started. There:

  * a unit that cannot be changed (Linux: a masked unit) is a unit whose task is not installed;
  * a daemon its unit did not start is the daemon app this test process runs itself;
  * units that cannot be read are the same app with no schtasks.exe on PATH;
  * the one rule with no twin is "the undo fails too": no real task can be made to accept one
    change and refuse the next, and the words for it are service_control._undo()'s, one piece
    of code for both managers, which the Linux case pins.

HERMETIC, as tests/test_dashboard_api.py: balancer_stage.stage() points HOME and the config
files into a throwaway directory before anything is imported; no `lms` exists; LM Studio, the
balancer and the vision port are closed ports; the unit names are staged ones only the fake
answers for.

Run: .venv/bin/python tests/test_dashboard_autostart.py (from the repo root)
"""
import json
import os
import shutil
import stat
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))
import balancer_stage as st  # noqa: E402
import bench_fixture as fx  # noqa: E402

FILES = st.stage("igorlm-dash-autostart-")
FILES.write_toml(st.toml_engine("local", st.closed_url(), "test-local-model"))
_NOWHERE = os.path.join(tempfile.gettempdir(), "no-such-dir-igorlm-dash-autostart")
import unit_fixture as uf  # noqa: E402  (after stage(): the units are made in the staged home)

UNITS_W = uf.Units("tm5") if uf.TASKS else None    # Windows: real units of this suite's own
DAEMON_UNIT = UNITS_W.daemon_unit if UNITS_W else "igorlm-test-tm5.service"
BALANCER_UNIT = UNITS_W.balancer_unit if UNITS_W else "igorlm-test-tm5-balancer.service"
os.environ.update({
    "IGORLM_LMS": os.path.join(_NOWHERE, "lms"),
    "IGORLM_NVIDIA_SMI": os.path.join(_NOWHERE, "nvidia-smi"),
    "IGORLM_CLEW_MCP": os.path.join(_NOWHERE, "clew-mcp"),
    "IGORLM_LMSTUDIO": st.closed_url() + "/v1",
    "IGORLM_VISION_PORT": st.closed_url().rsplit(":", 1)[1],
    "IGORLM_LMSTUDIO_HOME": tempfile.mkdtemp(prefix="igorlm-dash-autostart-lms-"),
    "IGORLM_DAEMON_UNIT": DAEMON_UNIT,
    "IGORLM_BALANCER_UNIT": BALANCER_UNIT,
    "IGORLM_AUTORESOLVE": "0",
    "IGORLM_EVIDENCE_HOLDOUT": "0",
})
for _k in ("IGORLM_CHAT_MODEL", "IGORLM_CHAT_CTX", "IGORLM_CHAT_PARALLEL",
           "IGORLM_LMS_WAKE_GATE", "IGORLM_BALANCER_PORT", "IGORLM_FOOTER",
           "IGORLM_LEDGER", "XDG_STATE_HOME", "CLEW_STATE_HOME"):
    os.environ.pop(_k, None)

FAKE_DIR = tempfile.mkdtemp(prefix="igorlm-dash-autostart-fake-")
FAKE_BIN = os.path.join(FAKE_DIR, "bin")
FAKE_SYSTEMCTL = os.path.join(FAKE_BIN, "systemctl")
ARGV_LOG = os.path.join(FAKE_DIR, "argv.log")
os.environ.update({"PATH": FAKE_BIN + os.pathsep + os.environ.get("PATH", ""),
                   "FAKE_SYSTEMCTL_DIR": FAKE_DIR, "FAKE_DAEMON_UNIT": DAEMON_UNIT,
                   "FAKE_UNITS": f"{BALANCER_UNIT} {DAEMON_UNIT}"})

# TM-5's fake systemctl. It answers only for the two staged unit names, records every argv, and
# never runs the real systemctl.
FAKE_SOURCE = r'''#!{python}
import json, os, sys
D = os.environ["FAKE_SYSTEMCTL_DIR"]
DAEMON = os.environ["FAKE_DAEMON_UNIT"]
UNITS = os.environ["FAKE_UNITS"].split()
args = sys.argv[1:]
with open(os.path.join(D, "argv.log"), "a") as f:
    f.write(json.dumps(args) + "\n")
if len(args) < 3 or args[0] != "--user" or args[2] not in UNITS:
    print("fake systemctl: not a staged call", file=sys.stderr)
    sys.exit(64)
verb, unit = args[1], args[2]

def path(name):
    return os.path.join(D, unit + "." + name)

def read(name, default=""):
    try:
        with open(path(name)) as f:
            return f.read().strip()
    except OSError:
        return default

if verb == "show" and unit == DAEMON:
    print("LoadState=loaded")
    print("ActiveState=active")
    print("MainPID=" + read("mainpid", "0"))
    print("ActiveEnterTimestampMonotonic=1000000")
    print("ExecStart={{ path=/x ; argv[]=/x/python /x/igorlm/server.py --transport http ; }}")
elif verb == "is-enabled" and len(args) == 3:
    if os.environ.get("FAKE_NO_MANAGER"):
        print("Failed to connect to bus: No medium found", file=sys.stderr)
        sys.exit(1)
    state = read("enabled", "disabled")
    print(state)
    sys.exit(0 if state == "enabled" else 1)
elif verb in ("enable", "disable") and len(args) == 3:
    if read("masked") or (verb == "disable" and read("fail-disable")):
        print(f"Failed to {{verb}} unit: Unit file {{unit}} is masked.", file=sys.stderr)
        sys.exit(1)
    with open(path("enabled"), "w") as f:
        f.write("enabled" if verb == "enable" else "disabled")
    print("Created symlink." if verb == "enable" else "Removed symlink.", file=sys.stderr)
else:
    print("fake systemctl: not a staged call", file=sys.stderr)
    sys.exit(64)
'''


def install_fake():
    os.makedirs(FAKE_BIN, exist_ok=True)
    with open(FAKE_SYSTEMCTL, "w") as f:
        f.write(FAKE_SOURCE.format(python=sys.executable))
    os.chmod(FAKE_SYSTEMCTL, os.stat(FAKE_SYSTEMCTL).st_mode | stat.S_IXUSR)
    assert shutil.which("systemctl") == FAKE_SYSTEMCTL, shutil.which("systemctl")


if uf.SYSTEMD:
    install_fake()                # before the daemon app exists: nothing can reach the real one

from igorlm import balancer as bal  # noqa: E402
from igorlm import dashboard_state as ds  # noqa: E402
from igorlm import server  # noqa: E402
from igorlm import settings_page as sp  # noqa: E402
from igorlm import service_control as sc_  # noqa: E402
import settings_daemon as sd  # noqa: E402

BAL_SRV, BAL_BASE = st.serve(bal.Handler)
os.environ["IGORLM_BALANCER"] = BAL_BASE + "/v1"
server.BALANCER = BAL_BASE + "/v1"
DAEMON = sd.Daemon(server.server)
HOST = DAEMON.host
os.environ["IGORLM_DAEMON_PORT"] = str(DAEMON.port)
AUTOSTART = "/settings/api/autostart"
UNITS = (BALANCER_UNIT, DAEMON_UNIT)
CHANGING = {"enable", "disable", "start", "stop", "restart", "kill", "mask", "unmask"}


# ---- the fake's staged state ------------------------------------------------------------------
def unit_file(unit, name):
    return os.path.join(FAKE_DIR, f"{unit}.{name}")


def stage(*, mainpid=None, enabled=(), masked=(), fail_disable=(), no_manager=False):
    """The fake's world: the daemon unit's MainPID (default: this process, which runs the
    daemon app), the enabled units, the masked ones, the ones whose `disable` fails; the argv
    log is cleared."""
    with open(unit_file(DAEMON_UNIT, "mainpid"), "w") as f:
        f.write(str(os.getpid() if mainpid is None else mainpid))
    for unit in UNITS:
        with open(unit_file(unit, "enabled"), "w") as f:
            f.write("enabled" if unit in enabled else "disabled")
        masked_file = unit_file(unit, "masked")
        if unit in masked:
            with open(masked_file, "w") as f:
                f.write("1")
        elif os.path.exists(masked_file):
            os.remove(masked_file)
        fail_file = unit_file(unit, "fail-disable")
        if unit in fail_disable:
            with open(fail_file, "w") as f:
                f.write("1")
        elif os.path.exists(fail_file):
            os.remove(fail_file)
    if no_manager:
        os.environ["FAKE_NO_MANAGER"] = "1"
    else:
        os.environ.pop("FAKE_NO_MANAGER", None)
    with open(ARGV_LOG, "w"):
        pass


def states():
    out = {}
    for unit in UNITS:
        with open(unit_file(unit, "enabled")) as f:
            out[unit] = f.read().strip()
    return out


def calls():
    try:
        with open(ARGV_LOG) as f:
            return [json.loads(line) for line in f if line.strip()]
    except FileNotFoundError:
        return []


def changes():
    """The logged calls that would change a unit (every verb but show and is-enabled)."""
    return [argv for argv in calls() if len(argv) > 1 and argv[1] in CHANGING]


def no_now_and_nothing_stopped():
    for argv in calls():
        assert "--now" not in argv, argv
        assert not {"start", "stop", "restart", "kill"} & set(argv), argv


# ---- requests -----------------------------------------------------------------------------------
TARGET = {"port": DAEMON.port, "host": HOST}       # the daemon the requests below go to


def request(method, path, host=None, **kw):
    return sd.request(TARGET["port"], method, path, host or TARGET["host"], **kw)


def token():
    import re
    status, _h, body = request("GET", "/settings")
    assert status == 200, status
    m = re.search(rb'name="igorlm-token" content="([^"]+)"', body)
    assert m, "the page embeds the token"
    return m.group(1).decode()


def post(payload, tok=None, host=None, origin=None, ctype="application/json", headers=None,
         raw=None):
    host = host or TARGET["host"]
    return request("POST", AUTOSTART, host=host, origin=origin or f"http://{host}",
                   ctype=ctype, token=token() if tok is None else tok,
                   body=raw if raw is not None else json.dumps(payload).encode(),
                   headers=headers)


def home():
    status, _h, body = request("GET", "/settings/api/home")
    assert status == 200, (status, body[:300])
    return json.loads(body)


def error(body):
    return json.loads(body)["error"]


def needs_systemd():
    if not uf.SYSTEMD:
        raise fx.Skip(uf.NOT_SYSTEMD)


def needs_tasks():
    if not uf.TASKS:
        raise fx.Skip(uf.NOT_HERE)


# ---- the tests ----------------------------------------------------------------------------------
def tm5_the_fake_is_the_systemctl_on_path():
    if not uf.SYSTEMD:
        raise fx.Skip("there is no stand-in for the service manager on this system: the "
                      "units are real ones of this suite's own (tests/unit_fixture.py)")
    assert shutil.which("systemctl") == FAKE_SYSTEMCTL, shutil.which("systemctl")


def t65_the_route_is_a_guarded_post_and_a_refused_request_runs_nothing():
    needs_systemd()
    assert sp.ROUTES.get(AUTOSTART) == "POST", sp.ROUTES.get(AUTOSTART)
    stage()
    tok = token()
    body = json.dumps({"enabled": True}).encode()
    cases = {
        "foreign Host": post(None, tok=tok, host="evil.example:1236", raw=body),
        "foreign Origin": post(None, tok=tok, origin="http://evil.example", raw=body),
        "X-Forwarded-For": post(None, tok=tok, raw=body,
                                headers={"X-Forwarded-For": "127.0.0.1"}),
        "cross-site": post(None, tok=tok, raw=body, headers={"Sec-Fetch-Site": "cross-site"}),
        "no token": post(None, tok="", raw=body),
        "wrong token": post(None, tok="x" + tok, raw=body),
        "not JSON": post(None, tok=tok, ctype="text/plain", raw=body),
    }
    for label, (status, h, resp) in cases.items():
        assert status in (403, 415), (label, status, resp[:300])
        assert h.get("x-frame-options") == "DENY" and "error" in json.loads(resp), (label, h)
    for bad in ({}, {"enabled": "yes"}, {"enabled": 1}, {"enabled": None}, [True]):
        status, _h, resp = post(bad, tok=tok)
        assert status == 400, (bad, status, resp[:300])
    assert changes() == [], changes()
    assert states() == {u: "disabled" for u in UNITS}, states()


def tm5_home_shows_the_switch_and_a_round_trip_enables_then_disables_both_units():
    needs_systemd()
    stage()
    before = home()
    a = before["autostart"]
    assert a == {"available": True, "reason": None, "enabled": False,
                 "units": [{"unit": BALANCER_UNIT, "state": "disabled"},
                           {"unit": DAEMON_UNIT, "state": "disabled"}]}, a
    assert [argv for argv in calls() if argv[1] == "is-enabled"] == \
        [["--user", "is-enabled", u] for u in UNITS], calls()

    stage()
    status, _h, body = post({"enabled": True})
    assert status == 200, (status, body[:300])
    doc = json.loads(body)
    assert doc["autostart"]["enabled"] is True and doc["autostart"]["available"], doc
    assert [s["state"] for s in doc["autostart"]["units"]] == ["enabled", "enabled"], doc
    assert changes() == [["--user", "enable", BALANCER_UNIT],
                         ["--user", "enable", DAEMON_UNIT]], calls()
    assert states() == {u: "enabled" for u in UNITS}, states()
    no_now_and_nothing_stopped()

    with open(ARGV_LOG, "w"):
        pass
    status, _h, body = post({"enabled": False})
    assert status == 200, (status, body[:300])
    assert json.loads(body)["autostart"]["enabled"] is False
    assert changes() == [["--user", "disable", BALANCER_UNIT],
                         ["--user", "disable", DAEMON_UNIT]], calls()
    assert states() == {u: "disabled" for u in UNITS}, states()
    no_now_and_nothing_stopped()
    after = home()
    assert after["boot_id"] == before["boot_id"], "the same daemon still answers"


def tm5_turning_on_when_one_unit_is_already_enabled_enables_the_other():
    needs_systemd()
    stage(enabled=(BALANCER_UNIT,))
    a = home()["autostart"]
    assert a["enabled"] is False and a["available"], "on only when every unit is enabled"
    status, _h, body = post({"enabled": True})
    assert status == 200 and json.loads(body)["autostart"]["enabled"] is True, body[:300]
    assert states() == {u: "enabled" for u in UNITS}, states()
    no_now_and_nothing_stopped()


def ec32_a_failed_enable_shows_the_error_and_leaves_the_state_unchanged():
    needs_systemd()
    stage(masked=(DAEMON_UNIT,))
    status, _h, body = post({"enabled": True})
    assert status == 503, (status, body[:300])
    msg = error(body)
    assert "masked" in msg and DAEMON_UNIT in msg and "as they were" in msg, msg
    assert changes() == [["--user", "enable", BALANCER_UNIT],
                         ["--user", "enable", DAEMON_UNIT],
                         ["--user", "disable", BALANCER_UNIT]], calls()
    assert states() == {u: "disabled" for u in UNITS}, "the balancer was changed back"
    a = home()["autostart"]
    assert a["enabled"] is False and a["available"], a
    no_now_and_nothing_stopped()


def ec32_a_failed_disable_changes_the_first_unit_back_on():
    needs_systemd()
    stage(enabled=UNITS, masked=(DAEMON_UNIT,))
    status, _h, body = post({"enabled": False})
    assert status == 503 and "masked" in error(body), (status, body[:300])
    assert changes()[-1] == ["--user", "enable", BALANCER_UNIT], calls()
    assert states() == {u: "enabled" for u in UNITS}, states()
    no_now_and_nothing_stopped()


def ec32_a_unit_that_cannot_be_changed_back_is_named():
    """The worst case: enabling the daemon fails, and disabling the balancer again fails too.
    The answer says the balancer is left enabled, and Home shows it so."""
    if not uf.SYSTEMD:
        raise fx.Skip("no real scheduled task can be made to accept one change and refuse "
                      "the next; the words for a unit left changed are "
                      "service_control._undo()'s, one piece of code for both managers, which "
                      "this case pins where the manager is the approved stand-in")
    stage(masked=(DAEMON_UNIT,), fail_disable=(BALANCER_UNIT,))
    status, _h, body = post({"enabled": True})
    assert status == 503, (status, body[:300])
    msg = error(body)
    assert "masked" in msg and BALANCER_UNIT in msg and "now enabled" in msg, msg
    assert "as they were" not in msg, msg
    assert states() == {BALANCER_UNIT: "enabled", DAEMON_UNIT: "disabled"}, states()
    units = {u["unit"]: u["state"] for u in home()["autostart"]["units"]}
    assert units == states(), units
    no_now_and_nothing_stopped()


def ec32_a_unit_whose_state_was_not_read_changes_nothing():
    """service_control.set_start_at_login() given an AtLogin with a read error (or no units)
    returns before any call: the undo bookkeeping needs every unit's state. Under TM-5, so a
    regression would show in the argv log instead of reaching a real systemctl."""
    needs_systemd()
    from igorlm import service_control as sc
    stage()
    unread = sc.at_login_of((sc.Enabled(BALANCER_UNIT, "enabled", True),
                             sc.Enabled(DAEMON_UNIT, "", False, "Failed to connect to bus")))
    for on in (True, False):
        o = sc.set_start_at_login(on, unread)
        assert o.ok is False and "Failed to connect to bus" in o.message, o
        assert "nothing was changed" in o.message, o
        assert o.argv == ("systemctl", "--user", "is-enabled", DAEMON_UNIT), o
        empty = sc.set_start_at_login(on, sc.at_login_of(()))
        assert empty.ok is False and "nothing was changed" in empty.message, empty
    assert changes() == [], calls()
    assert states() == {u: "disabled" for u in UNITS}, states()


def fr23_a_daemon_systemd_did_not_start_cannot_change_it():
    needs_systemd()
    stage(mainpid=1)
    a = home()["autostart"]
    assert a["available"] is False and a["reason"] == ds.AUTOSTART_UNMANAGED, a
    assert a["enabled"] is False, "the units' state is still shown"
    status, _h, body = post({"enabled": True})
    assert status == 409 and error(body) == ds.AUTOSTART_UNMANAGED, (status, body[:300])
    assert changes() == [], calls()
    assert states() == {u: "disabled" for u in UNITS}, states()


def fr23_units_that_cannot_be_read_cannot_be_changed():
    needs_systemd()
    stage(no_manager=True)
    try:
        a = home()["autostart"]
        assert a["available"] is False and a["enabled"] is None, a
        assert "Failed to connect to bus" in a["reason"], a
        status, _h, body = post({"enabled": True})
        assert status == 409 and "Failed to connect to bus" in error(body), body[:300]
        assert changes() == [], calls()
    finally:
        os.environ.pop("FAKE_NO_MANAGER", None)


# ---- the same rules on real units (Windows) ----------------------------------------------------
W_PORT = int(st.closed_url().rsplit(":", 1)[1])
_W = {}


def w_task(unit, kind):
    """Register `unit`'s task, not at login: the real daemon in the staged environment
    ("daemon") or the stand-in that only sleeps ("sleeper")."""
    stage_ = UNITS_W.stage
    argv = (uf.env_argv(_W["env"], uf.SERVER, "--transport", "http", "--host", "127.0.0.1",
                        "--port", str(W_PORT)) if kind == "daemon" else
            uf.env_argv(_W["env"], stage_.standin, ROOT, stage_.out, "balancer", "sleep"))
    UNITS_W.register(unit, argv, restart="no")


def w_managed():
    """The unit-managed daemon: started once, through the daemon unit's real task; requests
    go to it from here on. Returns its main pid."""
    if not _W:
        env = dict(os.environ, IGORLM_DAEMON_PORT=str(W_PORT))
        _W["env"] = uf.write_env(os.path.join(UNITS_W.stage.dir, "environment.json"), env)
        w_task(BALANCER_UNIT, "sleeper")
        w_task(DAEMON_UNIT, "daemon")
        out = sc_.start(DAEMON_UNIT)
        assert out.ok, out
        _W["pid"] = UNITS_W.main_pid(DAEMON_UNIT)
        TARGET.update(port=W_PORT, host=f"127.0.0.1:{W_PORT}")
        deadline = time.monotonic() + 60
        while True:
            try:
                if request("GET", "/settings/api/home")[0] == 200:
                    break
            except OSError:
                pass
            assert time.monotonic() < deadline and UNITS_W.active(DAEMON_UNIT), \
                f"the unit's daemon does not answer:\n{UNITS_W.log(DAEMON_UNIT)}"
            time.sleep(0.2)
    TARGET.update(port=W_PORT, host=f"127.0.0.1:{W_PORT}")
    return _W["pid"]


def w_stage(*, enabled=(), not_installed=()):
    """The real tasks' state for one case: which start at login, and which are not installed
    (a unit that cannot be changed). The daemon's supervisor runs on either way."""
    w_managed()
    for unit, kind in ((BALANCER_UNIT, "sleeper"), (DAEMON_UNIT, "daemon")):
        w_task(unit, kind)                       # installed, not at login
        if unit in enabled:
            assert sc_.set_enabled(unit, True).ok
        if unit in not_installed:
            UNITS_W.unregister(unit)


def w_states():
    return {u: sc_.is_enabled(u).state for u in UNITS}


def w_nothing_started_or_stopped():
    """The switch never starts or stops a unit: the daemon's unit runs the process it ran,
    its supervisor was asked nothing, and the balancer's unit was never started."""
    assert UNITS_W.main_pid(DAEMON_UNIT) == _W["pid"], UNITS_W.notes(DAEMON_UNIT)
    assert UNITS_W.asked(DAEMON_UNIT) == [] and len(UNITS_W.started(DAEMON_UNIT)) == 1, \
        UNITS_W.notes(DAEMON_UNIT)
    assert not UNITS_W.active(BALANCER_UNIT) and UNITS_W.started(BALANCER_UNIT) == [], \
        UNITS_W.notes(BALANCER_UNIT)


def t65w_the_route_is_a_guarded_post_and_a_refused_request_changes_nothing():
    needs_tasks()
    assert sp.ROUTES.get(AUTOSTART) == "POST", sp.ROUTES.get(AUTOSTART)
    w_stage()
    tok = token()
    body = json.dumps({"enabled": True}).encode()
    cases = {
        "foreign Host": post(None, tok=tok, host="evil.example:1236", raw=body),
        "foreign Origin": post(None, tok=tok, origin="http://evil.example", raw=body),
        "X-Forwarded-For": post(None, tok=tok, raw=body,
                                headers={"X-Forwarded-For": "127.0.0.1"}),
        "cross-site": post(None, tok=tok, raw=body, headers={"Sec-Fetch-Site": "cross-site"}),
        "no token": post(None, tok="", raw=body),
        "wrong token": post(None, tok="x" + tok, raw=body),
        "not JSON": post(None, tok=tok, ctype="text/plain", raw=body),
    }
    for label, (status, h, resp) in cases.items():
        assert status in (403, 415), (label, status, resp[:300])
        assert h.get("x-frame-options") == "DENY" and "error" in json.loads(resp), (label, h)
    for bad in ({}, {"enabled": "yes"}, {"enabled": 1}, {"enabled": None}, [True]):
        status, _h, resp = post(bad, tok=tok)
        assert status == 400, (bad, status, resp[:300])
    assert w_states() == {u: "disabled" for u in UNITS}, w_states()
    w_nothing_started_or_stopped()


def tm5w_home_shows_the_switch_and_a_round_trip_enables_then_disables_both_tasks():
    needs_tasks()
    w_stage()
    before = home()
    assert before["daemon"]["managed"] is True, before["daemon"]
    a = before["autostart"]
    assert a == {"available": True, "reason": None, "enabled": False,
                 "units": [{"unit": BALANCER_UNIT, "state": "disabled"},
                           {"unit": DAEMON_UNIT, "state": "disabled"}]}, a
    status, _h, body = post({"enabled": True})
    assert status == 200, (status, body[:300])
    doc = json.loads(body)
    assert doc["autostart"]["enabled"] is True and doc["autostart"]["available"], doc
    assert [s["state"] for s in doc["autostart"]["units"]] == ["enabled", "enabled"], doc
    assert w_states() == {u: "enabled" for u in UNITS}, w_states()
    w_nothing_started_or_stopped()
    status, _h, body = post({"enabled": False})
    assert status == 200, (status, body[:300])
    assert json.loads(body)["autostart"]["enabled"] is False
    assert w_states() == {u: "disabled" for u in UNITS}, w_states()
    w_nothing_started_or_stopped()
    after = home()
    assert after["boot_id"] == before["boot_id"], "the same daemon still answers"


def tm5w_turning_on_when_one_task_is_already_enabled_enables_the_other():
    needs_tasks()
    w_stage(enabled=(BALANCER_UNIT,))
    a = home()["autostart"]
    assert a["enabled"] is False and a["available"], "on only when every unit is enabled"
    status, _h, body = post({"enabled": True})
    assert status == 200 and json.loads(body)["autostart"]["enabled"] is True, body[:300]
    assert w_states() == {u: "enabled" for u in UNITS}, w_states()
    w_nothing_started_or_stopped()


def ec32w_a_failed_enable_shows_the_error_and_leaves_the_state_unchanged():
    needs_tasks()
    w_stage(not_installed=(DAEMON_UNIT,))
    status, _h, body = post({"enabled": True})
    assert status == 503, (status, body[:300])
    msg = error(body)
    assert "not installed" in msg and DAEMON_UNIT in msg and "as they were" in msg, msg
    assert w_states() == {BALANCER_UNIT: "disabled", DAEMON_UNIT: "not-found"}, \
        "the balancer was changed back"
    a = home()["autostart"]
    assert a["enabled"] is False and a["available"], a
    w_nothing_started_or_stopped()


def ec32w_a_failed_disable_changes_the_first_task_back_on():
    needs_tasks()
    w_stage(enabled=(BALANCER_UNIT,), not_installed=(DAEMON_UNIT,))
    status, _h, body = post({"enabled": False})
    assert status == 503 and "not installed" in error(body), (status, body[:300])
    assert "as they were" in error(body), body[:300]
    assert w_states() == {BALANCER_UNIT: "enabled", DAEMON_UNIT: "not-found"}, w_states()
    w_nothing_started_or_stopped()


def ec32w_a_unit_whose_state_was_not_read_changes_nothing():
    needs_tasks()
    w_stage(enabled=(BALANCER_UNIT,))
    unread = sc_.at_login_of((sc_.Enabled(BALANCER_UNIT, "enabled", True),
                              sc_.Enabled(DAEMON_UNIT, "", False, "the task was not read")))
    for on in (True, False):
        o = sc_.set_start_at_login(on, unread)
        assert o.ok is False and "the task was not read" in o.message, o
        assert "nothing was changed" in o.message, o
        empty = sc_.set_start_at_login(on, sc_.at_login_of(()))
        assert empty.ok is False and "nothing was changed" in empty.message, empty
    assert w_states() == {BALANCER_UNIT: "enabled", DAEMON_UNIT: "disabled"}, w_states()


def fr23w_a_daemon_its_unit_did_not_start_cannot_change_it():
    needs_tasks()
    w_stage()
    TARGET.update(port=DAEMON.port, host=HOST)   # the app this process runs: no unit's
    a = home()["autostart"]
    assert a["available"] is False and a["reason"] == ds.AUTOSTART_UNMANAGED, a
    assert "Task Scheduler task" in a["reason"], a
    assert a["enabled"] is False, "the units' state is still shown"
    assert [u["state"] for u in a["units"]] == ["disabled", "disabled"], a
    status, _h, body = post({"enabled": True})
    assert status == 409 and error(body) == ds.AUTOSTART_UNMANAGED, (status, body[:300])
    assert w_states() == {u: "disabled" for u in UNITS}, w_states()


def fr23w_units_that_cannot_be_read_cannot_be_changed():
    needs_tasks()
    w_stage()
    TARGET.update(port=DAEMON.port, host=HOST)   # this process's app: its PATH is ours
    path = os.environ["PATH"]
    without = [d for d in path.split(os.pathsep)
               if d and not os.path.isfile(os.path.join(d, "schtasks.exe"))]
    tok = token()
    os.environ["PATH"] = os.pathsep.join(without)
    try:
        assert shutil.which("schtasks.exe") is None, shutil.which("schtasks.exe")
        a = home()["autostart"]
        assert a["available"] is False and a["enabled"] is None, a
        assert "schtasks.exe not found" in a["reason"], a
        status, _h, body = post({"enabled": True}, tok=tok)
        assert status == 409 and "schtasks.exe not found" in error(body), body[:300]
    finally:
        os.environ["PATH"] = path
    assert w_states() == {u: "disabled" for u in UNITS}, w_states()


def stop_everything():
    DAEMON.stop()
    BAL_SRV.shutdown()
    shutil.rmtree(FAKE_DIR, True)
    if UNITS_W:
        UNITS_W.close()


TESTS = [tm5_the_fake_is_the_systemctl_on_path,
         t65_the_route_is_a_guarded_post_and_a_refused_request_runs_nothing,
         tm5_home_shows_the_switch_and_a_round_trip_enables_then_disables_both_units,
         tm5_turning_on_when_one_unit_is_already_enabled_enables_the_other,
         ec32_a_failed_enable_shows_the_error_and_leaves_the_state_unchanged,
         ec32_a_failed_disable_changes_the_first_unit_back_on,
         ec32_a_unit_that_cannot_be_changed_back_is_named,
         ec32_a_unit_whose_state_was_not_read_changes_nothing,
         fr23_a_daemon_systemd_did_not_start_cannot_change_it,
         fr23_units_that_cannot_be_read_cannot_be_changed,
         t65w_the_route_is_a_guarded_post_and_a_refused_request_changes_nothing,
         tm5w_home_shows_the_switch_and_a_round_trip_enables_then_disables_both_tasks,
         tm5w_turning_on_when_one_task_is_already_enabled_enables_the_other,
         ec32w_a_failed_enable_shows_the_error_and_leaves_the_state_unchanged,
         ec32w_a_failed_disable_changes_the_first_task_back_on,
         ec32w_a_unit_whose_state_was_not_read_changes_nothing,
         fr23w_a_daemon_its_unit_did_not_start_cannot_change_it,
         fr23w_units_that_cannot_be_read_cannot_be_changed]

if __name__ == "__main__":
    fx.run(TESTS, cleanup=(stop_everything,))
