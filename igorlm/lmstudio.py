"""LM Studio's lifecycle, as IgorLM sees it: is it installed, is it running, is it this
host's job to start it, and how to start it the right way (bug_lmstudio_autostart_vram_order).

WHY THIS EXISTS. From 2026-10-17 09:36 to 10-18 19:38 every IgorLM call failed because LM
Studio had crashed and the healer's only launch step, a bare `lms server start` from the
boot-started daemon, made lms start the desktop app (`lm-studio --run-as-service`) with the
DAEMON's environment: no WAYLAND_DISPLAY, XAUTHORITY or XDG_SESSION_TYPE. All 22 such
launches since 2026-09-18 failed; the one crash report apport kept is a SIGSEGV one second
after the daemon's `lms server start`. Every other `lms` subcommand (`ps`, `ls`) started the
app implicitly too, about 40 more times, and nothing recorded why any of it failed.

So, here:
  * detection reads LM Studio's own files the way lms does (`.internal/{llmster,app}-install-
    location.json`, `.internal/llmster-pid.lock`) and checks the pid against /proc;
  * the plan (`launch_plan`) is a pure function of those facts: a desktop app is started as a
    transient `systemd-run --user` unit, which gets the USER MANAGER's environment (GNOME
    imports the session variables there) and its own cgroup, and only when that environment
    shows a graphical session; a headless llmster install is started with `lms daemon up`;
    a running app with its API off only gets `lms server start`; nothing is started while any
    LM Studio process is alive, and nothing is ever stopped or killed;
  * retries are bounded by a persisted backoff, and an early death is read back from the
    unit (`unit_outcome`), so doctor and the journal say "signal SEGV after 1.1 s".

On Windows the same plan holds with the host's own mechanisms, and this module names
neither system: the transient unit is service_control.run_transient(collect=False) (a
supervisor of its own for the app, outside the daemon's Job Object; the Linux argv is
launch_argv()), its outcome is service_control.kept_properties() read by unit_outcome(),
and "is there a graphical session" is igorlm.hostos.session.desktop(), which the caller
passes to choose_method() (on Windows: this process is in an interactive session, not in
session 0 where a service or an ssh login runs).

Everything here is pure or reads files only; commands are run by the caller (server.py) or
through the `run` argument, so tests need no doubles for the logic. Stdlib only.
"""
import collections
import datetime as _dt
import ipaddress
import json
import os
import signal
import subprocess
import urllib.parse

from igorlm import lmstudio_owner as _owner
from igorlm import service_control
from igorlm.hostos import procs as hostprocs
from igorlm.hostos import session as hostsession

HELPER_MARK = "--type="           # Electron's helper processes (renderer, gpu, zygote ...)

UNIT = "igorlm-lmstudio"
BACKOFF_S = (0, 30, 120, 600, 1800)       # between consecutive failed attempts, capped
LAUNCH_WAIT_S = 90                        # how long a launch may take to answer on :1234
SERVER_START_AFTER_S = 10                 # app alive but API still down: one `lms server start`
SHOW_PROPS = service_control.KEPT_PROPERTIES     # what unit_outcome() reads
DESCRIPTION = "LM Studio, started by IgorLM"
X11_DIR = hostsession.X11_DIR
_INTERNAL = ".internal"
_PID_LOCK = "llmster-pid.lock"
# Install-location files, in lms's own order of preference: the headless daemon first.
_INSTALL_FILES = (("llmster", "llmster-install-location.json"),
                  ("desktop-app", "app-install-location.json"))
_RUNNING_ACTIVE_STATES = frozenset({"active", "activating", "reloading", "deactivating"})

Outcome = collections.namedtuple("Outcome", "state text")       # state: running | dead
TRANSIENT, DIRECT = "systemd-run", "direct"     # choose_method()'s methods
# What launch_plan decides from. kind: "desktop-app" | "llmster" | None (not installed);
# running: an LM Studio process for this user is alive; session_ok: True/False, or None when
# not checked (doctor); due: the backoff allows an attempt now; next_at: when it will; held:
# the reason of a live maintenance hold (lmstudio_jobs, feature_lmstudio_management FR-15), or
# None. feature_shared_lmstudio_keeper FR-K5: shared: another system owns the LM Studio process
# (lmstudio_owner.role); owner: its owner ref; owner_state: the owner unit's ActiveState (read
# only), or None when not read.
LaunchFacts = collections.namedtuple(
    "LaunchFacts",
    "kind applies running api_up session_ok autostart due next_at held shared owner owner_state",
    defaults=(None, True, False, False, None, True, True, 0.0, None, False, None, None))
_OWNER_BUSY_STATES = frozenset({"activating", "deactivating"})
OWNER_PLANS = ("owner-down", "owner-busy")      # their text comes from lmstudio_owner


# ---- small formatting ------------------------------------------------------------------
def age_text(seconds):
    """A compact age: 45s, 3m, 2h, 3d (rounded)."""
    s = max(0, int(round(seconds)))
    if s < 90:
        return f"{s}s"
    if s < 90 * 60:
        return f"{round(s / 60)}m"
    if s < 36 * 3600:
        return f"{round(s / 3600)}h"
    return f"{round(s / 86400)}d"


# ---- is it this host's job? ------------------------------------------------------------
def is_loopback_url(url):
    """True iff `url` names this host: 127.0.0.0/8, ::1 or localhost."""
    try:
        host = urllib.parse.urlsplit(url or "").hostname
    except ValueError:
        return False
    if not host:
        return False
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _host_of(url):
    try:
        return (urllib.parse.urlsplit(url).hostname or "").lower() or None
    except (ValueError, AttributeError, TypeError):
        return None


def this_host(url, lmstudio=None, env=None):
    """FR-K1, the ONE "this host" predicate: True when `url` names this machine's LM Studio,
    i.e. a loopback host (is_loopback_url), or the host of `lmstudio` (default: the explicitly
    set IGORLM_LMSTUDIO of `env`, os.environ by default). applies() and
    model_select.is_this_host() both delegate here (feature_shared_lmstudio_keeper OD-K5: the
    old implicit "[engine.local].url is this host" rule is gone)."""
    if not isinstance(url, str) or not url:
        return False
    if is_loopback_url(url):
        return True
    if lmstudio is None:
        lmstudio = (os.environ if env is None else env).get("IGORLM_LMSTUDIO")
    host = _host_of(url)
    return bool(host and lmstudio and host == _host_of(lmstudio))


def applies(urls, lmstudio=None):
    """FR-A2: LM Studio is this host's (to load in, and to start in the own role) only when an
    engine it serves names this machine (this_host)."""
    return any(this_host(u, lmstudio) for u in urls or ())


# ---- where is it, and is it running? ---------------------------------------------------
def home(lms_bin, env=None):
    """LM Studio's home: IGORLM_LMSTUDIO_HOME, else the directory above lms's bin/
    (~/.lmstudio for the default ~/.lmstudio/bin/lms)."""
    env = os.environ if env is None else env
    return env.get("IGORLM_LMSTUDIO_HOME") or os.path.dirname(os.path.dirname(lms_bin or ""))


def _internal(home_dir, name):
    return os.path.join(home_dir, _INTERNAL, name)


def _read_json(path):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def _str_list(value):
    return isinstance(value, list) and bool(value) and all(isinstance(a, str) for a in value)


def _install_from(kind, info):
    """One location file's install, or None when it does not name an existing program."""
    path = info.get("path") if isinstance(info, dict) else None
    if not isinstance(path, str) or not os.path.isfile(path):
        return None
    argv = info["argv"] if _str_list(info.get("argv")) else [path]
    cwd = info.get("cwd")
    if not (isinstance(cwd, str) and os.path.isdir(cwd)):
        cwd = os.path.dirname(path)
    return {"kind": kind, "path": path, "argv": argv, "cwd": cwd}


def installs(home_dir):
    """Every LM Studio install the location files name, llmster (the headless daemon) first,
    as lms prefers it. A corrupt or odd file is skipped, never trusted. The running check
    looks at ALL of them: either kind may be the one that is alive (FR-A5)."""
    found = (_install_from(kind, _read_json(_internal(home_dir, name)))
             for kind, name in _INSTALL_FILES)
    return [inst for inst in found if inst]


def install(home_dir):
    """FR-A1: {"kind", "path", "argv", "cwd"} of the install lms itself would wake (the first
    of `installs`), or None when nothing is installed."""
    found = installs(home_dir)
    return found[0] if found else None


def read_json(path):
    """A JSON file's value, or None when it is missing, unreadable or not JSON (never raises).
    The one reader of LM Studio's own files, here and in lmstudio_locate."""
    return _read_json(path)


# LM Studio's record of the runtime it selected, under .internal/ (the bench snapshot reads
# both too). It has had two formats. LM Studio 0.4.32 writes the second and leaves the first
# as it was, so a first file beside a second one is STALE (seen on Windows, 2026-12-20: the
# first still named 1.104.2 after 2.89.0 was selected and listed as selected by `lms runtime
# ls`).
#   v1  [{"model_format": "gguf", "name": <runtime>, "version": <version>}, ...]
#   v2  {"formatDefaults": {"gguf": <runtime>}, "versions": {<runtime>: <version>}}
BACKEND_PREFS = "backend-preferences-v1.json"
BACKEND_PREFS_V2 = "backend-preferences-v2.json"
BACKEND_PREFS_FILES = (BACKEND_PREFS_V2, BACKEND_PREFS)      # the newer one first


def _selected_v2(prefs, model_format):
    """(name, version) from a v2 preferences value, or None when it names none."""
    if not isinstance(prefs, dict):
        return None
    defaults, versions = prefs.get("formatDefaults"), prefs.get("versions")
    name = defaults.get(model_format) if isinstance(defaults, dict) else None
    version = versions.get(name) if isinstance(versions, dict) and isinstance(name, str) else None
    return (name, version) if isinstance(name, str) and isinstance(version, str) else None


def _selected_v1(prefs, model_format):
    """(name, version) from a v1 preferences value, or None when it names none."""
    for p in prefs if isinstance(prefs, list) else ():
        if isinstance(p, dict) and p.get("model_format") == model_format \
                and isinstance(p.get("name"), str) and isinstance(p.get("version"), str):
            return p["name"], p["version"]
    return None


def runtime_selected(home_dir, model_format="gguf"):
    """(name, version) of the runtime LM Studio selected for `model_format`, from its own
    `.internal/backend-preferences-v2.json`, else, when that file is missing, corrupt or
    names none, from `backend-preferences-v1.json` (the formats are above); None when
    neither names one (feature_lmstudio_model_catalog Task 1.3, T-19). A read-only read of
    LM Studio's files; the same on every OS."""
    return (_selected_v2(_read_json(_internal(home_dir, BACKEND_PREFS_V2)), model_format)
            or _selected_v1(_read_json(_internal(home_dir, BACKEND_PREFS)), model_format))

def _as_list(insts):
    """One install dict, or a list of them, as a list."""
    return [insts] if isinstance(insts, dict) else [i for i in insts or () if i]


def pid_is(pid, exe):
    """True iff process `pid` exists and runs `exe` (the program the system says it runs,
    against exe's realpath). A dead, reused or foreign pid, or garbage, is False."""
    try:
        return hostprocs.same_exe(hostprocs.exe(pid), exe)
    except (OSError, TypeError, ValueError):
        return False


def lock_pid(home_dir):
    """The pid in LM Studio's `.internal/llmster-pid.lock`, or None."""
    try:
        with open(_internal(home_dir, _PID_LOCK)) as f:
            text = f.read(64).strip()
    except OSError:
        return None
    return int(text) if text.isascii() and text.isdigit() else None   # "²".isdigit() is True


def _is_main_process(pid, uid, wants):
    """True iff `pid` is `uid`'s process running one of `wants` (program paths as
    os.path.normcase spells them), and not one of Electron's helper processes
    (`--type=renderer` etc.). A process whose facts cannot be read is not one."""
    running = hostprocs.exe(pid)
    if running is None:
        return False
    spelled = os.path.normcase(running)
    if spelled not in wants:
        # The system may name a running program by another spelling of its path than the
        # resolved one in `wants`: Windows keeps the spelling it was started by, a short
        # name included (RUNNER~1 for runneradmin, seen on a hosted runner, where LM Studio
        # then read as "not running"). Only a program of the same file name is resolved.
        if os.path.basename(spelled) not in {os.path.basename(w) for w in wants} or \
                os.path.normcase(os.path.realpath(running)) not in wants:
            return False
    if hostprocs.owner(pid) != uid:
        return False
    argv = hostprocs.cmdline(pid)
    return argv is not None and not any(HELPER_MARK in arg for arg in argv)


def scan_pids(exe, uid=None):
    """Pids of this user's main processes running `exe` (a path, or a list of them): the
    fallback when the pid lock is missing or stale. `uid` is hostos.procs.me()'s kind of
    value (default: this user)."""
    uid = hostprocs.me() if uid is None else uid
    wants = {os.path.normcase(os.path.realpath(e))
             for e in ([exe] if isinstance(exe, str) else exe)}
    return [pid for pid in hostprocs.pids() if _is_main_process(pid, uid, wants)]


def process_pid(home_dir, insts):
    """FR-A5: the pid of a live LM Studio process for this user, or None. `insts` is one
    install or a list: ANY installed kind counts. The pid lock when it names a process
    running one of them, else a /proc scan for one."""
    exes = [i["path"] for i in _as_list(insts)]
    if not exes:
        return None
    pid = lock_pid(home_dir)
    if pid and any(pid_is(pid, exe) for exe in exes):
        return pid
    pids = scan_pids(exes)
    return pids[0] if pids else None


def stale_lock(home_dir, insts):
    """EC-12: the pid of a pid lock that no live LM Studio holds (dead, or reused by another
    program), else None. Recorded with each failed launch; moved aside only by Phase 3."""
    pid = lock_pid(home_dir)
    if pid is None:
        return None
    exes = [i["path"] for i in _as_list(insts)]
    if not hostprocs.alive(pid) or (exes and not any(pid_is(pid, e) for e in exes)):
        return pid
    return None


def pid_alive(pid):
    """True iff `pid` is a positive int naming an existing process (any program)."""
    return hostprocs.alive(pid)


def lms_allowed(alive, api_up, launching=False, launch_in_progress=False):
    """FR-A3: may `lms` run now without starting LM Studio implicitly? Yes when the API
    answers. Otherwise only when an LM Studio process is alive, and, while a launch is in
    progress, only for the launcher itself: a just-launched app is alive before it answers
    lms, which would take it for down and start a second one (gate finding M1)."""
    if api_up:
        return True
    return bool(alive) and (launching or not launch_in_progress)


def move_stale_lock(home_dir, now):
    """Phase 3 (off by default): rename the pid lock to `llmster-pid.lock.stale-<ts>`, never
    deleting anything. The new path, or None when it could not be moved."""
    src = _internal(home_dir, _PID_LOCK)
    base = f"{src}.stale-{_dt.datetime.fromtimestamp(now).strftime('%Y%m%dT%H%M%S')}"
    dst, n = base, 1
    while os.path.exists(dst):
        dst, n = f"{base}.{n}", n + 1
    try:
        os.rename(src, dst)
    except OSError:
        return None
    return dst


# ---- the graphical session ---------------------------------------------------------------
def parse_env(text):
    """KEY=VALUE lines (`systemctl --user show-environment`, `systemctl show -p`) as a dict;
    a $'...' value is unwrapped, other lines are ignored. A dict (unit_show()'s) is
    returned as a copy."""
    return dict(text) if isinstance(text, dict) else hostsession.parse_env(text)


def session_from_env(env, x11_dir=X11_DIR):
    """FR-A4: (ok, why) — does this environment (text or dict) show a live graphical session?
    WAYLAND_DISPLAY with its socket, or a local DISPLAY with its X socket. A variable whose
    socket is gone (a session that ended) does not count. This is the Linux rule, pure on
    every system (hostos.session.sockets); the launcher asks hostos.session.desktop(), which
    is this rule on Linux and the process's own session on Windows."""
    return hostsession.sockets(env, x11_dir)


def choose_method(manager_rc, manager_text, own_env, x11_dir=X11_DIR,
                  session=session_from_env):
    """(session_ok, why, method). With a user manager (`systemctl --user show-environment`
    answered, rc 0: service_control.show_environment()), the launch is a transient unit and
    the MANAGER's environment decides. Without one (EC-20), a direct start, decided by the
    daemon's own environment. `session(env, x11_dir)` is the session rule: the launcher
    passes the host's (hostos.session.desktop); the default is the Linux one, pure. The
    method "systemd-run" names the transient unit on every system (TRANSIENT)."""
    if manager_rc == 0:
        ok, why = session(manager_text, x11_dir)
        return ok, f"user manager: {why}", TRANSIENT
    ok, why = session(own_env, x11_dir)
    return ok, (f"no systemd user manager (rc={manager_rc}); the daemon's own environment: "
                f"{why}"), DIRECT


# ---- how to start it -----------------------------------------------------------------------
def app_args(inst):
    """The arguments lms's own wake-up passes: `.` first when the install's argv has it."""
    return (["."] if inst["argv"][1:2] == ["."] else []) + ["--run-as-service"]


def launch_argv(inst, unit=UNIT):
    """FR-A4/FR-A8: the desktop app as a transient user service, as systemd is asked for it
    (service_control.run_transient(collect=False) runs exactly this on Linux). It gets the
    user manager's environment (the session variables GNOME imported) and a cgroup of its
    own, so neither the daemon's bare environment nor an IgorLM restart touches it. No
    --collect: a failed unit stays readable until the next launch resets it."""
    return service_control.transient_argv(unit, direct_argv(inst), log_path=None,
                                          description=DESCRIPTION, cwd=inst["cwd"],
                                          collect=False)


def direct_argv(inst):
    """EC-20's fallback start, without systemd."""
    return [inst["path"], *app_args(inst)]


def run_cmd(argv, timeout):
    """A plain runner for callers without their own: (rc, combined output), never raises.
    rc 124: timed out; 127: not found."""
    try:
        # UTF-8 with replacement, whatever this process's own encoding is: `lms` writes
        # UTF-8 (its progress marks), and a byte the reader cannot decode must not cost the
        # answer (on Windows the legacy code page raised on one and the call read as failed).
        r = subprocess.run(argv, capture_output=True, text=True, encoding="utf-8",
                           errors="replace", timeout=timeout)
        return r.returncode, (r.stdout or "") + (r.stderr or "")
    except FileNotFoundError:
        return 127, f"{argv[0]} not found"
    except subprocess.TimeoutExpired:
        return 124, f"{argv[0]} timed out after {timeout:g}s"
    except OSError as e:
        return 1, str(e)


def unit_show(unit, run=run_cmd):
    """The unit's SHOW_PROPS as the manager gives them (service_control.kept_properties():
    `systemctl --user show` on Linux), {} when it did not answer. unit_outcome() reads it."""
    return service_control.kept_properties(unit, run=run)


# ---- what happened to it ---------------------------------------------------------------------
def _signame(status):
    try:
        return signal.Signals(int(status)).name.removeprefix("SIG")
    except (TypeError, ValueError):
        return f"#{status}"


def _exit_text(status):
    """How an exit status reads; a status that names a crash (a Windows program ended by
    the system leaves one as its exit code: hostprocs.died_of) is named."""
    if str(status) == "0":
        return "exited cleanly (quit?)"
    try:
        crash = hostprocs.died_of(int(status))
    except (TypeError, ValueError):
        crash = ""
    return f"exited with status {status}" + (f" ({crash})" if crash else "")


def unit_outcome(show_text, elapsed):
    """FR-A6/FR-A7: the launched unit's state from `systemctl show` text (or the same
    properties as a dict: unit_show()). "running" while it
    runs; "dead" with why (a signal, an exit status, collected) once it is gone; "unknown"
    when systemctl said nothing, which never ends a wait by itself."""
    f = show_text if isinstance(show_text, dict) else parse_env(show_text)
    if not f:
        return Outcome("unknown", "no answer from systemctl")
    active = f.get("ActiveState", "")
    if active in _RUNNING_ACTIVE_STATES:
        return Outcome("running", f"running ({active})")
    return Outcome("dead", f"{_ended_text(f)} after {elapsed:.1f} s")


def _ended_text(f):
    """How a unit that is no longer running ended, from its `systemctl show` fields.
    ExecMainCode is the CLD_* code: 1 exited, 2 killed, 3 dumped core."""
    code, status, result = f.get("ExecMainCode"), f.get("ExecMainStatus"), f.get("Result")
    if code in ("2", "3") or result in ("signal", "core-dump"):
        return f"signal {_signame(status)}"
    if code == "1":
        return _exit_text(status)
    if f.get("LoadState") == "not-found":
        return "gone: the unit was already collected (a clean exit?)"
    return f"{f.get('ActiveState') or 'unknown'} (Result={result or '?'})"


def popen_outcome(returncode, elapsed):
    """unit_outcome for EC-20's direct start, from Popen.poll()."""
    if returncode is None:
        return Outcome("running", "running")
    after = f" after {elapsed:.1f} s"
    if returncode < 0:
        return Outcome("dead", f"signal {_signame(-returncode)}{after}")
    return Outcome("dead", _exit_text(returncode) + after)


# ---- bounded retries -----------------------------------------------------------------------
def _num(value, cast):
    try:
        return cast(value)
    except (TypeError, ValueError):
        return cast(0)


def backoff(n):
    """FR-A6: seconds to wait after `n` consecutive failed attempts (0, 30 s, 2, 10, 30 min)."""
    return BACKOFF_S[min(max(_num(n, int), 0), len(BACKOFF_S) - 1)]


def next_due(state, now, force=False):
    """(due, next_at) for the persisted launch state. `force` (doctor fix=True) is due. So is
    an attempt dated after `now`: the system clock was set back since (Windows corrects it
    after a restart on a machine that also starts Linux; measured 2026-12-20, five hours), and
    waiting for the old date would hold the next launch back by the size of the step. The
    in-progress mark has the same rule (_in_progress)."""
    n = _num(state.get("attempts"), int)
    if n <= 0:
        return True, 0.0
    last = _num(state.get("last_ts"), float)
    next_at = last + backoff(n)
    return (force or last > now or now >= next_at), next_at


def record_attempt(state, ok, outcome, now, **facts):
    """The launch state after one attempt: the count resets on success and grows on a
    failure; `facts` (method, plan, stale_lock_seen) are kept as last_<name>. A new dict."""
    new = dict(state)
    new.update({f"last_{k}": v for k, v in facts.items()})
    new.update(attempts=0 if ok else _num(state.get("attempts"), int) + 1, last_ts=now,
               last_outcome=outcome, in_progress=None)
    return new


# ---- the decision ----------------------------------------------------------------------------
def _owner_startable(f):
    """A shared host whose owner IgorLM may start (lmstudio_owner.owner_start_argv: a USER
    unit) and no LM Studio process is alive: the one start of the shared role (FR-K5)."""
    return not f.running and _owner.owner_start_argv(f.owner or "") is not None


# launch_plan's rules, FIRST MATCH WINS. The order is the policy: nothing is done while the API
# answers or on a host whose engines are elsewhere (FR-A2); a not-installed or disabled
# launcher is reported before any backoff; and a live app (running, API off) only ever gets
# `lms server start` (FR-A5). "backoff" is completed with the next due time.
_PLAN_RULES = (
    (lambda f: f.api_up, "none"),
    (lambda f: not f.applies, "not-applicable"),
    (lambda f: bool(f.held), "held"),
    # The shared role (FR-K5): never a launch of IgorLM's own; the owner unit busy, the owner
    # down (a system unit, external, or a live process IgorLM may not touch), or the user
    # unit's start under the same autostart switch and backoff as a launch.
    (lambda f: f.shared and f.owner_state in _OWNER_BUSY_STATES, "owner-busy"),
    (lambda f: f.shared and not _owner_startable(f), "owner-down"),
    (lambda f: f.shared and not f.autostart, "refuse:disabled"),
    (lambda f: f.shared and not f.due, "backoff"),
    (lambda f: f.shared, "owner-start"),
    (lambda f: not f.running and f.kind is None, "not-installed"),
    (lambda f: not f.running and not f.autostart, "refuse:disabled"),
    (lambda f: not f.due, "backoff"),
    (lambda f: f.running, "server-start"),
    (lambda f: f.kind == "llmster", "daemon-up"),
    (lambda f: f.session_ok is False, "refuse:no graphical session"),
)


def launch_plan(f):
    """RT-A1: what to do now, from LaunchFacts. "none" (the API answers), "not-applicable"
    (no loopback engine), "held" (a maintenance hold: nothing is launched), "not-installed",
    "refuse:disabled" (IGORLM_LMSTUDIO_AUTOSTART=0), "backoff:<next_at>", "server-start"
    (a live app with its API off: the ONLY case `lms server start` is used), "daemon-up"
    (llmster), "refuse:no graphical session", else
    "launch-app" (the desktop app, in the session). session_ok None: not checked yet. A
    shared host (FR-K5) gets "owner-busy", "owner-down" or "owner-start" instead of a launch."""
    for applies_to, plan in _PLAN_RULES:
        if applies_to(f):
            return f"backoff:{int(f.next_at)}" if plan == "backoff" else plan
    return "launch-app"


def _last_text(state, now):
    if not state.get("last_ts"):
        return ""
    return (f"last launch {state.get('last_outcome') or '?'} "
            f"({age_text(now - _num(state.get('last_ts'), float))} ago)")


def _backoff_text(plan, now):
    return (f"backing off, next attempt in {age_text(float(plan.split(':', 1)[1]) - now)} "
            "(doctor fix=True forces one now)")


HELD_PREFIX = "LM Studio is held "     # a full hold sentence (the user's hold) passes as it is


def held_text(reason):
    """What the healer and A1 answer while a maintenance hold is live (FR-15). The user's
    hold (feature_shared_lmstudio_keeper FR-K15) arrives as its own sentence ("LM Studio is held
    by the user (gaming) until 21:30") and is answered as it is, never as an update."""
    if isinstance(reason, str) and reason.startswith(HELD_PREFIX):
        return reason
    return (f"LM Studio is being updated by IgorLM ({reason or 'maintenance'}); it will be "
            "back shortly")


_FIXED_PLAN_TEXT = {
    "not-applicable": ("no engine in backends.toml is on this host (no loopback URL, nor the "
                       "IGORLM_LMSTUDIO host), so IgorLM does not start LM Studio"),
    "refuse:disabled": "IGORLM_LMSTUDIO_AUTOSTART=0: start LM Studio yourself",
}


def plan_detail(plan, state, now, home_dir, why=""):
    """Why nothing was launched, for the failed call (FR-A9) and the journal."""
    if plan in _FIXED_PLAN_TEXT:
        return _FIXED_PLAN_TEXT[plan]
    if plan == "not-installed":
        return (f"LM Studio is not installed (no install-location file under "
                f"{_internal(home_dir, '')})")
    if plan == "held":
        return held_text(why)
    if plan in OWNER_PLANS:
        return why or plan
    if plan.startswith("refuse:"):
        return (f"start LM Studio yourself ({plan.split(':', 1)[1]} in the user manager's "
                f"environment{': ' + why if why else ''})")
    if plan.startswith("backoff:"):
        last = _last_text(state, now)
        return f"{last + '; ' if last else ''}{_backoff_text(plan, now)}"
    return plan


def _in_progress(state, now):
    """The in-progress launch mark when it is fresh (younger than any launch can take) and
    its launcher, when named, is still alive; else None."""
    ip = state.get("in_progress")
    if not isinstance(ip, dict):
        return None
    if "pid" in ip and not pid_alive(ip["pid"]):
        return None
    since = _num(ip.get("since"), float)
    return ip if 0 <= now - since <= LAUNCH_WAIT_S + 60 else None


def launch_in_progress(state, now):
    """True while some IgorLM process is in the middle of launching LM Studio."""
    return _in_progress(state, now) is not None


def _next_step(view):
    plan = view.get("plan", "")
    if plan.startswith("backoff:"):
        return _backoff_text(plan, view.get("now", 0.0))
    if plan == "server-start":
        return "the next call runs `lms server start`"
    if plan == "owner-start":
        argv = _owner.owner_start_argv(view.get("owner") or "") or ["the owner unit's start"]
        return f"the next call runs `{' '.join(argv)}`"
    how = "lms daemon up" if view.get("kind") == "llmster" else _launch_how(view)
    return f"IgorLM starts it on the next call ({how})"


def _launch_how(view):
    """How the desktop app's launch reads: the view's "launch_how" (the caller's, from
    service_control.transient_text()), else the systemd wording."""
    return view.get("launch_how") or f"systemd-run --user --unit={UNIT}"


def _launch_log(view):
    """Where the launch's output is read: the view's "launch_log" (the caller's, from
    service_control.log_text()), else the journal command."""
    return view.get("launch_log") or f"journalctl --user -u {UNIT}"


_FIXED_DOWN_TEXT = {
    "not-applicable": "no engine in backends.toml is on this host, so IgorLM never starts it",
    "refuse:disabled": "IGORLM_LMSTUDIO_AUTOSTART=0: start it yourself",
}


def _down_parts(view):
    """The DOWN line's details when IgorLM may still act: a live but silent app (EC-5),
    the last launch, the next step and where the launch log is."""
    state, now = view.get("state") or {}, view.get("now", 0.0)
    parts = []
    if view.get("pid"):
        parts.append(f"running (pid {view['pid']}), API not answering; IgorLM never stops "
                     "or kills it")
    if _last_text(state, now):
        parts.append(_last_text(state, now))
    parts.append(_next_step(view))
    if view.get("kind") == "desktop-app":
        parts.append(f"launch log: {_launch_log(view)}")
    return parts


def _down_detail(view):
    """What doctor says after `DOWN (<error>) —`: a launch in progress, a fixed refusal, or
    the details of _down_parts."""
    state, now = view.get("state") or {}, view.get("now", 0.0)
    busy = _in_progress(state, now)
    if busy:
        return (f"launching ({busy.get('method') or '?'}, "
                f"{age_text(now - _num(busy.get('since'), float))} so far); see "
                f"{_launch_log(view)}")
    if view.get("plan") == "held":
        return held_text(view.get("held"))
    if view.get("plan") in OWNER_PLANS:
        return view.get("owner_text") or view["plan"]
    fixed = _FIXED_DOWN_TEXT.get(view.get("plan", ""))
    return fixed or "; ".join(_down_parts(view))


def doctor_line(view):
    """FR-A7: doctor's `lm studio` line. `view`: api_up, n_ids, url, error, plan (launch_plan
    with the session unchecked), kind, pid, state (the persisted launch state), now, home,
    lms; optionally launch_how and launch_log (how this host starts the desktop app and where
    its output is read; the systemd wording when absent)."""
    if view.get("api_up"):
        return f"lm studio  : UP — {view.get('n_ids', 0)} model ids on {view.get('url')}"
    if view.get("plan") == "not-installed":
        return (f"lm studio  : NOT INSTALLED — no install-location file under "
                f"{_internal(view.get('home', ''), '')} (lms: {view.get('lms')}); IgorLM "
                "cannot start it")
    return f"lm studio  : DOWN ({view.get('error') or 'no answer'}) — {_down_detail(view)}"
