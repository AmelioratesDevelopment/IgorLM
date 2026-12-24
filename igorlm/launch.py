"""The app-grid launcher: `igorlmctl open`, which igorlm.desktop runs (feature_dashboard
FR-10, FR-11; user decision U-1).

Opening IgorLM makes sure it is RUNNING, then shows the dashboard:

  gather()          the facts: each unit's state through service_control, and whether the
                    daemon answers (with the checkout it serves, and whether a Stop of its
                    own is pending, home.power.stop.pending, when it says); every path
                    decide() compares is resolved here, through igorlm/release/layout.py, so
                    <app>/current and the versions/<v> it points at are one tree
                    (bug_release_install_fresh_findings D1)
  decide(facts)     pure: the ordered actions. A unit that is down is started (the balancer
                    first), and a daemon start always starts the balancer with it, first, even
                    one that reads active (bug_daemon_slow_stop D-3: a pending stop job leaves
                    ActiveState=active, and `start` replaces that job); a unit whose ExecStart
                    points outside this checkout, a unit that is not installed, a daemon run by
                    hand and a daemon from another checkout are reported and left alone. A
                    stop in progress (the daemon says so, or it answers while a unit is
                    deactivating) is WAIT_STOP and nothing else: a start before the stop has
                    reached systemd is a no-op, and the stop would then end IgorLM
                    (bug_stop_everything_relaunch_race)
  await_stop()      gather + decide again every POLL_S while decide() says WAIT_STOP, up to
                    STOP_WAIT_S; then the stopped units are started as usual
  execute(actions)  runs the starts, waits until the daemon answers (60 s), then opens
                    <daemon>/dashboard?checkout=<this checkout, url-encoded>#home (FR-24: Home
                    tells a daemon serving another checkout), or the failure page written to
                    the state dir

"Up to date" means the page's values, not IgorLM's code (U-1): the launcher never restarts a
running unit, however old its code, never waits for idle engines, and never runs git. Home says
when the daemon runs older code, beside its Restart button.

A flock on <state>/launch.lock makes a double-click serial: the second launcher waits for the
first, then only opens the page. A state dir that cannot hold the lock (or the failure page) is
not mistaken for a busy lock: the launch goes on without it, and the page falls back to the temp
dir. With no desktop (an ssh session, no display) nothing is opened:
the URL, or the failure, is printed with the way in from another machine (an SSH tunnel) and
the terminal commands, as `igorlmctl settings` does (igorlm/desktop_rule.py remote_hint).

Stdlib only: it runs on the system python3 with no venv (NFR-4). What differs by operating
system (the bounded "is the daemon's port up" probe, who this user is) comes from igorlm.hostos,
which imports on every OS; the heavier igorlm modules (statefile, the report's desktop rule and
opener) are imported where they are used, so importing this module stays cheap (NFR-5).
"""
import argparse
import dataclasses
import html
import http.client
import json
import os
import re
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Mapping
from typing import TextIO

if __package__ in (None, ""):          # run as a file: make `igorlm` importable
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from igorlm import favicon  # noqa: E402
from igorlm import service_control  # noqa: E402
from igorlm.hostos import launchers as hostlaunchers  # noqa: E402
from igorlm.hostos import net as hostnet  # noqa: E402
from igorlm.hostos import procs as hostprocs  # noqa: E402
from igorlm.hostos import services as hostservices  # noqa: E402
from igorlm.release import layout  # noqa: E402

PAGE = "/dashboard?checkout={checkout}#home"   # FR-24: the checkout, url-encoded
PLAIN_PAGE = "/dashboard#home"                  # for a checkout path the page would refuse
# home.html's expectedCheckout() takes only an absolute path on one line of at most MAX_PATH
# (4096) characters, counted as JavaScript counts them (UTF-16 units); page_url() sends
# nothing else.
CHECKOUT_MAX = 4096
_ABSOLUTE = re.compile(r"(/|[A-Za-z]:[\\/])")
_CONTROL = re.compile(r"[\x00-\x1f\x7f]")
_DOT_SEGMENT = re.compile(r"(^|[\\/])\.\.?([\\/]|$)")      # home.html's DOT_SEGMENT
PROBE_PATH = "/settings/api/home"
ANSWER_DEADLINE_S = 60.0
STOP_WAIT_S = 90.0             # how long a launch waits for a Stop in progress (Q-2)
LOCK_WAIT_S = 300.0            # longer than one whole launch (stop wait + starts + answer, EC-6)
PROBE_TIMEOUT_S = 3.0
POLL_S = 0.5
ERROR_PAGE_NAME = "launch-error.html"
LOCK_NAME = "launch"           # statefile.state_lock adds ".lock"
PREFIX = "igorlm open: "
INSTALL_FIX = "igorlmctl install --force"             # a checkout's fix (and the fallback)
RELEASE_FIX_ARGS = ("--refresh", "--force")     # a release's: <app>/current's installer with these

START = "start"
FOREIGN_UNIT = "foreign-unit"
MISSING_UNIT = "missing-unit"
FOREIGN_DAEMON = "foreign-daemon"
UNMANAGED_DAEMON = "unmanaged-daemon"
NO_SERVICE_CONTROL = "no-service-control"
WAIT_STOP = "wait-stop"
KINDS = (START, FOREIGN_UNIT, MISSING_UNIT, FOREIGN_DAEMON, UNMANAGED_DAEMON, NO_SERVICE_CONTROL,
         WAIT_STOP)
DEACTIVATING = "deactivating"  # systemd's ActiveState while a unit's stop runs
WAIT_STOP_DETAIL = ("IgorLM is stopping (Stop or Stop everything): waiting for the stop to "
                    "finish, then starting it again")
STILL_STOPPING = "IgorLM was still stopping after {waited:g} s; open IgorLM again in a moment"
# Notices after which nothing here can bring the daemon up. decide() marks one `fatal` only
# when the daemon did not answer gather()'s probe: the launch then fails with it as the cause
# instead of waiting out the deadline (FR-11). A daemon that answers is never failed by one (H2).
BLOCKING = (FOREIGN_UNIT, MISSING_UNIT, NO_SERVICE_CONTROL)
# The failure page's "step that failed" for a notice that ends a launch: a fatal one (L10), or
# a WAIT_STOP still standing when await_stop()'s wait ran out (EC-7).
FATAL_STEPS = {FOREIGN_UNIT: "check which checkout the daemon's unit runs",
               MISSING_UNIT: "find the daemon's unit",
               NO_SERVICE_CONTROL: "reach systemd's user manager",
               WAIT_STOP: "wait for IgorLM to finish stopping"}

Opener = Callable[[str], None]

_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))   # loopback: no proxy


@dataclasses.dataclass(frozen=True)
class Answer:
    """Whether the daemon answered HTTP, the checkout it serves when it said so, and whether it
    said that a Stop (or Stop everything) of its own is pending."""
    answering: bool
    repo: str | None = None
    stopping: bool = False


@dataclasses.dataclass(frozen=True)
class Facts:
    """Everything decide() looks at.

    `canon` maps each path gather() resolved (this tree, every absolute ExecStart word of both
    units, the daemon's served repo) to its `layout.canonical()` form; decide() compares those
    and shows the raw strings. A path missing from it (facts built by hand) is compared as
    written. `fix` is the command that re-registers this install, and `noun` what the notices
    call it ("install" for a release, "checkout" otherwise), for the notices (FR-15).
    """
    repo: str
    balancer: service_control.UnitFacts
    daemon: service_control.UnitFacts
    answer: Answer
    canon: Mapping[str, str] = dataclasses.field(default_factory=dict, hash=False)
    fix: str = INSTALL_FIX
    noun: str = "checkout"


@dataclasses.dataclass(frozen=True)
class Action:
    """One step: `kind` is one of KINDS. Only START runs anything; the others are notices.
    `fatal` marks a notice that leaves nothing able to bring a silent daemon up."""
    kind: str
    unit: str | None = None
    detail: str = ""
    fatal: bool = False


# ---- facts -------------------------------------------------------------------------------------
def _page_takes(path: str) -> bool:
    """Whether home.html's expectedCheckout() accepts `path` (and it can be url-encoded)."""
    try:
        units = len(path.encode("utf-16-le")) // 2
    except UnicodeEncodeError:              # a path with undecodable bytes (lone surrogates)
        return False
    return (bool(_ABSOLUTE.match(path)) and not _CONTROL.search(path)
            and not _DOT_SEGMENT.search(path) and units <= CHECKOUT_MAX)


def page_url(base: str, repo: str) -> str:
    """The dashboard's address for the checkout `repo`: PAGE with `repo` url-encoded, or
    PLAIN_PAGE when the page would not take that path."""
    if not _page_takes(repo):
        return base + PLAIN_PAGE
    return base + PAGE.format(checkout=urllib.parse.quote(repo, safe=""))


def repo_root() -> str:
    """This install, as its registrations name it: `layout.stable_root()` of the directory
    holding igorlm/. That is <app>/current on the current release, however this process was
    started (`cd <app>/current && python3 -m` sees its files under the physical versions/<v>),
    and the resolved path of a checkout (bug_release_install_fresh_findings FR-2)."""
    return layout.stable_root(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _is_release(repo: str) -> bool:
    """Whether the tree at `repo` is a release tree (an unclear tree is not)."""
    try:
        return layout.install_kind(repo) == layout.RELEASE
    except layout.LayoutError:
        return False


def install_noun(repo: str) -> str:
    """What the notices call the tree at `repo`: "install" for a release, else "checkout"."""
    return "install" if _is_release(repo) else "checkout"


def install_fix(repo: str) -> str:
    """The command that makes the units serve the install at `repo` (FR-15): a release's
    <app>/current/install.sh --refresh --force, the installer written as a person types it on
    this system (hostlaunchers.typed: the path shell-quoted on Linux; install.cmd on Windows,
    in the one spelling cmd and PowerShell both run), else INSTALL_FIX: for a checkout, an
    unknown tree, or a release whose `current` does not resolve (EC-7: never advice naming a
    missing file)."""
    app = layout.release_app_dir(repo) if _is_release(repo) else None
    current = os.path.join(app, layout.CURRENT) if app else None
    if current is None or not os.path.isdir(current):
        return INSTALL_FIX
    return hostlaunchers.typed(os.path.join(current, "install.sh"), *RELEASE_FIX_ARGS)


def state_dir() -> str:
    """~/.local/state/igorlm, where the lock and the failure page live."""
    return os.path.expanduser("~/.local/state/igorlm")


def daemon_base() -> str:
    """The daemon's address (model_select.daemon_base: IGORLM_DAEMON_PORT, else 1236)."""
    from igorlm import model_select
    return model_select.daemon_base()


def _field(doc: object, *keys: str) -> object:
    """doc[k1][k2]..., or None where a level is missing or not a JSON object."""
    for key in keys:
        if not isinstance(doc, dict):
            return None
        doc = doc.get(key)
    return doc


def answer_from(doc: object) -> Answer:
    """The Answer of a daemon whose Home payload is `doc` (pure). `daemon.repo` is the checkout
    it serves; `power.stop.pending` is True while its Stop is pending (Phase B's contract). A
    daemon without the field (older), or with any value but True, reads as not stopping."""
    repo = _field(doc, "daemon", "repo")
    return Answer(True, repo if isinstance(repo, str) and repo else None,
                  stopping=_field(doc, "power", "stop", "pending") is True)


def probe(base: str, timeout: float = PROBE_TIMEOUT_S) -> Answer:
    """GET <base>/settings/api/home once. Any HTTP answer means the daemon is up; a 200 also
    says what answer_from() reads. A refused or timed-out connect is "down", and a loopback
    port nothing listens on is down at once (hostnet.loopback_down), on both systems."""
    if hostnet.loopback_down(base):
        return Answer(False)
    try:
        with _OPENER.open(base + PROBE_PATH, timeout=timeout) as r:
            body = r.read(1024 * 1024)
    except urllib.error.HTTPError as e:
        e.close()
        return Answer(True)                   # up, but too old (or too guarded) to say more
    except (urllib.error.URLError, http.client.HTTPException, OSError, ValueError):
        return Answer(False)
    try:
        doc = json.loads(body)
    except ValueError:
        return Answer(True)
    return answer_from(doc)


def resolved_facts(repo: str, balancer: service_control.UnitFacts,
                   daemon: service_control.UnitFacts, answer: Answer) -> Facts:
    """Facts for decide() with every path it compares resolved now (FR-3): this tree, each
    absolute ExecStart word of both units (`--port`, `1235` are not paths, EC-6) and the
    daemon's served repo, each mapped to `layout.canonical()`; and the fix advice and the noun
    for this install's kind (FR-15). decide() then needs no filesystem call (NFR-2)."""
    words = (w for unit in (balancer, daemon) for w in unit.exec_argv)
    paths = {repo, *(p for p in (*words, answer.repo or "") if os.path.isabs(p))}
    return Facts(repo=repo, balancer=balancer, daemon=daemon, answer=answer,
                 canon={p: layout.canonical(p) for p in paths}, fix=install_fix(repo),
                 noun=install_noun(repo))


def gather(repo: str, base: str) -> Facts:
    """The facts for decide(): both units and the daemon's answer, read now and resolved."""
    return resolved_facts(repo,
                          service_control.unit_facts(service_control.balancer_unit()),
                          service_control.unit_facts(service_control.daemon_unit()),
                          probe(base))


# ---- decide (pure) -----------------------------------------------------------------------------
def _canon(facts: Facts, path: str) -> str:
    """`path` as gather() resolved it; as written (normalised only) when it was not resolved."""
    return facts.canon.get(path) or os.path.normpath(path)


def _same_repo(facts: Facts, path: str) -> bool:
    """True when `path` names this install's tree (compared resolved)."""
    return _canon(facts, path) == _canon(facts, facts.repo)


def _points_into(facts: Facts, argv: tuple[str, ...]) -> bool:
    """True when some argv word is a path inside this install's tree, compared resolved (a
    sibling sharing its prefix is not: layout.is_beneath's separator boundary)."""
    root = _canon(facts, facts.repo)
    return any(layout.is_beneath(_canon(facts, word), root) for word in argv)


def _unit_action(unit: service_control.UnitFacts, facts: Facts) -> Action | None:
    """What one unit needs: None (running from here), START, or a notice."""
    if not unit.loaded:
        if unit.load_state in ("", "not-found"):
            why = "is not installed"
        else:
            why = f"cannot be started (LoadState={unit.load_state})"
        return Action(MISSING_UNIT, unit.unit, f"{unit.unit} {why}: run igorlmctl install")
    if not _points_into(facts, unit.exec_argv):
        shown = " ".join(unit.exec_argv) or "an unknown command"
        return Action(FOREIGN_UNIT, unit.unit,
                      f"{unit.unit} runs {shown}, not this {facts.noun} ({facts.repo}); it is "
                      f"left alone. To serve this {facts.noun} run: {facts.fix}")
    return None if unit.active else Action(START, unit.unit)


def stop_in_progress(facts: Facts) -> bool:
    """Whether a Stop is under way (pure): the daemon says its stop is pending, or it still
    answers while either unit is deactivating. A deactivating unit with nothing answering is
    not: its START is queued behind the stop (EC-2)."""
    units = (facts.balancer, facts.daemon)
    return facts.answer.answering and (
        facts.answer.stopping or any(u.state == DEACTIVATING for u in units))


def decide(facts: Facts) -> list[Action]:
    """The ordered actions for `facts`. Pure: every rule is a plain test (T-40..T-43), and
    paths are compared in the resolved forms gather() recorded (FR-3, NFR-2).

    Never a restart (U-1): a running unit stays as it is, however old its code. When the daemon
    is started, the balancer is started first even when it reads active (D-3, EC-4): `start` is
    a no-op on a running unit and replaces a stop job still pending from a Stop. A stop in
    progress gives WAIT_STOP alone (RT-01, RT-02): run() waits for it, then decides again.
    """
    silent = not facts.answer.answering
    errors = [u.error for u in (facts.balancer, facts.daemon) if u.error]
    if errors:
        return [Action(NO_SERVICE_CONTROL, None,
                       f"no service control here ({errors[0]}); nothing is started",
                       fatal=silent)]
    if stop_in_progress(facts):
        return [Action(WAIT_STOP, None, WAIT_STOP_DETAIL)]
    actions = []
    for unit in (facts.balancer, facts.daemon):          # the balancer first (EC-1, EC-16)
        action = _unit_action(unit, facts)
        if action is None:
            continue
        if action.kind == START and unit is facts.daemon and facts.answer.answering:
            # :1236 already answers while the unit is down: a daemon run by hand (EC-10).
            # Starting the unit would only crash-loop on the taken port.
            action = Action(UNMANAGED_DAEMON, unit.unit,
                            f"an IgorLM not started by {unit.unit} already answers; it is "
                            "left alone")
        elif action.kind in BLOCKING and unit is facts.daemon and silent:
            action = dataclasses.replace(action, fatal=True)
        actions.append(action)
    _start_the_balancer_with_the_daemon(facts, actions)
    served = facts.answer.repo
    if served and not _same_repo(facts, served):
        actions.append(Action(FOREIGN_DAEMON, None,
                              f"the daemon serves another {facts.noun} ({served}), not "
                              f"{facts.repo}. To serve this one run: {facts.fix}"))
    return actions


def _start_the_balancer_with_the_daemon(facts: Facts, actions: list[Action]) -> None:
    """D-3: when `actions` start the daemon and the balancer has no action of its own (it is
    installed, from this checkout, and reads active), insert its START first."""
    starts_daemon = any(a.kind == START and a.unit == facts.daemon.unit for a in actions)
    balancer_named = any(a.unit == facts.balancer.unit for a in actions)
    if starts_daemon and not balancer_named and \
            _unit_action(facts.balancer, facts) is None:
        actions.insert(0, Action(START, facts.balancer.unit))


# ---- execute -----------------------------------------------------------------------------------
def wait_answering(base: str, deadline_s: float = ANSWER_DEADLINE_S,
                   poll_s: float = POLL_S) -> Answer:
    """Probe until the daemon answers or `deadline_s` passes (monotonic clock).

    Each probe may take up to PROBE_TIMEOUT_S (a just-started daemon's first answer can be
    slow), capped at the time left; a probe that failed fast is followed by a `poll_s` pause.
    """
    end = time.monotonic() + deadline_s
    while True:
        began = time.monotonic()
        answer = probe(base, timeout=max(0.1, min(PROBE_TIMEOUT_S, end - began)))
        now = time.monotonic()
        if answer.answering or now >= end:
            return answer
        time.sleep(max(0.0, min(poll_s - (now - began), end - now)))


ERROR_TEMPLATE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">{icon}<title>IgorLM did not start</title>
<style>body{{font:16px/1.5 system-ui,sans-serif;max-width:46rem;margin:3rem auto;padding:0 1rem;
color:#1d1d1f;background:#fff}}code,pre{{background:#f2f2f2;padding:.1rem .3rem}}
@media (prefers-color-scheme:dark){{body{{color:#eee;background:#161616}}
code,pre{{background:#2a2a2a}}}}</style></head>
<body><h1>IgorLM did not start</h1>
<p>The step that failed: <strong>{step}</strong></p>
<pre>{detail}</pre>
{notes}<p>To see why, run in a terminal:</p>
<pre>{log}
igorlmctl status</pre>
<p>When it runs, the dashboard is at <a href="{url}">{url}</a>.</p>
</body></html>
"""


JOURNAL_COMMAND = "journalctl --user -u igorlm -n 50 --no-pager"
LOGS_COMMAND = "igorlmctl logs"


def log_command(manager: str | None) -> str:
    """The terminal command the failure page gives for reading why the daemon did not start,
    under the service manager `manager` (hostservices.manager()'s answer): systemd's journal
    where the units are systemd's (the page's words since it exists), and `igorlmctl logs`
    under any other, which has no journalctl: that verb shows the unit's own log there (on
    Windows, the file its supervisor keeps). Pure."""
    return JOURNAL_COMMAND if manager == hostservices.SYSTEMD else LOGS_COMMAND


def _render_error_page(step: str, detail: str, url: str, notes: list[str]) -> str:
    """The failure page's HTML, every value escaped."""
    items = "".join(f"<li>{html.escape(n)}</li>" for n in notes)
    return ERROR_TEMPLATE.format(step=html.escape(step), detail=html.escape(detail),
                                 url=html.escape(url, quote=True), icon=favicon.link_tag(),
                                 log=html.escape(log_command(hostservices.manager())),
                                 notes=f"<p>What the launcher saw:</p><ul>{items}</ul>\n"
                                 if notes else "")


def _fallback_name() -> str:
    """The failure page's name in the temp dir, which several users may share: per user, by
    the identity hostprocs.me() gives (the uid on Linux, the SID on Windows) (L9)."""
    who = hostprocs.me()
    return f"igorlm-{who}-{ERROR_PAGE_NAME}" if who is not None else f"igorlm-{ERROR_PAGE_NAME}"


def write_error_page(state: str, step: str, detail: str, url: str,
                     notes: list[str] | None = None) -> str | None:
    """Write FR-11's static failure page and return its path, or None when it cannot be written.

    The page goes to `state` (atomically); when that directory is unusable it goes to the temp
    dir as igorlm-<uid>-<ERROR_PAGE_NAME>, so the failure is still shown. When neither can be
    written the caller only prints the failure (an app-grid user then sees nothing: a rare
    double failure, accepted).
    """
    from igorlm import statefile
    text = _render_error_page(step, detail, url, notes or [])
    for directory, name in ((state, ERROR_PAGE_NAME),
                            (tempfile.gettempdir(), _fallback_name())):
        path = os.path.join(directory, name)
        try:
            os.makedirs(directory, exist_ok=True)
            statefile.save_text(path, text)
        except OSError:
            continue
        return path
    return None


def clear_error_page(state: str, temp_dir: str | None = None) -> None:
    """Delete an earlier launch's failure page, in `state` and in the temp-dir fallback
    (`temp_dir`, default the system temp dir), once a launch has worked (Q-6). Best effort: a
    page that is missing or cannot be removed is left as it is."""
    temp_dir = tempfile.gettempdir() if temp_dir is None else temp_dir
    for path in (os.path.join(state, ERROR_PAGE_NAME), os.path.join(temp_dir, _fallback_name())):
        try:
            os.remove(path)
        except OSError:                        # missing (the usual case) or not ours to remove
            pass


def _say(out: TextIO, message: str) -> None:
    """Print one progress line now (the app grid's journal reads it line by line)."""
    out.write(PREFIX + message + "\n")
    out.flush()


def headless_hint(url: str) -> str:
    """What a host with no desktop is told instead of being shown the page at `url`: the
    one line of igorlm/desktop_rule.py remote_hint (an SSH tunnel to the daemon's port, and
    the terminal commands)."""
    from igorlm import desktop_rule      # where it is used: importing this module stays cheap
    return desktop_rule.remote_hint(url)


def _show(out: TextIO, target: str, opener: Opener, headless: str | None,
          url: str | None = None) -> None:
    """Open `target` (the dashboard's address, or the failure page about the dashboard at
    `url`), or with no desktop print it and headless_hint() for that address."""
    if headless:
        _say(out, target)
        _say(out, f"no desktop here to open it ({headless}); {headless_hint(url or target)}")
    else:
        opener(target)


def _run_starts(actions: list[Action], out: TextIO) -> tuple[str, str] | None:
    """Run the START actions in order and print the notices. Returns (step, message) when the
    daemon's start failed (the balancer's failure is reported, and the daemon still started:
    it falls back without it)."""
    for action in actions:
        if action.kind != START:
            _say(out, action.detail)
            continue
        _say(out, f"starting {action.unit}")
        result = service_control.start(action.unit)
        if result.ok:
            continue
        _say(out, f"could not start {action.unit}: {result.message}")
        if action.unit != service_control.balancer_unit():
            return f"start {action.unit}", result.message
    return None


def _still_stopping(actions: list[Action]) -> tuple[str, str] | None:
    """(step, message) when `actions` still wait for a stop: run()'s wait ran out (EC-7)."""
    waiting = next((a for a in actions if a.kind == WAIT_STOP), None)
    return (FATAL_STEPS[WAIT_STOP], waiting.detail) if waiting else None


def _blocker(actions: list[Action]) -> Action | None:
    """decide()'s fatal notice, if there is one."""
    return next((a for a in actions if a.fatal), None)


def _fail(out: TextIO, failed: tuple[str, str], url: str, *, state: str, opener: Opener,
          headless: str | None, notes: list[str]) -> int:
    """Write and show the failure page (or, when it cannot be written, print the failure)."""
    step, detail = failed
    page = write_error_page(state, step, detail, url, notes)
    _say(out, f"{detail} ({step})" + (f"; details: {page}" if page else ""))
    if page:
        _show(out, page, opener, headless, url)
    elif headless:
        _say(out, headless_hint(url))
    return 1


def execute(actions: list[Action], *, base: str, opener: Opener, state: str,
            deadline_s: float = ANSWER_DEADLINE_S, headless: str | None = None,
            out: TextIO | None = None, poll_s: float = POLL_S, repo: str | None = None) -> int:
    """Run `actions`, wait until the daemon answers, then show the dashboard or the failure.

    Args:
        actions: decide()'s list.
        base: The daemon's address (http://127.0.0.1:<port>).
        opener: Called with the URL (or the failure page's path) to show; not called headless.
        state: The state dir, where the failure page is written.
        deadline_s: The whole launch's budget: the starts and the wait for the answer.
        headless: Why there is no desktop (nothing is opened), or None.
        out: Where progress lines go (default stdout).
        poll_s: The answer probe's interval.
        repo: The checkout the page is opened for (default: this one, repo_root()).

    Returns:
        0 when the dashboard was shown, 1 when the failure page was. A WAIT_STOP in `actions`
        (the stop outlasted run()'s wait) fails at once: nothing is started over a pending stop.
    """
    out = out or sys.stdout
    url = page_url(base, repo_root() if repo is None else repo)
    began = time.monotonic()
    notes = [a.detail for a in actions if a.kind not in (START, WAIT_STOP)]
    failed = _still_stopping(actions) or _run_starts(actions, out)
    if failed is None:
        blocker = _blocker(actions)
        if blocker:                          # one more full probe, not a wait (H2)
            answering = probe(base).answering
        else:
            left = max(0.0, deadline_s - (time.monotonic() - began))
            answering = wait_answering(base, left, poll_s).answering
        if answering:
            from igorlm import settings_client      # FR-22; statefile's flock: import here
            _say(out, settings_client.scan_on_launch(base))   # answers at once, no scan wait
            _show(out, url, opener, headless)
            clear_error_page(state)
            return 0
        failed = ((FATAL_STEPS.get(blocker.kind, blocker.kind), blocker.detail) if blocker else
                  ("wait for the daemon to answer",
                   f"IgorLM did not answer at {base} within {deadline_s:g} s"))
    return _fail(out, failed, url, state=state, opener=opener, headless=headless, notes=notes)


def _lock_problem(lock: str) -> str | None:
    """Why <lock>.lock cannot be opened (so state_lock's False would not mean "busy"), or None."""
    try:
        os.makedirs(os.path.dirname(lock) or ".", exist_ok=True)
        with open(lock + ".lock", "a"):
            pass
    except OSError as e:
        return str(e)
    return None


def still_stopping(action: Action, waited_s: float) -> Action:
    """decide()'s WAIT_STOP `action` once the wait has run out after `waited_s` (pure): its
    detail becomes STILL_STOPPING, the failure page's message (EC-7)."""
    return dataclasses.replace(action, detail=STILL_STOPPING.format(waited=waited_s))


def _waits_for_stop(actions: list[Action]) -> bool:
    """Whether decide() said WAIT_STOP (it then says nothing else)."""
    return [a.kind for a in actions] == [WAIT_STOP]


def await_stop(repo: str, base: str, *, out: TextIO, wait_s: float = STOP_WAIT_S,
               poll_s: float = POLL_S) -> tuple[list[Action], bool]:
    """gather() and decide(); while that is WAIT_STOP, again every `poll_s` up to `wait_s`.

    Returns decide()'s first list that is not WAIT_STOP, and whether a stop was waited for.
    The list holds the stopped units' STARTs, or is [] when the stop failed and IgorLM still
    runs (Home then shows power.stop.error, EC-1). A stop still in progress after `wait_s` comes
    back as WAIT_STOP saying how long it waited, for execute()'s failure page (EC-7). Prints one
    line when the wait begins and one when the stop ends (on a timeout, execute()'s failure
    line is the last).
    """
    actions = decide(gather(repo, base))
    if not _waits_for_stop(actions):
        return actions, False
    _say(out, f"{actions[0].detail} (up to {wait_s:g} s)")
    end = time.monotonic() + wait_s
    while _waits_for_stop(actions) and time.monotonic() < end:
        time.sleep(max(0.0, min(poll_s, end - time.monotonic())))
        actions = decide(gather(repo, base))
    if _waits_for_stop(actions):
        return [still_stopping(actions[0], wait_s)], True
    starts = any(a.kind == START for a in actions)
    _say(out, "stopped; starting it again" if starts else "the stop is over")
    return actions, True


def for_lock_waiter(actions: list[Action], waited: bool) -> list[Action]:
    """What the launcher that waited for the lock runs (pure). With no stop waited for, nothing:
    the first launcher already started what was down (EC-3). After a stop it waited for,
    await_stop()'s actions as they are: the first launcher cannot have started anything then
    (its own stop wait ran out, EC-7), so the STARTs are this one's to run (N1), and a
    WAIT_STOP still standing fails instead of opening the page over a pending stop."""
    return actions if waited else []


def run(*, repo: str, base: str, opener: Opener, state: str,
        deadline_s: float = ANSWER_DEADLINE_S, headless: str | None = None,
        out: TextIO | None = None, lock_wait_s: float = LOCK_WAIT_S,
        poll_s: float = POLL_S, stop_wait_s: float = STOP_WAIT_S) -> int:
    """One launch under <state>/launch.lock: gather and decide (through await_stop(), which
    waits up to `stop_wait_s` for a Stop in progress), then execute.

    A launcher that finds the lock held waits for it, then starts nothing and only opens the
    page (EC-9, EC-3): the first one already started what was down. It still waits for a stop
    in progress (for_lock_waiter()): after such a wait it starts what the stop left down, and
    it fails like the first one when that stop outlasts its wait, so it never opens the page
    over a pending stop. A lock that cannot be opened at all is not "held": the launch goes on
    without it.
    """
    from igorlm import statefile
    out = out or sys.stdout
    lock = os.path.join(state, LOCK_NAME)
    kw = {"base": base, "opener": opener, "state": state, "deadline_s": deadline_s,
          "headless": headless, "out": out, "poll_s": poll_s, "repo": repo}

    def decided() -> tuple[list[Action], bool]:
        return await_stop(repo, base, out=out, wait_s=stop_wait_s, poll_s=poll_s)

    problem = _lock_problem(lock)
    if problem:
        _say(out, f"the state dir cannot hold the lock ({problem}): launching without the "
                  "launch lock")
        return execute(decided()[0], **kw)
    with statefile.state_lock(lock, timeout=0) as held:
        if held:
            return execute(decided()[0], **kw)
    _say(out, "another launcher holds the launch lock: waiting for it, then only opening the "
              "page")
    with statefile.state_lock(lock, timeout=lock_wait_s):
        return execute(for_lock_waiter(*decided()), **kw)


def _open_on_desktop(target: str) -> None:
    from igorlm import cost
    cost.open_in_browser(target)


def main(argv: list[str] | None = None) -> int:
    """`python3 -m igorlm.launch`: what `igorlmctl open` runs."""
    # The Start Menu entry starts this on pythonw.exe, which has no stdout or stderr at all:
    # without streams the first progress line would end the launch before the page opens.
    from igorlm.hostos import terminal as hostterminal
    hostterminal.ensure_streams()
    parser = argparse.ArgumentParser(
        prog="igorlmctl open",
        description="Start IgorLM's units if they are down, wait until the daemon answers, "
                    "then open the dashboard (<daemon>/dashboard?checkout=<this checkout>#home). "
                    "A running daemon is never restarted. On failure a page with the next "
                    "steps is opened instead; with no desktop the URL or the failure is "
                    "printed.")
    parser.add_argument("--deadline", type=float, default=ANSWER_DEADLINE_S, metavar="SECONDS",
                        help="how long to wait for the daemon to answer (default %(default)g)")
    args = parser.parse_args(argv)
    from igorlm import performance
    return run(repo=repo_root(), base=daemon_base(), opener=_open_on_desktop,
               state=state_dir(), deadline_s=args.deadline,
               headless=performance.no_desktop_reason(os.environ))


if __name__ == "__main__":
    sys.exit(main())
