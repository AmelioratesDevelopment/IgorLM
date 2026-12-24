#!/usr/bin/env python3
"""
igorlmctl — control the IgorLM MCP daemon (local-LLM offload for Claude).

IgorLM runs as ONE persistent HTTP MCP server on 127.0.0.1:1236 (a systemd user
service on Linux, a per-user scheduled task on Windows), shared by every Claude Code
session on the machine. This tool is the "simple terminal interface": run with no
arguments for an interactive menu, or one of the verbs below. Help: every verb takes -h/--help anywhere after it (that verb's lines from this
list; nothing is run), and a verb listed with no arguments refuses any (exit 2):

  igorlmctl install        run this checkout's ./install.sh (install.cmd on Windows: the
                           ONE installer); flags pass straight through, e.g. --check,
                           --force, --skip-models, --no-hook, --no-doctrine
  igorlmctl status         service / port / registration / savings at a glance
  igorlmctl version        version facts (version= kind= channel=), then the deployed
                           commit / branch / dirty / ahead-behind (scriptable);
                           ahead/behind are as of the last fetch — add --fetch to refresh
                           (a fetch that fails says so on stderr and exits 1)
  igorlmctl update         pull the latest from origin and redeploy it here:
                           fetch -> ff-only pull -> ./install.sh --no-doctrine (without
                           it when the managed doctrine block is stale; on a headless
                           host that also installs the report refresh timer and shows
                           its step's lines) ->
                           restart units -> doctor (the installer stops a legacy tray);
                           warns when ~/.claude/CLAUDE.md's doctrine is unmanaged
                           or duplicated (in plugin wiring the doctrine comes from the
                           plugin: always --no-doctrine, no warning). Refuses on a dirty tree unless
                           --stash (which restores your changes afterwards).
                           --dry-run shows what would happen and touches nothing.
                           A fetch that fails (origin unreachable, or some refs not
                           updated) stops update and --dry-run at once: "fetch FAILED:
                           <git's reason> — nothing changed", exit 1. Nothing is ever
                           pulled or installed from the refs an earlier fetch left.
                           On a RELEASE install (feature_release_updates) update asks the
                           release channel instead: download, verify the signature, install
                           side by side, switch, restart, health-check, and switch back by
                           itself when the new version does not come up. --dry-run (or
                           --check) only asks the channel; --stash is refused (nothing to
                           stash). The token for a private channel is read from
                           ~/.config/igorlm/release-token (igorlmctl release config
                           --token-stdin), else the one built into the release, never from
                           the environment of a background update.
  igorlmctl rollback [--restore-state]
                           release installs: go back to the version kept before the last
                           update (no download); --restore-state also puts back the settings
                           saved before an update that changed their format
  igorlmctl release [status | check | config ... | repair]
                           release installs: the release client itself (python -m
                           igorlm.release; config --channel pilot|stable, --token-stdin)
  igorlmctl migrate --to-release [--channel pilot] [--yes]
                           on a git checkout: install the channel's current release into
                           ~/.local/share/igorlm/app and move this host's IgorLM onto it
                           (units, hooks, link, launcher, pointer); asks y/N first. The
                           checkout's files are left as they are
  igorlmctl migrate --to-git <checkout> [--yes]
                           on a release install: move back to that git checkout
  igorlmctl contribute     send local experiments back: show the diff, run the test
                           suite (RED BLOCKS THE PUSH), commit on a branch, push it.
                           -m "message" [-b branch]
  igorlmctl start|stop|restart
                           start, stop or restart the daemon's unit, then show the status
                           (Linux: the systemd user unit igorlm.service; Windows: the
                           scheduled task igorlm)
  igorlmctl logs           follow the daemon's log (Linux: its journal; Windows: the unit's
                           log file under ~/.local/state/igorlm/services)
  igorlmctl doctor         check + repair igorlm's own requirements (vision
                           model auto-download/load); doctor --no-fix to inspect
  igorlmctl setup          is LM Studio installed, and can IgorLM use it: the read-only
                           setup checklist (S0-S15), each failing check with its fix.
                           --summary lists only what wants attention, --json prints the
                           data. Changes nothing in LM Studio. Exit 0 ready, 1 a blocking
                           check fails, 2 a warning, unknown or wait remains.
  igorlmctl setup --fix ID
                           run one fix IgorLM offers (S6/A1 start LM Studio's server,
                           S9/A2 or A3 turn LM Link off or on): shows what will run and how
                           to undo it, then asks y/N. Needs a terminal; there is no --yes.
  igorlmctl savings        measured token-savings ledger
  igorlmctl performance    is IgorLM paying for itself, and how well is it used: catches
                           both transcript indexes up (or rebuilds one from scratch when
                           its code changed or it is damaged), then reports spend and
                           offset, Claude's use, latency/failures/outages, the overflow to
                           the second engine and the data coverage. [--days N | --all]
                           [--json] [--html [PATH]] [--no-open] [--full] [--no-color];
                           --full forces the rebuild; works headless. For programs and
                           timers: --html [PATH] --max-age MIN skips the rebuild while the
                           report is that young (same window and code), --wait SEC waits for
                           another run's lock (default 30), --html with --json also prints
                           the JSON. No browser opens on a headless host. stdout is the
                           absolute path; exit 0 current, 1 failed, 2 usage, 3 busy (the
                           old report may still be there). --help has the whole contract
  igorlmctl headless       exit 0 and say why when this shell is not the desktop session
                           (an ssh session, or no display), exit 1 and print nothing on the
                           desktop; the rule the report timer's installer step uses
  igorlmctl cost           what Claude usage COST and how much IgorLM offset, in USD
                           [--days N | --all] [--json]; first run indexes the whole
                           transcript history, later runs read only new bytes
  igorlmctl effectiveness  is IgorLM worth it, and is Claude using it as intended:
                           scorecard + metrics [--days N | --all] [--json] [--build]
                           [--no-scan]; --build makes the first (cold) index build
  igorlmctl mode [MODE]    show or set the routing mode — where the daemon sends work:
                           local-first | remote-first | balanced | local-only | remote-only
                           (applies to the NEXT call; also switchable on the dashboard).
                           Once a model list is saved it refuses: routing follows the list
  igorlmctl models [list | order NAME... | enable NAME | disable NAME | spread S |
                           vision ID|auto|off | connection URL|none | reset]
                           the ordered model list (models.json): what is used, in which
                           order, and what LM Studio offers (read from the daemon). A change
                           applies live; exit 1 when it was written but the balancer does
                           not run it yet (the reason is printed). reset = back to
                           backends.toml + the routing mode
  igorlmctl open           what the app-grid launcher runs: start the units that are down,
                           wait until the daemon answers (60 s), then open the dashboard
                           (/dashboard?checkout=<this checkout>#home); a running daemon is
                           never restarted. On failure it opens a page naming the step and
                           the commands to run
  igorlmctl catalog [list | status | install ID [--screening] | dismiss | stop]
                           the Model catalog through the daemon: each entry's state and
                           Install (Verify when the file is already on disk); install
                           downloads through LM Studio if needed and checks the sha256 (it
                           never loads the model); --screening does the same for an
                           entry with no test record for this machine yet (a candidate,
                           or an approved entry on a system it has not passed on), only for
                           bench --profile (catalog-candidates Setting on; never offered
                           for the model list or Load now); stop = stop watching a download
                           (LM Studio keeps downloading); dismiss clears a finished job
  igorlmctl lmstudio role [--url URL] | keeper [status] [--now] | hold --for DUR
                   [--reason TEXT] | release
                           LM Studio's role here (own, shared, view-only), or the role a URL
                           would get (read-only); the model keeper's state and the exact load
                           it would run (--now: one load past its backoff and cap); a user
                           hold (IgorLM loads no model, the keeper stands down) and its end
  igorlmctl bench corpus check [VERSION] [--split public|heldout]
                           verify a benchmark corpus: file hashes, task schema, privacy and
                           licence lint; exit 0 only with zero problems (no model, no network)
  igorlmctl bench [--quick|--full] [--target live|staged] [--tools LIST] [--resume ID]
                           run the IgorLM benchmark on the loaded model in an isolated
                           stage (your ledger, state, clew state and Claude Code are never
                           touched) and print the scored report; quick is the default and
                           indicative only. bench report|score ID, bench list: stored runs
  igorlmctl bench compare RUN_A RUN_B [...] [--json] [--deterministic] [--allow LIST]
                           [--tools LIST]
                           compare stored runs with the first, paired over their shared
                           tasks: deltas with intervals, McNemar p, speed; refuses runs that
                           measured different things (reads only, no model, no network)
  igorlmctl bench regrade RUN_ID [...] | --all [--dry-run]
                           re-grade stored runs with today's grader from their stored
                           answers; each original is backed up first (no model, no network)
  igorlmctl bench approval RUN_A RUN_B --tier GB [--reference RUN] [--json]
                           does a pair of --tier runs meet the tier's approval bar (memory,
                           quality, stability, repeatability, fast mode, a reference run):
                           each unmet item named; exit 0 met, 1 not met (reads only; the
                           approval itself stays the user's decision)
  igorlmctl bench pass-record RUN_A RUN_B --tier GB --tester NAME --host LABEL
                   [--reference RUN] [--override REASON] [--lmstudio TEXT]
                           print the catalog pass record of the pair as JSON (cap copied
                           from the run file); refused unless the bar is met or the user's
                           override reason is given; --lmstudio gives the LM Studio version
                           only for runs that recorded none; never edits the catalog
  igorlmctl bench tiers RUN_REF RUN_TIER [...] [--json] [--deterministic] [--allow LIST]
                           the VRAM tier comparison: each tier run against the 16 GB
                           reference (quality, memory against the tier budget, window,
                           speed with its best-case caveat); refused as bench compare refuses
  igorlmctl dashboard [models|catalog|lmstudio|about]
                           print the dashboard's URL and open it on the desktop, at that
                           panel (/dashboard#<panel>) when one is named; with no desktop
                           (a server reached over ssh) it opens nothing and says how to
                           reach the page from your own machine through an SSH tunnel
  igorlmctl settings [models|catalog|lmstudio|about]
                           the same page at its older address (/settings#<panel>)
  igorlmctl reload         tell the balancer to re-read models.json and backends.toml (after
                           a hand edit); prints the acknowledged generation and version
  igorlmctl footer [off|on|auto]  show or set the capacity footer, the note on every
                           answer's tag: [ms:<id> · k of n engines idle · w waiting] (counts
                           only). auto (default) says it when an engine is idle or nothing
                           is queued; applies to the NEXT answer, no restart; also in the
                           dashboard's Home tab. `footer get` prints just the mode
  igorlmctl profile [show [--json] | set <entry> <setting> <value> | reset <entry>]
                           model profiles: each catalog model's approved settings, your
                           overrides and the verdict (approved / "Custom configuration: not
                           approved" / no approved profile). `set <vision entry>
                           vision_placement cpu|gpu|auto` moves vision without a restart;
                           `reset` is "Use approved settings". Also on the dashboard's Home tab
  igorlmctl gates [show | lines N|default | bytes N|default | reset]
                           the view gates' threshold: a Read range or Bash view of a source
                           file over N lines AND over the byte floor is redirected to
                           locate (defaults 120 lines / 6144 bytes; IGORLM_VIEW_MAX_LINES
                           and _BYTES are the env fallback); no argument shows what is in
                           force; applies to the next Read or Bash command, no restart
  igorlmctl register       (re)register with Claude Code, user scope
  igorlmctl integration [settings|plugin]
                           how Claude Code gets the gate hooks and the doctrine: settings
                           (this checkout's hooks in ~/.claude/settings.json, the doctrine
                           block in ~/.claude/CLAUDE.md) or plugin (the IgorLM Claude Code
                           plugin). No argument shows the mode. plugin retires the
                           settings.json hooks and the CLAUDE.md block (backed up first;
                           refused beside an unmarked or duplicate doctrine); settings puts
                           them back (./install.sh --claude-only --settings; earlier
                           --no-hook/--no-doctrine choices are not kept). Install the plugin first
  igorlmctl launcher       (re)install the app launcher, rendered from
                           assets/igorlm.desktop.in; it runs `igorlmctl open` (Linux: the
                           app-grid entry in ~/.local/share/applications; Windows: the
                           Start Menu shortcut IgorLM)
  igorlmctl uninstall [--all | --keep] [--yes]
                           stop + disable both units + unregister + remove the legacy tray
                           autostart entry + launcher + this checkout's five Claude Code hooks +
                           the install pointer + the report refresh timer + the
                           ~/.local/bin/igorlmctl link when it points into this install (a
                           link to anything else, or a copy, is kept and named). What is left
                           then is IgorLM's own: its state (the savings ledger, backups), its
                           engine config, its block in ~/.claude/CLAUDE.md, the PATH entry for
                           an emptied ~/.local/bin and, where the one-line installer put it
                           there, the IgorLM folder itself. At a terminal it lists those and
                           asks whether to remove them too; --all removes them (asking once;
                           --yes does not ask), --keep keeps them without asking. LM Studio and
                           its models are never removed: they are named with where they are

"""
# The text above is the help: `igorlmctl --help` prints it whole (full_help), and `igorlmctl
# <verb> --help` prints that verb's entries from it (verb_help). It is the ONE source of
# both and the specification of every verb; nothing else holds a copy.
#
# This module is the control command itself, for Linux and Windows. bin/igorlmctl (a `#!`
# script) and bin/igorlmctl.cmd are its two launchers and hold no logic: each starts this
# file, by its path, on the system's Python. It was 1,100 lines of bash until the Windows
# port; a bash script cannot run there, and a second copy in another language would drift.
#
# Stdlib only, and it parses as Python 3.11: most verbs must work on the system Python where
# the daemon's venv is missing (status, uninstall, version, help). A verb that needs the venv
# (doctor, mode, setup, migrate) runs its program on the venv's interpreter, as a child.
# Imports are made where they are used: `--help`, `version` and `headless` are asked often and
# by scripts, and the service manager's module alone costs a tenth of a second to load.
#
# What differs by operating system is not decided here: the service manager is
# igorlm/service_control.py's, the launchers, the user's link and the app entry are
# igorlm/hostos/launchers.py's, the listening sockets are igorlm/hostos/net.py's, the
# desktop is igorlm/desktop_rule.py's and igorlm/hostos/desktop.py's.
import os
import sys

if __name__ == "__main__" and not __package__:
    # Started by its path (the launchers): this file's own directory is then first on
    # sys.path, where igorlm's modules would shadow the stdlib's. The tree goes after the
    # stdlib instead, never ahead of it (the gates' rule).
    _here = os.path.dirname(os.path.realpath(__file__))
    if sys.path and os.path.realpath(sys.path[0]) == _here:
        del sys.path[0]
    sys.path.append(os.path.dirname(_here))

import re            # noqa: E402
import subprocess    # noqa: E402
import time          # noqa: E402

from igorlm.hostos import launchers    # noqa: E402
from igorlm.hostos import tools as hosttools    # noqa: E402

PORT = 1236
URL = f"http://127.0.0.1:{PORT}/mcp"
MCP_NAME = "igorlm"
# How the MCP server is added where there is no `claude` command (Claude Code as an editor
# extension only): its own dialog. The installer's step 9 says the same.
BY_HAND = (f"no claude command here: in the Claude Code panel type /mcp, choose Add server, "
           f"name {MCP_NAME}, transport HTTP, URL {URL}, scope User")
START_WAIT_S = 15.0            # how long start/restart wait for the daemon to listen
START_WAIT_ENV = "IGORLM_START_WAIT"       # that wait in seconds; 0 shows the status at once
START_POLL_S = 0.2
BALANCER_STATUS = "http://127.0.0.1:1235/status"
BALANCER_TIMEOUT_S = 2.0
RELEASE_FILE = "RELEASE.json"
GIT_KIND, RELEASE_KIND, UNKNOWN_KIND = "git", "release", "unknown: "
SKIP_ENV = "IGORLM_SKIP_SERVICES"
INSTALLER, TEST_RUNNER = "install.sh", "run-tests.sh"
ENTRY_TEMPLATE = ("assets", "igorlm.desktop.in")
REPORT_TIMER = "igorlm-report.timer"            # the installer's step 8b, and its service
REPORT_UNIT_ENV = "IGORLM_REPORT_UNIT"          # another name for that timer (a test's own)
# The legacy tray's autostart entry: the installer's step 8a retires it; uninstall still
# removes it, by the same rule (only an entry whose Exec= starts an IgorLM legacy tray).
LEGACY_AUTOSTART = (".config", "autostart", "igorlm-tray.desktop")
DEFAULT_APP = (".local", "share", "igorlm", "app")
VERSIONS_DIR = "versions"
CREDIT_LINE = re.compile(r'^CREDIT = "([^"]+)"')
LEFT_ALONE_MOST = 20
INSTALLER_TAIL, TESTS_TAIL, DOCTOR_HEAD = 12, 15, 4
RESTART_SETTLE_S = 2.0
STEP_HEADER = re.compile(r"\[[0-9]+[a-z]?/[0-9]+\]")
REFRESH_LINES = re.compile(r"backed up CLAUDE\.md|could not back up|doctrine updated")
REGISTERED_AS = re.compile(r"http[^ \n]*|stdio")
HELP_WORDS = ("-h", "--help")
ENTRY_START = "  igorlmctl "
NOT_FOUND, INTERRUPTED = 127, 130       # a shell's exit codes: no such command, Ctrl-C
USAGE = 2
CAUTION = "\u26a0"                      # the warning sign

# The verbs whose own program parses the arguments (argparse, or the installer's flag loop):
# they print their own help for -h/--help anywhere, so the help guard leaves them alone.
ARGPARSE_VERBS = ("install", "doctor", "performance", "setup", "catalog", "lmstudio", "bench",
                  "open", "profile", "release", "rollback")


class Refused(Exception):
    """A verb refuses to run: `code` is the exit code; the words have been printed."""

    def __init__(self, code):
        super().__init__(code)
        self.code = code


def log(text=""):
    """One line on stdout, written out at once: a child's own output must land after it."""
    sys.stdout.write(text + "\n")
    sys.stdout.flush()


def caution(text):
    """`text` behind the warning sign, as this command marks a line that wants the user's
    attention. These are a terminal's lines, never answer text (igorlm/answer_signals.py,
    which lists the warnings an answer may carry, names this module as one that builds its
    own)."""
    return f"{CAUTION} {text}"


def warn(text):
    """One line on stderr."""
    sys.stderr.write(text + "\n")
    sys.stderr.flush()


def indented(text, by):
    """`text`'s lines, each behind `by` spaces (a shell's `| sed 's/^/  /'`)."""
    return [" " * by + line for line in text.splitlines()]


# ---- the tree this command belongs to --------------------------------------------------------
class Tree:
    """The install this command runs from.

    Attributes:
        here: This tree, fully resolved (for a release: <app>/versions/<v>).
        repo: The root registrations name: `here` for a checkout, <app>/current for the
            release `current` points at (igorlm/release/layout.py decides).
        kind: "git", "release", or "unknown: <why>" when a tree with a RELEASE.json is not
            clearly either (`update` then refuses: it needs the kind).
        home: The user's home directory.
    """

    def __init__(self, here=None, home=None):
        self.here = here or os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
        self.home = home or os.path.expanduser("~")
        self.repo, self.kind = self.here, GIT_KIND
        if os.path.isfile(os.path.join(self.here, RELEASE_FILE)):
            self.repo, self.kind = self._release()

    def _release(self):
        """(repo, kind) of a tree that carries a RELEASE.json."""
        try:
            from igorlm.release import layout
        except ImportError as e:
            return self.here, f"{UNKNOWN_KIND}igorlm.release.layout: {e}"
        try:
            kind = layout.install_kind(self.here)
        except layout.LayoutError as e:
            return self.here, f"{UNKNOWN_KIND}igorlm.release.layout: {e}"
        if kind != RELEASE_KIND:
            return self.here, kind
        try:
            return layout.stable_root(self.here), kind
        except (layout.LayoutError, OSError):
            return self.here, kind

    @property
    def python(self):
        """The interpreter of this install's venv (it may not exist yet)."""
        return venv_python(self.repo)

    @property
    def server(self):
        return os.path.join(self.repo, "igorlm", "server.py")

    def module(self, name):
        """The path of igorlm/<name>.py in this install."""
        return os.path.join(self.repo, "igorlm", name + ".py")

    @property
    def unknown(self):
        """Why the kind is not known ("" when it is)."""
        return self.kind[len(UNKNOWN_KIND):] if self.kind.startswith(UNKNOWN_KIND) else ""


def venv_python(root):
    """The interpreter of the venv of the tree at `root` (igorlm/release/tree.py knows the
    place on each system)."""
    from igorlm.release import tree
    return tree.venv_python(root)


def skip_services():
    """IGORLM_SKIP_SERVICES=1: no call to the service manager, no Claude Code registration
    (the tests' switch, and useful on a headless box); the installer still runs."""
    return os.environ.get(SKIP_ENV, "0") == "1"


# ---- running other programs ------------------------------------------------------------------
def run(argv, cwd=None, quiet=False):
    """Run `argv` in the foreground, on this process's own stdin, stdout and stderr (`quiet`:
    its output discarded). Returns its exit code; NOT_FOUND, after saying so, when the
    program is not there."""
    sys.stdout.flush()
    sink = subprocess.DEVNULL if quiet else None
    try:
        return subprocess.run(argv, cwd=cwd, stdout=sink, stderr=sink).returncode
    except FileNotFoundError:
        if not quiet:
            warn(f"igorlmctl: {argv[0]}: No such file or directory")
        return NOT_FOUND
    except OSError as e:
        if not quiet:
            warn(f"igorlmctl: {argv[0]} could not be started: {e}")
        return NOT_FOUND - 1


def said(argv, cwd=None, errors=None):
    """(exit code, what `argv` printed on stdout). `errors`: "merge" puts its stderr into
    that text, "drop" discards it, None leaves it on this process's stderr. The text is
    UTF-8, with whatever is not replaced."""
    sys.stdout.flush()
    stderr = {"merge": subprocess.STDOUT, "drop": subprocess.DEVNULL}.get(errors)
    try:
        r = subprocess.run(argv, cwd=cwd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                           stderr=stderr)
    except OSError as e:
        return NOT_FOUND, (f"{argv[0]}: {e.strerror or e}" if errors == "merge" else "")
    return r.returncode, r.stdout.decode("utf-8", "replace").replace("\r\n", "\n")


def flat(text):
    """`text` on one line: each line break a space (a shell's `$(... | tr '\\n' ' ')`)."""
    return text.replace("\n", " ")


def module_argv(module, *args):
    """The argv that runs igorlm.<module> on the system Python (with the install as the
    working directory: module_run and module_said see to that)."""
    return [sys.executable, "-m", f"igorlm.{module}", *args]


def module_run(tree, module, *args):
    return run(module_argv(module, *args), cwd=tree.repo)


def module_said(tree, module, *args, errors=None):
    return said(module_argv(module, *args), cwd=tree.repo, errors=errors)


def script_run(tree, name, *args):
    """Run igorlm/<name>.py of the install as a script on the system Python, in the caller's
    own working directory (a relative --html PATH means the caller's)."""
    return run([sys.executable, tree.module(name), *args])


def venv_run(tree, args, cwd=None, quiet=False):
    """Run the install's venv interpreter with `args`. NOT_FOUND, after saying so, when the
    venv is not there."""
    python = tree.python
    if not os.path.isfile(python):
        if not quiet:
            warn(f"igorlmctl: IgorLM's Python environment ({python}) is not installed yet; "
                 f"run ./{INSTALLER} first.")
        return NOT_FOUND
    return run([python, *args], cwd=cwd, quiet=quiet)


def installer_argv(tree):
    """The argv that starts this install's installer on this system (install.sh, or its
    `.cmd` on Windows), or None when it is not there or cannot be started."""
    return launchers.script_argv(os.path.join(tree.repo, INSTALLER))


def installer_name(tree):
    """How a message calls the installer: ./install.sh (./install.cmd where that starts it)."""
    path = os.path.join(tree.repo, INSTALLER)
    started = launchers.script(path)
    return "./" + os.path.basename(started if os.path.isfile(started) else path)


# ---- help and argument refusal (bug_cli_help_keeper_tick_lows BUG A) --------------------------
def full_help():
    """The whole help: this module's docstring (read from the file itself where Python was
    told to drop docstrings, -OO)."""
    if __doc__ is not None:
        return __doc__
    import ast
    with open(__file__, encoding="utf-8") as f:
        return ast.get_docstring(ast.parse(f.read()), clean=False) or ""


def verb_help(verb):
    """`verb`'s entries from the help: every block whose first line is "  igorlmctl VERB"
    (VERB alone or one of a|b|c), up to the next entry or the end of the list. The whole help
    when no entry names `verb`."""
    out, inside = [], False
    for line in full_help().split("\n"):
        if line.startswith(ENTRY_START):
            first = line[len(ENTRY_START):].split(" ", 1)[0]
            inside = verb in first.split("|")
        elif not line:
            inside = False
        if inside:
            out.append(line + "\n")
    return "".join(out) if out else full_help()


def refuse(verb, what, word):
    """The one refusal for a word a verb does not take: stderr, exit 2."""
    warn(f"igorlmctl {verb}: {what} (got '{word}'); igorlmctl {verb} --help")
    raise Refused(USAGE)


def no_args(verb, words):
    """A verb that takes no arguments refuses any word (even "" or --)."""
    if words:
        refuse(verb, "takes no arguments", words[0])


def version_args(words):
    """`version` takes --fetch and nothing else (a typo such as --fetsh used to skip the
    fetch silently)."""
    if not words:
        return
    if words[0] != "--fetch":
        refuse("version", "takes only --fetch", words[0])
    if len(words) > 1:
        refuse("version", "takes only --fetch", words[1])


# ---- status ----------------------------------------------------------------------------------
def service_line(unit):
    """`<state> (<start at login>)` of the unit, in the service manager's words."""
    from igorlm import service_control
    why = service_control.unsupported_reason()
    if why:
        return f"unknown ({why})"
    return f"{service_control.active_text(unit)} ({service_control.enabled_text(unit)})"


def port_up():
    """Whether anything listens on the daemon's port, on any address of this machine."""
    from igorlm.hostos import net as hostnet
    return bool(hostnet.listeners(PORT))


def balancer_up():
    """Whether the balancer answers its /status (2 s at most; at once when nothing listens
    there)."""
    import urllib.error
    import urllib.request
    from igorlm.hostos import net as hostnet
    if hostnet.loopback_down(BALANCER_STATUS):
        return False
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(BALANCER_STATUS, timeout=BALANCER_TIMEOUT_S) as r:
            return 200 <= r.status < 400
    except (OSError, ValueError, urllib.error.URLError):
        return False
    except Exception:       # http.client's own errors: an endpoint that is not HTTP
        return False


def claude_cli():
    """The `claude` command: the one on PATH, else the copy a Claude Code editor extension
    ships (claude_config.claude_program, the installer's rule), else None."""
    from igorlm import claude_config
    return claude_config.claude_program(launchers.home())


def registration():
    """Claude Code's own answer about the igorlm MCP server: its transport's first word (an
    http URL, or "stdio") when registered, None when not (or when there is no `claude`)."""
    claude = claude_cli()
    if not claude:
        return None
    code, out = said([claude, "mcp", "get", "igorlm"], errors="drop")
    if code != 0:
        return None
    found = REGISTERED_AS.search(out)
    return found.group(0) if found else ""


def registered_in_file(tree):
    """Whether Claude Code's own file names the igorlm server at URL (claude_config, the
    installer's rule): the answer where there is no `claude` command to ask, which is how
    Claude Code is installed as an editor extension only."""
    from igorlm import claude_config
    return claude_config.mcp_registered(tree.home, MCP_NAME, URL)


def status_credit(tree):
    """The author credit, read from igorlm/credit.py, its one definition (CREDIT = "..."):
    as text, so status works in a tree that cannot be imported."""
    try:
        with open(tree.module("credit"), encoding="utf-8") as f:
            for line in f:
                found = CREDIT_LINE.match(line)
                if found:
                    return f"  {found.group(1)}"
                if line.startswith('CREDIT = "'):
                    break
    except OSError:
        pass
    return "  credit    : unreadable (igorlm/credit.py)"


def do_status(tree):
    from igorlm import service_control
    log("── IgorLM ─────────────────────────────────────────────")
    log(f"  service   : {service_line(service_control.daemon_unit())}")
    if port_up():
        log(f"  endpoint  : UP ({URL})")
    else:
        log("  endpoint  : DOWN — Claude tools will fail loud")
    registered = registration()
    if registered is not None:
        log(f"  claude    : registered ({registered})")
    elif claude_cli():
        log("  claude    : NOT registered — run: igorlmctl register")
    elif registered_in_file(tree):
        log(f"  claude    : registered ({URL}; read from ~/.claude.json: no claude command here)")
    else:
        log(f"  claude    : NOT registered — {BY_HAND}")
    code, url = module_said(tree, "model_select", "url", errors="drop")
    log(f"  dashboard : {url.rstrip() if code == 0 else 'unknown (igorlmctl models url failed)'}")
    log(f"  balancer  : {'UP' if balancer_up() else 'DOWN — IgorLM will fail loud'}")
    if module_said(tree, "model_select", "source", errors="drop")[1].strip() == "saved":
        log(f"  models    : {flat(module_said(tree, 'model_select', 'summary', errors='merge')[1])}")
    elif os.path.isfile(tree.python):
        mode = said([tree.python, tree.module("routing_mode"), "get"], errors="merge")[1]
        log(f"  mode      : {flat(mode)}")
    else:
        log(f"  mode      : unknown ({tree.python} is not installed) ")
    log(f"  footer    : {flat(module_said(tree, 'capacity', 'get', errors='merge')[1])}")
    if is_checkout(tree):
        log(f"  checkout  : {version_line(tree)[1]}")
    elif tree.kind == RELEASE_KIND:
        facts = module_said(tree, "version", tree.repo, errors="drop")[1].rstrip("\n")
        log(f"  release   : {facts} ({tree.repo})")
    else:
        log("  checkout  : not a git checkout — igorlmctl update unavailable")
    log(status_credit(tree))                     # the author credit, the last line (D-8)
    return 0


# ---- deployment (a git deployment IS a git checkout) ------------------------------------------
# update and contribute are deliberately thin wrappers over git plus the idempotent
# installer. The value is in the guard rails, not the plumbing: an update must never
# silently discard an experiment, and contribute must never push a red tree.
def git_program():
    """git on PATH (never a `git.cmd` lying in the current directory), or the bare name."""
    return hosttools.on_path("git") or "git"


def git(tree, *args, errors="drop", config=()):
    """(exit code, stdout) of `git -C <repo> <args>`; `config`: -c settings before -C."""
    flags = [word for setting in config for word in ("-c", setting)]
    return said([git_program(), *flags, "-C", tree.repo, *args], errors=errors)


def git_word(tree, *args):
    """git's one-line answer, without its line break ("" when it failed)."""
    code, out = git(tree, *args)
    return out.strip() if code == 0 else ""


def git_passed(tree, *args, quiet=False):
    """Run git with its output on the terminal (`quiet`: discarded). Its exit code."""
    return run([git_program(), "-C", tree.repo, *args], quiet=quiet)


def is_checkout(tree):
    return git(tree, "rev-parse", "--git-dir")[0] == 0


def git_dirty(tree):
    return bool(git(tree, "status", "--porcelain")[1].strip())


def git_upstream(tree):
    return git_word(tree, "rev-parse", "--abbrev-ref", "--symbolic-full-name", "@{u}")


def short_head(tree):
    return git_word(tree, "rev-parse", "--short", "HEAD")


def fetch_origin(tree):
    """`git fetch --quiet origin`: (whether it worked, its output without the trailing line
    breaks; usually none). A non-zero exit, a partial fetch included, means origin's refs
    here cannot be trusted."""
    code, out = git(tree, "fetch", "--quiet", "origin", errors="merge")
    return code == 0, out.rstrip("\n")


def update_changes(tree, upstream):
    """The local changes as (blockers, spare): `git status --short` lines, split by whether a
    pull from `upstream` could clobber each (igorlm/checkout.py blocking(), the rule).
    core.quotePath=false so both of git's listings spell a path the same way."""
    from igorlm import checkout
    quote = ("core.quotePath=false",)
    incoming = git(tree, "diff", "--name-only", "HEAD", upstream, config=quote)[1].splitlines()
    status = git(tree, "status", "--porcelain", "--untracked-files=all",
                 config=quote)[1].splitlines()
    marked = checkout.blocking(incoming, status)
    return ([line for mark, line in marked if mark == checkout.BLOCKER],
            [line for mark, line in marked if mark == checkout.SPARE])


def version_line(tree, fetch=False):
    """(exit code, the checkout's facts line): commit, branch, dirty, ahead/behind and the
    upstream.

    OFFLINE BY DEFAULT: ahead/behind are measured against the last-fetched remote ref, so
    `status` stays fast and works without a network. `fetch` asks origin first (that is
    what `update` always does); a fetch that fails says so on stderr, the facts line still
    follows, and the exit code is 1."""
    from igorlm import checkout
    failed = ""
    if fetch:
        ok, out = fetch_origin(tree)
        if not ok:
            failed = checkout.fetch_reason(out)
            warn(f"fetch failed: {failed} — ahead/behind are as of the last successful fetch")
    upstream = git_upstream(tree)
    ahead = behind = 0
    if upstream:
        code, counts = git(tree, "rev-list", "--left-right", "--count", f"HEAD...{upstream}")
        numbers = (counts.split() if code == 0 else []) + ["0", "0"]
        ahead, behind = (int(n) if n.isdigit() else 0 for n in numbers[:2])
    branch = git_word(tree, "rev-parse", "--abbrev-ref", "HEAD")
    line = (f"commit={short_head(tree)} branch={branch} "
            f"dirty={'yes' if git_dirty(tree) else 'no'} ahead={ahead} behind={behind} "
            f"upstream={upstream or 'none'}")
    return (1 if failed else 0), line


def do_version(tree, fetch=False):
    if not is_checkout(tree):
        log(f"not a git checkout: {tree.repo}")
        return 1
    code, line = version_line(tree, fetch)
    log(line)
    return code


def do_version_cmd(tree, words):
    """`igorlmctl version`: version.py's facts line first (feature_release_updates FR-1),
    then the git line on a checkout. A release tree has no .git: its facts line is the whole
    answer."""
    if os.path.isfile(tree.module("version")):
        module_run(tree, "version", tree.repo)
    # The same precedence as version.py: RELEASE.json at the root, and no .git at the root.
    if os.path.isfile(os.path.join(tree.repo, RELEASE_FILE)) and \
            not os.path.exists(os.path.join(tree.repo, ".git")):
        return 0
    return do_version(tree, fetch=words[:1] == ["--fetch"])


# ---- release installs (feature_release_updates Phase 3) --------------------------------------
def release_client(tree, args):
    """`python -m igorlm.release ARGS` on the RESOLVED current version: its own venv
    interpreter and tree (cross-platform EC-25), never paths through `current`, which an
    update switches under the running process."""
    real = os.path.realpath(tree.repo)
    python = venv_python(real)
    if not os.path.isfile(python):
        warn(f"igorlmctl: {python}: No such file or directory")
        return NOT_FOUND
    return run([python, "-m", "igorlm.release", *args], cwd=real)


def require_release(tree, what):
    """Refuse (exit 2) unless this is a release install; the kind says why not."""
    if tree.kind == RELEASE_KIND:
        return
    if tree.kind == GIT_KIND:
        log(f"{what} is for release installs; this is the git checkout {tree.repo} "
            "(use git, or igorlmctl update)")
    else:
        log(f"{what}: {tree.unknown}")
    raise Refused(USAGE)


def do_update_cmd(tree, words):
    """`igorlmctl update`: the install kind decides (FR-11, D-A3: no --git flag)."""
    if tree.kind == GIT_KIND:
        return do_update(tree, words)
    if tree.kind == RELEASE_KIND:
        return do_release_update(tree, words)
    log(f"update: {tree.unknown}")
    return USAGE


def do_release_update(tree, words):
    dry = False
    for word in words:
        if word in ("--dry-run", "-n", "--check"):
            dry = True
        elif word == "--stash":
            log("update --stash is for git checkouts: a release install has no local "
                "changes to set aside")
            return USAGE
        else:
            log(f"update: unknown flag '{word}' (--dry-run)")
            return USAGE
    log(f"── update ({tree.repo}, release)")
    return release_client(tree, ["check" if dry else "update"])


def _existing_path(path):
    """`path` with every link resolved, as `readlink -f` gives it: "" when a folder on the
    way to it does not exist (or `path` is empty)."""
    if not path:
        return ""
    real = os.path.realpath(path)
    return real if os.path.isdir(os.path.dirname(real)) else ""


def ask(prompt):
    """One line from the terminal after `prompt` (on stderr, as a shell's `read -p`); "" at
    the end of input."""
    sys.stdout.flush()
    sys.stderr.write(prompt)
    sys.stderr.flush()
    return sys.stdin.readline().rstrip("\n").rstrip("\r")


def do_migrate(tree, words):
    """FR-15: --to-release on a checkout, --to-git <checkout> on a release install. Asks y/N
    on a terminal unless --yes; without a terminal it needs --yes."""
    to, target, yes, passed = "", "", False, []
    rest = list(words)
    while rest:
        word = rest.pop(0)
        if word == "--to-release":
            to = RELEASE_KIND
        elif word == "--to-git":
            to, target = GIT_KIND, _existing_path(rest.pop(0) if rest else "")
        elif word in ("--channel", "--url", "--source"):
            passed += [word, rest.pop(0) if rest else ""]
        elif word in ("--yes", "-y"):
            yes = True
        else:
            log(f"migrate: unknown argument '{word}' (--to-release [--channel C] | --to-git "
                "<checkout>) [--yes]")
            return USAGE
    if not to:
        log("migrate --to-release (on a git checkout) or --to-git <checkout> (on a release "
            "install)")
        return USAGE
    if tree.kind not in (GIT_KIND, RELEASE_KIND):
        log(f"migrate: {tree.unknown}")
        return USAGE
    if to == RELEASE_KIND and tree.kind == RELEASE_KIND:
        log(f"already a release install ({tree.repo}); igorlmctl update keeps it current")
        return USAGE
    if to == GIT_KIND and tree.kind == GIT_KIND:
        log(f"already running from the git checkout {tree.repo}")
        return USAGE
    if to == GIT_KIND and not target:
        log("migrate --to-git needs the checkout: igorlmctl migrate --to-git ~/IgorLM")
        return USAGE
    if not yes:
        from igorlm.hostos import terminal
        if not terminal.interactive(sys.stdin):
            log("migrate changes where this host runs IgorLM from: confirm with --yes (there "
                "is no terminal to ask)")
            return USAGE
        if to == RELEASE_KIND:
            log(f"This installs the release channel's IgorLM into {_app_root()}")
            log("and moves this host's units, Claude Code hooks, igorlmctl link, launcher "
                "and pointer")
            log(f"from {tree.repo} onto it, restarting IgorLM. The checkout's files are not "
                "touched.")
        else:
            log("This moves this host's units, hooks, link, launcher and pointer to "
                f"{target} and restarts IgorLM.")
        if ask("Continue? [y/N] ") not in ("y", "Y", "yes", "YES"):
            log("nothing was changed")
            return USAGE
    if to == RELEASE_KIND:
        return venv_run(tree, ["-m", "igorlm.release", "migrate", "--to-release", "--from",
                               tree.repo, *passed, "--yes"], cwd=tree.repo)
    return release_client(tree, ["migrate", "--to-git", target, "--yes"])


def _app_root():
    """Where a release install lives, for the question migrate asks."""
    try:
        from igorlm.release import layout
        return layout.app_root()
    except Exception:       # the import, or a bad IGORLM_APP_DIR: the question still asks
        return "~/.local/share/igorlm/app"


# ---- update (a git checkout) -----------------------------------------------------------------
def installer_step(output, step):
    """The lines of the installer's "[<step>/11]" step (header included) in its `output`."""
    want, shown, show = f"[{step}/", [], False
    for line in output.splitlines():
        if line.startswith(want):
            show = True
        elif STEP_HEADER.match(line):
            show = False
        if show:
            shown.append(line)
    return shown


def integration_mode(tree):
    """settings | plugin: how Claude Code is wired (igorlm/integration.py, the one reader of
    the mode, asked as a program so that after a pull the fresh code answers). settings when
    it cannot be read, as before the mode existed."""
    code, out = module_said(tree, "integration", "mode", errors="drop")
    return "plugin" if code == 0 and out.strip() == "plugin" else "settings"


def _doctrine_files(tree):
    """(igorlm/claude_config.py, the doctrine's source, ~/.claude/CLAUDE.md) of this
    install, or None when the first two are not both readable."""
    config = tree.module("claude_config")
    src = os.path.join(tree.repo, "docs", "claude-instructions.md")
    if not (os.access(config, os.R_OK) and os.access(src, os.R_OK)):
        return None
    return config, src, os.path.join(tree.home, ".claude", "CLAUDE.md")


def _claude_config(config, *args):
    """(exit code, output) of igorlm/claude_config.py's CLI: the freshly pulled file, run as
    a program, so the classification is the new code's and not this process's."""
    code, out = said([sys.executable, config, *args], errors="drop")
    return code, out.strip()


def _whole_lines(path, line):
    """How many lines of the file at `path` are exactly `line` (`grep -cxF`)."""
    with open(path, encoding="utf-8", errors="replace") as f:
        return sum(1 for text in f if text.rstrip("\n").rstrip("\r") == line)


def doctrine_stale_managed(tree):
    """True when ~/.claude/CLAUDE.md holds exactly ONE well-formed marked doctrine block (one
    BEGIN line, one END line) with older text and no unmarked copy: the one state an update
    fixes itself. The installer then replaces the marked block with the current one at the
    end of the file, keeping everything else. A BEGIN with no END is never refreshed here:
    the installer's rewrite has no end boundary and would drop everything after BEGIN. Any
    error means false."""
    files = _doctrine_files(tree)
    if files is None or not os.access(files[2], os.R_OK):
        return False
    config, src, doc = files
    try:
        from igorlm import claude_config
        if _whole_lines(doc, claude_config.BEGIN_MARK) != 1 or \
                _whole_lines(doc, claude_config.END_MARK) != 1:
            return False
    except (ImportError, OSError):
        return False
    return _claude_config(config, "doctrine-state", doc, src) == (0, "managed-stale")


def doctrine_warn(tree):
    """update passes --no-doctrine except for a stale, well-formed managed block
    (doctrine_stale_managed), so this one line is how the operator hears that the doctrine
    there is unmanaged, duplicated, or stale in a shape update will not rewrite itself. A
    checkout without the files stays silent. Silent in plugin wiring too: the doctrine is the
    plugin's then, and CLAUDE.md is not ours."""
    files = _doctrine_files(tree)
    if files is None or integration_mode(tree) == "plugin":
        return
    config, src, doc = files
    code, state = _claude_config(config, "doctrine-state", doc, src)
    if code != 0:
        return
    code, advice = _claude_config(config, "doctrine-advice", state, doc)
    if code == 0 and advice:
        log("  " + caution(advice))


def restart_units():
    """Restart the balancer and the daemon and wait for it; the manager's words, if any."""
    from igorlm import service_control
    _code, text = service_control.control(
        "restart", [service_control.balancer_unit(), service_control.daemon_unit()],
        capture=True)
    return text


def do_update(tree, words):
    from igorlm import checkout
    from igorlm import update_result as result
    stash = dry = stashed = False
    for word in words:
        if word == "--stash":
            stash = True
        elif word in ("--dry-run", "-n"):
            dry = True
        else:
            log(f"update: unknown flag '{word}' (--stash, --dry-run)")
            return USAGE
    if not is_checkout(tree):
        log(f"not a git checkout: {tree.repo} — this host was not deployed from git")
        return 1
    log(f"── update ({tree.repo})")
    # A failed fetch stops here (bug_update_fetch_failure D-1): every later step reads origin's
    # refs, which would be the last successful fetch's, so nothing may be decided from them.
    fetched, fetch_out = fetch_origin(tree)
    for line in indented(fetch_out, 2):
        log(line)
    if not fetched:
        log(f"  {result.FETCH_FAIL_MARK} {checkout.fetch_reason(fetch_out)} — nothing changed, "
            f"still at {short_head(tree)}")
        return 1
    upstream = git_upstream(tree)
    branch = git_word(tree, "rev-parse", "--abbrev-ref", "HEAD")
    if not upstream:
        log(f"  no upstream for {branch} — set one: git -C {tree.repo} branch -u origin/main")
        return 1
    if branch != "main":
        log("  " + caution(f"on '{branch}', not main — following {upstream} (git checkout "
                            "main to go back)"))
    behind = git_word(tree, "rev-list", "--count", f"HEAD..{upstream}") or "0"
    install = installer_name(tree)

    if dry:
        if behind == "0":
            log(f"  already current with {upstream} — nothing would change")
            return 0
        log(f"  would pull {behind} commit(s) from {upstream}:")
        for line in indented(git(tree, "log", "--oneline", f"HEAD..{upstream}")[1], 4):
            log(line)
        if integration_mode(tree) == "plugin":
            log(f"  would then run {install} --no-doctrine (Claude Code wiring: plugin, so the "
                "plugin delivers the doctrine), restart the units, and check doctor")
        else:
            log(f"  would then run {install} --no-doctrine (without it if the doctrine block "
                "is stale and managed), restart the units, and check doctor")
        if update_changes(tree, upstream)[0]:
            log("  " + caution("local changes a pull could clobber — the real run would "
                                "REFUSE without --stash"))
        return 0
    if behind == "0":
        log(f"  already current with {upstream} — nothing to do")
        doctrine_warn(tree)
        return 0

    blockers, spare = update_changes(tree, upstream)
    if spare and (not blockers or not stash):
        log("  left alone (untracked, and the pull does not touch them):")
        for line in checkout.capped(spare, LEFT_ALONE_MOST):
            log(line)
    if blockers:
        if not stash:
            log(f"  {result.GIT_REFUSAL_MARK}")
            for line in blockers:
                log("    " + line)
            log("  either send them back   : igorlmctl contribute -m 'what changed'")
            log("  or set them aside first : igorlmctl update --stash")
            return result.EXIT_REFUSED
        log("  stashing local changes, untracked files included (restored after the pull)")
        stamp = time.strftime("%Y-%m-%dT%H:%M:%S") + _utc_offset()
        if git_passed(tree, "stash", "push", "-u", "-q", "-m", f"igorlmctl update {stamp}"):
            log("  stash failed — aborting, nothing changed")
            return 1
        stashed = True

    previous = git_word(tree, "rev-parse", "HEAD")
    code, merged = git(tree, "merge", "--ff-only", upstream, errors="merge")
    for line in indented(merged, 2):
        log(line)
    if code != 0:
        log(f"  pull failed — checkout unchanged at {previous}")
        if stashed:
            git_passed(tree, "stash", "pop", "-q")
        return 1
    log(f"  now at {short_head(tree)} — {git_word(tree, 'log', '-1', '--format=%s')}")

    argv = installer_argv(tree)
    if argv:
        # --no-doctrine by default: an update redeploys code and never appends a doctrine copy
        # to the operator's ~/.claude/CLAUDE.md (the #13 duplicate). The one exception is a
        # stale MANAGED block (marked, no unmarked copy, only its source changed): then the
        # installer's step 11 rewrites just that block after a backup, so one command deploys
        # a doctrine change too. Every other state is left to doctrine_warn.
        flags, refresh = ["--no-doctrine"], False
        if integration_mode(tree) == "plugin":
            log(f"  running {install} --no-doctrine (Claude Code wiring: plugin)")
        elif doctrine_stale_managed(tree):
            flags, refresh = [], True
            log(f"  running {install} (refreshing the stale IgorLM doctrine block in "
                "~/.claude/CLAUDE.md)")
        else:
            log(f"  running {install} --no-doctrine")
        code, output = said([*argv, *flags], cwd=tree.repo, errors="merge")
        if code != 0:
            log(f"  installer FAILED — code is at {short_head(tree)}; roll back with: "
                f"git -C {tree.repo} reset --hard {previous}")
            for line in output.splitlines()[-INSTALLER_TAIL:]:
                log("    " + line)
            if stashed:
                git_passed(tree, "stash", "pop", "-q")
            return 1
        # The installer's own lines about the refresh (the backup path, or that it could not
        # back up) would otherwise vanish with its output.
        if refresh:
            for line in output.splitlines():
                if REFRESH_LINES.search(line):
                    log("    " + line.lstrip(" "))
        # Steps 8a (the legacy tray's retirement: what it removed or stopped, or a warning) and
        # 8b (the report refresh timer: it installs on a headless host and says why it did not
        # elsewhere) are the other parts of the installer an operator needs to hear about.
        for step in ("8a", "8b"):
            for line in installer_step(output, step):
                log("    " + line)
    doctrine_warn(tree)
    if skip_services():
        log(f"  {SKIP_ENV}=1 — not restarting units")
    else:
        log("  restarting units")
        for line in indented(restart_units(), 4):
            log(line)
        time.sleep(RESTART_SETTLE_S)
        if os.path.isfile(tree.python):
            doctor = said([tree.python, tree.server, "--doctor", "--no-fix"], errors="drop")[1]
            for line in doctor.splitlines()[:DOCTOR_HEAD]:
                log("    " + line)
    if stashed:
        log("  restoring your stashed changes")
        if git_passed(tree, "stash", "pop", "-q"):
            log("  " + caution("stash pop conflicted — your work is safe in: git -C "
                                f"{tree.repo} stash list"))
    log(f"  updated (was {previous[:7]})")
    return 0


def _utc_offset():
    """This zone's offset from UTC as +HH:MM (the end of `date -Is`)."""
    offset = time.strftime("%z")
    return f"{offset[:3]}:{offset[3:5]}" if len(offset) >= 5 else ""


# ---- the Claude Code wiring -----------------------------------------------------------------
def do_integration(tree, target):
    """Show or switch the Claude Code wiring (feature_claude_code_plugin FR-5, FR-6). plugin:
    refresh the install pointer the plugin reads, then retire this checkout's settings.json
    hooks and the CLAUDE.md block (integration.py writes the mode last). settings: the
    installer's own steps 10-11 put the hooks and the doctrine back (--claude-only skips the
    daemon steps), then --settings writes the mode, once both are back."""
    if not target:
        return module_run(tree, "integration", "show")
    if target == "plugin":
        if module_run(tree, "integration", "pointer", "write") != 0:
            return 1
        code = module_run(tree, "integration", "switch", "plugin")
        if code == 0:
            log("next: if the plugin is not installed yet, run")
            log(f"  claude plugin marketplace add {tree.repo}")
            log("  claude plugin install igorlm@igorlm")
            log("then start a new Claude Code session (or /reload-plugins).")
        return code
    if target == "settings":
        # Steps 10-11 first; the installer writes the mode last, once both are back.
        argv = installer_argv(tree)
        if not argv:
            warn(f"igorlmctl: {os.path.join(tree.repo, INSTALLER)}: No such file or directory")
            return NOT_FOUND
        code = run([*argv, "--claude-only", "--settings"])
        if code == 0:
            log("if the IgorLM plugin is installed, it now defers; remove it with: claude "
                "plugin uninstall igorlm@igorlm")
        return code
    log("usage: igorlmctl integration [settings|plugin]")
    return USAGE


# ---- contribute ------------------------------------------------------------------------------
def do_contribute(tree, words):
    message = branch = ""
    rest = list(words)
    while rest:
        word = rest.pop(0)
        if word in ("-m", "--message"):
            message = rest.pop(0) if rest else ""
        elif word in ("-b", "--branch"):
            branch = rest.pop(0) if rest else ""
        else:
            log(f"contribute: unknown flag '{word}' (-m MESSAGE, -b BRANCH)")
            return USAGE
    if not is_checkout(tree):
        log(f"not a git checkout: {tree.repo}")
        return 1
    if not git_dirty(tree):
        log("nothing to contribute — the checkout is clean")
        return 0
    log(f"── contribute ({tree.repo})")
    for line in indented(git(tree, "status", "--short", errors=None)[1], 4):
        log(line)

    tests = launchers.script_argv(os.path.join(tree.repo, TEST_RUNNER))
    if tests:
        log("  running the test suite — a red suite blocks the push")
        code, output = said(tests, cwd=tree.repo, errors="merge")
        if code != 0:
            log("  REFUSING: tests failed. Nothing committed, nothing pushed.")
            for line in output.splitlines()[-TESTS_TAIL:]:
                log("    " + line)
            return 1
        log("  tests green")
    else:
        log("  " + caution(f"no {TEST_RUNNER} here — pushing without a test gate"))

    if not message:
        log("  need a message: igorlmctl contribute -m 'what changed'")
        return USAGE
    if not branch:
        import socket
        host = socket.gethostname().split(".")[0] or "host"
        branch = f"contrib/{host}-{time.strftime('%Y%m%d-%H%M%S')}"
    if git_passed(tree, "checkout", "-q", "-b", branch):
        log(f"  could not create branch {branch}")
        return 1
    git_passed(tree, "add", "-A")
    if git_passed(tree, "commit", "-q", "-m", message):
        log("  commit failed")
        return 1
    code, pushed = git(tree, "push", "-q", "-u", "origin", branch, errors="merge")
    for line in indented(pushed, 4):
        log(line)
    if code != 0:
        log(f"  push FAILED — the commit is safe locally on '{branch}'")
        return 1
    log(f"  pushed '{branch}' to origin — {git_word(tree, 'log', '-1', '--format=%h %s')}")
    log(f"  this host is now ON '{branch}'. After it is merged: git -C {tree.repo} checkout "
        "main && igorlmctl update")
    return 0


# ---- the small verbs -------------------------------------------------------------------------
def do_mode(tree, mode):
    script = tree.module("routing_mode")
    return venv_run(tree, [script, "set", mode] if mode else [script, "list"])


def open_page(tree, page, panel):
    """Print the page's URL and open it on the desktop. model_select validates the panel
    and builds the /settings URL; `page` swaps in the page's address."""
    code, url = module_said(tree, "model_select", "url", *([panel] if panel else []))
    if code != 0:
        return 1
    url = url.strip().replace("/settings", page, 1)
    log(url)
    from igorlm import desktop_rule
    from igorlm.hostos import desktop as hostdesktop
    if desktop_rule.away_reason(os.environ):
        # No desktop here: the URL stays the first line for scripts; the second says how
        # the page is reached from a machine that has one, and what the terminal offers.
        log(f"no desktop here to open it; {desktop_rule.remote_hint(url)}")
    elif hostdesktop.switched_off():
        # The opener's switch (igorlm/hostos/desktop.py): nothing is ever opened, as every
        # test run asks. The URL above is the whole answer.
        log(f"not opened: {hostdesktop.NO_OPEN}")
    else:
        hostdesktop.open(url)
    return 0


def do_setup(tree, words):
    """The LM Studio setup checklist (setup_check.main), read-only, or with --fix ID one
    confirmed action (setup_actions.fix_from_terminal: a y/N in a terminal). It builds its
    facts in this process with the daemon's own gated `lms` runner, so it works while the
    daemon is down, and that needs the daemon's venv."""
    if not hosttools.is_program(tree.python):
        log(f"LM Studio setup: not checked. IgorLM's Python environment ({tree.python}) is "
            f"not installed yet; run {installer_name(tree)} first.")
        return 1
    return run([tree.python, "-m", "igorlm.setup_check", *words], cwd=tree.repo)


def do_headless(tree):
    """`igorlmctl headless`: exit 0 and say why when this shell is not the desktop session
    (igorlm/desktop_rule.py away_reason, the one rule), exit 1 and print nothing when it is.
    The report timer's installer step asks it."""
    from igorlm import desktop_rule
    why = desktop_rule.away_reason(os.environ)
    if not why:
        return 1
    log(why)
    return 0


def entry_path(tree):
    """This user's app entry (the app-grid launcher; the Start Menu shortcut on Windows)."""
    return launchers.entry_path(tree.home)


def do_launcher(tree):
    """The app launcher: how IgorLM is opened without a terminal (it runs `igorlmctl open`,
    which starts what is down and opens the dashboard). Rendered from
    assets/igorlm.desktop.in, the ONE template the installer renders too (it decides "up to
    date" by comparing the file to that text; two hand-kept copies drifted and overwrote each
    other). Written beside the entry and moved over it, so a missing template or a failed
    write never leaves a truncated launcher behind."""
    template, path = os.path.join(tree.repo, *ENTRY_TEMPLATE), entry_path(tree)
    try:
        with open(template, encoding="utf-8") as f:
            text = f.read()
    except OSError:
        log(f"missing {template}: the app launcher was left as it is")
        return 1
    try:
        launchers.write_entry(path, text, tree.repo)
    except OSError:
        log(f"could not write {path}: the app launcher was left as it is")
        return 1
    launchers.refresh_entries(path)
    log(f"app launcher installed ({path})")
    return 0


def do_install(tree, words):
    """ONE installer: this runs it, flags unchanged (--check, --force, --skip-models,
    --no-hook, ...). A second installer here would drift from it by construction."""
    argv = installer_argv(tree)
    if not argv:
        log("ERROR: installer missing or not executable: "
            f"{os.path.join(tree.repo, INSTALLER)}")
        return 1
    return run([*argv, *words])


def do_register(tree):
    """Register the daemon with Claude Code at user scope. 0 when `claude mcp add` succeeded,
    1 when it failed or there is no `claude` to run (the owner's decision, 2026-12-20: it
    used to exit 0 either way, so a script could not tell)."""
    claude = claude_cli()
    if not claude:
        warn("igorlmctl: claude: command not found")
        log("ERROR: claude mcp add failed")
        log(f"  {BY_HAND}")
        return 1
    run([claude, "mcp", "remove", "igorlm", "-s", "project"], quiet=True)   # the old stdio entry
    run([claude, "mcp", "remove", "igorlm", "-s", "user"], quiet=True)
    if run([claude, "mcp", "add", "--transport", "http", "-s", "user", "igorlm", URL]) == 0:
        log("registered with Claude Code (user scope — every project)")
        return 0
    log("ERROR: claude mcp add failed")
    return 1


# ---- uninstall -------------------------------------------------------------------------------
def remove_file(path):
    """`rm -f`: whether `path` is gone afterwards (a file that was never there counts)."""
    try:
        os.remove(path)
    except FileNotFoundError:
        return True
    except OSError:
        return False
    return True


def uninstall_hooks(tree):
    """Take this checkout's Claude Code hooks (igorlm/claude_config.py's table: the Read, Bash
    and clew gates and the SubagentStart briefing) out of ~/.claude/settings.json: back the
    file up once, then drop only the entries that start exactly one of THIS checkout's.
    Someone else's hooks are never touched. Without the module or a backup it edits nothing
    and names the manual removal instead."""
    settings = os.path.join(tree.home, ".claude", "settings.json")
    gates = os.path.join(tree.repo, "igorlm", "gates")
    scripts = "read_gate.sh,bash_gate.py,clew_gate.py,subagent_brief.py"
    if not os.path.isfile(settings):
        log(f"no {settings} — no IgorLM hooks to remove")
        return
    try:
        from igorlm import claude_config
        table = claude_config.hook_table(tree.repo)
        scripts = ",".join(os.path.basename(hook.argv[-1]) for hook in table)
    except Exception as e:      # a partial tree: the import, or a table that cannot be built
        log(caution(f"igorlm/claude_config.py could not be used ({type(e).__name__}), so "
                    "settings.json was not edited: remove the hooks running "
                    f"{gates}/{{{scripts}}} from {settings} by hand (/hooks)"))
        return
    by_hand = (f"remove the hooks running {gates}/{{{scripts}}} from {settings} by hand "
               "(/hooks)")
    present = [hook for hook in table
               if claude_config.has_hook(settings, hook.event, hook.argv)]
    if not present:
        log("this checkout's IgorLM hooks are not registered — nothing to remove")
        return
    # No backup, no edit: FR-7 promises the copy, and this file is not ours.
    try:
        copy = claude_config.backup(settings, os.path.join(tree.home, ".local", "state",
                                                           "igorlm", "backups"))
    except OSError:
        log(caution(f"could not back up {settings}, so it was not edited: {by_hand}"))
        return
    log(f"backed up settings.json -> {copy}")
    for hook in present:
        try:
            claude_config.remove_hook(settings, hook.event, hook.argv)
        except (OSError, claude_config.ConfigError):
            log(caution(f"could not edit {settings} (left as it was from here on): {by_hand}"))
            return
        log(f"removed the {hook.name} hook from {settings}")


def report_units():
    """(the report refresh's service unit, its timer): igorlm-report.service and
    igorlm-report.timer, or the timer IGORLM_REPORT_UNIT names with the service of the same
    stem (the installer reads the same variable, so a test installs and removes units that
    are not the user's)."""
    timer = os.environ.get(REPORT_UNIT_ENV) or REPORT_TIMER
    return os.path.splitext(timer)[0] + ".service", timer


def uninstall_report_timer(tree):
    """Remove the report refresh timer and its service (the installer's step 8b): stop the
    timer first, then delete both unit files. The one place where the skip mode
    (IGORLM_SKIP_SERVICES=1) still removes unit files, so the removal is testable without a
    service manager; it just makes no call to it. A unit the user masked is theirs and
    stays. Where a unit is no file (Windows: one scheduled task for both) the skip mode has
    nothing to remove and says nothing."""
    from igorlm import service_control
    skip = skip_services()
    service, timer = report_units()
    if not skip:
        service_control.retire(timer)
        service_control.control("stop", [service], capture=True)
    paths = [service_control.unit_path(unit, tree.home) for unit in (service, timer)]
    if None in paths and skip:
        return
    kept = False
    for unit, path in zip((service, timer), paths):
        if path is None:
            continue
        if service_control.masked(path):
            log(f"kept {path} — you masked it ({service_control.unmask_text(unit)} to undo)")
            kept = True
        else:
            remove_file(path)
    if not kept:
        log(f"removed the report refresh timer ({timer} + .service)")


def uninstall_ctl_link(tree):
    """Remove the user's igorlmctl entry when it is this install's (igorlm/ctl_link.py ours():
    its text is this root's bin/igorlmctl, or it leads to this tree's), so a later install
    from elsewhere finds no stale link (bug_release_install_fresh_findings FR-7). A link to
    anything else, a regular file or a copy is kept and named. What the installer wrote
    beside the entry for the same target (Windows: its `sh` twin) goes with it."""
    from igorlm import ctl_link
    link = ctl_link.link_path(tree.home)
    if not os.path.lexists(link):
        log(f"no ~/.local/bin/{os.path.basename(link)} to remove")
        return
    was = launchers.link_text(link)
    if not ctl_link.ours(link, tree.repo):
        if was is not None:
            log(f"kept {link} -> {was} — it is not this install's")
        else:
            log(f"kept {link} — a regular file, not this install's link")
    elif remove_file(link):
        for twin in launchers.link_twins(link):
            if launchers.link_text(twin) == was:
                remove_file(twin)
        log(f"removed the igorlmctl link ({link} -> {was})")
    else:
        log(caution(f"could not remove {link} — delete it by hand"))


def uninstall_legacy_autostart(tree):
    """Remove the legacy tray's autostart entry, when it is one (legacy_tray.entry_is_ours,
    the rule the installer's step 8a follows): an entry of the same name that starts
    something else is kept."""
    from igorlm import legacy_tray
    entry = os.path.join(tree.home, *LEGACY_AUTOSTART)
    if not os.path.exists(entry):
        return
    if not legacy_tray.entry_is_ours(entry):
        log(f"kept {entry} — it does not start an IgorLM legacy tray")
    elif remove_file(entry):
        log(f"removed the legacy tray autostart entry ({entry})")
    else:
        log(caution(f"could not remove {entry} — delete it by hand"))


def uninstall_app_left(tree):
    """On a release install, the line of the "left in place" list for the app directory:
    uninstall removes the registrations, and every installed version with its .venv stays
    there. This tree is <app>/versions/<v>, so <app> is read from its own path. The default
    place is printed as the list's other paths are (~/..., same column); any other place
    (IGORLM_APP_DIR) by its path. A checkout prints nothing: the clone is wherever the user
    put it. Nor does a release tree that was extracted and never adopted: <x>/versions/<name>
    with no <x>/current (layout.py's link, dangling or not) is a download, and <x> is not an
    app directory."""
    if not os.path.isfile(os.path.join(tree.here, RELEASE_FILE)):
        return
    versions = os.path.dirname(tree.here)
    if os.path.basename(versions) != VERSIONS_DIR:
        return
    app = os.path.dirname(versions)
    if not os.path.lexists(os.path.join(app, "current")):
        return
    label = app + os.sep
    if app == os.path.join(tree.home, *DEFAULT_APP):
        label = "~/.local/share/igorlm/app/"
    log(f"  {label:<26}  every installed version and its .venv (IgorLM's own files)")


def pointer_path(tree):
    """The install pointer (igorlm/integration.py pointer_path writes it; a test pins the two
    together). Named here as a path, so uninstall works where that module cannot load."""
    return os.path.join(tree.home, ".local", "state", "igorlm", "install.json")


UNINSTALL_FLAGS = ("--all", "--keep", "--yes")
FETCHED_MARK = (".git", "igorlm-fetched")       # the one-line installer's "I made this folder"
KEEP_TREE_ENV = "IGORLM_KEEP_TREE"              # 1: never remove this tree (tests)
SWEEP_DELAY_S, SWEEP_TRIES = 2.0, 60
# The folder IgorLM runs from is removed by a process of its own, a moment after this command
# and the launcher that started it have ended: a batch file that deletes itself says "The
# batch file cannot be found", and Windows refuses to remove what a running program still
# holds. It only waits and tries again; it asks nothing of any other process.
SWEEP = """
import os, shutil, stat, sys, time
folder, log = sys.argv[1], sys.argv[2]
def writable(function, path, _error):
    os.chmod(path, stat.S_IWRITE | stat.S_IREAD)
    function(path)
time.sleep(float(sys.argv[3]))
for _ in range(int(sys.argv[4])):
    if os.path.isdir(folder):
        shutil.rmtree(folder, onerror=writable)
    if not os.path.exists(folder):
        break
    time.sleep(0.5)
with open(log, "a", encoding="utf-8") as f:
    f.write(("removed " if not os.path.exists(folder) else "could not remove all of ") + folder + "\\n")
try:
    os.remove(__file__)
except OSError:
    pass
"""


def uninstall_args(words):
    """`uninstall` takes --all or --keep, and --yes, and nothing else."""
    for word in words:
        if word not in UNINSTALL_FLAGS:
            refuse("uninstall", "takes --all, --keep and --yes only", word)
    if "--all" in words and "--keep" in words:
        refuse("uninstall", "takes --all or --keep, not both", "--keep")


def app_in_force(app):
    """Whether `app` is the app directory the release layout says is in force on this system
    (its per-system default place, or IGORLM_APP_DIR when that is set): the one rule is
    layout.app_root. When it cannot be asked, or the spellings differ beyond case and
    separators, the answer is no: nothing is removed on a doubt."""
    try:
        from igorlm.release import layout
        force = layout.app_root()
    except Exception:
        return False
    same = lambda p: os.path.normcase(os.path.realpath(p))      # noqa: E731
    return same(app) == same(force)


def own_folder(tree, fetched):
    """The folder a clean uninstall may remove with everything in it, or None: a release
    install's app directory in its default place (IgorLM's own, whatever is in it), and a
    clone that the one-line installer made (`fetched`: its mark was in the folder). Any other
    folder is the user's own checkout or download and is never removed."""
    if os.environ.get(KEEP_TREE_ENV) == "1":
        return None
    if tree.kind == RELEASE_KIND:
        app = os.path.dirname(os.path.dirname(tree.here))
        return app if app_in_force(app) else None
    return tree.here if fetched else None


def leftovers(tree, fetched):
    """What a plain uninstall leaves that is IgorLM's own, as (what it is, path, remover)
    rows in the order they are removed; a remover returns a line to print."""
    from igorlm import claude_config
    from igorlm.hostos import install as hostinstall
    rows = []
    state = os.path.join(tree.home, ".local", "state", "igorlm")
    config = os.path.join(tree.home, ".config", "igorlm")
    doc = os.path.join(tree.home, ".claude", "CLAUDE.md")
    folder = os.path.join(tree.home, ".local", "bin")

    def remove_tree(path):
        import shutil
        shutil.rmtree(path, ignore_errors=True)
        return (f"could not remove all of {path}" if os.path.exists(path) else f"removed {path}")

    def remove_block():
        rest = claude_config.doctrine_unmarked(doc)
        if rest.strip():
            claude_config.write_file(doc, rest)
            return f"removed IgorLM's block from {doc} (the rest of the file is as it was)"
        os.remove(doc)
        return f"removed {doc} (it held IgorLM's block and nothing else)"

    def remove_path_entry():
        try:
            os.rmdir(folder)
        except OSError:
            return f"kept {folder} (not removed)"
        hostinstall.take_off_path(folder)
        return f"removed the empty folder {folder}" + (
            " and its entry in your PATH" if hostinstall.PATH_SETTABLE else "")

    if os.path.isdir(state):
        rows.append(("the savings ledger, the routing mode and the backups of your Claude "
                     "Code files", state, lambda: remove_tree(state)))
    if os.path.isdir(config):
        rows.append(("the engine config (backends.toml)", config, lambda: remove_tree(config)))
    try:
        blocked = os.path.isfile(doc) and claude_config.doctrine_unmarked(doc) != open(
            doc, "rb").read()
    except OSError:
        blocked = False
    if blocked:
        rows.append(("IgorLM's block in your Claude Code instructions", doc, remove_block))
    try:
        emptied = os.path.isdir(folder) and not os.listdir(folder)
    except OSError:
        emptied = False
    if emptied:
        rows.append(("the folder igorlmctl was in, empty now" + (
            ", and its PATH entry" if hostinstall.PATH_SETTABLE else ""), folder,
            remove_path_entry))
    own = own_folder(tree, fetched)
    if own:
        rows.append(("IgorLM itself: its code and its Python environment", own,
                     lambda: sweep_later(own)))
    return rows


def sweep_later(folder):
    """Start the process that removes `folder` once this command has ended; the line that
    says so."""
    import tempfile
    from igorlm.hostos import procs as hostprocs
    script = os.path.join(tempfile.gettempdir(), f"igorlm-sweep-{os.getpid()}.py")
    record = os.path.join(tempfile.gettempdir(), "igorlm-uninstall.log")
    try:
        with open(script, "w", encoding="utf-8") as f:
            f.write(SWEEP)
        subprocess.Popen([sys.executable, script, folder, record, str(SWEEP_DELAY_S),
                          str(SWEEP_TRIES)], cwd=tempfile.gettempdir(),
                         stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                         stderr=subprocess.DEVNULL, **hostprocs.detached_kwargs())
    except OSError as e:
        return caution(f"could not start the removal of {folder} ({e}): delete it yourself")
    return (f"removing {folder} in a moment, once this command has ended (leave that folder "
            "first if your terminal is in it)")


def lmstudio_left(tree):
    """The line about LM Studio, which is never IgorLM's to remove: where it is and how much
    is there, or nothing when none is found."""
    try:
        from igorlm import lmstudio_locate
        home = lmstudio_locate.locate_lmstudio()["home"]
    except Exception:
        return None
    if not home or not os.path.isdir(home):
        return None
    return (f"  LM Studio and its models are not IgorLM's and stay: {home} (delete that folder "
            "yourself if nothing else of yours uses LM Studio)")


def uninstall_rest(tree, words, fetched):
    """After the registrations are gone: what is left that is IgorLM's own, and removing it
    when the user says so (--all, or a yes at a terminal). Never without a yes: --all asks
    once unless --yes is given, and with nobody at a terminal to ask it removes nothing."""
    from igorlm.hostos import terminal as hostterminal
    rows = leftovers(tree, fetched)
    asked = sys.stdin is not None and hostterminal.interactive(sys.stdin) \
        and hostterminal.interactive(sys.stdout)
    want = "--all" in words
    if rows and (want or (asked and "--keep" not in words)):
        log("what is left is IgorLM's own:")
        for what, path, _remover in rows:
            log(f"  {path}")
            log(f"      {what}")
        if "--yes" not in words:
            if not asked:
                log(caution("--all needs a yes: run it at a terminal, or add --yes. Nothing "
                            "more was removed"))
                want = False
            else:
                try:
                    answer = input("Remove these too, so that nothing of IgorLM is left? [y/N] ")
                except (EOFError, OSError):
                    answer = ""
                want = answer.strip().lower() in ("y", "yes")
    if rows and want:
        for _what, path, remover in rows:
            try:
                log(remover())
            except OSError as e:
                log(caution(f"could not remove {path}: {e}"))
        log("nothing of IgorLM is left on this machine"
            + (" once that folder is gone" if own_folder(tree, fetched) else "") + ", except:")
        if tree.kind != RELEASE_KIND and not own_folder(tree, fetched):
            log(f"  {tree.here} is your own copy of the code (IgorLM did not download it): "
                "it stays")
        if tree.kind == RELEASE_KIND and not own_folder(tree, fetched):
            uninstall_app_left(tree)         # an app directory that is not the one in force
    else:
        log("left in place on purpose — remove by hand for a full wipe, or run igorlmctl "
            "uninstall --all:")
        log("  ~/.local/state/igorlm/      savings ledger + routing mode + Claude Code wiring "
            "mode (a reinstall resumes)")
        log("  ~/.config/igorlm/           your backends.toml")
        uninstall_app_left(tree)
        log("  ~/.claude/CLAUDE.md         the doctrine block between the IGORLM:BEGIN/END "
            "markers")
    line = lmstudio_left(tree)
    if line:
        log(line)
    log("  the IgorLM Claude Code plugin, if installed: claude plugin uninstall igorlm@igorlm")
    return 0


def do_uninstall(tree, words=()):
    uninstall_args(words)
    fetched = os.path.isfile(os.path.join(tree.here, *FETCHED_MARK))
    from igorlm import service_control
    daemon, balancer = service_control.daemon_unit(), service_control.balancer_unit()
    entry = entry_path(tree)
    if skip_services():
        # The tests' (and a headless box's) switch, as in do_update: no call to the service
        # manager, no Claude Code unregistration, and so the unit files stay with their units.
        log(f"{SKIP_ENV}=1 — not stopping units, not unregistering")
        remove_file(entry)
        uninstall_report_timer(tree)
    else:
        # Stop the daemon before the balancer it depends on (igorlm.service has
        # After=igorlm-balancer.service); the same order applies to disable and remove.
        for unit in (daemon, balancer):
            service_control.retire(unit)
        for unit in (daemon, balancer):
            path = service_control.unit_path(unit, tree.home)
            if path:
                remove_file(path)
        remove_file(entry)
        uninstall_report_timer(tree)
        service_control.reload_units()
        claude = claude_cli()
        if claude:
            run([claude, "mcp", "remove", "igorlm", "-s", "user"], quiet=True)
    uninstall_legacy_autostart(tree)
    launchers.refresh_entries(entry)
    uninstall_hooks(tree)
    uninstall_ctl_link(tree)
    pointer = pointer_path(tree)
    if not os.path.exists(pointer):
        log(f"no install pointer to remove ({pointer})")
    elif remove_file(pointer):
        log(f"removed the install pointer ({pointer})")
    else:
        log(caution(f"could not remove the install pointer {pointer}"))
    log(f"uninstalled {daemon} + {balancer}")
    return uninstall_rest(tree, words, fetched)


# ---- the units, from a terminal --------------------------------------------------------------
def unit_verb(tree, verb):
    """start | stop | restart the daemon's unit and wait for it, then show the status. After
    a start or restart the status waits until the daemon listens (wait_for_endpoint): the
    manager answers once the process runs, which is seconds before it serves."""
    from igorlm import service_control
    code, text = service_control.control(verb, [service_control.daemon_unit()])
    if text:
        warn(text)
    if code == 0 and verb != "stop":
        wait_for_endpoint()
    return do_status(tree)


def wait_for_endpoint(up=None, limit=None):
    """Wait until the daemon listens on its port, START_WAIT_S at most (IGORLM_START_WAIT
    seconds when set). The daemon needs a moment between "its process runs" and "it serves":
    measured 2026-12-20 on Windows 11, 2 to 5 s, in which `igorlmctl restart` printed
    "endpoint : DOWN — Claude tools will fail loud" over a daemon that was starting fine.
    True when it listens."""
    up = port_up if up is None else up
    if limit is None:
        asked = os.environ.get(START_WAIT_ENV, "").strip()
        try:
            limit = float(asked) if asked else START_WAIT_S
        except ValueError:
            limit = START_WAIT_S
    deadline = time.monotonic() + limit
    while not up():
        if time.monotonic() >= deadline:
            return False
        time.sleep(START_POLL_S)
    return True


def do_logs():
    from igorlm import service_control
    sys.stdout.flush()
    return service_control.follow_log(service_control.daemon_unit())


def menu(tree):
    do_status(tree)
    log()
    log("  1) start    2) stop    3) restart    4) logs    5) savings")
    log("  6) register with Claude    7) settings page    8) install    9) uninstall")
    log("  p) performance    r) routing mode    q) quit")
    choice = ask("> ")
    if choice in ("1", "2", "3"):
        return unit_verb(tree, {"1": "start", "2": "stop", "3": "restart"}[choice])
    if choice == "4":
        return do_logs()
    if choice == "5":
        return script_run(tree, "ledger_stats", "--savings")
    if choice == "p":
        return script_run(tree, "performance")
    if choice == "6":
        return do_register(tree)
    if choice == "7":
        return open_page(tree, "/settings", "")
    if choice == "r":
        code = do_mode(tree, "")
        if code != 0:
            return code
        mode = ask("mode> ")
        return do_mode(tree, mode) if mode else 1
    if choice == "8":
        return do_install(tree, [])
    if choice == "9":
        return do_uninstall(tree)
    return 0


# ---- the dispatch ----------------------------------------------------------------------------
def _first(words):
    return words[0] if words else ""


def _bare(verb, action):
    """A verb that takes no arguments: refuse any, then run `action(tree)`."""
    def handler(tree, words):
        no_args(verb, words)
        return action(tree)
    return handler


def _version(tree, words):
    version_args(words)
    return do_version_cmd(tree, words)


def _rollback(tree, words):
    require_release(tree, "rollback")
    return release_client(tree, ["rollback", *words])


def _release(tree, words):
    require_release(tree, "release")
    return release_client(tree, words)


VERBS = {
    "install": do_install,
    "status": _bare("status", do_status),
    "start": _bare("start", lambda tree: unit_verb(tree, "start")),
    "stop": _bare("stop", lambda tree: unit_verb(tree, "stop")),
    "restart": _bare("restart", lambda tree: unit_verb(tree, "restart")),
    "logs": _bare("logs", lambda tree: do_logs()),
    "doctor": lambda tree, words: venv_run(tree, [tree.server, "--doctor", *words]),
    "setup": do_setup,
    # The ONE savings count (D-7): ledger_stats, shared with the MCP savings_report tool and
    # the performance report, so failed calls are left out of the windows here too.
    "savings": _bare("savings", lambda tree: script_run(tree, "ledger_stats", "--savings")),
    "cost": lambda tree, words: script_run(tree, "cost", *words),
    "performance": lambda tree, words: script_run(tree, "performance", *words),
    "effectiveness": lambda tree, words: script_run(tree, "effectiveness", *words),
    "version": _version,
    "update": do_update_cmd,
    "rollback": _rollback,
    "release": _release,
    "migrate": do_migrate,
    "contribute": do_contribute,
    "mode": lambda tree, words: do_mode(tree, _first(words)),
    # The model list (feature_lmstudio_multi_engine FR-13): model_select is stdlib only, so
    # the system Python runs it, headless or not. It never runs lms; discovery comes from
    # the daemon.
    "models": lambda tree, words: module_run(tree, "model_select", *words),
    "catalog": lambda tree, words: module_run(tree, "catalog_cli", *words),
    "lmstudio": lambda tree, words: module_run(tree, "lmstudio_cli", *words),
    "bench": lambda tree, words: module_run(tree, "bench_cli", *words),
    "settings": lambda tree, words: open_page(tree, "/settings", _first(words)),
    "dashboard": lambda tree, words: open_page(tree, "/dashboard", _first(words)),
    # The app-grid launcher's command (igorlm/launch.py), on the system Python, venv or not.
    "open": lambda tree, words: module_run(tree, "launch", *words),
    "reload": _bare("reload", lambda tree: module_run(tree, "model_select", "reload")),
    # The view gates' threshold (view_policy.main), the capacity footer's mode (capacity.main)
    # and the model profiles (model_profiles.main): stdlib only, so the system Python, and
    # they work on a headless host. The daemon re-reads each file at its next check.
    "gates": lambda tree, words: module_run(tree, "view_policy", *words),
    "footer": lambda tree, words: module_run(tree, "capacity", *words),
    "profile": lambda tree, words: module_run(tree, "model_profiles", *(words or ["show"])),
    "register": _bare("register", do_register),
    "integration": lambda tree, words: do_integration(tree, _first(words)),
    "launcher": _bare("launcher", do_launcher),
    "headless": _bare("headless", do_headless),
    "uninstall": lambda tree, words: do_uninstall(tree, words),
}


def _plain_output():
    """stdout and stderr as this command has always written them: UTF-8 whatever the locale
    (its own text holds a dash and a warning sign outside ASCII), a line break as "\\n" on both systems (a shell reads
    the same bytes everywhere), and a name git printed that is no UTF-8 passed through."""
    from igorlm.hostos import terminal
    terminal.utf8_streams(newline="\n")


def main(argv=None):
    """Run `igorlmctl ARGV`; the exit code."""
    words = list(sys.argv[1:] if argv is None else argv)
    _plain_output()
    launchers.python_utf8()         # the programs the verbs start write UTF-8 too
    # BUG A's guard: -h/--help anywhere after a verb this command handles itself prints that
    # verb's help and runs nothing (`restart --help` used to restart the daemon, `uninstall
    # --help` to uninstall, `models reset --help` to delete the saved model list). It wins
    # over every other word, even a message that reads --help (`contribute -m --help`).
    if len(words) > 1 and words[0] not in ARGPARSE_VERBS and \
            any(word in HELP_WORDS for word in words[1:]):
        sys.stdout.write(verb_help(words[0]))
        return 0
    verb = _first(words)
    if verb in HELP_WORDS:
        sys.stdout.write(full_help())
        return 0
    try:
        if not words:
            return menu(Tree())
        handler = VERBS.get(verb)
        if handler is None:
            log(f"unknown command: {verb} (try --help)")
            return 1
        return handler(Tree(), words[1:])
    except Refused as refused:
        return refused.code
    except KeyboardInterrupt:
        return INTERRUPTED
    except BrokenPipeError:
        # The reader went away (`igorlmctl ... | head`): nothing more can be written.
        try:
            sys.stdout = open(os.devnull, "w")
        except OSError:
            pass
        return 141


if __name__ == "__main__":
    sys.exit(main())
