"""install.sh / install.cmd — set up IgorLM (local-LLM offload for Claude Code) from THIS
checkout, or from an IgorLM release. One installer for Linux and Windows.

  Linux     ./install.sh            do everything (idempotent — safe to re-run)
            ./install.sh --check    report what is present / missing, change nothing
  Windows   install.cmd             the same, from cmd or PowerShell (.\\install.cmd)
            install.cmd --check

Both files only find Python >= 3.11 and start this module (python -m igorlm.installer) from
the tree they lie in: every step, flag, message and exit code is here, once.

From a downloaded release (unzip igorlm-<version>.zip, cd into the folder, run the installer):
the folder is ADOPTED first (python -m igorlm.release adopt: copied into
<app>/versions/<version> with its own venv built from requirements.lock, and <app>/current
pointed at it), then <app>/current's installer runs with the same flags. Every registration of
a release install names <app>/current, never a version directory, so an update switches
`current` and changes no registration (feature_release_updates FR-12, FR-14). <app> is
~/.local/share/igorlm/app (Windows: %LOCALAPPDATA%\\igorlm\\app); IGORLM_APP_DIR moves it.
Nothing here asks for root or for an administrator.

Flags:
  --check          dry run: print what WOULD happen, touch nothing
  --skip-models    do not download LM Studio models (the chat model is large)
  --no-hook        do not register the Read/Bash/clew gates or the subagent briefing hook
  --no-doctrine    do not append the IgorLM doctrine to ~/.claude/CLAUDE.md
  --force          overwrite an igorlm.service / desktop entry / igorlmctl symlink
                   that already exists and points at a DIFFERENT checkout (step 3/6/7/8/8b).
                   A stale igorlmctl link (into an IgorLM tree that is gone, or that no
                   install pointer and no igorlm unit claims) is replaced without it
  --no-report-timer  do not install the report refresh timer (step 8b)
  --plugin         wire Claude Code through the IgorLM plugin instead of settings.json and
                   CLAUDE.md: steps 10-11 retire this checkout's hooks and the managed
                   doctrine block (backed up first) and set `claude-integration` to plugin.
                   Refused, with nothing changed, beside an unmarked or duplicate doctrine.
                   Once the mode is plugin every later run (and `igorlmctl update`) keeps
                   it; `igorlmctl integration settings` goes back. --no-hook and
                   --no-doctrine do not apply in plugin mode
  --claude-only    run only the Claude Code steps (1, 8c, 9-11); the service manager's
                   session is then not a hard prerequisite
  --refresh        re-register what names this tree, and nothing else (the release updater
                   runs <app>/current's installer with --refresh after switching versions):
                   unit files rewritten + daemon-reload (no enable, no start, no restart), the
                   igorlmctl link, the desktop entry, the report timer, the install pointer
                   and the hooks. The venv must already work (it is never built here); LM
                   Studio, the engine config and the MCP registration are skipped; the
                   doctrine is only refreshed when its managed block is stale, never appended.
                   Hooks are refreshed when the claude CLI is on PATH or ~/.claude/settings.json
                   exists. With --force it takes over another root's registrations (a migration)
  --settings       go back to settings.json wiring: steps 10-11 write this checkout's hooks
                   and the doctrine block as usual, then the mode becomes settings, only
                   once both are back (`igorlmctl integration settings` runs the installer
                   with --claude-only --settings). Earlier --no-hook/--no-doctrine
                   choices are not remembered: both come back. If only some come back the
                   mode stays plugin (the ✗ lines say why) and the next run retires them

Environment:
  IGORLM_REPORT_TIMER=auto|on|off   the report refresh timer (step 8b): auto (default)
                   installs it on a HEADLESS host only (an ssh session, or no display; on
                   Windows: a process outside the desktop session), on installs it anywhere,
                   off never. A timer you masked (systemctl --user mask igorlm-report.timer;
                   on Windows: a task you disabled) is left alone.
  IGORLM_SKIP_SERVICES=1   make no call that changes a service: unit FILES are still written,
                   but nothing is enabled, started or restarted (steps 6, 7, 8b), no scheduled
                   task is registered (Windows, where a unit is a task), and no legacy tray is
                   stopped (step 8a). Tests
  IGORLM_SKIP_SETUP_SUMMARY=1   do not print the closing LM Studio setup summary (tests:
                   the summary reads this machine's LM Studio, which a test must not)
  IGORLM_CHAT_MODEL, IGORLM_CHAT_CTX   the chat model steps 4-5 download, load and name in
                   the first backends.toml (default: the catalog's approved entry for this
                   machine's card; with no card read, qwen3.6-35b-a3b at 172032). Setting
                   IGORLM_CHAT_MODEL or IGORLM_CHAT_GET reads no card and keeps context
                   172032 unless IGORLM_CHAT_CTX is given
  IGORLM_NVIDIA_SMI=PATH   the nvidia-smi step 4 reads the card with (default: nvidia-smi on
                   PATH; read-only `--query-gpu=name,memory.total`)
  IGORLM_SKIP_LMSTUDIO=1   this machine runs no LM Studio of its own (its engines, named in
                   backends.toml, are other machines): step 1 does not require one and step 4
                   is skipped. Without it LM Studio is a hard prerequisite of an install
  IGORLM_LMSTUDIO_HEADLESS=ask|yes|no   what step 1 does when LM Studio is not found: ask
                   (default) offers, at a terminal, to install LM Studio's headless engine
                   (llmster) with LM Studio's own one-line installer, and installs it on a
                   yes; yes installs it without asking; no never does (the steps to install
                   it yourself are shown). IGORLM_LMSTUDIO_INSTALLER is that installer's
                   command (default: LM Studio's own; tests)
  IGORLM_ADD_TO_PATH=ask|yes|no   what the installer does when ~/.local/bin, where
                   igorlmctl goes, is not on PATH: ask (default) asks at a terminal and adds
                   it to the user's own PATH on a yes; yes adds it without asking; no never
                   does (the line that adds it is shown). Windows; on Linux the line is shown
  IGORLM_LMS=PATH  the `lms` steps 4-5 run (default: ~/.lmstudio/bin/lms, lms.exe on Windows;
                   never one that is only on PATH)
  IGORLM_INSTALL_LMSTUDIO=URL   the LM Studio base URL steps 4-5 talk to (default
                   http://127.0.0.1:1234; tests point it at their own server)
  IGORLM_INSTALL_BALANCER=URL   the balancer's base URL step 6 asks (default
                   http://127.0.0.1:1235; tests only: the unit itself always serves :1235)
  IGORLM_BALANCER_PYTHON=PATH   the interpreter step 1 checks for the balancer unit (default
                   /usr/bin/python3, the one igorlm-balancer.service runs; on Windows the
                   Python this installer runs on. Tests only on Linux, where the unit itself
                   always names /usr/bin/python3)
  IGORLM_DAEMON_UNIT, IGORLM_BALANCER_UNIT, IGORLM_REPORT_UNIT   other names for the three
                   units (tests: a unit, or on Windows a scheduled task, that is not the user's)
  IGORLM_INSTALL_STOP_AFTER=5   end the run after step 5 (tests only: steps 6-7 enable and
                   restart the user's units whatever HOME says)

Touches, outside this repo (all user-scope, no root):
  REPO/.venv                                        Python env (uv or venv+pip)
  ~/.local/bin/igorlmctl                             symlink -> REPO/bin/igorlmctl
                                                      (a stale IgorLM link is replaced)
  ~/.config/igorlm/backends.toml                     engine config (written once — an
                                                      existing file is NEVER overwritten)
  ~/.config/systemd/user/igorlm-balancer.service, igorlm.service
  ~/.config/systemd/user/igorlm-report.service, igorlm-report.timer   (headless hosts)
  ~/.config/autostart/igorlm-tray.desktop   REMOVED when it starts an IgorLM legacy tray
                                                      (step 8a; this user's legacy trays stop)
  ~/.local/share/applications/igorlm.desktop
  ~/.claude/settings.json   (hooks.PreToolUse -> igorlm/gates/{read_gate.sh,bash_gate.py,
                                                clew_gate.py},
                             hooks.SubagentStart -> igorlm/gates/subagent_brief.py)
  ~/.claude/CLAUDE.md       (appends docs/claude-instructions.md between marker comments;
                             refuses to append beside an unmarked hand-pasted copy)
  Claude Code MCP registration (user scope, http://127.0.0.1:1236/mcp)
  ~/.local/state/igorlm/install.json   the install pointer: where this checkout is, for
                             the IgorLM Claude Code plugin (step 8c, every real run)
  ~/.local/state/igorlm/claude-integration   the wiring mode, settings | plugin (--plugin)

On Windows the same list reads (~ is %USERPROFILE%):
  REPO\\.venv                                        the same
  ~\\.local\\bin\\igorlmctl.cmd                    a two-line launcher of
                                                      REPO\\bin\\igorlmctl.cmd (a stale one
                                                      is replaced; your PATH is never changed)
  ~\\.config\\igorlm\\backends.toml                  the same
  scheduled tasks igorlm-balancer, igorlm (and igorlm-report on a host with no desktop):
                             per-user Task Scheduler tasks, started at logon; their state
                             and logs are in ~\\.local\\state\\igorlm\\services
  Start Menu\\Programs\\IgorLM.lnk                    opens the dashboard (igorlmctl open)
  ~\\.claude\\settings.json, ~\\.claude\\CLAUDE.md, the MCP registration, install.json,
  claude-integration                                the same

In plugin mode steps 10-11 REMOVE this checkout's hooks from settings.json and the managed
block from CLAUDE.md instead of writing them: the plugin (claude-plugin/) provides both.
This checkout must not live under ~/.claude/plugins/ (a marketplace clone is replaced on every
plugin update, taking .venv and the units' code with it); the installer refuses to run there.

LM Studio is never installed by this installer: when it is missing, step 4 says where to get
it and what to run, and stops there. The models are downloaded through LM Studio's own `lms`.

Requires Python >= 3.11 (igorlm/backends.py reads backends.toml with the stdlib
`tomllib`, added in 3.11 — there is no TOML writer in the stdlib at any version, which
is why the engine config is emitted from a hand-rolled template, not a library), both as
python3 on PATH and as /usr/bin/python3, which igorlm-balancer.service runs (Windows: the
`python` on PATH, which also runs the balancer). jq is not needed any more.

Stdlib only, and it parses as Python 3.11: it runs on the system Python, before the venv
exists. Exit codes: 0 done (and every --check), 1 a step failed or a hard prerequisite is
missing, 2 finished with a pre-existing install left alone (re-run with --force), 130
interrupted.
"""
import sys

FLOOR = (3, 11)
if sys.version_info < FLOOR:                      # this line must parse on an old Python too
    print("python %d.%d.%d — IgorLM requires Python >= 3.11 (tomllib is stdlib only from "
          "3.11 on; install a newer python and re-run)" % sys.version_info[:3])
    sys.exit(1)

import glob                 # noqa: E402
import http.client          # noqa: E402
import json                 # noqa: E402
import os                   # noqa: E402
import signal               # noqa: E402
import subprocess           # noqa: E402
import time                 # noqa: E402
import urllib.parse         # noqa: E402
import urllib.request       # noqa: E402
from typing import NamedTuple       # noqa: E402

from igorlm import claude_config, ctl_link, desktop_rule, legacy_tray    # noqa: E402
from igorlm import service_control as sc                       # noqa: E402
from igorlm.hostos import install as hostinstall               # noqa: E402
from igorlm.hostos import launchers                            # noqa: E402
from igorlm.hostos import ports as hostports                   # noqa: E402
from igorlm.hostos import shell as hostshell                   # noqa: E402
from igorlm.hostos import terminal as hostterminal             # noqa: E402
from igorlm.hostos import tools as hosttools                   # noqa: E402
from igorlm.release import layout                              # noqa: E402
from igorlm.release import tree as release_tree                # noqa: E402

HERE = os.path.realpath(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PYTHON = hostshell.PYTHON       # the system Python's name in a message (python3 | python)
INSTALLER = "install.sh"        # a tree's installer; launchers.script() names what starts it
# How a message names the installer: ./install.sh (./install.cmd where that starts it).
INSTALLER_SHOWN = "./" + os.path.basename(launchers.script(os.path.join(HERE, INSTALLER)))
ENTRY_TEMPLATE = ("assets", "igorlm.desktop.in")
MCP_URL = "http://127.0.0.1:1236/mcp"
MCP_NAME = "igorlm"
RULE = "──────────────────────────────────────────────────────────"
GREEN, YELLOW, RED = "32", "33", "31"
HEADING, GOOD, WRONG = "1;36", "1;32", "1;31"     # a layer's banner, the two closing verdicts
LAYERS = 3
INTERRUPTED, TERMINATED = 130, 143
UP_TIMEOUT_S = 2.0
PROBE_TIMEOUT_S = 60.0          # an interpreter asked for its version
VENV_TIMEOUT_S = 1800.0
LMS_LIST_TIMEOUT_S = 120.0
LMS_SERVER_START_TIMEOUT_S = 120.0   # `lms server start` itself (step 1)
LMS_SERVER_WAIT_S = 15.0             # then this long for the server to answer
LMSTUDIO_DOWNLOAD = "https://lmstudio.ai/download"
LMSTUDIO_INSTALL_TIMEOUT_S = 3600.0  # LM Studio's own installer: a download of its engine
LMS_DAEMON_TIMEOUT_S = 120.0         # `lms daemon up`, what starts a headless LM Studio
DAEMON_WAIT_S = 30.0                 # layer 3: a daemon just started, until its port answers
SELFCHECK_TIMEOUT_S = 330.0          # layer 3: igorlm.selfcheck's own limit is 300 s
VERIFY_TIMEOUT_S = 900.0             # layer 3: one model's files read and hashed
VERIFY_POLL_S = 2.0
CTL_TIMEOUT_S = 300.0
CLAUDE_TIMEOUT_S = 120.0
LOCAL_COPY = ("yes", "no", "unknown")
VERSION_CODE = "import sys; print('%d.%d.%d' % sys.version_info[:3])"
FLOOR_CODE = "import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)"
# Where a Claude Code that is installed as an editor extension only keeps itself: no `claude`
# program is on PATH then, and the extension reads the same ~/.claude/settings.json and
# ~/.claude/CLAUDE.md as the CLI does (code.claude.com/docs/en/vs-code-settings).
EXTENSION_ROOTS = claude_config.EXTENSION_ROOTS
EXTENSION_GLOB = claude_config.EXTENSION_GLOB
SETUP_DOCS = "https://code.claude.com/docs/en/setup"
_NO_PROXY = urllib.request.build_opener(urllib.request.ProxyHandler({}))
_LOOPBACK = ("127.0.0.1", "localhost", "::1")

# Step 6, when something that is not this tree's balancer answers on its port. The tools it
# names are the registered tools that never post a chat completion to the balancer
# (tests/test_install_check.py holds the list to the server's own call graph).
PORT_CONFLICT = ("port conflict: something already answers on :1235 and it is not this repo's "
                 "igorlm-balancer.service — find it ({hint}), stop it, then re-run; the "
                 "balancer unit was NOT installed and every tool call that asks the chat model "
                 "will fail (describe_image, clew_build, doctor, savings_report and cost_report "
                 "do not ask it)")

FLAGS = {"--check": "check", "--skip-models": "skip_models", "--refresh": "refresh",
         "--no-hook": "no_hook", "--no-doctrine": "no_doctrine", "--force": "force",
         "--no-report-timer": "no_report_timer", "--plugin": "plugin",
         "--claude-only": "claude_only", "--settings": "settings"}


class Flags(NamedTuple):
    """The command line, one field per flag of FLAGS."""
    check: bool = False
    skip_models: bool = False
    refresh: bool = False
    no_hook: bool = False
    no_doctrine: bool = False
    force: bool = False
    no_report_timer: bool = False
    plugin: bool = False
    claude_only: bool = False
    settings: bool = False


class Stop(Exception):
    """The run ends here with this exit code (a refusal, or a hard prerequisite)."""

    def __init__(self, code):
        super().__init__(code)
        self.code = code


def help_text():
    """What --help prints: this module's description."""
    return "\n" + __doc__.strip("\n") + "\n"


def parse_flags(argv):
    """(Flags, None), or (None, (exit code, text)) for --help and for an unknown flag. Read
    in order, as the flags always were: the first -h or unknown flag decides."""
    chosen = {}
    for arg in argv:
        if arg in FLAGS:
            chosen[FLAGS[arg]] = True
        elif arg in ("-h", "--help"):
            return None, (0, help_text())
        else:
            return None, (1, f"unknown flag: {arg}")
    return Flags(**chosen), None


def _env(name, default):
    """$name, or `default` when it is unset or empty (the shell's ${name:-default})."""
    return os.environ.get(name) or default


def up(url):
    """Whether `url` answers an HTTP GET with a success within two seconds (`curl -sf
    --max-time 2`). A loopback port nothing listens on is known closed at once (on Windows
    a refused connection otherwise takes two seconds). Proxies are never used."""
    try:
        parts = urllib.parse.urlsplit(url)
        host, port = parts.hostname, parts.port or 80
    except ValueError:
        return False
    if host in _LOOPBACK and not hostports.port_open(port, host):
        return False
    try:
        with _NO_PROXY.open(url, timeout=UP_TIMEOUT_S) as answer:
            answer.read(1)
        return True
    except (OSError, ValueError, http.client.HTTPException):
        return False


def python_version(python):
    """ "3.12.3" for the interpreter `python`, "" when it cannot be run."""
    try:
        r = subprocess.run([python, "-c", VERSION_CODE], capture_output=True, text=True,
                           stdin=subprocess.DEVNULL, timeout=PROBE_TIMEOUT_S)
    except (OSError, subprocess.SubprocessError):
        return ""
    return r.stdout.strip() if r.returncode == 0 else ""


def python_new_enough(python):
    """Whether the interpreter `python` is 3.11 or newer."""
    try:
        r = subprocess.run([python, "-c", FLOOR_CODE], capture_output=True,
                           stdin=subprocess.DEVNULL, timeout=PROBE_TIMEOUT_S)
    except (OSError, subprocess.SubprocessError):
        return False
    return r.returncode == 0


def claude_extension(home):
    """The folder of the newest Claude Code editor extension under `home`, or None
    (claude_config.claude_extensions, where the editors' folders are named)."""
    found = claude_config.claude_extensions(home)
    return found[0] if found else None


def mcp_registered(home):
    """Whether Claude Code's own file already names the igorlm server at MCP_URL
    (claude_config.mcp_registered, the rule `igorlmctl status` reads too)."""
    return claude_config.mcp_registered(home, MCP_NAME, MCP_URL)


class Installer:
    """One run of the installer over the tree at `repo`.

    Attributes:
        repo: The root every registration names (a checkout; <app>/current for a release).
        kind: layout.GIT or layout.RELEASE.
        flags: The command line.
        home: The user's home directory.
        missing: A step failed or a hard prerequisite is missing (exit 1).
        warnings: A pre-existing install was left alone (exit 2).
        have_claude: Claude Code is used on this host (step 1 decides; steps 9-11 ask).
        claude: The `claude` CLI on PATH, or None.
        wiring: "settings" or "plugin": who wires Claude Code (decided before step 8c).
    """

    def __init__(self, repo, flags=Flags(), kind=layout.GIT, out=None):
        self.repo, self.kind, self.flags = repo, kind, flags
        self.out = out or sys.stdout
        self.home = hostinstall.home()
        self.missing = self.warnings = False
        self.have_claude, self.claude, self.extension = False, None, None
        self.wiring = "settings"
        self.units_written = False
        self.register_by_hand = False
        self.skip_services = os.environ.get("IGORLM_SKIP_SERVICES", "0") == "1"
        self.skip_lmstudio = os.environ.get("IGORLM_SKIP_LMSTUDIO", "0") == "1"
        self.backups = os.path.join(self.home, ".local", "state", "igorlm", "backups")
        # This run's copy of settings.json, taken before step 10's first edit of it.
        self.settings_copy = ""
        self.lmstudio = _env("IGORLM_INSTALL_LMSTUDIO", "http://127.0.0.1:1234")
        self.lmstudio = self.lmstudio[:-1] if self.lmstudio.endswith("/") else self.lmstudio
        self.balancer_url = _env("IGORLM_INSTALL_BALANCER", "http://127.0.0.1:1235")
        self.lms = _env("IGORLM_LMS", os.path.join(self.home, ".lmstudio", "bin",
                                                   hosttools.exe_name("lms")))
        self.chat_model = _env("IGORLM_CHAT_MODEL", "qwen3.6-35b-a3b")
        self.chat_get = _env(
            "IGORLM_CHAT_GET", "https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF@iq3_xxs")
        self.chat_ctx = _env("IGORLM_CHAT_CTX", "172032")
        self.chat_parallel = _env("IGORLM_CHAT_PARALLEL", "1")
        self.vision_model = _env("IGORLM_VISION_MODEL", "qwen3-vl-4b-instruct")
        self.vision_get = _env(
            "IGORLM_VISION_GET",
            "https://huggingface.co/lmstudio-community/Qwen3-VL-4B-Instruct-GGUF@q4_k_m")
        self.chat_download, self.card_line, self.card_status = "~14 GB", "", "todo"
        # Step 4's `lms ls` fact for the chat model, handed to step 5 (FR-13).
        self.chat_local_copy = "unknown"
        # What the closing lines list: every ✗ of the run, and what is left for the user.
        self.failures, self.yours = [], []
        # Layer 1's answer to "put igorlmctl on your PATH?", which step 3 acts on.
        self.add_to_path = False
        # The three layers are for a person at a terminal: --refresh and --claude-only are
        # started by other programs (the updater, igorlmctl), which keep the plain step list.
        self.layered = not (flags.refresh or flags.claude_only)

    # ---- reporting ------------------------------------------------------------------------
    def say(self, line=""):
        """One line of output, written at once (children write to the same stream)."""
        print(line, file=self.out, flush=True)

    def _mark(self, colour, mark, text):
        self.say(f"  \033[{colour}m{mark}\033[0m {text}")

    def ok(self, text):
        """A ✓ line."""
        self._mark(GREEN, "✓", text)

    def todo(self, text):
        """A → line: something to know, or something a real run would do."""
        self._mark(YELLOW, "→", text)

    def bad(self, text, fix=None):
        """A ✗ line: a step failed, or a hard prerequisite is missing (exit 1). `fix` is what
        the closing lines list for it, a few words on what to do, where the line itself only
        says what went wrong."""
        self._mark(RED, "✗", text)
        self.missing = True
        self.failures.append(fix or text)

    def ask(self, variable, question, about=()):
        """The user's yes or no to `question`: True, False, or None when nobody can be asked.
        The environment variable `variable` answers ahead of time (yes | no); otherwise the
        `about` lines and the question are put to the terminal ([Y/n], Enter is yes). Nobody
        at a terminal is None, never a guess. Every question is asked in layer 1, so that
        what follows runs without anyone watching."""
        choice = os.environ.get(variable, "ask").strip().lower()
        if choice in ("yes", "no"):
            return choice == "yes"
        if not (hostterminal.interactive(sys.stdin) and hostterminal.interactive(sys.stdout)):
            return None
        self.say()
        for line in about:
            self.say(f"  {line}")
        try:
            answer = input(f"  {question} [Y/n] ")
        except (EOFError, OSError):
            return None
        return answer.strip().lower() in ("", "y", "yes")

    def phase(self, number, title, note=""):
        """The banner that opens one of the install's three layers."""
        if not self.layered:
            return
        self.say()
        self.say(f"\033[{HEADING}m━━ {number} of {LAYERS} · {title} ━━\033[0m"
                 + (f"  {note}" if note else ""))

    def collision(self, text):
        """bad()'s red ✗ without `missing`: a pre-existing-install collision (steps 3/6/7/8)
        is refused pending --force, but it is NOT the same condition as a missing hard
        prerequisite (step 1) and must not be reported as one in the closing summary."""
        self._mark(RED, "✗", text)
        self.warnings = True

    def act(self, text):
        """Announce a change. False under --check (which prints "would: ..." instead): the
        caller then makes no change."""
        if self.flags.check:
            self.todo(f"would: {text}")
            return False
        self.todo(text)
        return True

    def backup_file(self, path):
        """A timestamped copy before a file this installer did not create is rewritten.

        Steps 10 and 11 edit ~/.claude/settings.json and ~/.claude/CLAUDE.md, which belong
        to Claude Code and can be large and irreplaceable (a real one measured 132 KB of
        settings this installer must not be the reason anyone loses). Both edits are additive
        and both stage through a tmp file, so a failure mid-write cannot corrupt the original
        — but a correct-looking edit with an unintended result has no undo, and that is what
        this is for. Copies land under the project's own state dir, never in ~/.claude, and
        survive `igorlmctl uninstall` along with the ledger. Never fatal: a failed backup is
        reported and the caller goes on."""
        if not os.path.isfile(path):
            return True                                  # nothing to preserve
        try:
            dest = claude_config.backup(path, self.backups)
        except OSError:
            dest = ""
        if dest:
            self.ok(f"backed up {os.path.basename(path)} -> {dest}")
            return True
        self.todo(f"could not back up {path} — continuing (the edit below stages through a "
                  "tmp file)")
        return False

    # ---- the steps ------------------------------------------------------------------------
    def run(self):
        """The install's three layers in order, and the exit code.

          1  Check this machine: step 1. It changes nothing, and a real run that lacks a hard
             prerequisite ends there, so a machine is never left half installed for the want
             of something that could have been asked first.
          2  Install: steps 2-8, IgorLM itself.
          3  Verify, then connect: what was installed is asked one real question the way
             Claude Code will ask (igorlm.selfcheck), and only then do steps 9-11 point
             Claude Code at it; what they wrote is read back.

        A dry run reports every step under the first two banners and verifies nothing."""
        f = self.flags
        self.say(f"── IgorLM install ({self.repo}) ────────────────────────────────")
        if f.check:
            self.say("[check] dry run — nothing below will be written")
        self.phase(1, "Checking this machine", "nothing is changed in this part")
        self.step_1()
        if self.layered and not f.check:
            self.path_question()
            self.say("  everything IgorLM needs is here")
        self.phase(2, "What an install would do" if f.check else "Installing")
        if self.flags.claude_only:
            # --claude-only (igorlmctl integration settings): skip the daemon half.
            self.say("steps 2-8b skipped (--claude-only: the Claude Code steps only)")
        else:
            self.step_2()
            self.step_3()
            self.card_pins()
            self.step_4()
            self.step_5()
            # Tests only: steps 6-7 enable and restart the user's units whatever HOME says, so
            # a test that runs steps 4-5 for real stops here.
            if os.environ.get("IGORLM_INSTALL_STOP_AFTER") == "5":
                self.say("stopped after step 5 (IGORLM_INSTALL_STOP_AFTER=5)")
                return 1 if self.missing else 2 if self.warnings else 0
            self.step_6()
            self.step_7()
            self.step_8()
            self.step_8a()
            self.step_8b()
            self.reload_after_refresh()
        self.decide_wiring()
        self.step_8c()
        verifying = self.layered and not f.check
        if verifying:
            self.phase(3, "Verifying that it works, then connecting Claude Code")
            self.verify_engine()
        self.claude_steps()
        self.settings_switch()
        if verifying:
            self.verify_claude()
        return self.closing()

    def path_question(self):
        """Layer 1's question about PATH: `igorlmctl` goes in ~/.local/bin, and where that is
        not on PATH and this system keeps a PATH of the user's own to add it to, ask. Step 3
        adds it on a yes; on a no, or with nobody to ask, step 3 shows the line that does."""
        folder = os.path.join(self.home, ".local", "bin")
        if (not hostinstall.PATH_SETTABLE or hostinstall.on_path(folder)
                or hostinstall.user_path_has(folder)):
            return
        self.add_to_path = bool(self.ask(
            "IGORLM_ADD_TO_PATH", "Add it to your PATH?",
            about=(f"\033[{HEADING}migorlmctl\033[0m, IgorLM's command, goes in {folder},",
                   "which is not on your PATH yet. Adding it changes your own PATH setting "
                   "only (no administrator).")))

    def verify_engine(self):
        """Layer three, before Claude Code is connected: is IgorLM there and does it answer?
        The two services are asked, then igorlm.selfcheck puts one real question through the
        daemon's MCP endpoint, which takes the daemon, the balancer, LM Studio and the loaded
        chat model to answer. A ✗ here keeps steps 9-11 from running (claude_steps).

        Nothing is asked where nothing can answer, and that is said: after a failed step,
        with IGORLM_SKIP_SERVICES or IGORLM_SKIP_LMSTUDIO, or with no chat model on this
        machine yet (--skip-models)."""
        if self.missing:
            self.todo("not verified: a step above did not complete (its ✗ line says which)")
            return
        if self.skip_services:
            self.todo("not verified (IGORLM_SKIP_SERVICES=1: no service was started here)")
            return
        if up(self.balancer_url + "/status"):
            self.ok(f"the balancer answers on {self.balancer_url}")
        else:
            self.bad(f"the balancer does not answer on {self.balancer_url}")
        port = urllib.parse.urlsplit(MCP_URL).port
        deadline = time.monotonic() + DAEMON_WAIT_S
        while not hostports.port_open(port) and time.monotonic() < deadline:
            time.sleep(0.5)
        if not hostports.port_open(port):
            self.bad(f"the daemon does not answer on {MCP_URL}")
            return
        self.ok(f"the daemon answers on {MCP_URL}")
        if self.skip_lmstudio:
            self.todo("no question asked (IGORLM_SKIP_LMSTUDIO=1: the engines are elsewhere)")
            return
        if not self.have_model(self.chat_model):
            self.todo(f"no question asked: the chat model {self.chat_model} is not on this "
                      "machine yet" + (" (--skip-models)" if self.flags.skip_models else ""))
            return
        self.todo(f"asking {self.chat_model} one real question through IgorLM, the way Claude "
                  "Code will (the first answer can take a minute while the model loads)")
        answer = self.selfcheck()
        if answer.get("ok"):
            self.ok(f"it answered correctly in {answer.get('seconds', 0):g} s "
                    f"({answer.get('tools', 0)} tools on offer)")
            self.verify_models()
        else:
            self.bad(f"IgorLM did not answer the question: {answer.get('detail', 'no detail')}")

    def verify_models(self):
        """Layer three: the model files on this disk are the catalog's files. Every catalog
        entry whose files are all here and not verified yet is verified now, one at a time:
        the catalog's own Verify, asked of the daemon as `igorlmctl catalog install` asks it
        (a sha256 read; nothing is downloaded and nothing is loaded). Setup then does not
        open on a step left for the user.

        Never a ✗: IgorLM answered a moment ago. A Verify that is refused, fails or outlasts
        its time is said in a line, and Setup's own row has the button."""
        try:
            from igorlm import catalog_cli, settings_client
            client = settings_client.Client()
            listing = client.get(catalog_cli.CATALOG)
        except Exception as e:                 # an extra: the install stands without it
            self.todo(f"the model files were not verified ({type(e).__name__}: {e}): Setup "
                      "has Verify")
            return
        if not listing.ok:
            self.todo(f"the model files were not verified ({listing.error}): Setup has Verify")
            return
        for card in listing.data.get("entries") or ():
            install = card.get("install") or {}
            if install.get("label") != "Verify" or not install.get("enabled"):
                continue
            name = card.get("display_name") or card.get("id")
            self.todo(f"verifying {name} against the catalog (reads its files, a minute or "
                      "so; nothing is downloaded)")
            started = client.post(catalog_cli.INSTALL, catalog_cli.install_body(card["id"],
                                                                                False))
            if not started.ok:
                self.todo(f"{name} was not verified ({started.error}): Setup has Verify")
                continue
            job = self.verify_wait(client, card["id"])
            if job.get("state") == "verified":
                self.ok(f"{name}: its files are the catalog's (sha256)")
            else:
                self.todo(f"{name} was not verified: {catalog_cli.describe_job(job)}. Setup "
                          "has Verify")

    def verify_wait(self, client, entry):
        """The catalog job for `entry` once it is no longer running (its last record), or
        what it was when VERIFY_TIMEOUT_S ran out."""
        from igorlm import catalog_cli
        deadline, job = time.monotonic() + VERIFY_TIMEOUT_S, {}
        while time.monotonic() < deadline:
            answer = client.get(catalog_cli.CATALOG)
            job = (answer.data.get("job") or {}) if answer.ok else {}
            if job.get("entry") == entry and job.get("state") in (
                    "verified", "failed", "interrupted"):
                return job
            time.sleep(VERIFY_POLL_S)
        return job

    def selfcheck(self):
        """igorlm.selfcheck's answer (a dict with "ok"), run on the venv's Python."""
        python = release_tree.venv_python(self.repo)
        try:
            r = subprocess.run([python, "-X", "utf8", "-m", "igorlm.selfcheck", "--url", MCP_URL],
                               cwd=self.repo, capture_output=True, text=True, encoding="utf-8",
                               errors="replace", stdin=subprocess.DEVNULL,
                               timeout=SELFCHECK_TIMEOUT_S)
            lines = r.stdout.strip().splitlines()
            answer = json.loads(lines[-1]) if lines else None
        except (OSError, subprocess.SubprocessError, ValueError) as e:
            return {"ok": False, "detail": f"the check could not run ({type(e).__name__}: {e})"}
        if not isinstance(answer, dict):
            said = (r.stderr.strip().splitlines() or ["it printed nothing"])[-1]
            return {"ok": False, "detail": f"the check could not run ({said})"}
        return answer

    def verify_claude(self):
        """Layer three, after steps 9-11: what they wrote is read back from Claude Code's own
        files. Only what this run was asked to write, and only when it got that far."""
        if self.missing or not self.have_claude or self.wiring != "settings":
            return
        if not self.flags.no_hook:
            settings = os.path.join(self.home, ".claude", "settings.json")
            hooks = claude_config.hook_table(self.repo)
            absent = [h.name for h in hooks
                      if not claude_config.has_hook(settings, h.event, h.argv)]
            if absent:
                self.bad(f"{settings} does not hold the {', '.join(absent)} hook"
                         + ("s" if len(absent) > 1 else "") + " after step 10")
            else:
                self.ok(f"Claude Code has the {len(hooks)} hooks ({settings})")
        if self.register_by_hand:
            self.todo(f"the {MCP_NAME} server is yours to add in Claude Code (step 9)")
        elif mcp_registered(self.home):
            self.ok(f"Claude Code has the {MCP_NAME} server ({MCP_URL})")

    def claude_steps(self):
        """Steps 9-11, what makes Claude Code use IgorLM: the registration, the gates and
        the doctrine. A first install or a plain re-run takes them only when every step
        before them worked. The gates send every session's large reads to IgorLM, and a
        session cannot tell that the IgorLM it is sent to has no engine: wiring it up after
        a failed step leaves the user worse off than not installing (seen 2026-12-24).
        Whatever an earlier run registered is left as it is. A dry run reports all three;
        --refresh re-registers what names this tree whatever else happened, as it always
        did (the updater decides what a failure there means)."""
        if self.missing and not self.flags.check and not self.flags.refresh:
            self.say("[9-11/11] Claude Code: registration, gate hooks and doctrine")
            self.todo("skipped: a step above did not complete (its ✗ line says which). Claude "
                      "Code is not pointed at an IgorLM that cannot answer; see to that step "
                      "and run this again, and these three run then")
            return
        self.step_9()
        self.step_10()
        self.step_11()

    def step_1(self):
        """Prerequisites. A dry run reports and never stops early; a real run refuses to go
        on without a hard one."""
        f = self.flags
        self.say("[1/11] prerequisites")
        version = "%d.%d.%d" % sys.version_info[:3]
        self.ok(f"{hostshell.PYTHON} {version} (>= 3.11 required — igorlm/backends.py needs "
                "stdlib tomllib)")
        # FR-16 (bug_release_install_fresh_findings): igorlm-balancer.service runs
        # /usr/bin/python3, not the python3 on PATH, and crash-loops on `import tomllib`
        # below 3.11 (Ubuntu 22.04's is 3.10, even when a newer python3 comes first on PATH).
        # Not needed for --claude-only (no balancer).
        if not f.claude_only:
            self.balancer_python()
        why = sc.session_reason()
        if why is None:
            self.ok(hostinstall.SESSION_OK)
        elif f.claude_only:
            self.todo(hostinstall.SESSION_CLAUDE_ONLY)
        elif f.refresh:
            self.todo(hostinstall.SESSION_REFRESH)
        else:
            self.bad(hostinstall.SESSION_MISSING)
        shell = hostinstall.shell_prerequisite()
        if shell is not None:
            if shell[0]:
                self.ok(shell[1])
            elif f.claude_only:
                self.todo(shell[1])
            else:
                self.bad(shell[1])
        self.lmstudio_prerequisite()
        self.find_claude()
        if hosttools.on_path("uv"):
            self.ok("uv")
        else:
            self.todo(f"no uv: falling back to {hostshell.PYTHON} -m venv + pip")
        if hosttools.on_path("nvidia-smi"):
            self.ok("nvidia-smi (GPU-aware placement)")
        else:
            self.todo("no nvidia-smi: vision runs on CPU")
        # A DRY RUN REPORTS; it never exits early: `--check` is the first command in the
        # README, which promises it always exits 0. A real run still refuses to proceed.
        if self.missing:
            if not f.check:
                self.say("missing hard prerequisites — install them and re-run")
                self.say("nothing was installed or changed: every check above comes before "
                         "the first change")
                self.verdict(False)
                raise Stop(1)
            self.todo("check: continuing anyway — later steps may report less than they "
                      "would with these installed")

    def lmstudio_prerequisite(self):
        """LM Studio, a hard prerequisite like the ones before it: asked for here, before
        the first change, because every later step leans on it (step 4 downloads and loads
        the models through it; steps 9-11 send Claude Code's work to it). Its `lms` command
        must be there AND its server must answer. A real run starts the server when it does
        not (nothing of IgorLM's changes); a dry run says it would.

        Not found at all: a real run offers LM Studio's own headless install (llmster,
        install_llmster) and goes on when that brought one that answers. Declined, not at a
        terminal, or failed: lmstudio_missing() says what to do, and the run ends in step 1.
        An LM Studio that IS installed and does not start is never installed over.

        An `lms` whose server cannot be started is not an LM Studio: the app's uninstaller
        leaves ~/.lmstudio and the `lms` in it behind. Seen on Windows, 2026-12-24, when
        this was step 4's job and no reason to stop: the install went on past a failed
        `lms server start` and two failed downloads, and registered Claude Code and its
        gates with an engine that was not there.

        Not asked for under --claude-only and --refresh (neither touches LM Studio), nor with
        IGORLM_SKIP_LMSTUDIO=1 (this machine's engines are other machines)."""
        f = self.flags
        if f.claude_only or f.refresh:
            return
        if self.skip_lmstudio:
            self.todo("LM Studio not asked for (IGORLM_SKIP_LMSTUDIO=1: this machine's engines "
                      "are elsewhere)")
            return
        models, said = self.lmstudio + "/v1/models", ""
        answers = f"LM Studio ({self.lms}; its server answers on {self.lmstudio})"
        if hosttools.is_program(self.lms):
            if up(models):
                self.ok(answers)
                return
            if not self.act("start LM Studio's server (lms server start: it does not answer "
                            f"on {self.lmstudio})"):
                return
            said = self.lmstudio_start()
            if up(models):
                self.ok(answers)
                return
        elif f.check:
            self.lmstudio_missing()
            self.todo("a real run offers to install LM Studio's headless engine "
                      "(IGORLM_LMSTUDIO_HEADLESS=ask|yes|no)")
            return
        if not self.lmstudio_install() and self.install_llmster():
            said = self.lmstudio_start()
            if up(models):
                self.ok(answers)
                return
        self.lmstudio_missing(said)

    def lmstudio_start(self):
        """Start LM Studio's server and give it a while to answer; the last line `lms` said,
        for the ✗ line when it does not. A headless LM Studio (llmster) is brought up first
        (`lms daemon up`), as the daemon's own healer does."""
        if self.lmstudio_install().get("kind") == "llmster":
            self.lms_run("daemon", "up", timeout=LMS_DAEMON_TIMEOUT_S)
        rc, _out, said = self.lms_run("server", "start", timeout=LMS_SERVER_START_TIMEOUT_S)
        # An `lms` that says it failed is believed at once; one that says it started is given
        # a little while for the server to answer.
        deadline = time.monotonic() + (LMS_SERVER_WAIT_S if rc == 0 else 0.0)
        while not up(self.lmstudio + "/v1/models") and time.monotonic() < deadline:
            time.sleep(0.5)
        told = [ln.strip() for ln in said.replace("\r", "\n").splitlines() if ln.strip()]
        return told[-1].rstrip(".") if told else "no answer"

    def install_llmster(self):
        """Offer LM Studio's headless engine, llmster, and install it with LM Studio's own
        one-line installer when the user says yes: True when it ran and left an `lms`.

        This is the one piece of software the installer ever brings itself, and only on a
        yes: asked at a terminal (IGORLM_LMSTUDIO_HEADLESS=ask, the default), taken as given
        with =yes, never with =no. Nobody at the keyboard and no =yes: not installed, and
        that is said. The installer is LM Studio's (catalog.install_guidance: the line their
        site gives for this system), started in the shell it is written for with this
        terminal as its own, so its progress and any question of its own reach the user."""
        line = os.environ.get("IGORLM_LMSTUDIO_INSTALLER")
        if not line:
            try:
                from igorlm import catalog
                line = catalog.install_guidance(None).get("headless")
            except Exception:                  # no line for this system: nothing to offer
                line = None
        if not line:
            return False
        answer = self.ask(
            "IGORLM_LMSTUDIO_HEADLESS", "Install LM Studio's headless engine now?",
            about=(f"\033[{HEADING}mLM Studio was not found on this machine.\033[0m IgorLM runs "
                   "its models through it.",
                   "It can install LM Studio's headless engine (llmster: no window, the same "
                   "engine) now,",
                   f"with LM Studio's own installer:  {line}",
                   f"For the desktop app instead, answer n and get it from {LMSTUDIO_DOWNLOAD}"))
        if answer is None:
            self.todo("LM Studio was not found, and nobody is at a terminal to ask: its "
                      "headless engine is not installed here (IGORLM_LMSTUDIO_HEADLESS=yes "
                      "installs it without asking)")
        if not answer:
            return False
        self.todo(f"installing LM Studio's headless engine with its own installer: {line}")
        try:
            rc = subprocess.run(hostinstall.vendor_line(line), env=hostinstall.vendor_env(),
                                timeout=LMSTUDIO_INSTALL_TIMEOUT_S).returncode
        except (OSError, subprocess.SubprocessError) as e:
            self.todo(f"LM Studio's installer could not be run: {e}")
            return False
        if hosttools.is_program(self.lms):
            self.ok(f"LM Studio's installer finished ({self.lms})")
            return True
        self.todo(f"LM Studio's installer ended with exit code {rc} and left no {self.lms}")
        return False

    def balancer_python(self):
        """The balancer unit's interpreter must be Python 3.11 or newer."""
        python = hostinstall.system_python()
        version = python_version(python)
        about = "igorlm-balancer.service's interpreter"
        if not version:
            self.bad(f"{python} not found or not runnable — {about} must be Python >= 3.11 "
                     f"(install python3 3.11 or newer as {python} and re-run)")
        elif python_new_enough(python):
            self.ok(f"{python} {version} ({about}, >= 3.11)")
        else:
            self.bad(f"{python} {version} — {about} must be Python >= 3.11 (it imports the "
                     "stdlib tomllib); a newer python3 first on PATH does not help the "
                     "service. Upgrade the system python3 (Ubuntu 24.04 ships 3.12) and "
                     "re-run")

    def find_claude(self):
        """Is Claude Code used on this host: the CLI on PATH, on a refresh its settings
        file, or an editor extension."""
        settings = os.path.join(self.home, ".claude", "settings.json")
        self.claude = hosttools.on_path("claude")
        self.extension = None if self.claude else claude_extension(self.home)
        bundled = None if self.claude else claude_config.claude_program(self.home)
        if self.claude:
            self.have_claude = True
            self.ok("claude CLI")
        elif bundled:
            # Installed as an editor extension only, which ships its own `claude` program:
            # the same command, so step 9 registers through it as it does through one on
            # PATH (claude_config.claude_program).
            self.have_claude, self.claude = True, bundled
            self.ok(f"Claude Code (editor extension: {self.extension}; its own claude "
                    "program is used, there is none on PATH)")
        elif self.flags.refresh and os.path.isfile(settings):
            # A refresh runs from the updater, whose PATH may not hold the claude CLI; the
            # settings file says Claude Code is used here, and its hooks must keep naming
            # this tree.
            self.have_claude = True
            self.ok(f"Claude Code settings present ({settings})")
        elif self.extension:
            # Installed as an editor extension only: it has no `claude` on PATH, and it reads
            # the same settings.json hooks and CLAUDE.md, so steps 10-11 apply; step 9 cannot
            # run the CLI and says what to do instead.
            self.have_claude = True
            self.ok(f"Claude Code (editor extension: {self.extension}; no claude CLI on PATH)")
        else:
            # SOFT on purpose. The daemon serves ANY MCP client over
            # http://127.0.0.1:1236/mcp; registering it with Claude Code, installing the gate
            # hooks and appending the doctrine are all client-side conveniences that only
            # make sense where Claude Code actually runs. Making this hard blocked `igorlmctl
            # update` on the headless engine host entirely (found 2026-09-21): steps 9-11
            # skip instead.
            self.have_claude = False
            self.todo("no claude CLI: skipping MCP registration, gate hooks and doctrine "
                      "(steps 9-11) — the daemon still serves any MCP client on :1236")

    def step_2(self):
        """The venv: present with its dependencies, or built from requirements.txt."""
        self.say("[2/11] python environment (venv)")
        repo = self.repo
        python = release_tree.venv_python(repo)
        venv = os.path.join(repo, release_tree.VENV_DIR)
        if hosttools.is_program(python) and self.venv_imports(python):
            versions = self.capture([python, "-c", "import importlib.metadata as m; print("
                                     "'mcp '+m.version('mcp')+', uvicorn '+m.version('uvicorn'))"])
            self.ok(f"venv present with deps ({versions or 'mcp, uvicorn importable'})")
        elif self.flags.refresh:
            self.bad(f"no working venv at {venv}: --refresh does not create a venv (the "
                     "release updater makes each version's venv before switching)")
        elif self.act(f"create {venv} from requirements.txt"):
            self.say("      (a minute or two: it downloads IgorLM's Python packages)")
            requirements = os.path.join(repo, "requirements.txt")
            uv = hosttools.on_path("uv")
            if uv:
                made = self.quiet([uv, "venv", venv]) and self.quiet(
                    [uv, "pip", "install", "--python", python, "-r", requirements])
            else:
                made = self.quiet([sys.executable, "-m", "venv", venv]) and self.quiet(
                    [python, "-m", "pip", "install", "-q", "-r", requirements])
            if made and self.venv_imports(python):
                self.ok("venv ready")
            else:
                self.bad(f"venv install failed — check {venv}")

    def venv_imports(self, python):
        """Whether the venv's interpreter imports the daemon's two dependencies."""
        try:
            return subprocess.run([python, "-c", "import mcp, uvicorn"], capture_output=True,
                                  stdin=subprocess.DEVNULL,
                                  timeout=PROBE_TIMEOUT_S).returncode == 0
        except (OSError, subprocess.SubprocessError):
            return False

    def capture(self, argv, timeout=PROBE_TIMEOUT_S):
        """The command's stdout, stripped; "" when it fails or cannot run."""
        try:
            r = subprocess.run(argv, capture_output=True, text=True, encoding="utf-8",
                               errors="replace", stdin=subprocess.DEVNULL, timeout=timeout)
        except (OSError, subprocess.SubprocessError):
            return ""
        return r.stdout.strip() if r.returncode == 0 else ""

    def quiet(self, argv, timeout=VENV_TIMEOUT_S):
        """Run a command with its stdout dropped (its errors are shown); whether it worked."""
        try:
            return subprocess.run(argv, stdout=subprocess.DEVNULL, stdin=subprocess.DEVNULL,
                                  timeout=timeout).returncode == 0
        except (OSError, subprocess.SubprocessError) as e:
            print(f"{argv[0]}: {e}", file=sys.stderr)
            return False

    def step_3(self):
        """`igorlmctl` on PATH: the entry in ~/.local/bin (igorlm/ctl_link.py has the rules
        of whose an entry is; igorlm/hostos/launchers.py what one is on each system: a
        symbolic link, or a launcher script that states its target)."""
        link, target = ctl_link.link_path(self.home), ctl_link.target(self.repo)
        shown = "~/.local/bin/" + launchers.CTL_NAME
        noun = hostinstall.LINK_WORD
        self.say(f"[3/11] igorlmctl on PATH ({shown})")
        is_collision = is_stale = False
        was = ""
        if os.path.lexists(link) and not self.link_points(link, target):
            was = launchers.link_text(link) or ""
            # A leftover IgorLM link (an uninstalled or deleted checkout that nothing live
            # claims, FR-8) is replaced; anything else is a collision, as always.
            is_stale, why = ctl_link.stale(link, self.repo, self.home)
            if not is_stale:
                is_collision = True
                self.say(f"  ⚠ pre-existing {shown} does not point into this repo:")
                self.say(f"      current: {link} -> {self.link_now(link) or '<unreadable>'}")
                if why:
                    self.say(f"      kept: {why}")
        if is_collision and not self.flags.force:
            self.collision(f"igorlmctl {noun} collision — not overwritten (re-run with --force "
                           "to replace it)")
        elif os.path.exists(link) and self.link_points(link, target):
            self.ok(f"{shown} -> this repo")
        elif is_stale:
            if self.flags.check:
                self.todo(f"would replace the stale link {shown} (was -> {was}) with -> "
                          f"{target}")
            elif self.write_link(link, target):
                self.ok(f"replaced the stale link {shown} (was -> {was})")
            else:
                self.bad(f"failed to replace the stale link {link} (-> {was})")
        elif self.act((f"--force: replace the foreign {noun} above, then " if is_collision
                       else "") + f"{hostinstall.LINK_DO} {shown} -> {target}"):
            if self.write_link(link, target):
                self.ok(f"{hostinstall.LINK_DID} {shown} -> this repo")
            else:
                self.bad(f"failed to {hostinstall.LINK_DO} {link}")
        if hostinstall.EXECUTABLE_BITS:
            for path in (os.path.join(self.repo, "bin", "igorlmctl"),
                         os.path.join(self.repo, "bin", "igorlm-describe"),
                         os.path.join(self.repo, "igorlm", "gates", "read_gate.sh")):
                self.make_executable(path)
        folder = os.path.dirname(link)
        if hostinstall.on_path(folder):
            self.ok("~/.local/bin is on PATH")
        elif hostinstall.user_path_has(folder) or (
                self.add_to_path and not self.flags.check and hostinstall.put_on_path(folder)):
            self.ok("~/.local/bin is on your PATH: every terminal opened from now on finds "
                    "igorlmctl")
        else:
            self.todo(f"~/.local/bin is not on PATH — {hostinstall.path_advice()}")
            self.yours.append(f"put igorlmctl on PATH — {hostinstall.path_advice()}")

    def link_now(self, link):
        """What the entry at `link` names now, as step 3 compares it: a link's own text on a
        release install (it must name <app>/current itself, not the version behind it), the
        fully resolved path on a checkout (as always). "" when that cannot be told."""
        text = launchers.link_text(link)
        if self.kind == layout.RELEASE:
            return text or ""
        found = os.path.realpath(os.path.join(os.path.dirname(link), text) if text else link)
        return found if os.path.isdir(os.path.dirname(found)) else ""

    def link_points(self, link, target):
        """Whether the entry at `link` already is this install's (link_now() is `target`)."""
        now = self.link_now(link)
        if self.kind == layout.RELEASE:
            return now == target
        return bool(now) and launchers.link_text(link) is not None \
            and layout.canonical(now) == layout.canonical(target)

    def write_link(self, link, target):
        """Point the entry at this tree (launchers.link_write); whether it then does."""
        try:
            launchers.link_write(link, target)
        except OSError as e:
            print(f"{link}: {e}", file=sys.stderr)
            return False
        return self.link_points(link, target)

    def make_executable(self, path):
        """Step 3's "is it executable" line for one of the tree's programs."""
        name = os.path.basename(path)
        if os.access(path, os.X_OK):
            self.ok(f"executable: {name}")
        elif self.act(f"chmod +x {path}"):
            try:
                os.chmod(path, os.stat(path).st_mode | 0o111)
                self.ok(f"made executable: {name}")
            except OSError:
                self.bad(f"chmod +x failed: {path}")

    def card_pins(self):
        """FR-15 (feature_vram_tiers Task 4.4): the chat entry is the catalog's pick for this
        machine's card (H5's read-only nvidia-smi query; the PCI bus only to word the line).
        No card read: the largest approved entry, the defaults. IGORLM_CHAT_MODEL or
        IGORLM_CHAT_GET (a model of the user's own) keeps the defaults and reads no card, so
        the download always belongs to the model; IGORLM_CHAT_CTX and _PARALLEL still win
        over the pick. Nothing is written to disk for it, so an interrupted read leaves
        nothing behind."""
        if self.flags.refresh or os.environ.get("IGORLM_CHAT_MODEL") \
                or os.environ.get("IGORLM_CHAT_GET"):
            return
        try:
            from igorlm import catalog, install_card
            pins = install_card.card_pins(install_card.read_card())
            lines, problems = catalog.pin_lines(pins)
            if problems:
                raise ValueError(problems[0])
        except Exception as e:      # the catalog cannot answer: say so, keep the defaults
            reason = next((ln for ln in str(e).splitlines() if ln.strip()), "")
            self.card_line = (f"could not choose the chat model for this card ({PYTHON} -m "
                              "igorlm.catalog installer-pins --card, exit 1"
                              + (f": {reason}" if reason else "") + f"): using {self.chat_model}")
            return
        pin = dict(pins)
        self.chat_model = pin.get("CHAT_MODEL") or self.chat_model
        self.chat_get = pin.get("CHAT_GET") or self.chat_get
        if not os.environ.get("IGORLM_CHAT_CTX"):
            self.chat_ctx = pin.get("CHAT_CTX") or self.chat_ctx
        if not os.environ.get("IGORLM_CHAT_PARALLEL"):
            self.chat_parallel = pin.get("CHAT_PARALLEL") or self.chat_parallel
        self.chat_download = pin.get("CHAT_DOWNLOAD") or self.chat_download
        self.card_line = pin.get("CARD_LINE") or ""
        self.card_status = pin.get("CARD_STATUS") or "todo"
        if self.card_line and os.environ.get("IGORLM_CHAT_CTX"):
            self.card_line += f"; IGORLM_CHAT_CTX sets context {self.chat_ctx}"

    # ---- LM Studio ------------------------------------------------------------------------
    def lms_run(self, *args, timeout=None):
        """(exit code, stdout, stdout + stderr) of one `lms` call; (127, "", why) when it
        cannot run."""
        try:
            r = subprocess.run([self.lms, *args], capture_output=True, text=True,
                               encoding="utf-8", errors="replace", stdin=subprocess.DEVNULL,
                               timeout=timeout)
        except (OSError, subprocess.SubprocessError) as e:
            return 127, "", str(e)
        return r.returncode, r.stdout, r.stdout + r.stderr

    def lms_download(self, url):
        """(exit code, what it said) of `lms get URL --yes`. At a terminal LM Studio writes
        to it itself, so a download of many gigabytes shows its own progress and is never
        minutes of silence (then nothing it said is known here: ""); anywhere else its output
        is collected, as lms_run does."""
        if self.out is sys.stdout and hostterminal.interactive(sys.stdout):
            try:
                return subprocess.run([self.lms, "get", url, "--yes"],
                                      stdin=subprocess.DEVNULL).returncode, ""
            except (OSError, subprocess.SubprocessError) as e:
                return 127, str(e)
        rc, _out, said = self.lms_run("get", url, "--yes")
        return rc, said

    def local_copy(self, key):
        """yes | no from this machine's `lms ls --json` rows (an LM Link peer's row never
        counts), unknown when lms gives no JSON listing. A local row of model key `key` is
        the bare key, or one variant `key@<quant>`, the name LM Studio gives each variant
        once a key has two on disk (bug_vision_two_variants D-3; igorlm/lms_variants.py owns
        the rule: prefix-similar keys never match, and a key with its own @quant matches
        only that variant)."""
        from igorlm import lms_variants
        rc, listing, _all = self.lms_run("ls", "--json", timeout=LMS_LIST_TIMEOUT_S)
        try:
            rows = json.loads(listing) if rc == 0 else None
        except ValueError:
            rows = None
        if not isinstance(rows, list):
            return "unknown"
        return "yes" if lms_variants.local_variants(rows, key) else "no"

    def have_model(self, key):
        """Whether this machine holds a copy of model `key`."""
        return self.local_copy(key) == "yes"

    def chat_loaded(self):
        """Whether `lms ps --json` lists the chat model loaded on this machine."""
        rc, listing, _all = self.lms_run("ps", "--json", timeout=LMS_LIST_TIMEOUT_S)
        try:
            rows = json.loads(listing) if rc == 0 else []
        except ValueError:
            rows = []
        return any(isinstance(r, dict) and r.get("identifier") == self.chat_model
                   and r.get("deviceIdentifier") is None
                   for r in (rows if isinstance(rows, list) else []))

    def step_4(self):
        """LM Studio: its API up, the two models on disk, the chat model loaded. LM Studio
        itself is never installed here."""
        self.say("[4/11] LM Studio (local engine)")
        if self.card_line:
            (self.ok if self.card_status == "ok" else self.todo)(self.card_line)
        if self.flags.refresh:
            self.todo("skipped (--refresh registers this tree; LM Studio is left as it is)")
            return
        if self.skip_lmstudio:
            self.todo("skipped (IGORLM_SKIP_LMSTUDIO=1: this machine's engines are elsewhere)")
            return
        if not hosttools.is_program(self.lms):
            # Step 1 said so, with where to get it (a dry run goes on to here; a real run
            # stopped there).
            self.todo("skipping model/API checks until lms is installed")
            return
        self.ok(f"lms CLI ({self.lms})")
        models = self.lmstudio + "/v1/models"
        if up(models):
            self.ok(f"LM Studio API on {self.lmstudio}")
        elif self.act("lms server start"):
            self.lms_run("server", "start")
            time.sleep(3)
            if up(models):
                self.ok("LM Studio API up")
            else:
                self.bad("LM Studio API did not come up")
        for key, url, size in ((self.chat_model, self.chat_get, self.chat_download),
                               (self.vision_model, self.vision_get, "~3.3 GB")):
            self.model(key, url, size)
        if self.chat_loaded():
            self.ok("chat model loaded")
        elif self.have_model(self.chat_model) and self.act(
                f"lms load {self.chat_model} -c {self.chat_ctx} --parallel {self.chat_parallel}"):
            _rc, _out, said = self.lms_run("load", self.chat_model, "--yes", "--context-length",
                                           self.chat_ctx, "--parallel", self.chat_parallel)
            told = [ln for ln in said.replace("\r", "\n").splitlines()
                    if "loaded" in ln or "Error" in ln]
            if told:
                self.say(told[-1])
        self.chat_local_copy = self.local_copy(self.chat_model)

    def model(self, key, url, size):
        """One model: on disk, or downloaded through `lms get` (never with --skip-models)."""
        if self.have_model(key):
            self.ok(f"model {key} downloaded")
        elif self.flags.skip_models:
            self.todo(f"model {key} missing (--skip-models): lms get '{url}' -y")
        elif self.act(f"download {key} ({size}): lms get {url}"):
            rc, said = self.lms_download(url)
            lines = said.splitlines()
            if lines:
                self.say(lines[-1])
            if self.have_model(key):
                self.ok(f"downloaded {key}")
            elif rc != 0:
                self.bad(f"lms get failed (rc={rc}): lms get '{url}' -y")
            elif "already downloaded" in said.lower():
                self.bad(f"lms get says {key} is already downloaded, but lms ls lists no "
                         f"local copy this installer recognizes as {key}")
            else:
                self.bad(f"lms get finished, but lms ls still lists no local copy of {key}: "
                         f"lms get '{url}' -y")

    def lmstudio_install(self):
        """The first LM Studio its own records name that is still on this disk, as
        {"kind", "path", ...} (kind "llmster" for the headless engine), else {}. (An LM
        Studio installed and never opened has no record yet: it reads as not found, and what
        lmstudio_missing() says covers that.)"""
        try:
            from igorlm import lmstudio_locate
            home = lmstudio_locate.locate_lmstudio()["home"]
            installs = lmstudio_locate.lmstudio_installs(home)
        except Exception:                      # an extra: without it the plain steps are shown
            return {}
        return installs[0] if installs else {}

    def lmstudio_missing(self, start_said=""):
        """LM Studio is not here, or is here and does not run: say which, and what to do as
        numbered steps with its download page. Nothing is installed (the owner's rule: IgorLM
        never installs LM Studio). `start_said` is `lms server start`'s last line when that
        was tried and the server still does not answer."""
        app = self.lmstudio_install().get("path", "")
        if app:
            self.bad("LM Studio is installed but is not running, and it did not start"
                     + (f" (lms server start: {start_said})" if start_said else ""),
                     fix="open LM Studio and wait until its window is up")
            steps = [f"IgorLM runs its models through LM Studio ({app}).",
                     "  1. Open LM Studio and wait until its window is up.",
                     "  2. Run the same command again."]
        else:
            self.bad("LM Studio was not found on this machine",
                     fix=f"install LM Studio from {LMSTUDIO_DOWNLOAD} and open it once")
            steps = ["IgorLM runs its models through LM Studio, and it was not installed here. "
                     "To get it:",
                     f"  1. Download LM Studio: {LMSTUDIO_DOWNLOAD}",
                     "  2. Install it (skip this if it is installed already), then open it once "
                     "and wait until its window is up: its first start finishes its own setup.",
                     "  3. Run the same command again."]
            try:
                from igorlm import catalog
                headless = catalog.install_guidance(None).get("headless")
            except Exception:                  # an extra; the steps above stand
                headless = None
            if headless:
                steps.append(f"  Or the headless engine instead (no window): {headless}")
            if hosttools.is_program(self.lms):
                steps.append(f"  (Only what an earlier install left behind is here: {self.lms}"
                             + (f", which says: {start_said}" if start_said else "") + ".)")
        for line in steps:
            self.say(f"      {line}")

    def step_5(self):
        """The first engine configuration, written once and never overwritten."""
        self.say("[5/11] engine configuration")
        config = os.path.join(self.home, ".config", "igorlm", "backends.toml")
        if self.flags.refresh:
            self.todo("skipped (--refresh; the engine configuration is the user's and shared "
                      "by every version)")
        elif os.path.isfile(config):
            self.ok(f"backends.toml present ({config}) — never overwritten by this installer")
        elif self.act(f"write {config} naming {self.chat_model} (context {self.chat_ctx}; "
                      f"local copy: {self.chat_local_copy}) with {PYTHON} -m igorlm.backends "
                      "first-config"):
            self.first_config(config)

    def first_config(self, config):
        """backends.first_config (the B/D contract, FR-12): it writes `config` only when it
        does not exist, and gives one line and a code: 0 (written; LM Studio answered), 3
        (written; LM Studio unreachable) or 1 (error; nothing written). The model and the
        context are always ours, never the template's literals."""
        try:
            os.makedirs(os.path.dirname(config), exist_ok=True)
        except OSError:
            pass                                 # first_config says what is in the way
        line, error = "", ""
        try:
            from igorlm import backends
            try:
                context = int(self.chat_ctx)
            except ValueError:
                code = backends.FIRST_CONFIG_ERROR
                line = f"nothing written: argument --context: invalid int value: {self.chat_ctx!r}"
            else:
                code, line = backends.first_config(config, self.chat_model, context,
                                                   self.chat_local_copy, url=self.lmstudio)
        except Exception as e:                   # an older backends.py, a bug: a failure
            code, error = 1, f"{type(e).__name__}: {e}"
        line = next((ln for ln in reversed(line.splitlines()) if ln.strip()), "")
        why = f"exit {code}" + (f": {line or error}" if line or error else "")
        # "Written" is believed only when the file is there.
        if code in (0, 3) and not os.path.isfile(config):
            why = f"exit {code}, but no file was written" + (f" ({line})" if line else "")
            code = 1
        if code == 0:
            self.ok(line or f"wrote {config} naming {self.chat_model}")
        elif code == 3:
            self.todo(line or f"wrote {config} naming {self.chat_model}; LM Studio did not "
                              "answer, IgorLM uses it once LM Studio runs")
        else:
            self.bad(f"could not write {config} ({PYTHON} -m igorlm.backends first-config, "
                     f"{why})")
            self.todo(f"nothing was written; re-run {INSTALLER_SHOWN} once the "
                      "error above is fixed")
        # FR-13: the approved (or overridden) chat model is not on this machine. The lms get
        # hint only when the download belongs to the model (both the card's pick or the
        # defaults, or IGORLM_CHAT_GET given).
        if self.chat_local_copy == "no" and code in (0, 3):
            hint = ""
            if not os.environ.get("IGORLM_CHAT_MODEL") or os.environ.get("IGORLM_CHAT_GET"):
                hint = f", or: lms get '{self.chat_get}' -y"
            self.todo(f"the chat model {self.chat_model} is not on this machine yet: download "
                      f"it (Settings → Model catalog{hint}), or choose an LM Link peer that "
                      "has it in Settings")

    # ---- the services ---------------------------------------------------------------------
    def units(self, make):
        """hostinstall's units for this tree, or None after a ✗ line when they cannot be
        described (a unit template is missing)."""
        try:
            return make(self.repo)
        except (OSError, ValueError) as e:
            self.bad(f"cannot describe the unit for {self.repo}: {e}")
            return None

    def foreign_unit(self, unit, heading, keys=("ExecStart",)):
        """Whether `unit` is installed for another tree; says so when it is. The TRAILING
        SEPARATOR on the root is load-bearing (hostinstall): a bare root is a SUBSTRING test,
        which with /home/u/IgorLM matches a foreign unit pointing at /home/u/IgorLM-other,
        reports no collision, and overwrites another checkout's install without ever
        demanding --force — the precise incident this guard exists to prevent."""
        if not unit.foreign(self.repo):
            return False
        self.say(f"  ⚠ pre-existing {heading} — {unit.where} does not point into this repo "
                 f"({self.repo}):")
        for line in unit.shows(keys):
            self.say(f"      current: {line}")
        return True

    def write_unit(self, unit, keep_login=False):
        """Write one unit's definition; False after saying why when nothing was written."""
        if hostinstall.WRITES_NEED_MANAGER and self.skip_services:
            self.todo(f"IGORLM_SKIP_SERVICES=1 — {unit.where} was not registered")
            return False
        try:
            unit.write(keep_login=keep_login)
        except OSError as e:
            self.bad(f"could not write {unit.where}" + (f" ({e})" if str(e) else ""))
            return False
        return True

    def refresh_unit(self, unit, label):
        """--refresh's steps 6-7: the unit's definition only (the caller starts the units)."""
        if unit.current():
            self.ok(f"{label} up to date")
        elif self.act(f"write {unit.where} ({hostinstall.NOT_STARTED})"):
            if self.write_unit(unit, keep_login=True):
                self.ok(f"{label} written")
                self.units_written = True

    def start_unit(self, unit):
        """Reload, enable --now and restart: False when IGORLM_SKIP_SERVICES forbids it.

        `enable --now` is a NO-OP on an already-active unit — it does not restart it. If a
        FOREIGN unit was just replaced (--force), the old process would otherwise keep
        serving its port while this installer reports success (the exact failure that broke
        a working install mid-build). So: restart unconditionally, and the caller then
        proves the NEW unit is what is actually running — "active" alone cannot tell our
        service from someone else's."""
        if self.skip_services:
            self.todo(f"IGORLM_SKIP_SERVICES=1 — {unit.unit} was not enabled or started")
            return False
        sc.reload_units()
        sc.enable_now(unit.unit)
        done = sc.restart_installed(unit.unit)
        if not done.ok and done.message:
            print(done.message, file=sys.stderr)
        return True

    def runs_from_here(self, unit):
        """Whether the manager says the unit is active AND running this tree's command."""
        return self.is_active(unit) and hostinstall.points_into(sc.exec_start(unit.unit),
                                                                self.repo)

    def is_active(self, unit):
        """Whether the manager says the unit runs now (`systemctl --user is-active`)."""
        return sc.active_text(unit.unit) == sc.ACTIVE

    def step_6(self):
        """The balancer's service. `up :1235` alone proves only that SOMETHING answers there
        — a foreign checkout's balancer satisfies it just as well as ours — so the service
        manager is asked which command is actually running."""
        self.say("[6/11] balancer service (igorlm-balancer.service, :1235)")
        units = self.units(hostinstall.balancer)
        if units is None:
            return
        unit, status = units[0], self.balancer_url + "/status"
        foreign = self.foreign_unit(unit, "balancer unit")
        if foreign and not self.flags.force:
            self.collision("igorlm-balancer.service collision — not overwritten (see warning "
                           "above; re-run with --force to replace it)")
        elif self.flags.refresh:
            self.refresh_unit(unit, "balancer unit")
        elif unit.current() and self.runs_from_here(unit) and up(status):
            self.ok("balancer unit installed + UP (confirmed running from this repo)")
        elif not unit.exists() and up(status):
            # NOT a `todo`: this branch installs NOTHING, and the balancer is a hard
            # dependency of every chat-path tool (each tool that asks the chat model fails on
            # first use without it). A run that ends here must not print "done." and exit 0.
            self.bad(PORT_CONFLICT.format(hint=hostinstall.PORT_HINT.format(port=1235)))
        elif self.act(("--force: overwrite the foreign balancer unit above, then " if foreign
                       else "") + f"write {unit.where}, {hostinstall.START_NOW}"):
            if self.write_unit(unit) and self.start_unit(unit):
                time.sleep(3)
                if self.runs_from_here(unit) and up(status):
                    self.ok("balancer UP on :1235 (confirmed running from this repo)")
                else:
                    self.bad("balancer not up from this repo ("
                             + hostinstall.down_hints(unit.unit, 1235) + ")")

    def step_7(self):
        """The daemon's service."""
        self.say("[7/11] igorlm daemon service (igorlm.service, :1236)")
        units = self.units(hostinstall.daemon)
        if units is None:
            return
        unit = units[0]
        foreign = self.foreign_unit(unit, "install detected")
        if foreign and not self.flags.force:
            self.collision("igorlm.service collision — not overwritten (see warning above; "
                           "re-run with --force to replace it)")
        elif self.flags.refresh:
            self.refresh_unit(unit, "daemon unit")
        elif unit.current() and self.is_active(unit):
            self.ok("daemon unit installed + active")
        elif self.act(("--force: overwrite the foreign unit above, then " if foreign else "")
                      + f"write {unit.where}, {hostinstall.START_NOW}"):
            if self.write_unit(unit) and self.start_unit(unit):
                time.sleep(1)
                if self.runs_from_here(unit):
                    self.ok("daemon active on :1236 (confirmed running from this repo)")
                else:
                    self.bad("daemon not active from this repo after restart ("
                             + hostinstall.down_hints(unit.unit) + ")")

    def step_8(self):
        """The desktop's entry that opens IgorLM: ONE template, assets/igorlm.desktop.in,
        which `igorlmctl launcher` renders the same way (the "up to date" check compares
        with it, so two copies drifted; they did). An entry that already exists and does not
        point into THIS repo is a collision with another checkout's install (the exact hazard
        --force exists for, see step 7): warn, name what it currently points at, and refuse
        to touch it without --force."""
        self.say(f"[8/11] {hostinstall.ENTRY_NAME}")
        path = launchers.entry_path(self.home)
        source = os.path.join(self.repo, *ENTRY_TEMPLATE)
        try:
            with open(source, encoding="utf-8") as f:
                template = f.read()
        except OSError:
            template = ""
        if template.strip():
            self.desktop_entry(path, hostinstall.ENTRY_NAME, template)
        else:
            self.bad(f"{hostinstall.ENTRY_NAME} template missing ({source}): git -C {self.repo} "
                     "checkout -- assets")
        if not self.flags.check:
            launchers.refresh_entries(path)

    def desktop_entry(self, path, label, template):
        """Write the entry, unless it is another checkout's (no --force) or up to date."""
        if hostinstall.entry_foreign(path, self.repo):
            self.say(f"  ⚠ pre-existing {label} — {path} does not point into this repo:")
            for line in hostinstall.entry_shows(path):
                self.say(f"      current: {line}")
            if not self.flags.force:
                self.collision(f"{label} collision — not overwritten (re-run with --force to "
                               "replace it)")
                return
            self.say("      --force: would replace it" if self.flags.check
                     else "      --force: replacing it")
        if hostinstall.entry_current(path, template, self.repo):
            self.ok(f"{label} up to date")
        elif self.act(f"write {label} ({path})"):
            try:
                launchers.write_entry(path, template, self.repo)
                self.ok(f"{label} installed")
            except OSError as e:
                self.bad(f"could not write {path} ({e})")

    def step_8a(self):
        """The legacy tray's retirement (igorlm/legacy_tray.py); nothing in it fails the
        install."""
        self.say("[8a/11] legacy tray (the dashboard replaced it: its autostart entry goes, "
                 "a running one stops)")
        if self.flags.refresh:
            self.todo("skipped (--refresh)")
        elif not hostinstall.LEGACY_TRAY:
            self.todo("nothing to do here: the legacy tray only ever ran on Linux")
        else:
            legacy_tray.step(self, self.home, self.flags.check, self.skip_services)

    # ---- the report refresh timer (step 8b) -----------------------------------------------
    def step_8b(self):
        """Keeps ~/.local/state/igorlm/performance-report.html current on a host where
        nobody opens the dashboard to rebuild it: on a headless host nothing ever builds
        the Performance report, and a program that wants one has no safe way to ask. The
        timer runs `igorlmctl performance --html --no-open --max-age 10` every 15 minutes
        (systemd/igorlm-report.{service,timer}), which keeps the report fresh and both
        transcript indexes warm. Nothing here fails the install: everything is a → line
        except a unit that points into another checkout, which is a collision refused
        without --force (the rule of steps 3, 6, 7 and 8)."""
        self.say("[8b/11] report refresh timer (headless hosts only; "
                 "IGORLM_REPORT_TIMER=on|off|auto, --no-report-timer)")
        self.report_timer_step()

    def report_timer_step(self):
        """Decide, write, enable. --refresh writes the units only: nothing is enabled or
        started (an enabled timer keeps running and reads the new files at the reload)."""
        units = self.report_timer_decide()
        if units is None:
            return
        before = [unit.current() for unit in units]
        if not self.report_timer_units(units):
            return
        if self.flags.refresh:
            if before != [unit.current() for unit in units]:
                self.units_written = True
        else:
            self.report_timer_enable(units)

    def headless(self):
        """Whether this host has no desktop (igorlm/desktop_rule.py, the one rule, which
        `igorlmctl headless` answers with too)."""
        return desktop_rule.away_reason(os.environ) is not None

    def report_timer_decide(self):
        """The report units when this host should get the timer, else None after a → line
        saying why not. auto = the host is headless, on = always, off / --no-report-timer =
        never. A unit the user masked is their decision and is never written through."""
        mode = os.environ.get("IGORLM_REPORT_TIMER") or "auto"
        if mode not in ("on", "off", "auto"):
            self.todo(f"unknown IGORLM_REPORT_TIMER='{mode}' (use on, off or auto) — treated "
                      "as auto")
            mode = "auto"
        if self.flags.no_report_timer:
            self.todo("report refresh timer skipped (--no-report-timer)")
            return None
        if mode == "off":
            self.todo("report refresh timer skipped (IGORLM_REPORT_TIMER=off)")
            return None
        try:
            units = hostinstall.report(self.repo)
        except (OSError, ValueError) as e:
            self.todo(f"report refresh timer skipped ({e})")
            return None
        if any(unit.masked() for unit in units):
            self.todo(hostinstall.report_masked(units))
            return None
        if mode == "auto" and not self.headless():
            self.todo(hostinstall.DESKTOP_NO_TIMER)
            return None
        return units

    def report_timer_units(self, units):
        """Write the units, or say they are current. False when nothing may follow (a
        collision without --force, or nothing could be written)."""
        foreign = False
        for unit in units:
            foreign = self.foreign_unit(unit, unit.name, ("ExecStart", "Documentation")) \
                or foreign
        if foreign and not self.flags.force:
            self.collision("report timer units collision — not overwritten (re-run with "
                           "--force to replace them)")
            return False
        if foreign:
            self.say("      --force: would replace it" if self.flags.check
                     else "      --force: replacing it")
        if all(unit.current() for unit in units):
            self.ok("report timer units up to date")
        elif self.act(hostinstall.report_what(units, self.flags.refresh)):
            for unit in units:
                if not self.write_unit(unit, keep_login=self.flags.refresh):
                    return False
            self.ok("report timer units written")
        return True

    def report_timer_enable(self, units):
        """Switch the timer on and start one catch-up run. Also warns, and never changes
        anything, when the user manager would stop at logout (no linger), because the timer
        then only runs while the user is logged in."""
        if self.flags.check:
            return
        if self.skip_services:
            self.todo("IGORLM_SKIP_SERVICES=1 — the report timer was not enabled or started")
            return
        for level, text in hostinstall.report_enable(units):
            getattr(self, level)(text)
        user = os.environ.get("USER") or os.environ.get("USERNAME") or ""
        if user and sc.linger(user) is False:
            self.todo(f"⚠ Linger=no for {user}: the user manager stops at logout, so the timer "
                      "only runs while you are logged in (not changed here; to keep it "
                      f"running: loginctl enable-linger {user})")

    def reload_after_refresh(self):
        """--refresh: unit definitions changed (steps 6, 7, 8b), so the manager reads them
        again; the caller starts the units."""
        if not (self.flags.refresh and self.units_written):
            return
        if self.skip_services:
            self.todo(hostinstall.RELOAD_SKIPPED)
        elif sc.reload_units().ok:
            self.ok(hostinstall.RELOAD_OK)
        else:
            self.bad(hostinstall.RELOAD_FAILED)

    # ---- Claude Code ----------------------------------------------------------------------
    def decide_wiring(self):
        """Who wires Claude Code (FR-5): igorlm/integration.py decides; --plugin asks for
        plugin and --settings for settings. Read as `settings` when it cannot be read."""
        try:
            from igorlm import integration
            mode = integration.mode()
        except Exception:
            mode = "settings"
        self.wiring = "plugin" if mode == "plugin" else "settings"
        if self.flags.plugin:
            self.wiring = "plugin"
        if self.flags.settings:
            self.wiring = "settings"

    def step_8c(self):
        """The install pointer: the plugin's launcher finds this checkout through it (FR-2,
        FR-4); refreshed on every real run."""
        from igorlm import integration
        self.say("[8c/11] install pointer (~/.local/state/igorlm/install.json, read by the "
                 "Claude Code plugin)")
        path, repo = integration.pointer_path(), self.repo
        try:
            if integration.read_pointer()[0] == integration.pointer_record(repo):
                said = f"install pointer up to date ({path} -> {repo})"
            elif self.flags.check:
                said = f"would write install pointer {path} -> {repo}"
            else:
                said = f"wrote install pointer {integration.write_pointer(repo)} -> {repo}"
        except OSError as e:
            said = f"could not write the install pointer {path} ({e})"
        if said.startswith("would "):
            self.todo(said)
        elif said.startswith(("install pointer up to date", "wrote install pointer")):
            self.ok(said)
        elif self.wiring == "plugin":
            self.bad(said)
        else:
            # Only the plugin needs it: a settings-mode install does not fail over it.
            self.todo(f"{said} (only the Claude Code plugin reads it)")

    def claude_run(self, *args, quiet=False):
        """(exit code, stdout) of one `claude` call. `quiet` drops what it prints."""
        try:
            r = subprocess.run([self.claude, *args], stdin=subprocess.DEVNULL,
                               stdout=subprocess.PIPE if quiet else None,
                               stderr=subprocess.DEVNULL if quiet else None, text=True,
                               encoding="utf-8", errors="replace", timeout=CLAUDE_TIMEOUT_S)
        except (OSError, subprocess.SubprocessError):
            return 127, ""
        return r.returncode, r.stdout or ""

    def step_9(self):
        """Register the daemon with Claude Code as a user-scope HTTP MCP server."""
        self.say("[9/11] Claude Code registration")
        add = f"claude mcp add --transport http -s user {MCP_NAME} {MCP_URL}"
        if self.flags.refresh:
            self.todo(f"skipped (--refresh: the registration is {MCP_URL}, which names no path)")
        elif not self.have_claude:
            self.todo("no claude CLI on this host — nothing to register; point any MCP client "
                      f"at {MCP_URL}")
        elif not self.claude:
            # Claude Code as an editor extension only. Its documented ways to add a server
            # are the `claude` CLI and the extension's own /mcp dialog; the file both write
            # (~/.claude.json) is Claude Code's and is not edited here.
            if mcp_registered(self.home):
                self.ok("registered with Claude Code (user scope; read from ~/.claude.json)")
            else:
                self.register_by_hand = True
                self.yours.append(f"add the {MCP_NAME} MCP server in Claude Code: /mcp, Add "
                                  f"server, transport HTTP, URL {MCP_URL}, scope User")
                self.todo("no claude CLI on PATH, so the MCP server is yours to add (once): "
                          "in the Claude Code panel type /mcp, choose Add server, name "
                          f"{MCP_NAME}, transport HTTP, URL {MCP_URL}, scope User. Or install "
                          f"the claude CLI ({SETUP_DOCS}) and run this installer again, or "
                          f"run: {add}")
        elif MCP_URL in self.claude_run("mcp", "get", MCP_NAME, quiet=True)[1]:
            self.ok("registered with Claude Code (user scope)")
        elif self.act(add):
            self.claude_run("mcp", "remove", MCP_NAME, "-s", "project", quiet=True)   # an old
            self.claude_run("mcp", "remove", MCP_NAME, "-s", "user", quiet=True)   # stdio entry
            if self.claude_run("mcp", "add", "--transport", "http", "-s", "user", MCP_NAME,
                               MCP_URL)[0] == 0:
                self.ok("registered with Claude Code (user scope — every project)")
            else:
                self.bad("claude mcp add failed")

    def plugin_wiring(self):
        """Steps 10-11 in plugin mode: retire this checkout's settings.json hooks and the
        managed CLAUDE.md block (backups first, the mode written last). Leaves `wiring` at
        what is in force afterwards: plugin when the switch went through (or would, under
        --check), else settings, so step 10 registers the settings.json wiring as usual. A
        refusal (an unmarked or duplicate doctrine) is advice, not a failure, as in step 11."""
        from igorlm import integration
        try:
            outcome = integration.retire(self.flags.check, root=self.repo)
        except Exception as e:
            outcome = integration.Outcome(integration.FAILED, [f"{type(e).__name__}: {e}"])
        for line in outcome.lines:
            if not line:
                continue
            if outcome.code == integration.OK:
                (self.todo if self.flags.check else self.ok)(line)
            elif outcome.code == integration.REFUSED:
                self.todo(line)
            else:
                self.bad(line)
        # What is in force now: a refusal or a failure keeps the mode it had, and a host that
        # was already in plugin mode must not get its settings.json hooks back (they would
        # run twice).
        try:
            still_plugin = integration.mode() == "plugin"
        except Exception:
            still_plugin = False
        self.wiring = "plugin" if outcome.code == integration.OK or still_plugin else "settings"

    def step_10(self):
        """The gate and briefing hooks in ~/.claude/settings.json: one per row of
        claude_config's hook table (the one list, shared with retire and `igorlmctl
        uninstall`), registered additively, once per exact command, backed up, staged via a
        tmp file. The briefing has no matcher, so it applies to every agent type. Plugin mode
        retires them instead; a refused or failed switch leaves the wiring at settings, and
        the loop below then keeps the settings.json wiring whole."""
        self.say("[10/11] Claude Code: gate + briefing hooks (FR-8, opt out with --no-hook)")
        settings = os.path.join(self.home, ".claude", "settings.json")
        hooks = claude_config.hook_table(self.repo)
        if self.wiring == "plugin":
            self.plugin_wiring()
        if self.wiring != "settings":
            return
        for hook in hooks:
            if not self.have_claude:
                self.todo(f"{hook.name} hook skipped (no Claude Code on this host)")
            elif self.flags.no_hook:
                self.todo(f"{hook.name} hook skipped (--no-hook)")
            elif claude_config.has_hook(settings, hook.event, hook.argv):
                self.ok(f"{hook.name} hook registered")
            elif self.act(f"register {hook.event}" + (f" {hook.matcher}" if hook.matcher else "")
                          + f" hook in {settings}"):
                self.register_hook(settings, hook)

    def register_hook(self, settings, hook):
        """One hook into settings.json (claude_config.ensure_hook). The file is copied aside
        once a run, before the run's first edit: that copy is the file as the user had it,
        and a copy per hook would only add four of a file this run had already edited."""
        if hostinstall.EXECUTABLE_BITS:
            try:
                script = hook.argv[-1]
                os.chmod(script, os.stat(script).st_mode | 0o111)
            except OSError as e:
                print(f"chmod: {e}", file=sys.stderr)
        backups = None if self.settings_copy else self.backups
        try:
            result = claude_config.ensure_hook(settings, backups, hook.event, hook.matcher,
                                               hook.argv, hook.timeout, hook.label)
        except (claude_config.ConfigError, OSError) as e:
            print(f"claude_config hooks-ensure: {e}", file=sys.stderr)
            self.bad(f"failed to update {settings}")
            return
        if result == "added -":
            if backups is not None:
                self.todo(f"could not back up {settings} — continued (the edit was staged)")
        elif result != "present":
            self.settings_copy = result[len("added "):]
            self.ok(f"backed up {os.path.basename(settings)} -> {self.settings_copy}")
        self.ok(f"{hook.name} registered (review with /hooks)")

    def step_11(self):
        """The doctrine block in ~/.claude/CLAUDE.md. The markers, the unmarked-copy
        signature and the classification are igorlm/claude_config.py's, shared with
        `igorlmctl update`'s doctrine warning."""
        self.say("[11/11] Claude Code: doctrine (FR-8, opt out with --no-doctrine)")
        doc = os.path.join(self.home, ".claude", "CLAUDE.md")
        source = os.path.join(self.repo, "docs", "claude-instructions.md")
        if self.wiring == "plugin":
            # Retired from CLAUDE.md in step 10; the plugin injects it at SessionStart.
            self.ok("doctrine delivered by the IgorLM plugin's SessionStart hook, not "
                    f"{doc} (Claude Code wiring: plugin)")
        elif not self.have_claude:
            self.todo("doctrine skipped (no Claude Code on this host)")
        elif self.flags.no_doctrine:
            self.todo("doctrine skipped (--no-doctrine)")
        elif not os.path.isfile(source):
            self.todo(f"doctrine source not present yet ({source}) — nothing to append")
        else:
            self.doctrine(doc, source)

    def doctrine(self, doc, source):
        """Write, refresh or leave the managed block, by the state of `doc`."""
        state = claude_config.doctrine_state(doc, source)
        if state == "unmanaged":
            # REFUSED, before any act(): an unmarked copy has no reliable end boundary, so it
            # is never rewritten, and appending the managed block beside it is exactly how
            # hosts ended up with the doctrine twice. Not a failure (exit code unchanged),
            # the same line under --check, and --force does not override it.
            self.todo(claude_config.doctrine_advice("unmanaged", doc))
        elif state in ("duplicate", "managed-current", "managed-stale"):
            if state == "duplicate":
                self.todo(claude_config.doctrine_advice("duplicate", doc))
            if claude_config.doctrine_block_current(doc, source):
                self.ok(f"doctrine present in {doc}")
            elif self.act(f"update the doctrine block in {doc} (source changed since it was "
                          "installed)"):
                self.backup_file(doc)
                try:
                    rest = claude_config.doctrine_unmarked(doc)
                    block = claude_config.doctrine_block(source)
                    claude_config.write_file(doc, rest + (b"\n" if rest else b"") + block)
                    self.ok("doctrine updated")
                except OSError as e:
                    self.bad(f"could not rewrite {doc} ({e})")
        elif self.flags.refresh:                               # absent | none
            self.todo(f"no IgorLM doctrine in {doc}: --refresh never appends it "
                      f"({INSTALLER_SHOWN} does)")
        elif self.act(f"append the doctrine block to {doc}"):
            try:
                os.makedirs(os.path.dirname(doc), exist_ok=True)
                block = claude_config.doctrine_block(source)
                blank = os.path.isfile(doc) and os.path.getsize(doc) > 0
                with open(doc, "ab") as f:
                    f.write((b"\n" if blank else b"") + block)
                self.ok("doctrine installed")
            except OSError as e:
                self.bad(f"could not write {doc} ({e})")

    def settings_switch(self):
        """--settings: the mode becomes settings only now, and only when steps 10-11 put both
        back (integration.py checks); until then the plugin keeps running the gates."""
        if not self.flags.settings:
            return
        from igorlm import integration
        outcome = integration.switch("settings", self.flags.check)
        if self.flags.check:
            self.todo("\n".join(outcome.lines))
        elif outcome.code == integration.OK:
            self.ok("\n".join(outcome.lines))
        else:
            for line in outcome.lines:
                self.bad(line)

    # ---- the end --------------------------------------------------------------------------
    def ctl(self):
        """The argument vector that runs this tree's igorlmctl, or None when it cannot be
        run here (the script is missing or not executable, or nothing runs it)."""
        return hostinstall.ctl_argv(self.repo)

    def igorlmctl(self, *args):
        """Print what the tree's igorlmctl says for `args`, indented; nothing when it cannot
        be run here."""
        argv = self.ctl()
        if argv is None:
            return False
        try:
            r = subprocess.run([*argv, *args], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                               stderr=subprocess.DEVNULL, text=True, encoding="utf-8",
                               errors="replace", timeout=CTL_TIMEOUT_S)
        except (OSError, subprocess.SubprocessError):
            return True
        for line in r.stdout.splitlines():
            self.say(f"    {line}")
        return True

    def closing(self):
        """The summary and the exit code."""
        f = self.flags
        self.say(RULE)
        daemon_half = not f.claude_only and not f.refresh
        # The LM Studio setup checklist (feature_lmstudio_setup_assistant FR-S7): read-only,
        # the same under --check and a full run. It prints what still wants attention and
        # where the fixes are; this installer never runs a fix itself. --check also keeps the
        # checklist's summary file unwritten (--no-write). Its exit code is informational.
        if daemon_half and os.environ.get("IGORLM_SKIP_SETUP_SUMMARY", "0") != "1" \
                and self.ctl() is not None:
            self.say("LM Studio setup (read-only — the fixes: igorlmctl setup, or Settings → "
                     "LM Studio)")
            self.igorlmctl("setup", "--summary", *(["--no-write"] if f.check else []))
        if f.check:
            self.say("[check] complete — nothing changed")
            if self.missing:
                self.say("  (hard prerequisites are missing — see the ✗ lines above)")
            if self.warnings:
                self.say("  (pre-existing install collision(s) detected — see the ⚠ lines "
                         "above; re-run with --force to replace them)")
            return 0
        if daemon_half:
            self.igorlmctl("status")
        # `missing` is set by bad() at any step (venv install failed, LM Studio never came up,
        # a model download failed, the daemon did not end up active, the settings.json patch
        # failed, ...), not just step 1 — a real run that hit one of those must never print
        # "done" and exit 0. Checked ahead of `warnings` (a step skipped pending --force is a
        # lesser condition than an outright failure) and on a DIFFERENT exit code so the two
        # are tellable apart from the shell.
        if self.missing:
            self.say("install FAILED — one or more steps did not complete (see the ✗ lines "
                     "above)")
            self.verdict(False)
            return 1
        if self.warnings:
            self.say("install finished WITH WARNINGS — some steps were skipped (see ⚠ above); "
                     "re-run with --force if that pre-existing install should be replaced")
            return 2
        if f.refresh:
            self.say(f"refreshed: every registration names {self.repo}")
        elif self.wiring == "plugin":
            self.say("done. Claude Code wiring: plugin. New sessions get the igorlm tools; the "
                     "IgorLM plugin brings the doctrine, the gate hooks and the subagent "
                     "briefing (install it: README, \"Install with the Claude Code plugin\").")
        elif self.register_by_hand:
            self.say("done, except one step that is yours: add the igorlm MCP server in Claude "
                     "Code (step 9 above). The doctrine, the gate hooks and the subagent "
                     "briefing are in place for new Claude Code sessions.")
        else:
            self.say("done. New Claude Code sessions get the igorlm tools, the doctrine, the "
                     "gate hooks and the subagent briefing automatically.")
        self.verdict(True)
        return 0

    def show_dashboard(self):
        """The install's last act for a person at a terminal: IgorLM's own page, opened the
        way its app entry opens it (igorlm.launch, which prints the address instead where
        there is no desktop). Seeing it is how they know it runs. Not from a script (no
        terminal), not when no service was started here, and IGORLM_NO_OPEN=1 opens nothing
        anywhere."""
        if (self.skip_services or self.flags.claude_only or self.flags.refresh
                or not hostterminal.interactive(sys.stdout)):
            return
        self.say(f"  Opening its dashboard in your browser now (later: the {hostinstall.ENTRY_NAME} "
                 "\"IgorLM\", or igorlmctl open).")
        try:
            subprocess.run([sys.executable, "-X", "utf8", "-m", "igorlm.launch"], cwd=self.repo,
                           stdin=subprocess.DEVNULL, timeout=CTL_TIMEOUT_S)
        except (OSError, subprocess.SubprocessError) as e:
            self.todo(f"the dashboard could not be opened ({e}): igorlmctl open")

    def verdict(self, worked):
        """The last lines a person reads: whether IgorLM is ready, each thing that did not
        work (the run's ✗ lines, in order) and what is left for them to do."""
        if not self.layered:
            return
        self.say()
        if worked:
            self.say(f"\033[{GOOD}m✔ IgorLM is installed and working.\033[0m")
            self.show_dashboard()
            if self.have_claude:
                self.yours.append("start a NEW Claude Code session (restart the editor): the "
                                  "tools are there as mcp__igorlm__*")
        else:
            self.say(f"\033[{WRONG}m✘ IgorLM is NOT ready yet.\033[0m What stands in the way:")
            for number, text in enumerate(self.failures, 1):
                self.say(f"   {number}. {text}")
            self.say("  See to that, then run the same command again: every part is safe to "
                     "run twice.")
        if self.yours and worked:
            self.say("  Yours to do:")
            for number, text in enumerate(self.yours, 1):
                self.say(f"   {number}. {text}")


# ---- which tree, and a release's first install ------------------------------------------------
def _inside(path, folder):
    """Whether `path` is `folder` or lies in it, as this system compares paths."""
    return os.path.normcase(path + os.sep).startswith(os.path.normcase(folder + os.sep))


def locate(here=HERE):
    """(kind, repo) for the tree at `here`. A checkout is its own root, as always. A release
    tree (RELEASE.json) asks igorlm/release/layout.py, the ONE place that decides the install
    kind and the root registrations name (feature_release_updates FR-11, FR-12): <app>/current
    when this tree is the current version (`here` is resolved THROUGH current, so it must not
    be the answer), else this tree itself (a download to adopt). Stop(1) for a tree that is
    neither clearly a checkout nor clearly a release."""
    if not os.path.isfile(os.path.join(here, "RELEASE.json")):
        return layout.GIT, here
    try:
        kind = layout.install_kind(here)
    except layout.LayoutError as e:
        print(f"refusing to install: igorlm.release.layout: {e}")
        raise Stop(1) from None
    return kind, (layout.stable_root(here) if kind == layout.RELEASE else here)


def refuse_plugin_directory(repo, home):
    """FR-11 (feature_claude_code_plugin): never from Claude Code's plugin directory. A
    marketplace clone there is replaced on every plugin update, which would wipe .venv and
    leave the units pointing at code that is gone. Checked before anything else, --check
    included. Both sides resolved: ~/.claude itself is often a link into a dotfiles checkout."""
    plugins = (os.path.realpath(os.path.join(home, ".claude", "plugins")),
               os.path.join(os.path.realpath(home), ".claude", "plugins"))
    if not any(_inside(repo, folder) for folder in plugins):
        return
    print(f"refusing to install from {repo}: it is inside ~/.claude/plugins/, which Claude "
          "Code replaces on every plugin update.")
    print("clone IgorLM to a stable path (for example: git clone <repo> ~/IgorLM), run "
          f"{INSTALLER_SHOWN} --plugin there, and add that clone as the plugin "
          "marketplace.")
    raise Stop(1)


def _pointer_root(home):
    """The tree the install pointer names ("" when there is none)."""
    return ctl_link.pointer_root(home)


def adopt(here, flags, argv, home):
    """A release tree that is not <app>/current: a downloaded release, adopted first (FR-14),
    or an installed version that is not the current one, which is never installed from.
    Returns None to go on with this tree (a dry run), else the exit code of the adopted
    tree's installer, which did the install."""
    try:
        app = layout.app_root()
    except layout.LayoutError:
        print("cannot find the IgorLM app directory (is IGORLM_APP_DIR an absolute path?)")
        raise Stop(1) from None
    current = os.path.join(app, layout.CURRENT)
    if _inside(here, os.path.realpath(app)):
        print(f"refusing to install from {here}: it is an installed IgorLM version, but not "
              f"the current version ({current}). Run igorlmctl update or igorlmctl rollback "
              "instead.")
        raise Stop(1)
    # A host that already runs IgorLM from elsewhere (a git checkout) moves with `igorlmctl
    # migrate --to-release`, which retires that install's hooks; adopting beside it would run
    # every gate twice. The pointer names that install while its tree exists.
    other = _pointer_root(home)
    if other and os.path.isdir(other) and other not in (
            current, os.path.join(os.path.realpath(app), layout.CURRENT)):
        print(f"refusing to install from {here}: this host already runs IgorLM from {other}. "
              "Move it with: igorlmctl migrate --to-release (it installs the channel's release "
              f"and retires {other}'s registrations)")
        raise Stop(1)
    info = release_tree.read_info(here)
    version = info.version if info else "<version>"
    launcher = launchers.script(os.path.join(current, INSTALLER))
    if flags.check:
        print(f"[check] would adopt {here} into {os.path.join(app, layout.VERSIONS, version)} "
              f"(copy it, build its venv from requirements.lock, point {current} at it), then "
              f"run {launcher} {' '.join(argv)}")
        print(f"[check] the dry run below is from this folder; after adoption every path "
              f"names {current}")
        return None
    if flags.refresh:
        print("--refresh re-registers an installed release; this folder is not installed yet: "
              f"run {INSTALLER_SHOWN}")
        raise Stop(1)
    print(f"── IgorLM first install: adopting {here} into {app} ──", flush=True)
    from igorlm.release import __main__ as release_cli
    if release_cli.main(["adopt", here]) != 0:
        print(f"install FAILED — {here} was not adopted (see above); nothing is registered")
        raise Stop(1)
    sys.stdout.flush()
    started = launchers.script_argv(os.path.join(current, INSTALLER))
    if started is None:
        print(f"install FAILED — {launcher} cannot be started; nothing is registered")
        raise Stop(1)
    return subprocess.run([*started, *argv]).returncode


def run(argv, here=HERE):
    """The installer for the tree at `here` with the command line `argv`; the exit code."""
    home = hostinstall.home()
    kind, repo = locate(here)
    flags, stop = parse_flags(argv)
    if stop:
        print(stop[1])
        return stop[0]
    if flags.plugin and flags.settings:
        print("--plugin and --settings ask for opposite wirings: pick one")
        return 1
    if flags.refresh and (flags.plugin or flags.settings or flags.claude_only):
        print("--refresh re-registers the current wiring: it takes no --plugin, --settings or "
              "--claude-only")
        return 1
    refuse_plugin_directory(repo, home)
    if kind == layout.RELEASE and repo == here:
        done = adopt(here, flags, argv, home)
        if done is not None:
            return done
    return Installer(repo, flags, kind).run()


def _terminated(_signal, _frame):
    raise Stop(TERMINATED)


def utf8_output():
    """Write UTF-8 whatever the console's code page says (the lines hold ✓, → and ✗), and
    make the console draw the colours."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
    hostinstall.enable_ansi()


def main(argv=None):
    """`python -m igorlm.installer [flags]`, which install.sh and install.cmd start."""
    utf8_output()
    signal.signal(signal.SIGTERM, _terminated)
    try:
        return run(sys.argv[1:] if argv is None else argv)
    except Stop as stop:
        return stop.code
    except KeyboardInterrupt:
        return INTERRUPTED


if __name__ == "__main__":
    from igorlm.hostos import terminal as hostterminal
    hostterminal.utf8_streams()
    sys.exit(main())
