"""launch — the ONE statement of how Claude Code starts each IgorLM hook, on Linux and on
Windows: what `~/.claude/settings.json` registers, and what the plugin's hooks.json says.

A hook is a Python script in this directory. How Claude Code can start one differs by system,
and the difference is the host layer's (igorlm.hostos.shell.script_argv); this module turns
it into the hook entry, so the installer, the plugin entry and every test that starts a hook
use the same command. igorlm/claude_config.py, which writes and reads settings.json, takes
all of it from here: argv() for what a hook is registered as, fields() for how an argument
vector is spelled in an entry, entry_argv() to read one back, and same() to tell whether an
entry is one of ours.

settings.json (the installer writes it per machine, so it can say what this machine needs):

    Linux    {"command": "<checkout>/igorlm/gates/bash_gate.py"}
             Shell form, the registered commands since 2026-08: Claude Code runs `sh -c`, and
             the script's `#!` line starts python3. The Read gate keeps the path registered
             since 2026-08-20, read_gate.sh (a shim that runs read_gate.py and exits 0), so
             no settings migration is needed.
    Windows  {"command": "python", "args": ["<checkout>\\igorlm\\gates\\bash_gate.py"]}
             Exec form: Claude Code starts python.exe itself, with no shell. Windows starts no
             script by its path, and shell form would start Git Bash first (50 ms measured,
             before Python's own 30) or PowerShell where there is no Git Bash (180 ms). The
             Read gate is read_gate.py like the others: no bash is involved, and the script
             keeps the shim's promise (exit 0, whatever happens) itself.

hooks.json (one static file inside the plugin, the same on every machine, so it cannot name
this machine's interpreter): shell form, a command that picks it,

    py=python3; [ "$OS" = Windows_NT ] && py=python; "$py" "${CLAUDE_PLUGIN_ROOT}/scripts/igorlm_hook.py" read

Exec form is not possible there: its `command` must be one real executable on PATH, and no
name is Python on both systems (Ubuntu has `python3` and no `python`; Windows has `python`,
and its `python3` is the Store's stub wherever it exists). Claude Code runs shell form in
`sh -c` on Linux and in Git Bash on Windows, and both read this line; %OS% is Windows_NT in
every Windows process and unset elsewhere. It is the one OS test outside igorlm/hostos: it
runs before any Python does. `"onFailure": "continue"` goes with it (PLUGIN_ON_FAILURE):
where Claude Code finds no Git Bash it runs shell form in PowerShell, which cannot read the
line, and without that field a failed PreToolUse hook there BLOCKS the tool.

The shell gate is registered twice, once per shell tool of Claude Code: "bash"
(bash_gate.py, matcher `Bash`) and "powershell" (powershell_gate.py, matcher `PowerShell`,
the tool Windows sessions run most commands through). It is one gate: powershell_gate.py
starts bash_gate's rules, and the hook input's tool_name picks the parser. Two scripts,
because a hook is identified by what it starts: the second row reaches a machine that
installed before it existed through the installer's ordinary "ensure" step, and nothing
registered earlier has to be rewritten. The PowerShell row is registered on Linux too, where
it costs nothing until that tool is switched on (CLAUDE_CODE_USE_POWERSHELL_TOOL=1).

Stdlib only; importing it loads `os` and the host layer's shell facts.
"""
import os

from igorlm.hostos import shell

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
# Hook name (the plugin contract's argv[1]) -> its script in this directory.
GATES = {"read": "read_gate.py", "bash": "bash_gate.py", "powershell": "powershell_gate.py",
         "clew": "clew_gate.py", "subagent": "subagent_brief.py"}
# The shell shims registered where a script starts by its path (see the module docstring).
SHIMS = {"read": "read_gate.sh"}
PLUGIN_LAUNCHER = "${CLAUDE_PLUGIN_ROOT}/scripts/igorlm_hook.py"
# What every hooks.json command starts with; the hook's name follows it.
PLUGIN_COMMAND = ('py=python3; [ "$OS" = Windows_NT ] && py=python; "$py" "'
                  + PLUGIN_LAUNCHER + '" ')
PLUGIN_ON_FAILURE = "continue"


def gates_dir(root=REPO):
    """The hooks' directory in the checkout at `root`."""
    return os.path.join(root, "igorlm", "gates")


def script(gate, root=REPO):
    """The Python script of hook `gate` ("read", "bash", "powershell", "clew", "subagent")."""
    return os.path.join(gates_dir(root), GATES[gate])


def argv(gate, root=REPO):
    """The argument vector that starts hook `gate` as settings.json registers it on this
    system: argv[0] is the hook's `command`, argv[1:] its `args`."""
    started = shell.script_argv(script(gate, root))
    if gate in SHIMS and len(started) == 1:          # started by its path: the registered shim
        return [os.path.join(gates_dir(root), SHIMS[gate])]
    return started


def fields(argv):
    """The `command` (and, in exec form, `args`) fields of a settings.json hook entry that
    starts the argument vector `argv`: one element is shell form (no `args` key), more are
    exec form."""
    command, *args = argv
    return {"command": command, "args": args} if args else {"command": command}


def settings_fields(gate, root=REPO):
    """The `command` (and, in exec form, `args`) fields of hook `gate`'s settings.json entry
    on this system: no `args` key means shell form."""
    return fields(argv(gate, root))


def entry_argv(entry):
    """The argument vector the settings.json hook entry `entry` starts: its `command`, then
    its `args` (fields() read back). None for anything else: no text `command`, or `args`
    that are not a list of text."""
    command = entry.get("command") if isinstance(entry, dict) else None
    args = entry.get("args", []) if isinstance(entry, dict) else None
    if type(command) is not str or not isinstance(args, list):
        return None
    if any(type(arg) is not str for arg in args):
        return None
    return [command, *args]


def same(a, b):
    """Whether the argument vectors `a` and `b` start the same thing: equal, element by
    element, as this system compares file names (os.path.normcase: exactly on Linux; letter
    case and the two separators aside on Windows, where `c:/igorlm/gates/x.py` is the file
    `C:\\IgorLM\\gates\\x.py`). It is how "is this hook ours" is asked, so a checkout
    reached under another spelling finds the hook it registered instead of adding a second."""
    return [os.path.normcase(x) for x in a] == [os.path.normcase(x) for x in b]


def plugin_command(hook):
    """The shell-form `command` of the plugin's hooks.json entry for `hook` (a GATES name or
    "session-start"): the same text on every system."""
    return PLUGIN_COMMAND + hook


def silence_stdout():
    """Point stdout at the null device, so the interpreter's exit flush of output the reader
    never took cannot turn the exit status non-zero (120). For a hook whose own exit status
    is its promise; raises nothing."""
    import sys
    try:
        null = os.open(os.devnull, os.O_WRONLY)
        try:
            os.dup2(null, sys.stdout.fileno())
        finally:
            os.close(null)
    except Exception:
        pass
