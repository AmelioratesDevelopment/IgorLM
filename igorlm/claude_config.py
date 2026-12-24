"""claude_config — the ONE way IgorLM reads and edits Claude Code's own files.

Two files in ~/.claude belong to Claude Code and to everything else the operator runs, and
IgorLM puts something of its own into each:

    settings.json   five hooks: the Read gate, the shell gate once for the Bash tool and
                    once for the PowerShell tool, the clew gate and the SubagentStart briefing
    CLAUDE.md       the doctrine, as one managed block between two marker lines

A real settings.json measured 132 KB, and a CLAUDE.md holds the operator's own instructions,
so every edit here is:

    additive     only our hook group is appended; nothing else is reordered, and a number
                 someone else wrote is written back with the very digits it had
    idempotent   a hook is identified by what it starts (its command and arguments);
                 present means no edit
    backed up    ensure_hook copies the file aside (backup) before its one edit
    atomic       the new content goes to a unique tmp file beside the target, is flushed to
                 disk, and replaces the target in one step (igorlm.hostos.files.replace); a
                 failure removes the tmp file and leaves the target as it was. A symlink is
                 edited at its target, so the link survives, and the file keeps its mode
    precise      remove_hook drops only entries whose command is ours, and prunes only the
                 groups (and the event) it emptied
    refusing     a settings.json that is not a JSON object is never rewritten; a doctrine
                 copy outside the markers has no reliable end, so it is never rewritten
                 either: the operator is told how to remove it

Who uses it. igorlm/integration.py imports it (the wiring mode, retire, doctor), and so does
the installer (igorlm/installer.py); igorlmctl (igorlm/ctl.py) reaches it through
integration. install.sh and bin/igorlmctl (and their .cmd twins on Windows) are thin
launchers that start those two Python programs. lib/hooks.sh and lib/doctrine.sh are what remains for a shell caller: they
hold no logic of their own and run this file's CLI, so the rules are the same wherever they
are applied, and nothing here needs bash or jq.

The hook command. HOOKS is the one list of the hooks: which event and matcher each gate of
igorlm/gates/launch.py answers, and how it is labelled. HOW a gate is started and registered
is that module's alone: launch.argv() gives the argument vector for this system (the
script's own path on Linux; `python` and the script on Windows, where Claude Code then starts
python.exe itself, with no shell in between), launch.fields() spells it as an entry's
`command` and `args`, and a registered hook is ours when launch.same() says the vector its
entry starts is that one. No code here builds a command or decides what one looks like.

For the bash callers a vector is one text field, its elements joined by a tab (COMMAND_TAB):
a bare path on Linux, exactly the text hooks_table has always printed. No file name holds a
tab on Windows, and one in a Linux checkout path could never work as a hook.

The doctrine is recognised two ways:
    managed    between BEGIN_MARK and END_MARK, written by the installer, safe to rewrite
    unmarked   a hand-pasted copy, found by its heading OUTSIDE the markers, never rewritten
A line ends at "\\n"; a "\\r" before it belongs to the line ending, so a CLAUDE.md saved with
Windows line endings holds the same block as one saved with Unix ones.

CLI, for the two bash libraries (`python3 igorlm/claude_config.py ...`, or `-m
igorlm.claude_config`). Output is bytes with "\\n" line ends on both systems, so a shell
reads the same text everywhere:
    hooks-table ROOT                       one "event|matcher|command|name|label|timeout" each
                                           (COMMAND below is that command field)
    hooks-has FILE EVENT COMMAND           exit 0 when registered, 1 when not
    hooks-backup FILE DIR                  prints the copy's path (nothing: no FILE to copy)
    hooks-ensure FILE BACKUP_DIR EVENT MATCHER COMMAND TIMEOUT LABEL
                                           prints "present" or "added <backup path | ->"
    hooks-remove FILE EVENT COMMAND        prints "absent" or "removed"
    doctrine-block SRC | doctrine-marked DOC | doctrine-unmarked DOC
    doctrine-block-current DOC SRC         exit 0 when DOC's block is SRC's, 1 when not
    doctrine-state DOC SRC                 prints one of DOCTRINE_STATES
    doctrine-advice STATE DOC              prints the remediation; exit 1, silent, when none
Exit codes: 0 done (or "yes"), 1 failed (or "no"), 2 usage.

Stdlib only, and it parses as Python 3.11: it runs on the system Python.
"""
import os
import sys

if __name__ == "__main__" and not __package__:
    # Started by its path (the bash libraries): this file's own directory is then first on
    # sys.path. The checkout goes after the stdlib instead, never ahead of it (the gates' rule).
    _here = os.path.dirname(os.path.realpath(__file__))
    if sys.path and os.path.realpath(sys.path[0]) == _here:
        del sys.path[0]
    sys.path.append(os.path.dirname(_here))

import contextlib      # noqa: E402
import json            # noqa: E402
import random          # noqa: E402
import re              # noqa: E402
import shutil          # noqa: E402
import stat            # noqa: E402
import tempfile        # noqa: E402
import time            # noqa: E402
from typing import NamedTuple     # noqa: E402

from igorlm.gates import launch                   # noqa: E402
from igorlm.hostos import files as hostfiles      # noqa: E402

OK, FAILED, USAGE = 0, 1, 2
BOM = b"\xef\xbb\xbf"
BACKUP_SUFFIX = ".bak"
BACKUP_STAMP = "%Y%m%d-%H%M%S"
_BACKUP_ALPHABET = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
_BACKUP_TRIES = 100
_TABLE_SEPARATOR = "|"
COMMAND_TAB = "\t"           # joins a hook's argument vector into the one field bash reads

# The marker text is load-bearing: every installed host already carries it. Never change it.
# lib/doctrine.sh spells both out again for the bash callers that grep for them;
# tests/test_claude_config.py pins the two spellings equal.
BEGIN_MARK = ("<!-- IGORLM:BEGIN (managed by install.sh — do not hand-edit between these "
              "markers) -->")
END_MARK = "<!-- IGORLM:END -->"
_BEGIN, _END = BEGIN_MARK.encode("utf-8"), END_MARK.encode("utf-8")
# A heading line (any level, any letter case) naming the doctrine. A hand-pasted copy may
# spell the name in another case than the source does. Headings only, so the phrase in
# running prose is no match.
_SIGNATURE = re.compile(rb"#{1,6}[ \t\r\f\v]+prefer igorlm for token-heavy work", re.I)
MANAGED_STATES = ("managed-current", "managed-stale")
UNSAFE_STATES = ("unmanaged", "duplicate")       # a copy outside the markers: never rewritten
DOCTRINE_STATES = ("absent", "none") + UNSAFE_STATES + MANAGED_STATES
_HEADING = '"Prefer IgorLM for token-heavy work"'
_ADVICE = {
    "unmanaged": "doctrine unmanaged: {doc} has an unmarked {heading} section, and install "
                 "will not add a second copy beside it — back up {doc}, delete that old "
                 "section by hand, then re-run: igorlmctl install",
    "duplicate": "doctrine duplicate: {doc} has the managed block AND an unmarked {heading} "
                 "copy outside the IGORLM markers — back up {doc}, delete the unmarked copy "
                 "by hand (keep the marked block), then run: igorlmctl install",
    "managed-stale": "doctrine stale: the managed block in {doc} is older than this "
                     "checkout's docs/claude-instructions.md — refresh it with: igorlmctl "
                     "install",
}


class ConfigError(Exception):
    """A file of Claude Code's is not in a shape this module edits; the message says how.
    Nothing was written."""


class Hook(NamedTuple):
    """One hook as it is registered for a checkout: `argv` is what its settings.json entry
    starts on this system (launch.argv: the entry's `command`, then its `args`)."""
    event: str
    matcher: str
    argv: tuple[str, ...]
    name: str
    label: str
    timeout: int


class _Spec(NamedTuple):
    """One row of HOOKS. `gate` is the hook's name in igorlm/gates/launch.py (GATES), which
    says what script it is and how it is started."""
    event: str
    matcher: str          # "" applies to everything (every agent type)
    gate: str
    name: str
    label: str
    timeout: int


# The ONE list of the hooks IgorLM wires into Claude Code: the installer's step 10 registers
# it, retire (igorlm/integration.py) and `igorlmctl uninstall` remove it, and
# tests/test_plugin_package.py T-15 pins the plugin's claude-plugin/hooks/hooks.json to it. The
# clew gate (feature_offset_gaps_round2 FR-3.3) sends a direct clew dossier in an indexed repo
# to clew_digest; <state>/gates.off brakes every gate. The PowerShell row is the Bash gate for
# Claude Code's other shell tool (igorlm/gates/launch.py says why it is a row of its own): a
# machine that installed before the row existed gets it from the same idempotent "ensure" as
# any hook, since no entry starts its command yet, and its Bash entry is left exactly as it
# is. A matcher never holds a "|": table_lines() separates its fields with one.
HOOKS = (
    _Spec("PreToolUse", "Read", "read", "Read gate", "igorlm read gate", 10),
    _Spec("PreToolUse", "Bash", "bash", "Bash gate", "igorlm bash gate", 10),
    _Spec("PreToolUse", "PowerShell", "powershell", "PowerShell gate", "igorlm powershell gate",
          10),
    _Spec("PreToolUse", "mcp__(plugin_clew_)?clew__dossier", "clew", "Clew gate",
          "igorlm clew gate", 10),
    _Spec("SubagentStart", "", "subagent", "SubagentStart briefing",
          "igorlm subagent briefing", 5),
)


# ---- files -----------------------------------------------------------------------------------
# Where an editor keeps the Claude Code extension under the user's home, and where the
# extension keeps its own copy of the `claude` program (measured 2026-12-23 with the VS Code
# extension 2.1.353 and 2.1.357 on Windows: resources\\native-binary\\claude.exe, which
# answers `--version` and `mcp get` as the command-line install does).
EXTENSION_ROOTS = (".vscode", ".vscode-insiders", ".vscode-server", ".cursor", ".windsurf")
EXTENSION_GLOB = os.path.join("extensions", "anthropic.claude-code-*")
BUNDLED_PROGRAM = ("resources", "native-binary")
CLAUDE = "claude"


def _version_key(folder):
    """The numbers in an extension folder's name, to order versions (2.1.100 after 2.1.99)."""
    return [int(n) for n in re.findall(r"\d+", os.path.basename(folder))]


def claude_extensions(home):
    """The folders of the Claude Code editor extensions under `home`, newest version first
    within each editor, editors in EXTENSION_ROOTS order."""
    import glob
    found = []
    for root in EXTENSION_ROOTS:
        found += sorted(glob.glob(os.path.join(home, root, EXTENSION_GLOB)),
                        key=_version_key, reverse=True)
    return found


def bundled_claude(extension):
    """The `claude` program an editor extension ships, or None when it ships none this
    system can start."""
    from igorlm.hostos import tools as hosttools
    return hosttools.program(os.path.join(extension, *BUNDLED_PROGRAM), CLAUDE)


def claude_program(home, env=None):
    """The `claude` program to ask and to register with: the one on PATH, else the copy the
    newest Claude Code editor extension under `home` ships, else None. Where Claude Code is
    installed as an extension only there is no `claude` on PATH, and the installer could not
    register IgorLM's server (found on the first real Windows install, 2026-12-20: the user
    was left to add it by hand through /mcp). The extension's own program is the same
    command and writes the same configuration."""
    from igorlm.hostos import tools as hosttools
    on_path = hosttools.on_path(CLAUDE, env)
    if on_path:
        return on_path
    for extension in claude_extensions(home):
        bundled = bundled_claude(extension)
        if bundled:
            return bundled
    return None


def mcp_registered(home, name, url):
    """Whether <home>/.claude.json (where Claude Code keeps user-scope MCP servers) names the
    server `name` at `url`. Read only: that file is Claude Code's own and nothing here writes
    it. It answers where there is no `claude` command to ask (Claude Code as an editor
    extension only). False when the file cannot be read or says nothing of the kind."""
    try:
        with open(os.path.join(home, ".claude.json"), encoding="utf-8") as f:
            server = json.load(f)["mcpServers"][name]
        return server.get("url") == url
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return False


def _default_mode():
    """The permission bits a new file gets from this process's umask."""
    mask = os.umask(0)
    os.umask(mask)
    return 0o666 & ~mask


def write_file(path, data):
    """Make `data` (bytes) the whole content of `path`, atomically: a unique tmp file beside
    the target, flushed to disk, then one replace. A symlink is written at its target. The
    target keeps its permission bits (a new file gets the umask's). OSError when it cannot
    be done; the tmp file is then gone and `path` is as it was."""
    target = os.path.realpath(path)
    try:
        mode = stat.S_IMODE(os.stat(target).st_mode)
    except FileNotFoundError:
        mode = _default_mode()
    fd, tmp = tempfile.mkstemp(prefix=os.path.basename(target) + ".", suffix=".tmp",
                               dir=os.path.dirname(target) or ".")
    try:
        with os.fdopen(fd, "wb") as f:
            hostfiles.private(f.fileno(), mode)
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        hostfiles.replace(tmp, target)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp)
        raise


def backup(path, dest):
    """Copy `path` to a NEW `dest`/<name>.<timestamp>.<random>.bak (mode and times kept) and
    return that path; "" when there is no file to copy. Unique names, because the installer
    backs up as often as three times in one second: the first copy must stay the
    pre-install file. OSError when the copy could not be made (nothing is left behind)."""
    if not os.path.isfile(path):
        return ""
    os.makedirs(dest, exist_ok=True)
    stem = f"{os.path.basename(path)}.{time.strftime(BACKUP_STAMP)}."
    for _ in range(_BACKUP_TRIES):
        copy = os.path.join(dest, stem + "".join(random.choices(_BACKUP_ALPHABET, k=6))
                            + BACKUP_SUFFIX)
        try:
            os.close(os.open(copy, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600))
        except FileExistsError:
            continue
        try:
            shutil.copy2(path, copy)
        except BaseException:
            with contextlib.suppress(OSError):
                os.unlink(copy)
            raise
        return copy
    raise FileExistsError(f"no free backup name for {path} in {dest}")


def _read(path):
    """The bytes of `path`; b"" when it cannot be read."""
    try:
        with open(path, "rb") as f:
            return f.read()
    except OSError:
        return b""


# ---- settings.json as JSON -------------------------------------------------------------------
class _Number(str):
    """A JSON number someone else wrote, kept as its text: 1.10 goes back as 1.10, and a
    number no float can hold goes back as it came."""


def _no_constant(name):
    raise ValueError(f"{name} is not JSON")


_LONE_SURROGATE = re.compile("[\ud800-\udfff]")


def _string(text):
    """`text` as a JSON string, non-ASCII characters as themselves (jq's own output). A lone
    surrogate, which no UTF-8 file can hold, stays the escape it was read from."""
    return _LONE_SURROGATE.sub(lambda m: f"\\u{ord(m.group()):04x}",
                               json.dumps(text, ensure_ascii=False))


def _dump(value, depth=0):
    """`value` as JSON text indented by two spaces, as `jq .` and Claude Code write it."""
    pad = "  " * depth
    if isinstance(value, _Number):
        return str(value)
    if isinstance(value, str):
        return _string(value)
    if isinstance(value, dict):
        if not value:
            return "{}"
        rows = (f"{pad}  {_string(key)}: {_dump(item, depth + 1)}" for key, item in value.items())
        return "{\n" + ",\n".join(rows) + f"\n{pad}}}"
    if isinstance(value, list):
        if not value:
            return "[]"
        rows = (f"{pad}  {_dump(item, depth + 1)}" for item in value)
        return "[\n" + ",\n".join(rows) + f"\n{pad}]"
    return json.dumps(value)                   # true, false, null, a number of our own


def load_settings(path):
    """(the JSON value in the settings file `path`, whether the file starts with a byte-order
    mark). Numbers come back as _Number, which holds their text. A file that holds nothing
    but white space reads as {}: nothing is configured in it yet. FileNotFoundError when
    there is no file; ConfigError when it cannot be read or is not JSON (NaN and Infinity
    are not)."""
    try:
        with open(path, "rb") as f:
            raw = f.read()
    except FileNotFoundError:
        raise
    except OSError as e:
        raise ConfigError(f"{path} is not readable JSON ({e})") from None
    marked = raw.startswith(BOM)
    try:
        text = raw[len(BOM):].decode("utf-8") if marked else raw.decode("utf-8")
        if not text.strip():
            return {}, marked
        return json.loads(text, parse_int=_Number, parse_float=_Number,
                          parse_constant=_no_constant), marked
    except (ValueError, RecursionError) as e:
        raise ConfigError(f"{path} is not readable JSON ({e})") from None


def _save_settings(path, data, marked):
    """Write the JSON value `data` to the settings file `path` (write_file's rules), with the
    byte-order mark it had. ConfigError when it is nested too deep to write."""
    try:
        text = _dump(data) + "\n"
    except RecursionError:
        raise ConfigError(f"{path} is nested too deep to rewrite") from None
    write_file(path, (BOM if marked else b"") + text.encode("utf-8"))


# ---- hooks -----------------------------------------------------------------------------------
def hook_table(root):
    """The hooks IgorLM wires into Claude Code for the checkout at `root`, as Hook rows whose
    `argv` is what this system registers (igorlm/gates/launch.py's argv)."""
    return [Hook(spec.event, spec.matcher, tuple(launch.argv(spec.gate, root)), spec.name,
                 spec.label, spec.timeout) for spec in HOOKS]


def command_text(argv):
    """The argument vector `argv` as the one text field the bash callers carry: its elements
    joined by COMMAND_TAB. ConfigError for a vector that cannot be carried so (an element
    holds the tab, the table's separator or a line break)."""
    for element in argv:
        if any(mark in element for mark in (COMMAND_TAB, _TABLE_SEPARATOR, "\n")):
            raise ConfigError(f"the hook command {list(argv)!r} cannot be listed: {element!r} "
                              f"holds a tab, a {_TABLE_SEPARATOR!r} or a line break")
    return COMMAND_TAB.join(argv)


def command_argv(text):
    """command_text() read back: the argument vector the text field `text` stands for."""
    return tuple(text.split(COMMAND_TAB))


def table_lines(root):
    """hook_table(root) as "event|matcher|command|name|label|timeout" lines, the form the bash
    callers read; the command field is command_text(). ConfigError for a root whose commands
    cannot be carried in it."""
    return [_TABLE_SEPARATOR.join((hook.event, hook.matcher, command_text(hook.argv), hook.name,
                                   hook.label, str(hook.timeout)))
            for hook in hook_table(root)]


def _runs(entry, argv):
    """Whether the hook entry `entry` of a settings.json starts `argv`."""
    found = launch.entry_argv(entry)
    return found is not None and launch.same(found, argv)


def _entries(group):
    """The hook entries of one group of a settings.json event ([] for any other shape)."""
    entries = group.get("hooks") if isinstance(group, dict) else None
    return entries if isinstance(entries, list) else []


def hook_registered(data, event, argv):
    """Whether any `event` group of the parsed settings `data` starts `argv`."""
    hooks = data.get("hooks") if isinstance(data, dict) else None
    groups = hooks.get(event) if isinstance(hooks, dict) else None
    if not isinstance(groups, list):
        return False
    return any(_runs(entry, argv) for group in groups for entry in _entries(group))


def _vector(argv):
    """`argv` as a tuple, for the functions below. TypeError for a bare string (a hook is
    named by its argument vector) or an empty vector."""
    if isinstance(argv, str) or not argv or any(type(x) is not str for x in argv):
        raise TypeError(f"a hook's argument vector is a non-empty sequence of text, not {argv!r}")
    return tuple(argv)


def has_hook(path, event, argv):
    """True when any `event` group in the settings file `path` starts `argv`; False also
    when there is no file or it is not JSON."""
    argv = _vector(argv)
    try:
        return hook_registered(load_settings(path)[0], event, argv)
    except (OSError, ConfigError):
        return False


def _with_hook(path, data, event, matcher, argv, timeout, label):
    """Append one group starting `argv` to `event` in the parsed settings `data`. An empty
    `matcher` leaves the key out, so the hook applies to everything (all agents).
    ConfigError when `data` has no place for it."""
    if not isinstance(data, dict):
        raise ConfigError(f"{path} does not hold a JSON object")
    hooks = data.get("hooks")
    if hooks is None:
        hooks = data["hooks"] = {}
    if not isinstance(hooks, dict):
        raise ConfigError(f'"hooks" in {path} is not a JSON object')
    groups = hooks.get(event)
    if groups is None or groups is False:
        groups = hooks[event] = []
    if not isinstance(groups, list):
        raise ConfigError(f'"hooks"."{event}" in {path} is not a JSON array')
    group = {} if matcher == "" else {"matcher": matcher}
    group["hooks"] = [{"type": "command", **launch.fields(argv), "timeout": timeout,
                       "statusMessage": label}]
    groups.append(group)


def ensure_hook(path, backups, event, matcher, argv, timeout, label):
    """Register the hook unless the settings file `path` already starts `argv` for `event`.
    Creates `path` ({}) and its directory when absent, backs it up into `backups`, then adds.
    Returns "present", or "added <backup path>" ("added -" when no backup could be taken:
    the edit is atomic all the same). `backups` None takes no copy, for a caller that holds
    one from before its first edit: a run that adds five hooks keeps one copy, the file as
    it was before the run, not five. ConfigError or OSError when the edit failed; `path` is
    then unchanged."""
    argv = _vector(argv)
    try:
        data, marked = load_settings(path)
    except FileNotFoundError:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "wb") as f:
            f.write(b"{}\n")
        data, marked = {}, False
    if hook_registered(data, event, argv):
        return "present"
    _with_hook(path, data, event, matcher, argv, timeout, label)
    copy = ""
    if backups is not None:
        with contextlib.suppress(OSError):
            copy = backup(path, backups)
    _save_settings(path, data, marked)
    return f"added {copy or '-'}"


def remove_hook(path, event, argv):
    """Drop every `event` hook in the settings file `path` that starts `argv`. A group left
    with no hooks is dropped, and `event` itself when it is left empty; groups that never
    started `argv` are not touched. Returns "absent" (no edit) or "removed". ConfigError or
    OSError when the edit failed; `path` is then unchanged."""
    argv = _vector(argv)
    try:
        data, marked = load_settings(path)
    except (OSError, ConfigError):
        return "absent"
    if not hook_registered(data, event, argv):
        return "absent"
    kept = []
    for group in data["hooks"][event]:
        entries = _entries(group)
        if any(_runs(entry, argv) for entry in entries):
            rest = [entry for entry in entries if not _runs(entry, argv)]
            if not rest:
                continue
            group["hooks"] = rest
        kept.append(group)
    if kept:
        data["hooks"][event] = kept
    else:
        del data["hooks"][event]
    _save_settings(path, data, marked)
    return "removed"


# ---- the doctrine ----------------------------------------------------------------------------
def _lines(data):
    """`data` as (text, raw) per line: `text` without its line ending ("\\n", or "\\r\\n"),
    `raw` with it. A last line with no ending is a line too."""
    rows = data.split(b"\n")
    last = rows.pop()
    lines = [(row[:-1] if row.endswith(b"\r") else row, row + b"\n") for row in rows]
    if last:
        lines.append((last[:-1] if last.endswith(b"\r") else last, last))
    return lines


def doctrine_block(src):
    """The managed block exactly as the installer writes it: BEGIN_MARK, the bytes of the
    doctrine source `src`, END_MARK. OSError when `src` cannot be read."""
    with open(src, "rb") as f:
        return _BEGIN + b"\n" + f.read() + _END + b"\n"


def _marked(data):
    """The text of the managed block(s) in `data`, markers included, one "\\n" per line."""
    out, inside = [], False
    for text, _raw in _lines(data):
        inside = inside or text == _BEGIN
        if inside:
            out.append(text + b"\n")
        inside = inside and text != _END
    return b"".join(out)


def _unmarked(data):
    """`data` without its managed block(s). Every kept line keeps its own ending; a last
    line that had none gets "\\n". A BEGIN_MARK with no END_MARK takes all that follows."""
    out, skip = [], False
    for text, raw in _lines(data):
        skip = skip or text == _BEGIN
        if not skip:
            out.append(raw if raw.endswith(b"\n") else raw + b"\n")
        skip = skip and text != _END
    return b"".join(out)


def doctrine_marked(doc):
    """The managed block(s) in the file `doc`, markers included. OSError."""
    with open(doc, "rb") as f:
        return _marked(f.read())


def doctrine_unmarked(doc):
    """The file `doc` with its managed block(s) removed. OSError."""
    with open(doc, "rb") as f:
        return _unmarked(f.read())


def _block_current(data, src):
    """Whether the managed block in `data` is exactly `src`'s (line endings and the blank
    lines after it aside). A `src` that cannot be read counts as empty."""
    block = (_BEGIN + b"\n" + _read(src) + _END + b"\n").replace(b"\r\n", b"\n")
    return _marked(data).rstrip(b"\n") == block.rstrip(b"\n")


def doctrine_block_current(doc, src):
    """True when the managed block in the file `doc` is exactly the source `src`'s."""
    return _block_current(_read(doc), src)


def doctrine_state(doc, src):
    """Exactly one of DOCTRINE_STATES for the file `doc` against the doctrine source `src`:
        absent           `doc` does not exist
        none             `doc` holds no doctrine
        unmanaged        an unmarked copy only (install refuses to append beside it)
        managed-current  the managed block, identical to `src`
        managed-stale    the managed block, older than `src`
        duplicate        the managed block AND an unmarked copy outside it"""
    if not os.path.isfile(doc):
        return "absent"
    data = _read(doc)
    loose = any(_SIGNATURE.match(text) for text, _raw in _lines(_unmarked(data)))
    if _BEGIN not in data:
        return "unmanaged" if loose else "none"
    if loose:
        return "duplicate"
    return "managed-current" if _block_current(data, src) else "managed-stale"


def doctrine_advice(state, doc):
    """The one-line remediation for a `state` that needs the operator; "" for one that does
    not."""
    template = _ADVICE.get(state)
    return template.format(doc=doc, heading=_HEADING) if template else ""


def doctrine_stripped(doc):
    """The bytes of the file `doc` without its managed block and without the one blank line
    the installer put before the block, so a later install writes the block back where it
    was (exactly, when the text before the block ended in a line break, as the installer's
    own output does). ConfigError unless `doc` holds exactly one BEGIN_MARK line followed by
    exactly one END_MARK line; OSError when it cannot be read."""
    with open(doc, "rb") as f:
        lines = _lines(f.read())
    begins = [i for i, (text, _raw) in enumerate(lines) if text == _BEGIN]
    ends = [i for i, (text, _raw) in enumerate(lines) if text == _END]
    if len(begins) != 1 or len(ends) != 1 or ends[0] < begins[0]:
        raise ConfigError(f"{doc} does not hold exactly one IGORLM:BEGIN ... END block; "
                          "remove the doctrine between the markers by hand")
    keep = [raw for _text, raw in lines[:begins[0]] + lines[ends[0] + 1:]]
    if begins[0] > 0 and keep[begins[0] - 1] in (b"\n", b"\r\n"):
        del keep[begins[0] - 1]
    return b"".join(keep)


# ---- CLI -------------------------------------------------------------------------------------
def _say(text):
    """One line on stdout, as bytes: no "\\r\\n" on Windows, and a path prints as it is named."""
    sys.stdout.buffer.write(os.fsencode(text) + b"\n")


def _timeout(text):
    """A hook's timeout from the command line: a JSON number, kept as its text."""
    try:
        value = json.loads(text)
    except ValueError:
        value = None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError(f"the timeout {text!r} is not a number")
    return _Number(text.strip())


def _hooks_table(root):
    for line in table_lines(root):
        _say(line)
    return OK


def _hooks_has(path, event, command):
    return OK if has_hook(path, event, command_argv(command)) else FAILED


def _hooks_backup(path, dest):
    copy = backup(path, dest)
    if copy:
        _say(copy)
    return OK


def _hooks_ensure(path, backups, event, matcher, command, timeout, label):
    _say(ensure_hook(path, backups, event, matcher, command_argv(command), _timeout(timeout),
                     label))
    return OK


def _hooks_remove(path, event, command):
    _say(remove_hook(path, event, command_argv(command)))
    return OK


def _doctrine_bytes(read):
    def run(path):
        sys.stdout.buffer.write(read(path))
        return OK
    return run


def _doctrine_block_current(doc, src):
    return OK if doctrine_block_current(doc, src) else FAILED


def _doctrine_state(doc, src):
    _say(doctrine_state(doc, src))
    return OK


def _doctrine_advice(state, doc):
    advice = doctrine_advice(state, doc)
    if not advice:
        return FAILED
    _say(advice)
    return OK


# command -> (function, number of arguments)
COMMANDS = {
    "hooks-table": (_hooks_table, 1),
    "hooks-has": (_hooks_has, 3),
    "hooks-backup": (_hooks_backup, 2),
    "hooks-ensure": (_hooks_ensure, 7),
    "hooks-remove": (_hooks_remove, 3),
    "doctrine-block": (_doctrine_bytes(doctrine_block), 1),
    "doctrine-marked": (_doctrine_bytes(doctrine_marked), 1),
    "doctrine-unmarked": (_doctrine_bytes(doctrine_unmarked), 1),
    "doctrine-block-current": (_doctrine_block_current, 2),
    "doctrine-state": (_doctrine_state, 2),
    "doctrine-advice": (_doctrine_advice, 2),
}
USAGE_TEXT = "usage: python3 -m igorlm.claude_config " + " | ".join(COMMANDS) + "  ARGS..."


def main(argv):
    """The CLI behind lib/hooks.sh and lib/doctrine.sh."""
    run, count = COMMANDS.get(argv[0] if argv else "", (None, 0))
    if run is None or len(argv) - 1 != count:
        print(USAGE_TEXT, file=sys.stderr)
        return USAGE
    try:
        code = run(*argv[1:])
        sys.stdout.flush()
        return code
    except (ConfigError, OSError) as e:
        print(f"claude_config {argv[0]}: {e}", file=sys.stderr)
        return FAILED


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
