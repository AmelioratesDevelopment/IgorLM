r"""What starts IgorLM from outside its own tree: the launchers in the tree, the command a
user types, and the entry in the desktop's list of applications.

  command(name)            the file name of the launcher of the command `name` in a tree's
                           bin/ ("igorlmctl" | "igorlmctl.cmd")
  script(path)             the file that starts the tree's shell script `path` on this system
                           (`install.sh` | `install.cmd` beside it)
  script_argv(path)        the argument vector that starts that script, or None when this
                           system cannot start it
  LINK_NOUN                what a link is called in a message ("symlink" | "launcher script")
  link_text(link)          what the user's link `link` names (its text), or None when `link`
                           is no link (absent, a regular file, somebody's own script)
  link_target(link)        that text as a path (a relative one is beside the link), or None
  write_link(link, target) make `link` a link to `target`, replacing a link that is there
  entry_path(home, env)    where this user's app entry is kept
  write_entry(path, template, marks)
                           write the app entry the desktop-entry template describes, each
                           placeholder of `marks` ({"__REPO__": <tree>}) filled in
  rendered(template, marks)  the template's text with the placeholders filled in
  read_entry(path)         {"name", "comment", "exec", "icon"} of the app entry at `path`
                           (None when there is none this system reads)
  refresh_entries(path)    tell the desktop its list of entries changed, where it has to be
                           told

Launchers in the tree. A tree ships each launcher twice, with one body of code behind both:
a `#!` script (bin/igorlmctl, install.sh, run-tests.sh) that Linux starts by its path and
its execute bit, and a `.cmd` file of the same stem beside it that Windows starts by its
extension. script_argv() is how a program starts one without a shell: the script itself on
Linux, when this user may execute it; on Windows the `.cmd` beside it, and for a script that
has none (a test's stand-in, an older tree) Git for Windows' bash with the script, which is
the bash IgorLM's scripts run in there (hostos.tools.bash()). None when neither is there.

The command on PATH. On Linux it is a symbolic link, ~/.local/bin/igorlmctl ->
<tree>/bin/igorlmctl, and the link's text says whose it is. Windows makes symbolic links only
for an administrator or in developer mode, so there the link is a two-line `.cmd` file in
the same folder, ~/.local/bin/igorlmctl.cmd, that starts <tree>\bin\igorlmctl.cmd with the
same arguments; its second line is the link's text. A file of that name with any other
content is not a link: it is somebody's own script, and is never taken for ours. A real
symbolic link is read as one on both systems.

The app entry. Linux desktops list ~/.local/share/applications/*.desktop; the entry is the
desktop-entry text itself (mode 0644, written beside the target and moved over it, so a
failed write never leaves a truncated entry), and `update-desktop-database` is run when the
desktop has it. Windows lists the shortcuts under the Start Menu's Programs folder
(%APPDATA%\Microsoft\Windows\Start Menu\Programs): the entry is a shortcut there, written
through the shell's own IShellLink object (ctypes, no extra package) from the same template:
Name is the shortcut's file name, Comment its description, Exec its program and arguments
(the program's `.cmd` launcher when the template names the `#!` one), and Icon its icon
when an `.ico` of that stem lies beside the named picture. The template's words are split
BEFORE the placeholders are filled in, so a tree under a path with a space in it (a user
profile often has one) stays one word. The shortcut starts its command minimised, so the
launcher's console does not flash over the desktop. Nothing has to be refreshed there.

Stdlib only (ctypes on Windows); importing it runs nothing and reads nothing.
"""
import os
import shlex
import subprocess
import tempfile

from igorlm.hostos import WINDOWS
from igorlm.hostos import tools as hosttools

CMD_EXT = ".cmd"
ENTRY_KEYS = ("Name", "Comment", "Exec", "Icon")
# The first line of a `.cmd` link: what tells it from somebody's own script of that name.
LINK_MARK = "@rem IgorLM link (igorlm/hostos/launchers.py): this file is rewritten, not edited"
DESKTOP_ENTRY = "igorlm.desktop"
SHORTCUT_NAME, SHORTCUT_EXT = "IgorLM", ".lnk"
ENTRY_MODE = 0o644
REFRESH_TOOL = "update-desktop-database"
REFRESH_TIMEOUT_S = 30.0


def rendered(template, marks):
    """The desktop-entry `template` with every placeholder of `marks` replaced by its
    value. Pure."""
    for mark, value in marks.items():
        template = template.replace(mark, value)
    return template


def entry_fields(template, marks=None):
    """The Name, Comment, Exec and Icon values of the desktop-entry `template`, as {"name",
    "comment", "exec", "icon"}, with the placeholders of `marks` filled in. Exec is split
    into its words first and filled in afterwards, so a value with a space in it stays inside
    its word. A key the text lacks is "" (an empty list for Exec). Pure."""
    marks = marks or {}
    found = {}
    for line in template.splitlines():
        key, sep, value = line.partition("=")
        if sep and key in ENTRY_KEYS and key not in found:
            found[key] = value.strip()
    try:
        words = shlex.split(found.get("Exec", ""))
    except ValueError:
        words = found.get("Exec", "").split()
    return {"name": rendered(found.get("Name", ""), marks),
            "comment": rendered(found.get("Comment", ""), marks),
            "exec": [rendered(word, marks) for word in words],
            "icon": rendered(found.get("Icon", ""), marks)}


def _link_lines(target):
    """The text of a `.cmd` link to `target`."""
    return f'{LINK_MARK}\n@"{target}" %*\n'


def cmd_link_text(text):
    """What the `.cmd` link with the content `text` names, or None when `text` is not one
    write_link() wrote. Pure: the same answer on both systems."""
    lines = text.replace("\r\n", "\n").split("\n")
    if len(lines) < 2 or lines[0] != LINK_MARK:
        return None
    body = lines[1]
    if not (body.startswith('@"') and body.endswith('" %*')) or any(lines[2:]):
        return None
    return body[2:-4] or None


def _symlink_text(link):
    try:
        return os.readlink(link) if os.path.islink(link) else None
    except OSError:
        return None


def link_target(link):
    """What `link` names, as a path: its text, taken from the link's own folder when it is
    relative. None when `link` is no link."""
    text = link_text(link)
    if text is None:
        return None
    return text if os.path.isabs(text) else os.path.join(os.path.dirname(link), text)


if WINDOWS:
    LINK_NOUN = "launcher script"

    def command(name):
        """The launcher file of the command `name` in a tree's bin/: `name.cmd`."""
        return name if name.lower().endswith(CMD_EXT) else name + CMD_EXT

    def script(path):
        """The file that starts the tree's shell script `path` here: the `.cmd` of the same
        stem beside it (`install.sh` -> `install.cmd`, `bin\\igorlmctl` -> `igorlmctl.cmd`)."""
        stem, ext = os.path.splitext(path)
        return path if ext.lower() == CMD_EXT else stem + CMD_EXT

    def script_argv(path):
        """The argument vector that starts the tree's shell script `path`: its `.cmd`, else
        Git for Windows' bash with the script itself; None when there is neither."""
        launcher = script(path)
        if os.path.isfile(launcher):
            return [launcher]
        shell = hosttools.bash()
        if shell and os.path.isfile(path):
            return [shell, hosttools.slashed(path)]
        return None

    def link_text(link):
        """What the link `link` names: the target line of a `.cmd` link, or a symbolic
        link's text. None for anything else."""
        text = _symlink_text(link)
        if text is not None:
            return text
        if not os.path.isfile(link):
            return None
        try:
            with open(link, encoding="utf-8", errors="replace", newline="") as f:
                return cmd_link_text(f.read(8192))
        except OSError:
            return None

    def write_link(link, target):
        """Make `link` a `.cmd` link to `target`, written beside it and moved over it.
        OSError when it could not be written; a directory in its place is never removed."""
        folder = os.path.dirname(link)
        os.makedirs(folder, exist_ok=True)
        fd, tmp = tempfile.mkstemp(prefix=os.path.basename(link) + ".", dir=folder)
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="\r\n") as f:
                f.write(_link_lines(target))
            os.replace(tmp, link)
        except BaseException:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise

    def entry_path(home=None, env=None):
        """This user's Start Menu shortcut for IgorLM: under %APPDATA% (the roaming profile
        of `home` when the environment names none)."""
        env = os.environ if env is None else env
        roaming = env.get("APPDATA") or os.path.join(
            home or os.path.expanduser("~"), "AppData", "Roaming")
        return os.path.join(roaming, "Microsoft", "Windows", "Start Menu", "Programs",
                            SHORTCUT_NAME + SHORTCUT_EXT)

    def refresh_entries(path):
        """Nothing to do: the Start Menu watches its folders itself."""
        return False

    def write_entry(path, template, marks):
        """Write the shortcut `path` from the desktop-entry `template` (module docstring).
        OSError when it could not be written."""
        from igorlm.hostos import _shortcut
        fields = entry_fields(template, marks)
        if not fields["exec"]:
            raise OSError(f"the desktop entry names no program (Exec=) for {path}")
        program, *args = fields["exec"]
        program = os.path.normpath(program)
        launcher = script(program)
        if os.path.isfile(launcher) or not os.path.isfile(program):
            program = launcher
        icon = os.path.splitext(os.path.normpath(fields["icon"]))[0] + ".ico" \
            if fields["icon"] else ""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        _shortcut.write(path, program, subprocess.list2cmdline(args),
                        description=fields["comment"],
                        cwd=os.path.dirname(os.path.dirname(program)),
                        icon=icon if os.path.isfile(icon) else "")

    def read_entry(path):
        """{"name", "comment", "exec", "icon"} of the shortcut at `path`, or None when it
        cannot be read as one."""
        from igorlm.hostos import _shortcut
        try:
            found = _shortcut.read(path)
        except OSError:
            return None
        args = _split_arguments(found["arguments"])
        return {"name": os.path.splitext(os.path.basename(path))[0],
                "comment": found["description"], "exec": [found["path"], *args],
                "icon": found["icon"]}

    def _split_arguments(text):
        """A shortcut's argument text as words (the rule Windows programs split by)."""
        from igorlm.hostos import services as hostservices
        return list(hostservices.split_command_line(text)) if text else []
else:
    LINK_NOUN = "symlink"

    def command(name):
        """The launcher file of the command `name` in a tree's bin/: the name itself."""
        return name

    def script(path):
        """The file that starts the tree's shell script `path` here: the script itself."""
        return path

    def script_argv(path):
        """The argument vector that starts the tree's shell script `path`: the script, when
        this user may execute it; else None."""
        return [path] if hosttools.is_program(path) else None

    def link_text(link):
        """What the symbolic link `link` names (its text); None when `link` is not one."""
        return _symlink_text(link)

    def write_link(link, target):
        """Make `link` a symbolic link to `target`, replacing a link or file that is there
        (never descending into a link to a directory: `ln -sfn`). OSError on failure."""
        folder = os.path.dirname(link)
        os.makedirs(folder, exist_ok=True)
        tmp = tempfile.mktemp(prefix=os.path.basename(link) + ".", dir=folder)
        os.symlink(target, tmp)
        try:
            os.replace(tmp, link)
        except BaseException:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise

    def entry_path(home=None, env=None):
        """This user's app-grid entry: ~/.local/share/applications/igorlm.desktop."""
        return os.path.join(home or os.path.expanduser("~"), ".local", "share",
                            "applications", DESKTOP_ENTRY)

    def refresh_entries(path):
        """Run `update-desktop-database` on the folder of the entry `path`, when the desktop
        has that tool. Whether it ran; its outcome is not this caller's concern."""
        tool = hosttools.on_path(REFRESH_TOOL)
        if not tool:
            return False
        try:
            subprocess.run([tool, os.path.dirname(path)], stdin=subprocess.DEVNULL,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                           timeout=REFRESH_TIMEOUT_S)
        except (OSError, subprocess.TimeoutExpired):
            return False
        return True

    def write_entry(path, template, marks):
        """Write the desktop entry `path`: the template with its placeholders filled in,
        written beside it with mode 0644 and then moved over it. OSError when it could not
        be written (nothing is left behind)."""
        text = rendered(template, marks)
        folder = os.path.dirname(path)
        os.makedirs(folder, exist_ok=True)
        fd, tmp = tempfile.mkstemp(prefix=os.path.basename(path) + ".", dir=folder)
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="") as f:
                f.write(text)
            os.chmod(tmp, ENTRY_MODE)
            os.replace(tmp, path)
        except BaseException:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise

    def read_entry(path):
        """{"name", "comment", "exec", "icon"} of the desktop entry at `path`, or None when
        it cannot be read."""
        try:
            with open(path, encoding="utf-8", errors="replace") as f:
                return entry_fields(f.read())
        except OSError:
            return None
