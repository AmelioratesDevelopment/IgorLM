"""`igorlmctl` for the suites: its launcher on this system, a copy of it in a throwaway tree,
and an environment in which it cannot reach the machine it runs on. Not a suite.

The control command is igorlm/ctl.py, one body of code for Linux and Windows, behind two
launchers (bin/igorlmctl, a `#!` script, and bin/igorlmctl.cmd). A suite starts it the way a
user does, through the launcher of the system it runs on:

    launcher(root)           <root>/bin/igorlmctl | <root>\\bin\\igorlmctl.cmd
    argv(root, *args)        the argument vector that runs `igorlmctl args...` of that tree
    CTL                      launcher() of this checkout
    SOURCE                   igorlm/ctl.py of this checkout: where the command's code and
                             its help text are (a test that reads them, reads this)

    deploy(tree, *more)      copy the launchers and MODULES (and `more`: files and
                             directories, relative to the checkout) into `tree`, so
                             `igorlmctl` runs from there; returns its launcher. Verbs that
                             start another module need that module in `more`
    MODULES                  what igorlm/ctl.py itself needs: its own imports, every verb's

    system_python_dir(tmp)   a PATH directory that holds this system's Python under the name
                             the launcher looks for, and nothing else
    sealed_path(tmp, *tools) that directory, plus the named real tools: no service manager,
                             no `claude`, no `git` unless named
    env(home, path, **more)  a whole environment rooted at the throwaway `home`: every
                             variable that names a place under the home, the services
                             switched off, nothing opened on the desktop, throwaway unit
                             names; `more` overrides (None removes a variable)
    dir_link(target, link)   a link to a directory, as this system makes one
    venv_link(tree)          <tree>/.venv -> the environment this suite runs in
    release_tree(dest, v)    a release tree the command runs from (deploy + RELEASE.json)
    release_app(app, v)      <app>/versions/<v> and <app>/current -> it, as the layout
                             module links them; returns <app>/current
    link(home, target)       make the user's igorlmctl entry under `home` stand for `target`
                             (a tree's bin/igorlmctl), by the mechanism of this system;
                             returns the entry's path
    help_text()              what `igorlmctl --help` prints, read from SOURCE's own text

SAFETY. `igorlmctl` changes a machine (uninstall, update, start, stop, register). A suite
that runs a verb which could, passes env(): the home is then a scratch directory on every
variable a path is built from (on Windows %APPDATA% and %LOCALAPPDATA% too: the Start Menu
entry and the release app directory are found through them, and a home that was moved only
by HOME would leave them pointing at the real profile), IGORLM_SKIP_SERVICES=1 keeps the
service manager and Claude Code's registration out, IGORLM_NO_OPEN=1 keeps the desktop out,
IGORLM_KEEP_TREE=1 keeps `uninstall --all` from removing the tree it runs from (this checkout,
for most suites), the user's own PATH is a registry key that is nobody's (Windows), and the
unit names are ones no machine has. sealed_path() is the second line: with it a
regression that ignored the switch would still find no `systemctl`, `schtasks`, `claude`,
`lms` or `curl` to run.

Stdlib and igorlm.hostos only (which system this is, is the host layer's answer).
"""
import ast
import os
import shutil
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from igorlm.hostos import WINDOWS  # noqa: E402
from igorlm.hostos import launchers  # noqa: E402
from igorlm.hostos import shell as hostshell  # noqa: E402

COMMAND = "igorlmctl"
SOURCE = os.path.join(ROOT, "igorlm", "ctl.py")
LAUNCHERS = (os.path.join("bin", "igorlmctl"), os.path.join("bin", "igorlmctl.cmd"))
# igorlm/ctl.py and every module it imports itself (the verbs that start another program,
# such as `models` or `performance`, need that program's modules besides: deploy(tree, ...)).
MODULES = ("__init__.py", "ctl.py", "ctl_link.py", "checkout.py", "desktop_rule.py",
           "legacy_tray.py", "update_result.py", "service_control.py", "version.py", "credit.py",
           "hostos", os.path.join("release", "__init__.py"),
           os.path.join("release", "layout.py"), os.path.join("release", "state.py"),
           os.path.join("release", "tree.py"), os.path.join("release", "atomic.py"),
           # the edits to Claude Code's files (uninstall's hooks, update's doctrine check)
           "claude_config.py", os.path.join("gates", "launch.py"))
# What the system itself gives every process (tests/bench_fixture.py SYSTEM_VARS): a Windows
# program does not start without the first ones. Linux has none of them.
SYSTEM_VARS = ("SYSTEMROOT", "WINDIR", "SYSTEMDRIVE", "COMSPEC", "PATHEXT", "TEMP", "TMP",
               "PROGRAMFILES", "PROGRAMFILES(X86)", "PROGRAMW6432", "PROGRAMDATA",
               "NUMBER_OF_PROCESSORS", "PROCESSOR_ARCHITECTURE")
TEST_UNITS = {"IGORLM_DAEMON_UNIT": "igorlm-test-ctl-fixture.service",
              "IGORLM_BALANCER_UNIT": "igorlm-test-ctl-fixture-balancer.service",
              "IGORLM_REPORT_UNIT": "igorlm-test-ctl-fixture-report.timer"}
_IGNORE = shutil.ignore_patterns("__pycache__", "*.pyc")


def launcher(root=ROOT):
    """The launcher of the tree at `root` on this system."""
    return os.path.join(root, "bin", launchers.command(COMMAND))


CTL = launcher()


def argv(root, *args):
    """The argument vector that runs `igorlmctl args...` of the tree at `root` (or of the
    launcher or link `root`, when it is a file)."""
    return [root if os.path.isfile(root) else launcher(root), *args]


def _copy(rel_src, src_root, tree):
    src, dest = os.path.join(src_root, rel_src), os.path.join(tree, rel_src)
    if os.path.isdir(src):
        shutil.copytree(src, dest, ignore=_IGNORE, symlinks=True, dirs_exist_ok=True)
    elif os.path.isfile(src):
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        shutil.copy2(src, dest)
    else:
        raise FileNotFoundError(f"{src}: the checkout has no such file to deploy")


def deploy(tree, *more):
    """Make `tree` a tree `igorlmctl` runs from: this checkout's launchers and MODULES, and
    `more` (paths relative to the checkout: "lib", "assets", "igorlm/launch.py", or "igorlm"
    for the whole package). Existing files are replaced; nothing else in `tree` is touched.
    Returns the tree's launcher."""
    for rel in LAUNCHERS:
        _copy(rel, ROOT, tree)
    for rel in MODULES:
        _copy(os.path.join("igorlm", rel), ROOT, tree)
    for rel in more:
        _copy(os.path.normpath(rel), ROOT, tree)
    return launcher(tree)


def _base_python():
    """The interpreter behind this one (a venv's python is a redirector to it)."""
    return os.path.realpath(getattr(sys, "_base_executable", None) or sys.executable)


def system_python_dir(tmp):
    """A PATH directory that holds this system's Python under the name the launchers start
    (hostshell.PYTHON) and no other program. On Linux a new directory with one symlink; on
    Windows the interpreter's own folder, which holds python.exe and its libraries only (a
    python.exe cannot be linked out of it: it finds its DLLs beside itself)."""
    if WINDOWS:
        return os.path.dirname(_base_python())
    folder = os.path.join(tmp, "system-python")
    os.makedirs(folder, exist_ok=True)
    link = os.path.join(folder, hostshell.PYTHON)
    if not os.path.lexists(link):
        os.symlink(_base_python(), link)
    return folder


def sealed_path(tmp, *tools, python=True):
    """A PATH with the system's Python (unless `python` is False) and the named real `tools`
    by symlink, and nothing else: no service manager, no `claude`. On Linux the launcher's
    own needs (bash, readlink, dirname) are always added. On Windows a tool is named by its
    folder instead (a program cannot be linked away from its DLLs), so only `git` and the
    like, which live in folders of their own, may be asked for there."""
    folders = [system_python_dir(tmp)] if python else []
    if WINDOWS:
        for tool in tools:
            found = shutil.which(tool)
            assert found, f"{tool} is not installed"
            folders.append(os.path.dirname(found))
        return os.pathsep.join(dict.fromkeys(folders))
    folder = os.path.join(tmp, "sealed-bin" + ("" if python else "-no-python"))
    os.makedirs(folder, exist_ok=True)
    for tool in dict.fromkeys(("bash", "readlink", "dirname") + tools):
        found = shutil.which(tool, path="/usr/local/bin:/usr/bin:/bin")
        assert found, f"{tool} is not installed"
        if not os.path.lexists(os.path.join(folder, tool)):
            os.symlink(found, os.path.join(folder, tool))
    return os.pathsep.join([*folders, folder])


def env(home, path=None, **more):
    """An environment for one `igorlmctl` run, built from nothing and rooted at the
    throwaway `home` (module docstring, SAFETY). `path` defaults to this process's PATH.
    `more` adds or overrides; a value of None removes that variable."""
    out = {k: os.environ[k] for k in SYSTEM_VARS if k in os.environ}
    out.update(HOME=home, PATH=os.environ.get("PATH", "") if path is None else path,
               IGORLM_SKIP_SERVICES="1", IGORLM_NO_OPEN="1", PYTHONDONTWRITEBYTECODE="1",
               IGORLM_START_WAIT="0",        # start/restart show the status at once
               IGORLM_KEEP_TREE="1",         # uninstall --all never removes the tree it runs from
               LC_ALL="C.UTF-8", **TEST_UNITS)
    if WINDOWS:
        out.update(USERPROFILE=home, APPDATA=os.path.join(home, "AppData", "Roaming"),
                   LOCALAPPDATA=os.path.join(home, "AppData", "Local"), PYTHONUTF8="1",
                   # the "user's own PATH" is a registry key that is nobody's
                   IGORLM_PATH_KEY=r"Software\IgorLM-test-ctl-fixture\Environment")
    for key, value in more.items():
        if value is None:
            out.pop(key, None)
        else:
            out[key] = value
    os.makedirs(home, exist_ok=True)
    return out


def link(home, target):
    """Make the user's igorlmctl entry under `home` stand for `target` (the text as given),
    by this system's mechanism (a symlink | a launcher script), as the installer writes it.
    Returns the entry's path."""
    from igorlm import ctl_link
    path = ctl_link.link_path(home)
    launchers.link_write(path, target)
    return path


# RELEASE.json as tools/release/release.py writes it (tests/release_install_fixture.py
# release_json has the same fields).
RELEASE_JSON = ('{{"schema": 1, "product": "igorlm", "version": "{version}", "commit": '
                '"0000000000000000000000000000000000000000", "built_at": '
                '"2026-11-23T12:00:00Z", "state_schema": 1, "requires_python": "3.11", '
                '"lock_sha256": "' + "0" * 64 + '", "channel": "pilot", '
                '"channel_source": "forgejo", "channel_url": "https://git.example/o/r"}}\n')


def dir_link(target, link):
    """Make `link` a link to the directory `target`, as this system links a directory: a
    symbolic link, or a directory junction where symbolic links need a privilege."""
    if WINDOWS:
        import _winapi
        _winapi.CreateJunction(os.path.abspath(target), link)
    else:
        os.symlink(target, link, target_is_directory=True)


def venv_link(tree):
    """Give the tree a `.venv` that is the environment this suite runs in (a link to it:
    building one per test from PyPI would take minutes and need the network)."""
    dir_link(sys.prefix, os.path.join(tree, ".venv"))


def release_tree(dest, version, *more):
    """A release tree `igorlmctl` runs from at `dest`: deploy(dest, *more) and a RELEASE.json
    for `version` (no venv: the verbs that need one are not for this tree). Returns dest."""
    deploy(dest, *more)
    with open(os.path.join(dest, "RELEASE.json"), "w", encoding="utf-8") as f:
        f.write(RELEASE_JSON.format(version=version))
    return dest


def release_app(app, version, *more):
    """A release install's layout: <app>/versions/<version> (release_tree) and <app>/current
    pointing at it, made by igorlm/release/layout.py's own link (a relative symlink | a
    directory junction). Returns <app>/current."""
    from igorlm.release import layout
    lay = layout.Layout(app)
    release_tree(lay.version_dir(version), version, *more)
    layout._make_link(lay, version, lay.current)
    return lay.current


def help_text():
    """What `igorlmctl --help` prints: the docstring of igorlm/ctl.py, read from the file's
    own text (not through the code under test)."""
    with open(SOURCE, encoding="utf-8") as f:
        return ast.get_docstring(ast.parse(f.read()), clean=False)


def function_source(name):
    """The source text of the top-level function `name` of igorlm/ctl.py."""
    with open(SOURCE, encoding="utf-8") as f:
        text = f.read()
    for node in ast.parse(text).body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return ast.get_source_segment(text, node)
    raise AssertionError(f"igorlm/ctl.py has no function {name}")
