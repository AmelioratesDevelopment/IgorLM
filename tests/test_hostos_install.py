#!/usr/bin/env python3
"""igorlm/hostos/install.py: the installer's host half, held to one contract on Linux and on
Windows.

The installer asks the same questions of each system; what answers them differs (a unit is a
file under the home on Linux and a per-user scheduled task on Windows; the app entry is a
desktop file or a Start Menu shortcut). Each case below asserts the same thing on both:

  * H-1  a unit that is not installed reads as not there, not foreign, not current; after
         write() it exists, is current, points into its tree, and shows what it runs. The
         same unit asked for another tree is foreign: so is the sibling whose path only STARTS
         with the tree's (IgorLM-other beside IgorLM), which is the incident the separator in
         "points into" exists for;
  * H-2  write(keep_login=True) (what --refresh does) leaves a unit's start at login as the
         user set it, and a plain write() switches it on (Windows; on Linux a rewritten unit
         file does not touch the enablement link, which is checked as a file fact);
  * H-3  the report refresh is described for a tree (two unit files on Linux, one task on
         Windows), names both parts in what the step prints, and is current only when every
         part is;
  * H-4  the app entry: absent is neither current nor foreign; written from the template it
         is current and shows what it starts; the same entry is foreign to another tree and
         to the prefix sibling; a changed template makes it out of date;
  * H-5  points_into() needs the separator; on_path() and path_advice() are about
         ~/.local/bin and change nothing; system_python() is an interpreter that runs and is
         3.11 or newer; the per-system words the steps print are all there.

No test double. On Windows the units are REAL scheduled tasks, named so that they can never
be IgorLM's own (`IgorLM-test-p<pid>-...`, tests/service_fixture.py's rule and its sweep),
registered only (never started: a task registered here has a logon trigger and nothing
else), with their state directory in a temp folder, and deleted in a `finally`; the suite
ends by checking that none is left. On Linux the units are files under a temp home.

Run: python3 tests/test_hostos_install.py
"""
import glob
import os
import secrets
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(1, os.path.join(ROOT, "tests"))
import bench_fixture as fx  # noqa: E402  run() and Skip
import release_install_fixture as rif  # noqa: E402
from igorlm import service_control as sc  # noqa: E402
from igorlm.hostos import WINDOWS  # noqa: E402
from igorlm.hostos import install as hostinstall  # noqa: E402
from igorlm.hostos import launchers  # noqa: E402
from igorlm.hostos import services as hostservices  # noqa: E402

TAG = f"IgorLM-test-p{os.getpid()}-{secrets.token_hex(3)}"
UNIT_ENV = {"IGORLM_DAEMON_UNIT": f"{TAG}-daemon.service",
            "IGORLM_BALANCER_UNIT": f"{TAG}-balancer.service",
            "IGORLM_REPORT_UNIT": f"{TAG}-report.timer"}
REGISTERED = []                # every task this suite registered (Windows), for the clean-up
SCRATCH = tempfile.mkdtemp(prefix="igorlm-hostos-install-")
HOME = os.path.join(SCRATCH, "home")
SIBLING_SUFFIX = "-other"      # <tree>-other: a path that only starts with the tree's


def _setup():
    """A temp home, this suite's unit names, and the supervisors' state in the scratch folder:
    nothing of the user's is read or written from here on."""
    os.makedirs(HOME, exist_ok=True)
    os.environ.update(rif.home_vars(HOME))
    os.environ.update(UNIT_ENV)
    os.environ["IGORLM_SERVICE_DIR"] = os.path.join(SCRATCH, "services")
    os.environ.pop("IGORLM_BALANCER_PYTHON", None)
    assert hostinstall.home() == HOME, hostinstall.home()
    for name in UNIT_ENV.values():
        assert name.startswith("IgorLM-test-"), name


def _cleanup():
    """Delete every task this suite registered and check that none of its names is left."""
    problems = []
    if WINDOWS:
        for unit in sorted(set(REGISTERED) | set(UNIT_ENV.values())):
            done = hostservices.unregister(unit)
            if not done.ok:
                problems.append(f"{unit}: {done.message}")
        r = subprocess.run(["schtasks.exe", "/Query", "/FO", "CSV", "/NH"], capture_output=True,
                           text=True, errors="replace", timeout=60)
        left = [ln for ln in r.stdout.splitlines() if TAG.lower() in ln.lower()]
        if left:
            problems.append(f"tasks left behind: {left}")
    import shutil
    shutil.rmtree(SCRATCH, ignore_errors=True)
    assert not problems, problems


def _written(unit):
    """write() one unit, remembering it for the clean-up."""
    REGISTERED.append(unit.unit)
    unit.write()
    return unit


def _tree(name="IgorLM"):
    """A tree path in the scratch folder that holds this checkout's unit templates (the units
    of a tree are described from ITS templates), and nothing else of it."""
    import shutil
    tree = os.path.join(SCRATCH, name)
    if not os.path.isdir(tree):
        shutil.copytree(os.path.join(ROOT, "systemd"), os.path.join(tree, "systemd"))
    return tree


def h1_a_unit_is_installed_current_and_its_trees_own():
    tree, sibling = _tree(), _tree("IgorLM" + SIBLING_SUFFIX)
    for make in (hostinstall.daemon, hostinstall.balancer):
        (unit,) = make(tree)
        assert unit.unit in UNIT_ENV.values() and unit.where, (unit.unit, unit.where)
        assert not unit.exists() and not unit.current() and not unit.foreign(tree), unit.where
        assert unit.shows() == [] and not unit.masked()
        _written(unit)
        assert unit.exists() and unit.current(), f"{unit.where} is not what was written"
        assert not unit.foreign(tree), "a unit of this tree read as another's"
        shows = unit.shows()
        assert shows and all(line.startswith("ExecStart=") for line in shows), shows
        assert hostinstall.points_into(shows[0], tree), shows
        (same_name,) = make(sibling)                 # the same unit, asked for the sibling
        assert same_name.exists() and same_name.foreign(sibling), \
            "the prefix sibling took this tree's unit for its own"
        assert not same_name.current(), "another tree's unit read as up to date"
        unit.write(keep_login=True)                  # a second write changes nothing
        assert unit.current() and not unit.foreign(tree)


def h2_a_refresh_keeps_the_start_at_login_the_user_chose():
    tree = _tree()
    (unit,) = hostinstall.balancer(tree)
    _written(unit)
    if hostinstall.WRITES_NEED_MANAGER:              # the task holds its own logon trigger
        assert sc.is_enabled(unit.unit).enabled, "a fresh install starts at logon"
        assert sc.set_enabled(unit.unit, False).ok
        unit.write(keep_login=True)
        assert not sc.is_enabled(unit.unit).enabled, "--refresh switched start at logon back on"
        assert unit.current(), "the logon switch is not part of 'up to date'"
        unit.write()
        assert sc.is_enabled(unit.unit).enabled, "an install switches start at logon on"
    else:                                            # the unit file never holds it
        link = os.path.join(os.path.dirname(unit.where), "default.target.wants", unit.name)
        os.makedirs(os.path.dirname(link))
        os.symlink(unit.where, link)                 # what `systemctl --user enable` makes
        before = os.readlink(link)
        unit.write(keep_login=True)
        unit.write()
        assert os.readlink(link) == before, "writing the unit file touched its enablement"


def h3_the_report_refresh_is_described_for_a_tree():
    tree = _tree()
    os.makedirs(os.path.join(tree, "bin"), exist_ok=True)
    script = os.path.join(tree, "bin", "igorlmctl")
    with open(os.path.join(ROOT, "bin", "igorlmctl"), "rb") as src, open(script, "wb") as dst:
        dst.write(src.read())
    os.chmod(script, 0o755)
    units = hostinstall.report(tree)
    assert units and all(u.unit.startswith(TAG) for u in units), [u.unit for u in units]
    assert not any(u.exists() or u.current() or u.masked() for u in units)
    for refresh in (False, True):
        what = hostinstall.report_what(units, refresh)
        assert all(u.where in what for u in units) and ("--refresh" in what) == refresh, what
    assert units[0].where in hostinstall.report_masked(units) or \
        os.path.dirname(units[-1].where) in hostinstall.report_masked(units)
    if hostinstall.WRITES_NEED_MANAGER:
        print("  (the report task is described and compared, not registered: a timer's task "
              "starts running a minute after it is registered)")
        return
    units[0].write()
    assert units[0].current() and not all(u.current() for u in units), "one of two is not both"
    units[-1].write()
    assert all(u.current() and not u.foreign(tree) for u in units)
    with open(units[-1].where, encoding="utf-8") as f:
        assert "OnUnitActiveSec=15min" in f.read()
    assert units[0].shows(("ExecStart", "Documentation")), units[0].shows()


def h4_the_app_entry_is_current_only_for_its_tree_and_template():
    tree, sibling = _tree(), _tree("IgorLM" + SIBLING_SUFFIX)
    with open(os.path.join(ROOT, "assets", "igorlm.desktop.in"), encoding="utf-8") as f:
        template = f.read()
    path = launchers.entry_path(HOME, {"APPDATA": os.path.join(SCRATCH, "roaming")})
    assert not hostinstall.entry_current(path, template, tree)
    assert not hostinstall.entry_foreign(path, tree) and hostinstall.entry_shows(path) == []
    launchers.write_entry(path, template, tree)
    folder = sorted(os.listdir(os.path.dirname(path)))
    assert hostinstall.entry_current(path, template, tree), "what was just written is current"
    assert sorted(os.listdir(os.path.dirname(path))) == folder, \
        "asking whether the entry is current wrote beside it (a dry run asks too)"
    probes = os.path.join(tempfile.gettempdir(), "igorlm-entry-*")
    before = set(glob.glob(probes))
    for _ in range(25):                     # the answer never depends on the probe's clean-up
        assert hostinstall.entry_current(path, template, tree), "a current entry read as stale"
    assert set(glob.glob(probes)) <= before, "asking left a temporary folder behind"
    assert not hostinstall.entry_foreign(path, tree)
    shows = hostinstall.entry_shows(path)
    assert any(ln.startswith("Exec=") and ("open" in ln or "igorlm.launch" in ln)
               for ln in shows), shows
    assert any(ln.startswith("Icon=") for ln in shows), shows
    for other in (sibling, os.path.join(SCRATCH, "elsewhere")):
        assert hostinstall.entry_foreign(path, other), f"the entry read as {other}'s"
        assert not hostinstall.entry_current(path, template, other)
    changed = template.replace("Comment=", "Comment=changed: ")
    assert changed != template and not hostinstall.entry_current(path, changed, tree), \
        "a changed template leaves the installed entry out of date"


def h5_paths_python_and_the_words_of_each_step():
    tree = os.path.join(SCRATCH, "IgorLM")
    inside = os.path.join(tree, "igorlm", "server.py")
    assert hostinstall.points_into(f"python {inside} --port 1236", tree)
    assert not hostinstall.points_into(f"python {tree}{SIBLING_SUFFIX}{os.sep}x.py", tree)
    assert not hostinstall.points_into(tree, tree), "the root alone names nothing inside it"
    local_bin = os.path.join(HOME, ".local", "bin")
    assert hostinstall.on_path(local_bin, {"PATH": os.pathsep.join(("x", local_bin))})
    assert not hostinstall.on_path(local_bin, {"PATH": local_bin + "-other"})
    assert not hostinstall.on_path(local_bin, {})
    advice = hostinstall.path_advice()
    assert ".local" in advice and "bin" in advice and "\n" not in advice, advice
    python = hostinstall.system_python()
    r = subprocess.run([python, "-c", "import sys; print(sys.version_info >= (3, 11))"],
                       capture_output=True, text=True, timeout=60)
    assert r.returncode == 0 and r.stdout.strip() == "True", (python, r.stdout, r.stderr)
    os.environ["IGORLM_BALANCER_PYTHON"] = os.path.join(SCRATCH, "named-python")
    try:
        assert hostinstall.system_python() == os.path.join(SCRATCH, "named-python")
    finally:
        del os.environ["IGORLM_BALANCER_PYTHON"]
    for name in ("SESSION_OK", "SESSION_CLAUDE_ONLY", "SESSION_REFRESH", "SESSION_MISSING",
                 "START_NOW", "NOT_STARTED", "RELOAD_OK", "RELOAD_SKIPPED", "RELOAD_FAILED",
                 "DESKTOP_NO_TIMER", "LINK_WORD", "LINK_DO", "LINK_DID", "PORT_HINT"):
        text = getattr(hostinstall, name)
        assert isinstance(text, str) and text.strip() and "\n" not in text, name
    assert "{port}" in hostinstall.PORT_HINT and "1235" in hostinstall.down_hints("x.service", 1235)
    assert hostinstall.down_hints(UNIT_ENV["IGORLM_DAEMON_UNIT"]), "a hint without a port"
    shell = hostinstall.shell_prerequisite()
    assert shell is None or (isinstance(shell[0], bool) and shell[1]), shell
    assert isinstance(hostinstall.LEGACY_TRAY, bool) and isinstance(
        hostinstall.EXECUTABLE_BITS, bool)
    assert hostinstall.report_unit() == UNIT_ENV["IGORLM_REPORT_UNIT"]
    hostinstall.enable_ansi()                        # never raises, console or not


def _throwaway_key():
    """A registry key of this test's own under HKEY_CURRENT_USER, never the user's
    Environment; (its path for the host layer, the key to delete afterwards)."""
    top = rf"Software\IgorLM-test-{secrets.token_hex(4)}"
    return top + r"\Environment", top


def _delete_key(top):
    import winreg
    for sub in (top + r"\Environment", top):
        try:
            winreg.DeleteKey(winreg.HKEY_CURRENT_USER, sub)
        except OSError:
            pass


def h6_the_users_own_path_gains_one_folder_and_keeps_everything_it_held():
    """put_on_path, on a registry key of this test's own. A REG_EXPAND_SZ value with a
    %VARIABLE% in it gains the folder at its end and is otherwise the text and the kind it
    was; a second call changes nothing; a folder listed under another spelling
    (%USERPROFILE%, case, a trailing separator) is already there; a key with no Path value
    gets one. On Linux there is no such setting: nothing is settable and nothing is written."""
    folder = os.path.join(os.path.expanduser("~"), ".local", "bin")
    if not WINDOWS:
        assert hostinstall.PATH_SETTABLE is False
        assert hostinstall.put_on_path(folder) is False
        assert hostinstall.user_path_has(folder) is False
        return
    import winreg
    assert hostinstall.PATH_SETTABLE is True
    key, top = _throwaway_key()
    assert key != "Environment"
    try:
        held = r"%SystemRoot%\system32;C:\Tools\one;"
        with winreg.CreateKeyEx(winreg.HKEY_CURRENT_USER, key) as handle:
            winreg.SetValueEx(handle, "Path", 0, winreg.REG_EXPAND_SZ, held)
        assert not hostinstall.user_path_has(folder, key)
        assert hostinstall.put_on_path(folder, key) is True
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, key) as handle:
            value, kind = winreg.QueryValueEx(handle, "Path")
        assert value == held + folder and kind == winreg.REG_EXPAND_SZ, (value, kind)
        assert hostinstall.user_path_has(folder, key)
        assert hostinstall.put_on_path(folder, key) is True
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, key) as handle:
            assert winreg.QueryValueEx(handle, "Path")[0] == value, "a second call adds nothing"
        with winreg.CreateKeyEx(winreg.HKEY_CURRENT_USER, key) as handle:
            winreg.SetValueEx(handle, "Path", 0, winreg.REG_SZ,
                              r"C:\a;%USERPROFILE%\.LOCAL\bin\\")
        assert hostinstall.user_path_has(folder, key), "another spelling of the same folder"
        assert hostinstall.put_on_path(folder, key) is True
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, key) as handle:
            value, kind = winreg.QueryValueEx(handle, "Path")
        assert value == r"C:\a;%USERPROFILE%\.LOCAL\bin\\" and kind == winreg.REG_SZ, value
    finally:
        _delete_key(top)
    key, top = _throwaway_key()
    try:
        assert hostinstall.put_on_path(folder, key) is True       # no key, no value yet
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, key) as handle:
            assert winreg.QueryValueEx(handle, "Path") == (folder, winreg.REG_EXPAND_SZ)
    finally:
        _delete_key(top)


def h6b_the_users_own_path_loses_one_folder_and_keeps_everything_else():
    """take_off_path, on a registry key of this test's own. The folder is removed under
    another spelling (%USERPROFILE%, case, a trailing separator); the other entries keep their
    text and order, and the value keeps its kind; a folder that is not listed changes nothing
    (not even the kind). On Linux there is no such setting: True, and nothing is written."""
    folder = os.path.join(os.path.expanduser("~"), ".local", "bin")
    if not WINDOWS:
        assert hostinstall.take_off_path(folder) is True
        assert hostinstall.user_path_has(folder) is False
        return
    import winreg

    def seed(key, text, kind):
        with winreg.CreateKeyEx(winreg.HKEY_CURRENT_USER, key) as handle:
            winreg.SetValueEx(handle, "Path", 0, kind, text)

    def read(key):
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, key) as handle:
            return winreg.QueryValueEx(handle, "Path")

    key, top = _throwaway_key()
    assert key != "Environment"
    try:
        other = r"%SystemRoot%\system32;C:\Tools\one"
        for spelling in (folder, r"%USERPROFILE%\.local\bin", folder.upper(),
                         folder + "\\", folder.replace("\\", "/")):
            seed(key, f"{other};{spelling};C:\\Tools\\two", winreg.REG_EXPAND_SZ)
            assert hostinstall.take_off_path(folder, key) is True, spelling
            assert read(key) == (f"{other};C:\\Tools\\two", winreg.REG_EXPAND_SZ), (
                spelling, read(key))
            assert not hostinstall.user_path_has(folder, key), spelling
        seed(key, f"{folder};{other}", winreg.REG_SZ)               # first, and kind REG_SZ
        assert hostinstall.take_off_path(folder, key) is True
        assert read(key) == (other, winreg.REG_SZ), read(key)
        held = r"C:\a;%SystemRoot%\b;"                                # not listed: untouched
        seed(key, held, winreg.REG_SZ)
        assert hostinstall.take_off_path(folder, key) is True
        assert read(key) == (held, winreg.REG_SZ), read(key)
        seed(key, folder, winreg.REG_EXPAND_SZ)                      # the only entry
        assert hostinstall.take_off_path(folder, key) is True
        assert read(key) == ("", winreg.REG_EXPAND_SZ), read(key)
    finally:
        _delete_key(top)
    key, top = _throwaway_key()
    try:
        assert hostinstall.take_off_path(folder, key) is True        # no key, no value: nothing
        try:
            winreg.OpenKey(winreg.HKEY_CURRENT_USER, key).Close()
            raise AssertionError("take_off_path created a key to remove nothing from")
        except OSError:
            pass
    finally:
        _delete_key(top)


def h7_a_vendors_line_runs_in_this_systems_shell_and_can_load_its_modules():
    """vendor_line + vendor_env start the shell a vendor's install line is written for, and
    the line's exit code is the command's. On Windows that shell is Windows PowerShell, which
    cannot load its own modules when it inherits PowerShell 7's PSModulePath (Get-FileHash
    failed, and LM Studio's installer skipped its checksum check, 2026-12-24): with such a
    variable in the environment handed in, Get-FileHash still works."""
    if WINDOWS:
        env = dict(os.environ, PSModulePath=r"C:\Program Files\PowerShell\7\Modules")
        assert "PSMODULEPATH" not in {k.upper() for k in hostinstall.vendor_env(env)}
        line = ("(Get-FileHash -LiteralPath $env:ComSpec -Algorithm SHA512 "
                "-ErrorAction Stop).Algorithm; exit 5")
    else:
        env = dict(os.environ)
        assert hostinstall.vendor_env(env) == env
        line = "echo SHA512; exit 5"
    r = subprocess.run(hostinstall.vendor_line(line), env=hostinstall.vendor_env(env),
                       capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=120)
    assert r.returncode == 5 and r.stdout.strip() == "SHA512", (r.returncode, r.stdout, r.stderr)


TESTS = [h1_a_unit_is_installed_current_and_its_trees_own,
         h2_a_refresh_keeps_the_start_at_login_the_user_chose,
         h3_the_report_refresh_is_described_for_a_tree,
         h4_the_app_entry_is_current_only_for_its_tree_and_template,
         h5_paths_python_and_the_words_of_each_step,
         h6_the_users_own_path_gains_one_folder_and_keeps_everything_it_held,
         h6b_the_users_own_path_loses_one_folder_and_keeps_everything_else,
         h7_a_vendors_line_runs_in_this_systems_shell_and_can_load_its_modules]

if __name__ == "__main__":
    _setup()
    fx.run(TESTS, cleanup=[_cleanup])
