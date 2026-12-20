#!/usr/bin/env python3
"""The tray is gone and existing installs migrate (feature_dashboard Phase 5, FR-17).

Covers T-50 (the tray code is gone), T-51's static half (no GTK check, no autostart writer),
T-52 with EC-17 (the installer's migration removes an IgorLM tray autostart entry and leaves a
foreign one alone), IT-7's process half (an exact-argv legacy tray is stopped, a lookalike is
not), T-53's status half (U-4 removed the `igorlmctl tray` shim), T-54 (the doctrine source
names the dashboard and no tray) and T-55 (a repo-wide `tray` search matches only the
allow-list below).

No test double: the migration runs for real in a throwaway HOME, and the processes it stops are
real ones this suite starts. The stop is always narrowed to this suite's own staged path, so the
machine's own tray (if one still runs) is never matched.

The migration is the installer's step 8a, igorlm/legacy_tray.py (the installer is Python, one
program for Linux and Windows). The tray itself only ever ran on Linux: the cases that start
a stand-in tray and stop it say so and are skipped where the installer skips the step
(igorlm.hostos.install.LEGACY_TRAY); the autostart entry's rules are plain files and run
everywhere.
"""
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(1, os.path.join(ROOT, "tests"))
import ctl_fixture  # noqa: E402
import release_install_fixture as rif  # noqa: E402
from igorlm.hostos import launchers  # noqa: E402
from igorlm import legacy_tray  # noqa: E402
from igorlm.hostos import install as hostinstall  # noqa: E402
from igorlm.hostos import procs as hostprocs  # noqa: E402

INSTALL = os.path.join(ROOT, "install.sh")
# Where the installer's code is: no file of it may bring the tray back.
INSTALLER_FILES = [os.path.join(ROOT, *rel) for rel in (
    ("igorlm", "installer.py"), ("igorlm", "legacy_tray.py"), ("igorlm", "hostos", "install.py"),
    ("install.sh",), ("install.cmd",))]
LINUX_ONLY = "the legacy tray only ever ran on Linux, and the installer skips this step here"
DOCTRINE = os.path.join(ROOT, "docs", "claude-instructions.md")
ENTRY = os.path.join(".config", "autostart", "igorlm-tray.desktop")
# argv[0] of a legacy tray: the matcher wants a python3 basename, so never .venv/bin/python.
PY3 = "/usr/bin/python3" if os.path.exists("/usr/bin/python3") else shutil.which("python3")
TRAY_WORD = re.compile(r"(?<![a-z])tray", re.I)       # "stray" and "astray" are not the tray

GONE = ["igorlm/tray.py", "igorlm/gdk_backend.py", "tests/test_tray_menu.py",
        "tests/test_tray_settings.py", "tests/test_gdk_backend.py"]


def _legacy_entry(exec_line):
    return ("[Desktop Entry]\nType=Application\nName=IgorLM Tray\n"
            f"Exec={exec_line}\nX-GNOME-Autostart-enabled=true\n")


def _write(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


class _Lines:
    """The installer's two reporters the step uses, as plain recorders."""

    def __init__(self):
        self.lines = []

    def ok(self, text):
        self.lines.append(f"OK {text}")

    def todo(self, text):
        self.lines.append(f"TODO {text}")


def _step(home, *, check=0, match="", skip_services=False):
    """Run the installer's step 8a (igorlm/legacy_tray.py step()) for the home `home`, with
    the installer's reporting functions as plain recorders; its lines as one text. `match`
    narrows the process match (never empty in a real run here, so only this suite's
    processes can be stopped). On a system that never had the tray only the autostart half
    runs, as the entry is a plain file."""
    said = _Lines()
    if hostinstall.LEGACY_TRAY:
        legacy_tray.step(said, home, bool(check), skip_services, match)
    else:
        legacy_tray.autostart_step(said, home, bool(check))
    return "\n".join(said.lines) + "\n"


def _needs_the_tray():
    """False, after saying why, where no legacy tray ever ran."""
    if not hostinstall.LEGACY_TRAY:
        print(f"  SKIPPED: {LINUX_ONLY}")
    return hostinstall.LEGACY_TRAY


def _start(argv):
    proc = subprocess.Popen(argv, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                            start_new_session=True)
    deadline = time.time() + 10
    while time.time() < deadline:                     # until its argv shows in the process list
        if (hostprocs.cmdline(proc.pid) or [])[:len(argv)] == list(argv):
            return proc
        time.sleep(0.05)
    proc.kill()
    proc.wait(timeout=10)
    raise AssertionError(f"the stand-in never started: {argv}")


def _reap(*procs):
    for p in procs:
        if p.poll() is None:
            p.kill()                                  # only ever this suite's own children
        p.wait(timeout=10)


# ---- T-50 / T-51 (static) -------------------------------------------------------------------
def t50_the_tray_code_and_its_suites_are_gone():
    left = [rel for rel in GONE if os.path.exists(os.path.join(ROOT, rel))]
    assert not left, f"still present: {left}"
    with open(ctl_fixture.SOURCE, encoding="utf-8") as f:
        ctl = f.read()
    for fn in ("do_tray", "tray_pids", "tray_stop", "tray_restart", "tray_launch",
               "tray_deps_ok", "tray_wait_gone"):
        assert not re.search(rf"^def {fn}\(", ctl, re.M), f"igorlm/ctl.py still defines {fn}"


def t51_the_installer_has_no_gtk_check_and_no_autostart_writer():
    text = ""
    for path in INSTALLER_FILES:
        with open(path, encoding="utf-8") as f:
            text += f.read()
    for gone in ("AyatanaAppIndicator", "gir1.2-ayatana", "AUTOSTART_WANT",
                 "Exec=/usr/bin/python3 $REPO/igorlm/tray.py", "tray.py {"):
        assert gone not in text, f"the installer still has {gone!r}"
    assert not re.search(r"Exec=\S*python3? \S*tray\.py[\"'\\]", text), \
        "the installer still writes a tray autostart line"
    assert "legacy_tray.step(" in text, "the installer never runs the legacy-tray migration"


# ---- T-52 / EC-17: the autostart entry --------------------------------------------------------
def t52_the_migration_removes_a_igorlm_tray_autostart_entry():
    with tempfile.TemporaryDirectory() as home:
        entry = os.path.join(home, ENTRY)
        _write(entry, _legacy_entry("/usr/bin/python3 /opt/my checkout/igorlm/tray.py"))
        other = os.path.join(home, ".config", "autostart", "someapp.desktop")
        _write(other, _legacy_entry("/usr/bin/someapp"))
        out = _step(home, match="/nonexistent/igorlm/tray.py")
        assert not os.path.exists(entry), out
        assert os.path.exists(other), "another program's autostart entry was touched"
        assert "removed the legacy tray autostart entry" in out, out
        out = _step(home, match="/nonexistent/igorlm/tray.py")          # idempotent
        assert "no legacy tray autostart entry" in out, out


def t52_a_foreign_entry_with_the_same_name_is_left_alone():
    with tempfile.TemporaryDirectory() as home:
        entry = os.path.join(home, ENTRY)
        text = _legacy_entry("/usr/local/bin/my-own-tray --flag")
        _write(entry, text)
        out = _step(home, match="/nonexistent/igorlm/tray.py")
        with open(entry, encoding="utf-8") as f:
            assert f.read() == text, "a foreign entry was rewritten"
        assert "left alone" in out, out
        assert not legacy_tray.entry_is_ours(entry), "the rule uninstall asks too"


def t52_a_dry_run_reports_and_removes_nothing():
    with tempfile.TemporaryDirectory() as home:
        entry = os.path.join(home, ENTRY)
        _write(entry, _legacy_entry("/usr/bin/python3 /opt/ck/igorlm/tray.py"))
        assert legacy_tray.entry_is_ours(entry)
        out = _step(home, check=1, match="/nonexistent/igorlm/tray.py")
        assert os.path.exists(entry), out
        assert "would remove the legacy tray autostart entry" in out, out


# ---- IT-7 (process half): the exact-argv legacy tray is stopped, nothing else --------------
def it7_the_migration_stops_an_exact_argv_legacy_tray_only():
    if not _needs_the_tray():
        return
    with tempfile.TemporaryDirectory() as d:
        home = os.path.join(d, "home")
        fake = os.path.join(d, "old checkout", "igorlm", "tray.py")
        _write(fake, "import time\ntime.sleep(120)\n")
        _write(os.path.join(home, ENTRY), _legacy_entry(f"/usr/bin/python3 {fake}"))
        tray = _start([PY3, fake])
        lookalike = _start([PY3, fake, "--not-a-tray"])       # three argv words: never matched
        try:
            out = _step(home, match=fake)
            assert tray.wait(timeout=15) is not None, "the legacy tray survived"
            assert lookalike.poll() is None, "a lookalike command line was stopped"
            assert f"stopped the legacy tray (pid {tray.pid})" in out, out
            assert not os.path.exists(os.path.join(home, ENTRY)), out
        finally:
            _reap(tray, lookalike)


def it7_a_dry_run_or_skip_services_stops_nothing():
    if not _needs_the_tray():
        return
    with tempfile.TemporaryDirectory() as d:
        home = os.path.join(d, "home")
        os.makedirs(home)
        fake = os.path.join(d, "ck", "igorlm", "tray.py")
        _write(fake, "import time\ntime.sleep(120)\n")
        tray = _start([PY3, fake])
        try:
            out = _step(home, check=1, match=fake)
            assert tray.poll() is None, "a dry run stopped a process"
            assert f"would stop the legacy tray (pid {tray.pid})" in out, out
            out = _step(home, match=fake, skip_services=True)
            assert tray.poll() is None, "IGORLM_SKIP_SERVICES=1 stopped a process"
            assert "IGORLM_SKIP_SERVICES=1" in out, out
        finally:
            _reap(tray)


def _pids(match=""):
    """The installer's own list of legacy trays (igorlm/legacy_tray.py pids()), run for real
    (read-only: it only lists)."""
    found = legacy_tray.pids(match or None)
    assert found is not None, "the process list could not be read"
    return set(found)


def it7_lookalike_command_lines_are_never_a_legacy_tray():
    """Ported from bug_tray_gtk_wayland T-6, no double: ordinary decoys under a temp
    <tmp>/igorlm/tray.py path, none of them a tray: a shell that mentions the path, a
    `python3 -c` that takes it as an argument, python3 running `<path>.bak`, and an
    editor-shaped `cat <path>` whose argv is exactly two words with the exact path second (the
    path is a FIFO, so cat blocks in open()). The default (every checkout) scope names none of
    them; only the python3 argv[0] check rejects `cat`. The exact-argv stand-in is found."""
    if not _needs_the_tray():
        return
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "igorlm", "tray.py")
        os.makedirs(os.path.dirname(path))
        os.mkfifo(path)
        _write(path + ".bak", "import time\ntime.sleep(120)\n")
        real = os.path.join(tmp, "real", "igorlm", "tray.py")
        _write(real, "import time\ntime.sleep(120)\n")
        procs = []
        try:
            for argv in (["bash", "-c", "sleep 30; : " + shlex.quote(path)],
                         [PY3, "-c", "import time; time.sleep(30)", path],
                         [PY3, path + ".bak"], ["cat", path], [PY3, real]):
                procs.append(_start(argv))
            decoys, stand_in = {p.pid for p in procs[:-1]}, procs[-1].pid
            found = _pids()
            assert not found & decoys, f"decoy(s) counted: {sorted(found & decoys)}"
            assert stand_in in found, f"the exact-argv stand-in was missed: {found}"
        finally:
            for p in procs:
                try:
                    os.killpg(p.pid, signal.SIGKILL)  # each decoy is its own session
                except ProcessLookupError:
                    pass
                p.wait(timeout=10)


def t52_install_check_reports_the_migration_in_a_staged_home():
    """The whole installer, started as a user starts it, under --check: step 8a reports the
    migration and removes nothing. Where no tray ever ran the step says so in one line."""
    with tempfile.TemporaryDirectory() as home:
        entry = os.path.join(home, ENTRY)
        _write(entry, _legacy_entry("/usr/bin/python3 /opt/ck/igorlm/tray.py"))
        r = rif.run_installer(INSTALL, home, "--check")
        assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
        assert os.path.exists(entry), "--check removed the entry"
        step = r.stdout[r.stdout.index("[8a/11]"):r.stdout.index("[8b/11]")]
        if hostinstall.LEGACY_TRAY:
            assert "would remove the legacy tray autostart entry" in step, step
        else:
            assert len(step.strip().splitlines()) == 2 and "only ever ran on Linux" in step, step
        assert "tray deps" not in r.stdout and "gir1.2-ayatana" not in r.stdout


def t52_uninstall_removes_only_a_igorlm_legacy_autostart_entry():
    """`igorlmctl uninstall` keeps removing the legacy entry (U-4), by step 8a's rule. Run for
    real under IGORLM_SKIP_SERVICES=1 with a throwaway HOME and a sealed PATH
    (ctl_fixture.sealed_path: no systemctl, no schtasks, no claude), so it can reach no unit
    and no registration."""
    with tempfile.TemporaryDirectory() as d:
        tools = ctl_fixture.sealed_path(d)
        for exec_line, kept in (("/usr/bin/python3 /opt/ck/igorlm/tray.py", False),
                                ("/usr/local/bin/my-own-tray", True)):
            home = os.path.join(d, "home-kept" if kept else "home-ours")
            entry = os.path.join(home, ENTRY)
            _write(entry, _legacy_entry(exec_line))
            r = subprocess.run(ctl_fixture.argv(ROOT, "uninstall"), capture_output=True,
                               text=True, encoding="utf-8", timeout=60,
                               stdin=subprocess.DEVNULL, env=ctl_fixture.env(home, tools))
            assert r.returncode == 0, r.stdout + r.stderr
            assert os.path.exists(entry) == kept, r.stdout + r.stderr


# ---- H1: the app-grid launcher opens the dashboard -----------------------------------------
def h1_the_app_grid_launcher_runs_igorlmctl_open_never_tray():
    """Phase 5 gate H1: with the tray command gone, the app-grid entry must run `igorlmctl
    open` (Phase 4's launcher). `igorlmctl launcher` renders it for real under a throwaway
    HOME with a sealed PATH (no update-desktop-database, nothing else), and the installer's
    own copy (install.sh step 8) may name no `igorlmctl tray` either. Where the entry is a
    Start Menu shortcut (Windows) it runs what `igorlmctl open` runs, igorlm.launch in this
    tree, on the interpreter that opens no console."""
    with tempfile.TemporaryDirectory() as d:
        home = os.path.join(d, "home")
        env = ctl_fixture.env(home, ctl_fixture.sealed_path(d))
        r = subprocess.run(ctl_fixture.argv(ROOT, "launcher"), capture_output=True, text=True,
                           encoding="utf-8", timeout=60, stdin=subprocess.DEVNULL, env=env)
        entry = launchers.entry_path(home, env=env)
        assert r.returncode == 0 and os.path.isfile(entry), r.stdout + r.stderr
        assert entry.startswith(home + os.sep), f"the entry is outside the throwaway home: {entry}"
        found = launchers.read_entry(entry)
        text = ""
        if entry.endswith(".desktop"):
            with open(entry, encoding="utf-8") as f:
                text = f.read()
    if text:
        execs = [ln for ln in text.splitlines() if ln.startswith("Exec=")]
        assert execs == [f"Exec={ROOT}/bin/igorlmctl open"], execs
    else:
        assert found and found["exec"][1:] == ["-X", "utf8", "-m", "igorlm.launch"], found
        assert os.path.normcase(found["cwd"]) == os.path.normcase(ROOT), found
        assert os.path.basename(found["exec"][0]).lower().startswith("python"), found
        text = " ".join(found["exec"]) + " " + found["comment"]
    assert found["exec"] and found["comment"].startswith("IgorLM dashboard"), found
    rest = text.replace(ROOT, "<repo>")             # a checkout path may itself say "tray"
    assert not TRAY_WORD.search(rest), f"the launcher still names a tray:\n{rest}"
    for path in INSTALLER_FILES:
        with open(path, encoding="utf-8") as f:
            assert "igorlmctl tray" not in f.read(), \
                f"{os.path.relpath(path, ROOT)} still writes `igorlmctl tray`"


# ---- T-53 (status half; U-4 removed the shim) -------------------------------------------------
def t53_status_names_the_dashboard_and_the_tray_command_is_gone():
    body = ctl_fixture.function_source("do_status")
    assert not TRAY_WORD.search(body), "do_status still reports a tray"
    assert 'log(f"  dashboard : ' in body, "do_status has no dashboard line"
    with tempfile.TemporaryDirectory() as home:
        r = subprocess.run(ctl_fixture.argv(ROOT, "tray"), capture_output=True, text=True,
                           encoding="utf-8", timeout=30, stdin=subprocess.DEVNULL,
                           env=ctl_fixture.env(home))
    assert r.returncode != 0 and "unknown command: tray" in r.stdout + r.stderr, r


# ---- T-54: the doctrine source ----------------------------------------------------------------
def t54_the_doctrine_names_the_dashboard_and_no_tray():
    with open(DOCTRINE, encoding="utf-8") as f:
        text = f.read()
    hits = [ln for ln in text.splitlines() if TRAY_WORD.search(ln)]
    assert not hits, f"docs/claude-instructions.md still names a tray: {hits}"
    assert "dashboard" in text.lower(), "the doctrine never names the dashboard"


# ---- T-55: the repo-wide search ---------------------------------------------------------------
# (path, span regex). The spans every entry for a file matches are cut out of the line, and the
# line is allowed only when no TRAY_WORD is left, so an allowed word never carries a stale tray
# claim beside it on the same line. An empty regex allows the whole file; an empty path means
# every file; a path ending in "/" covers a directory. .claude/ is the plan, report and progress
# history (CHANGELOG-style) and is not searched.
ALLOWED = [
    # the migration (the installer's step 8a), what is left of it in shell, and its tests
    ("igorlm/legacy_tray.py", r""),
    ("lib/legacy_tray.sh", r""),
    ("tests/test_tray_removal.py", r""),
    # the laptop dashboard test checks that the legacy tray is gone
    ("tests/dashboard_test.sh", r""),
    # the legacy entry's file name, the migration library's name, and the plans that are now
    # history (named in test docstrings and section headers)
    ("", r"igorlm-tray\.desktop"),
    ("", r"legacy_tray"),
    ("", r"bug_update_tray_doctrine|bug_tray_gtk_wayland|test_tray_removal"),
    ("tests/test_igorlmctl_update.py", r"tray_\\w\+|do_tray|tray code|a legacy tray"),
    ("install.sh", r"legacy tray"),
    ("igorlm/ctl.py", r"legacy tray|LEGACY_TRAY_TAIL|/igorlm/tray\.py"),
    ("igorlm/installer.py", r"legacy tray|LEGACY_TRAY"),
    ("igorlm/hostos/install.py", r"legacy tray|LEGACY_TRAY"),
    ("tests/test_hostos_install.py", r"LEGACY_TRAY"),
    ("bin/igorlmctl", r"legacy tray"),
    ("README.md", r"legacy tray"),
    # LM Studio's own tray icon (how to quit LM Studio), not IgorLM's
    ("igorlm/setup_actions.py", r"tray icon"),
    ("igorlm/setup_fixes.py", r"tray icon"),
    # ...and the test scripts' steps that quit LM Studio from it ("its tray icon, then Quit")
    ("tests/", r"tray icon(?=.*\bQuit\b)"),
    # a recorded clew reply (test data; its text is history)
    ("tests/fixtures/clew_replies.json", r""),
]
# Lines another track of this plan still has to rewrite; each entry goes when that track
# merges, and t55_every_pending_entry_still_matches fails until it does. None is left now that
# Phase 4 and Task 1.1 are merged in.
PENDING: list[tuple[str, str]] = []


def _covers(path, rel):
    return not path or rel == path or (path.endswith("/") and rel.startswith(path))


def _allowed(rel, line):
    rest = line
    for path, rx in ALLOWED + PENDING:
        if not _covers(path, rel):
            continue
        if not rx:
            return True
        rest = re.sub(rx, " ", rest)
    return not TRAY_WORD.search(rest)


def _repo_files():
    out = subprocess.run(["git", "-C", ROOT, "ls-files", "-co", "--exclude-standard", "-z"],
                         capture_output=True, timeout=30, check=True).stdout
    for rel in sorted(set(out.decode().split("\0")) - {""}):
        if rel.startswith(".claude/") or not os.path.isfile(os.path.join(ROOT, rel)):
            continue
        yield rel


def t55_a_repo_wide_tray_search_matches_only_the_allow_list():
    bad = []
    for rel in _repo_files():
        try:
            with open(os.path.join(ROOT, rel), encoding="utf-8") as f:
                lines = f.read().splitlines()
        except (UnicodeDecodeError, OSError):
            continue                                  # binary assets
        bad += [f"{rel}:{n}: {ln.strip()[:120]}" for n, ln in enumerate(lines, 1)
                if TRAY_WORD.search(ln) and not _allowed(rel, ln)]
    assert not bad, f"{len(bad)} tray mention(s) outside the allow-list:\n" + "\n".join(bad)


def t55_every_pending_entry_still_matches():
    stale = []
    for path, rx in PENDING:
        with open(os.path.join(ROOT, path), encoding="utf-8") as f:
            if not any(re.search(rx, ln) for ln in f.read().splitlines()):
                stale.append((path, rx))
    assert not stale, f"the track merged: drop these PENDING entries: {stale}"


def t55_the_allow_list_rule_is_not_vacuous():
    assert not _allowed("igorlm/server.py", "the tray switches the routing mode")
    assert not _allowed("README.md", "Click the tray icon")
    assert not _allowed("README.md", "the legacy tray is gone; use the tray menu")
    assert _allowed("README.md", "stops this user's running legacy tray processes")
    assert _allowed("igorlm/ctl.py",
                    'LEGACY_AUTOSTART = (".config", "autostart", "igorlm-tray.desktop")')
    assert not TRAY_WORD.search("never leave a stray tmp file")


TESTS = [t50_the_tray_code_and_its_suites_are_gone,
         t51_the_installer_has_no_gtk_check_and_no_autostart_writer,
         t52_the_migration_removes_a_igorlm_tray_autostart_entry,
         t52_a_foreign_entry_with_the_same_name_is_left_alone,
         t52_a_dry_run_reports_and_removes_nothing,
         it7_the_migration_stops_an_exact_argv_legacy_tray_only,
         it7_a_dry_run_or_skip_services_stops_nothing,
         it7_lookalike_command_lines_are_never_a_legacy_tray,
         t52_install_check_reports_the_migration_in_a_staged_home,
         t52_uninstall_removes_only_a_igorlm_legacy_autostart_entry,
         h1_the_app_grid_launcher_runs_igorlmctl_open_never_tray,
         t53_status_names_the_dashboard_and_the_tray_command_is_gone,
         t54_the_doctrine_names_the_dashboard_and_no_tray,
         t55_a_repo_wide_tray_search_matches_only_the_allow_list,
         t55_every_pending_entry_still_matches,
         t55_the_allow_list_rule_is_not_vacuous]

if __name__ == "__main__":
    failed = 0
    for t in TESTS:
        try:
            t()
            print(f"PASS {t.__name__}")
        except Exception as e:
            failed += 1
            print(f"FAIL {t.__name__}: {type(e).__name__}: {str(e)[:600]}")
    print(f"{len(TESTS) - failed}/{len(TESTS)} passed")
    sys.exit(1 if failed else 0)
