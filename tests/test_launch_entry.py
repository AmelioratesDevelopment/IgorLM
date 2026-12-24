#!/usr/bin/env python3
"""Tests for the launcher's desktop entry and its igorlmctl commands (feature_dashboard Phase 4,
Task 4.2, FR-12).

Pinned:

  * the ONE template, assets/igorlm.desktop.in: Name=IgorLM, the dashboard Comment, and
    Exec=__REPO__/bin/igorlmctl open,
  * `igorlmctl launcher` writes exactly the rendered template, and the installer's step-8
    up-to-date comparison then calls it current (the two writers can no longer drift),
  * T-46: `open`, `dashboard` and `settings` are in the usage header and dispatch; `open --help`
    is the launcher's own help; `dashboard [panel]` and `settings [panel]` print their URL and,
    with no desktop, open nothing and print the way in from another machine (an SSH tunnel
    to the daemon's port) and the terminal commands.

The command is igorlm/ctl.py behind this system's launcher (tests/ctl_fixture.py). A run
that must have no desktop, or one, is staged for real by tests/desktop_stage.py.

HERMETIC: every command runs with the home pointed at a temp dir (ctl_fixture.env),
IGORLM_SKIP_SERVICES=1, the setup summary off, and the daemon port pointed at a closed port.
The installer is not run whole (its step 1 asks the service manager): its step-8 comparison
is asked on its own. Nothing is opened, no unit is touched, and nothing is mocked.

Run: python3 tests/test_launch_entry.py
"""
import inspect
import os
import socket
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))
import ctl_fixture  # noqa: E402
import desktop_stage  # noqa: E402
from igorlm.hostos import launchers  # noqa: E402

CTL_SCRIPT = ctl_fixture.SOURCE      # igorlm/ctl.py: what both launchers start
TEMPLATE = os.path.join(ROOT, "assets", "igorlm.desktop.in")


def closed_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return str(s.getsockname()[1])


def staged_env(home, **more):
    """ctl_fixture.env(): a whole environment rooted at the throwaway `home`, with the
    services switched off, nothing opened on the desktop, no variable of the desktop rule,
    and the daemon's port a closed one."""
    return ctl_fixture.env(home, IGORLM_SKIP_SETUP_SUMMARY="1",
                           IGORLM_DAEMON_PORT=closed_port(), **more)


def ctl(home, *args, timeout=60):
    return subprocess.run(ctl_fixture.argv(ROOT, *args), capture_output=True, text=True,
                          encoding="utf-8", timeout=timeout, env=staged_env(home), cwd=home,
                          stdin=subprocess.DEVNULL)


def entry_of(home):
    """Where `igorlmctl launcher` puts the app entry under the throwaway `home`."""
    return launchers.entry_path(home, env=staged_env(home))


def rendered():
    with open(TEMPLATE, encoding="utf-8") as f:
        return f.read().replace("__REPO__", ROOT)


def the_template_is_the_dashboard_launcher():
    text = rendered()
    lines = text.splitlines()
    assert lines[0] == "[Desktop Entry]", lines
    assert "Name=IgorLM" in lines, lines
    assert "Comment=IgorLM dashboard: local-LLM offload for Claude Code" in lines, lines
    assert f"Exec={ROOT}/bin/igorlmctl open" in lines, lines
    assert f"Icon={ROOT}/assets/igorlm.png" in lines, lines
    assert "__REPO__" not in text and text.endswith("\n") and not text.endswith("\n\n")


def launcher_writes_the_template_and_install_check_calls_it_current():
    """`igorlmctl launcher` writes the rendered template, and the installer's own step-8
    comparison (igorlm.hostos.install.entry_current, over the same template) calls it up to
    date. The comparison runs on its own: a whole installer run would also ask the service
    manager, which this test has no reason to."""
    from igorlm import installer
    from igorlm.hostos import install as hostinstall
    step8 = inspect.getsource(installer.Installer.step_8) \
        + inspect.getsource(installer.Installer.desktop_entry)
    assert installer.ENTRY_TEMPLATE == ("assets", "igorlm.desktop.in"), installer.ENTRY_TEMPLATE
    assert "hostinstall.entry_current(path, template, self.repo)" in step8, \
        "step 8's up-to-date check changed"
    with open(os.path.join(ROOT, *installer.ENTRY_TEMPLATE), encoding="utf-8") as f:
        template = f.read()
    with tempfile.TemporaryDirectory(prefix="igorlm-entry-") as home:
        r = ctl(home, "launcher")
        assert r.returncode == 0, r.stdout + r.stderr
        path = entry_of(home)
        assert path.startswith(home + os.sep) and path in r.stdout, (path, r.stdout)
        if not path.endswith(".desktop"):
            # No desktop-entry file here (Windows: a Start Menu shortcut): the same command
            # writes the shortcut under the throwaway home, starting what `igorlmctl open`
            # runs (igorlm.launch in this tree), described by the template's Comment.
            found = launchers.read_entry(path)
            assert found and found["exec"][1:] == ["-X", "utf8", "-m", "igorlm.launch"], found
            assert os.path.normcase(found["cwd"]) == os.path.normcase(ROOT), found
            assert found["comment"] == "IgorLM dashboard: local-LLM offload for Claude Code"
        else:
            with open(path, encoding="utf-8") as f:
                assert f.read() == rendered()
        assert hostinstall.entry_current(path, template, ROOT), \
            "the installer would rewrite the entry `igorlmctl launcher` just wrote"
        # A template whose description changed makes the entry out of date on both systems
        # (a desktop entry is compared whole, a shortcut by what it starts and says).
        changed = template.replace("Comment=", "Comment=changed: ", 1)
        assert changed != template and not hostinstall.entry_current(path, changed, ROOT)
        assert not hostinstall.entry_foreign(path, ROOT)


def a_missing_template_leaves_the_launcher_alone():
    """L3: `igorlmctl launcher` writes beside the entry and moves the result over it, so a
    checkout without the template keeps the installed entry and fails loudly."""
    with tempfile.TemporaryDirectory(prefix="igorlm-entry-") as tmp:
        repo = os.path.join(tmp, "repo")
        ctl_fixture.deploy(repo)                                  # a checkout, no assets/
        home = os.path.join(tmp, "home")
        entry = entry_of(home)
        apps = os.path.dirname(entry)
        os.makedirs(apps)
        with open(entry, "w", newline="\n") as f:
            f.write("[Desktop Entry]\nName=kept\n")
        r = subprocess.run(ctl_fixture.argv(repo, "launcher"), capture_output=True, text=True,
                           encoding="utf-8", timeout=60, env=staged_env(home), cwd=home,
                           stdin=subprocess.DEVNULL)
        with open(entry, encoding="utf-8") as f:
            assert f.read() == "[Desktop Entry]\nName=kept\n", "the entry was clobbered"
        assert r.returncode != 0, r.stdout + r.stderr
        assert "igorlm.desktop.in" in r.stdout + r.stderr, r.stdout + r.stderr
        assert os.listdir(apps) == [os.path.basename(entry)], os.listdir(apps)    # no tmp left


def t46_usage_names_open_dashboard_and_settings():
    with tempfile.TemporaryDirectory(prefix="igorlm-entry-") as home:
        r = ctl(home, "--help")
    assert r.returncode == 0, r.stderr
    for cmd in ("igorlmctl open", "igorlmctl dashboard", "igorlmctl settings"):
        assert cmd in r.stdout, (cmd, r.stdout[-1500:])


def t46_open_help_is_the_launchers_help():
    with tempfile.TemporaryDirectory(prefix="igorlm-entry-") as home:
        r = ctl(home, "open", "--help")
        assert r.returncode == 0, r.stdout + r.stderr
        assert "usage:" in r.stdout and "/dashboard" in r.stdout, r.stdout
        assert not os.listdir(home), os.listdir(home)            # --help writes nothing


def headless(home, *args):
    """`igorlmctl ARGS` as a process with no desktop, staged for real on this system
    (tests/desktop_stage.py: the environment on Linux, a window station without a display
    on Windows). The staging starts a Python script, so this is igorlm/ctl.py itself, the
    file both launchers start."""
    argv, changes, reason = desktop_stage.command([CTL_SCRIPT, *args], desktop=False)
    r = subprocess.run(argv, capture_output=True, text=True, encoding="utf-8", timeout=60,
                       env={**staged_env(home), **changes}, cwd=home, stdin=subprocess.DEVNULL)
    return r, reason


def t46_dashboard_and_settings_print_their_url_headless():
    with tempfile.TemporaryDirectory(prefix="igorlm-entry-") as home:
        for args, path in ((("dashboard",), "/dashboard"),
                           (("dashboard", "models"), "/dashboard#models"),
                           (("settings",), "/settings"),
                           (("settings", "models"), "/settings#models")):
            r, _reason = headless(home, *args)
            assert r.returncode == 0, (args, r.stdout, r.stderr)
            first = r.stdout.splitlines()[0]
            assert first.startswith("http://127.0.0.1:") and first.endswith(path), (args, first)
            assert "no desktop here to open it" in r.stdout, r.stdout
            port = first.split(":")[2].split("/")[0]
            assert f"ssh -L {port}:127.0.0.1:{port} <this host>" in r.stdout, r.stdout
            assert "igorlmctl status" in r.stdout and "igorlmctl tui" not in r.stdout, r.stdout
        r = ctl(home, "dashboard", "nosuchpanel")
        assert r.returncode != 0, r.stdout
        r, reason = headless(home, "headless")
        assert (r.returncode, r.stdout.strip()) == (0, reason), (r.returncode, r.stdout, reason)


def the_opener_switch_stops_igorlmctl_from_opening_on_a_desktop():
    """IGORLM_NO_OPEN=1 (igorlm/hostos/desktop.py's switch, which every test run sets) is
    honoured by `igorlmctl dashboard` and `settings` too: on a desktop the URL is printed,
    the opener is not started, and the line says why. Without the switch the same command
    hands that URL to the desktop's opener: here a recording stand-in named in
    IGORLM_OPEN_COMMAND (tests/desktop_stage.py), with which the opener tries nothing else,
    so the real browser of a desktop the suite may be running on is never reached."""
    # The stand-in opener is started and not waited for, with this directory as its working
    # directory: on Windows it may still hold it for a moment when the case ends.
    with tempfile.TemporaryDirectory(prefix="igorlm-entry-", ignore_cleanup_errors=True) as home:
        opener, log = desktop_stage.recording_opener(os.path.join(home, "bin"))
        try:
            argv, changes, _none = desktop_stage.command([CTL_SCRIPT], desktop=True)
        except desktop_stage.NoDesktop as e:
            raise Skip(str(e))
        env = {**staged_env(home), **changes, desktop_stage.hostdesktop.OPEN_COMMAND_VAR: opener}
        for verb in ("dashboard", "settings"):
            r = subprocess.run([*argv, verb], capture_output=True, text=True,
                               encoding="utf-8", timeout=60, env=env, cwd=home,
                               stdin=subprocess.DEVNULL)
            assert r.returncode == 0, (verb, r.stdout, r.stderr)
            assert r.stdout.splitlines()[0].startswith("http://127.0.0.1:"), r.stdout
            assert "not opened: IGORLM_NO_OPEN is set" in r.stdout, r.stdout
        assert desktop_stage.opened(log, 0.7) == [], "the switch did not stop igorlmctl's opener"
        del env["IGORLM_NO_OPEN"]
        r = subprocess.run([*argv, "dashboard"], capture_output=True, text=True,
                           encoding="utf-8", timeout=60, env=env, cwd=home,
                           stdin=subprocess.DEVNULL)
        assert r.returncode == 0, (r.stdout, r.stderr)
        assert desktop_stage.opened(log, 10.0) == [r.stdout.splitlines()[0]], \
            (desktop_stage.opened(log), r.stdout)


def a_launcher_started_with_no_output_streams_does_what_it_does_with_them():
    """The Start Menu entry starts the launcher on pythonw.exe: no console, and no stdout or
    stderr at all (Python sets both to None). On 2026-12-24 that launcher ended on its first
    progress line, exit 1, and the dashboard never opened, with nothing shown to say why.

    The real launcher is started twice in a throwaway home with units that are nobody's and
    the daemon's port a closed one, so each run ends the same way (it cannot start anything
    and shows its failure page): once with streams, once with none (Windows: a detached
    process; Linux: both descriptors closed). The run without streams ends with the same exit
    code and hands the opener a page too, where the run with streams did (a recording
    stand-in, tests/desktop_stage.py: no real browser is reached)."""
    def launch(home, streams):
        opener, log = desktop_stage.recording_opener(os.path.join(home, "bin"))
        port = closed_port()
        env = staged_env(home, IGORLM_NO_OPEN=None, IGORLM_BALANCER_PORT=port,
                         IGORLM_BALANCER=f"http://127.0.0.1:{port}/v1",
                         **{desktop_stage.hostdesktop.OPEN_COMMAND_VAR: opener})
        argv = [sys.executable, "-X", "utf8", "-m", "igorlm.launch", "--deadline", "1"]
        if streams:
            how = {"stdin": subprocess.DEVNULL, "stdout": subprocess.DEVNULL,
                   "stderr": subprocess.DEVNULL}
        elif os.name == "nt":
            # No stream is named at all: naming one makes subprocess hand the child all
            # three, and a detached child that is handed none has none.
            how = {"creationflags": subprocess.DETACHED_PROCESS}
        else:
            how = {"stdin": subprocess.DEVNULL,
                   "preexec_fn": lambda: (os.close(1), os.close(2))}
        r = subprocess.run(argv, cwd=ROOT, env=env, timeout=180, **how)
        return r.returncode, desktop_stage.opened(log, 10.0)

    with tempfile.TemporaryDirectory(prefix="igorlm-entry-", ignore_cleanup_errors=True) as tmp:
        with_streams = launch(os.path.join(tmp, "a"), True)
        without = launch(os.path.join(tmp, "b"), False)
    assert without[0] == with_streams[0], (with_streams, without)
    assert bool(without[1]) == bool(with_streams[1]), (with_streams, without)


class Skip(Exception):
    """A case that cannot run on this machine; main prints it as SKIP, never as a pass."""


TESTS = [the_template_is_the_dashboard_launcher,
         launcher_writes_the_template_and_install_check_calls_it_current,
         a_missing_template_leaves_the_launcher_alone,
         t46_usage_names_open_dashboard_and_settings, t46_open_help_is_the_launchers_help,
         t46_dashboard_and_settings_print_their_url_headless,
         the_opener_switch_stops_igorlmctl_from_opening_on_a_desktop,
         a_launcher_started_with_no_output_streams_does_what_it_does_with_them]

if __name__ == "__main__":
    failed = skipped = 0
    for t in TESTS:
        try:
            t()
            print(f"PASS {t.__name__}")
        except Skip as why:
            skipped += 1
            print(f"SKIP {t.__name__}: {why}")
        except Exception as e:                                       # report and go on
            failed += 1
            print(f"FAIL {t.__name__}: {type(e).__name__}: {e}")
    ran = len(TESTS) - skipped
    print(f"{ran - failed}/{ran} passed" + (f", {skipped} SKIPPED (see above)" if skipped else ""))
    sys.exit(1 if failed else 0)
