#!/usr/bin/env python3
"""Tests for the launcher's desktop entry and its igorlmctl commands (feature_dashboard Phase 4,
Task 4.2, FR-12).

Pinned:

  * the ONE template, assets/igorlm.desktop.in: Name=IgorLM, the dashboard Comment, and
    Exec=__REPO__/bin/igorlmctl open,
  * `igorlmctl launcher` writes exactly the rendered template, and install.sh's step-8 render
    and up-to-date comparison then call it current (the two writers can no longer drift),
  * T-46: `open`, `dashboard` and `settings` are in the usage header and dispatch; `open --help`
    is the launcher's own help; `dashboard [panel]` and `settings [panel]` print their URL and,
    with no desktop, open nothing and print the way in from another machine (an SSH tunnel
    to the daemon's port) and the terminal commands.

HERMETIC: every command runs with HOME pointed at a temp dir, IGORLM_SKIP_SERVICES=1, the
setup summary off, no display, and the daemon port pointed at a closed port. install.sh is not
run whole (its --check probes the live balancer port): its step-8 render and comparison lines
are run on their own. Nothing is opened, no unit is touched, and nothing is mocked.

Run: python3 tests/test_launch_entry.py
"""
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
CTL = os.path.join(ROOT, "bin", "igorlmctl")
INSTALL = os.path.join(ROOT, "install.sh")
TEMPLATE = os.path.join(ROOT, "assets", "igorlm.desktop.in")
DESKTOP_VARS = ("DISPLAY", "WAYLAND_DISPLAY", "SSH_CONNECTION", "SSH_TTY", "XDG_SESSION_TYPE",
                "IGORLM_REPORT_TIMER", "XDG_STATE_HOME", "XDG_DATA_HOME", "XDG_CONFIG_HOME")


def closed_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return str(s.getsockname()[1])


def staged_env(home):
    env = {k: v for k, v in os.environ.items() if k not in DESKTOP_VARS}
    env.update({"HOME": home, "IGORLM_SKIP_SERVICES": "1", "IGORLM_SKIP_SETUP_SUMMARY": "1",
                "IGORLM_NO_OPEN": "1",          # nothing here may open a real browser
                "IGORLM_DAEMON_PORT": closed_port()})
    return env


def ctl(home, *args, timeout=60):
    return subprocess.run([CTL, *args], capture_output=True, text=True, timeout=timeout,
                          env=staged_env(home), cwd=home)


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
    """`igorlmctl launcher` writes the rendered template, and install.sh's own step-8 render
    and comparison (`[ "$(cat "$path")" = "$content" ]` in install_desktop_entry) call it up to
    date. The two install.sh lines run on their own: a whole `install.sh --check` would also
    probe the live balancer port, which a test must not touch."""
    with open(INSTALL, encoding="utf-8") as f:
        install = f.read()
    render = [line for line in install.splitlines() if line.startswith("LAUNCHER_WANT=")]
    assert len(render) == 1 and "assets/igorlm.desktop.in" in render[0], render
    compare = '[ -f "$path" ] && [ "$(cat "$path" 2>/dev/null)" = "$content" ]'
    assert compare in install, "install_desktop_entry's up-to-date check changed"
    with tempfile.TemporaryDirectory(prefix="igorlm-entry-") as home:
        r = ctl(home, "launcher")
        assert r.returncode == 0, r.stdout + r.stderr
        path = os.path.join(home, ".local", "share", "applications", "igorlm.desktop")
        with open(path, encoding="utf-8") as f:
            assert f.read() == rendered()
        script = (f'REPO="$1"; path="$2"; {render[0]}; content=$LAUNCHER_WANT; '
                  f'if {compare}; then echo up-to-date; else echo stale; fi')
        r = subprocess.run(["bash", "-c", script, "bash", ROOT, path], capture_output=True,
                           text=True, timeout=30, env=staged_env(home))
        assert r.stdout.strip() == "up-to-date", r.stdout + r.stderr


def a_missing_template_leaves_the_launcher_alone():
    """L3: `igorlmctl launcher` renders into a temp file first, so a checkout without the
    template keeps the installed entry and fails loudly."""
    with tempfile.TemporaryDirectory(prefix="igorlm-entry-") as tmp:
        repo = os.path.join(tmp, "repo")
        os.makedirs(os.path.join(repo, "bin"))
        shutil.copy2(CTL, os.path.join(repo, "bin", "igorlmctl"))   # a checkout, no assets/
        home = os.path.join(tmp, "home")
        apps = os.path.join(home, ".local", "share", "applications")
        os.makedirs(apps)
        entry = os.path.join(apps, "igorlm.desktop")
        with open(entry, "w") as f:
            f.write("[Desktop Entry]\nName=kept\n")
        r = subprocess.run([os.path.join(repo, "bin", "igorlmctl"), "launcher"],
                           capture_output=True, text=True, timeout=60, env=staged_env(home),
                           cwd=home)
        with open(entry, encoding="utf-8") as f:
            assert f.read() == "[Desktop Entry]\nName=kept\n", "the entry was clobbered"
        assert r.returncode != 0, r.stdout + r.stderr
        assert "igorlm.desktop.in" in r.stdout + r.stderr, r.stdout + r.stderr
        assert os.listdir(apps) == ["igorlm.desktop"], os.listdir(apps)    # no tmp left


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


def t46_dashboard_and_settings_print_their_url_headless():
    with tempfile.TemporaryDirectory(prefix="igorlm-entry-") as home:
        for args, path in ((("dashboard",), "/dashboard"),
                           (("dashboard", "models"), "/dashboard#models"),
                           (("settings",), "/settings"),
                           (("settings", "models"), "/settings#models")):
            r = ctl(home, *args)
            assert r.returncode == 0, (args, r.stdout, r.stderr)
            first = r.stdout.splitlines()[0]
            assert first.startswith("http://127.0.0.1:") and first.endswith(path), (args, first)
            assert "no desktop here to open it" in r.stdout, r.stdout
            port = first.split(":")[2].split("/")[0]
            assert f"ssh -L {port}:127.0.0.1:{port} <this host>" in r.stdout, r.stdout
            assert "igorlmctl models" in r.stdout and "igorlmctl tui" not in r.stdout, r.stdout
        r = ctl(home, "dashboard", "nosuchpanel")
        assert r.returncode != 0, r.stdout


# bash's own stand-in for `xdg-open` (igorlmctl is a bash script and calls it by that name):
# it appends its argument to opened.log beside itself. First on PATH, so the real opener of
# a desktop the suite may be running on is never reached.
RECORDING_XDG_OPEN = '#!/bin/sh\necho "$1" >> "$(dirname "$0")/opened.log"\n'


def _recorded(log, wait_s):
    deadline = time.monotonic() + wait_s
    while True:
        if os.path.exists(log) and os.path.getsize(log):
            with open(log, encoding="utf-8") as f:
                return f.read().split()
        if time.monotonic() >= deadline:
            return []
        time.sleep(0.05)


def the_opener_switch_stops_igorlmctl_from_opening_on_a_desktop():
    """IGORLM_NO_OPEN=1 (igorlm/hostos/desktop.py's switch, which every test run sets) is
    honoured by `igorlmctl dashboard` and `settings` too: on a desktop the URL is printed,
    the opener is not started, and the line says why. Without the switch the same command
    hands that URL to `xdg-open`: here a recording stand-in, first on PATH."""
    from igorlm.hostos import tools as hosttools
    with tempfile.TemporaryDirectory(prefix="igorlm-entry-") as home:
        bindir = os.path.join(home, "bin")
        os.makedirs(bindir)
        with open(os.path.join(bindir, "xdg-open"), "w", encoding="utf-8", newline="\n") as f:
            f.write(RECORDING_XDG_OPEN)
        os.chmod(os.path.join(bindir, "xdg-open"), 0o755)
        log = os.path.join(bindir, "opened.log")
        env = staged_env(home)
        env.update({"DISPLAY": ":0", "USERPROFILE": home,
                    "PATH": bindir + os.pathsep + env["PATH"]})
        for verb in ("dashboard", "settings"):
            r = subprocess.run([hosttools.bash(), CTL, verb], capture_output=True, text=True,
                               encoding="utf-8", timeout=60, env=env, cwd=home)
            assert r.returncode == 0, (verb, r.stdout, r.stderr)
            assert r.stdout.splitlines()[0].startswith("http://127.0.0.1:"), r.stdout
            assert "not opened: IGORLM_NO_OPEN is set" in r.stdout, r.stdout
        assert _recorded(log, 0.7) == [], "the switch did not stop igorlmctl's opener"
        del env["IGORLM_NO_OPEN"]
        r = subprocess.run([hosttools.bash(), CTL, "dashboard"], capture_output=True, text=True,
                           encoding="utf-8", timeout=60, env=env, cwd=home)
        assert r.returncode == 0, (r.stdout, r.stderr)
        assert _recorded(log, 10.0) == [r.stdout.splitlines()[0]], (_recorded(log, 0), r.stdout)


TESTS = [the_template_is_the_dashboard_launcher,
         launcher_writes_the_template_and_install_check_calls_it_current,
         a_missing_template_leaves_the_launcher_alone,
         t46_usage_names_open_dashboard_and_settings, t46_open_help_is_the_launchers_help,
         t46_dashboard_and_settings_print_their_url_headless,
         the_opener_switch_stops_igorlmctl_from_opening_on_a_desktop]

if __name__ == "__main__":
    failed = 0
    for t in TESTS:
        try:
            t()
            print(f"PASS {t.__name__}")
        except Exception as e:                                       # report and go on
            failed += 1
            print(f"FAIL {t.__name__}: {type(e).__name__}: {e}")
    print(f"{len(TESTS) - failed}/{len(TESTS)} passed")
    sys.exit(1 if failed else 0)
