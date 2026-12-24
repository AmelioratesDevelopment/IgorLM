#!/usr/bin/env python3
"""`igorlmctl` and the units: status, start, stop, restart, logs, register and the uninstall
that is NOT in skip mode, on Linux and on Windows.

Why this exists: these verbs were the part of the bash igorlmctl no suite ran (every other
suite sets IGORLM_SKIP_SERVICES=1, and the verbs talk to the user's real service manager).
The command is now igorlm/ctl.py for both systems, and it asks igorlm/service_control.py for
everything a unit is, so the two managers have to be shown to get the same requests.

Pinned, through this system's launcher of the real command:

  * U-1  `status` prints the unit's state and its start at login in the manager's own words
         ("  service   : <state> (<login>)"), and what Claude Code says about the
         registration;
  * U-2  `start`, `restart` and `stop` each act on the daemon's unit alone, wait for it, and
         print the status that results; a refused word (`start now`) reaches no manager;
  * U-3  `logs` shows the unit's log and keeps following it;
  * U-4  `register` retires the project-scope and user-scope entries and adds the http one;
  * U-5  `uninstall` outside skip mode stops and removes the daemon's unit, the balancer's
         and the report refresh timer's, in that order, unregisters from Claude Code, and
         afterwards the units are gone;
  * U-6  a supervisor's state file that is being replaced still reads as a record
         (igorlm/hostos/supervise.py read). On Windows such a read is refused about once in
         two hundred, and "no record" used to be the answer: `igorlmctl stop` then returned
         while the unit was still stopping (found by the case below, 1 run in 4).

How each system is driven:

  Linux    the units are systemd's, and a test may not start or stop the user's. TM-5
           (APPROVED 2026-11-18 for tests/test_igorlmctl_update.py T-67: "a fake `systemctl`
           executable first on PATH, recording its argv") is used the same way here, with
           `journalctl` beside it: the stand-ins record each argument vector and answer the
           read-only questions (is-active, is-enabled) with fixed words. What is asserted is
           the exact calls, which are the ones the bash command made.
  Windows  no stand-in for the manager: a real scheduled task and its real supervisor, made
           through tests/service_fixture.py (named IgorLM-test-*, in a temporary service
           directory, running a stand-in program that only sleeps), named to the command by
           IGORLM_DAEMON_UNIT. The balancer's and the report timer's names are test names
           too, so the user's own tasks are never named. Everything is deleted at the end,
           and the fixture checks that nothing is left.

  Both     `claude` is a recording stand-in first on PATH (tests/standin.py): the real
           Claude Code registration of whoever runs the suite must not be changed.

Every run has a throwaway home (tests/ctl_fixture.py env()).

Run: python3 tests/test_igorlmctl_units.py
"""
import json
import os
import subprocess
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))
import bench_fixture as fx  # noqa: E402
import ctl_fixture  # noqa: E402
import standin  # noqa: E402
from igorlm import service_control  # noqa: E402
from igorlm.hostos import procs as hostprocs  # noqa: E402

SYSTEMD = service_control.manager() == "systemd"
TASKS = service_control.manager() == "task-scheduler"
URL = "http://127.0.0.1:1236/mcp"
# A stand-in that appends its argv, as one JSON line, to <its own name>.log beside itself, and
# answers systemctl's two read-only questions and `claude mcp get` with fixed words.
RECORDER = r'''
import json, os, sys
here = os.path.dirname(os.path.abspath(__file__))
name = os.path.splitext(os.path.basename(__file__))[0]
with open(os.path.join(here, name + ".log"), "a", encoding="utf-8") as f:
    f.write(json.dumps(sys.argv[1:]) + "\n")
args = sys.argv[1:]
if name == "systemctl" and "is-active" in args:
    print("active")
elif name == "systemctl" and "is-enabled" in args:
    print("enabled")
elif name == "journalctl":
    print("-- a journal line --")
elif name == "claude" and args[:2] == ["mcp", "get"]:
    print("igorlm: http://127.0.0.1:1236/mcp (HTTP) - connected")
'''


def recorded(folder, name):
    """The argument vectors the stand-in `name` in `folder` was started with, in order."""
    try:
        with open(os.path.join(folder, name + ".log"), encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]
    except OSError:
        return []


class World:
    """One throwaway home, a folder of recording stand-ins first on PATH, and the environment
    of an `igorlmctl` run that is NOT in skip mode."""

    def __init__(self, tmp, *standins, **env):
        self.home = os.path.join(tmp, "home")
        self.bin = os.path.join(tmp, "stand-ins")
        os.makedirs(self.bin)
        for name in standins:
            standin.program(self.bin, name, RECORDER)
        path = self.bin + os.pathsep + os.environ.get("PATH", "")
        self.env = ctl_fixture.env(self.home, path, IGORLM_SKIP_SERVICES=None, **env)

    def run(self, *args, timeout=120):
        return subprocess.run(ctl_fixture.argv(ROOT, *args), capture_output=True, text=True,
                              encoding="utf-8", timeout=timeout, stdin=subprocess.DEVNULL,
                              env=self.env, cwd=self.home)

    def calls(self, name):
        return recorded(self.bin, name)


def service_line(out):
    lines = [ln for ln in out.splitlines() if ln.startswith("  service   : ")]
    assert len(lines) == 1, out
    return lines[0][len("  service   : "):]


# ---- Linux: the exact calls --------------------------------------------------------------------
DAEMON, BALANCER = "igorlm.service", "igorlm-balancer.service"
DEFAULT_NAMES = {"IGORLM_DAEMON_UNIT": None, "IGORLM_BALANCER_UNIT": None,
                 "IGORLM_REPORT_UNIT": None}
STATUS_CALLS = [["--user", "is-active", DAEMON], ["--user", "is-enabled", DAEMON]]


def needs_systemd():
    if not SYSTEMD:
        raise fx.Skip("the units are not systemd's on this system: its side of these verbs "
                      "is the cases against real scheduled tasks below")


def u1_status_prints_the_managers_words_and_the_registration():
    needs_systemd()
    with tempfile.TemporaryDirectory(prefix="igorlm-units-") as tmp:
        w = World(tmp, "systemctl", "claude", **DEFAULT_NAMES)
        r = w.run("status")
        assert r.returncode == 0, r.stdout + r.stderr
        assert service_line(r.stdout) == "active (enabled)", r.stdout
        assert f"  claude    : registered ({URL})" in r.stdout, r.stdout
        assert w.calls("systemctl") == STATUS_CALLS, w.calls("systemctl")
        assert w.calls("claude") == [["mcp", "get", "igorlm"]], w.calls("claude")


def u2_start_stop_restart_act_on_the_daemon_unit_and_show_the_status():
    needs_systemd()
    for verb in ("start", "stop", "restart"):
        with tempfile.TemporaryDirectory(prefix="igorlm-units-") as tmp:
            w = World(tmp, "systemctl", "claude", **DEFAULT_NAMES)
            r = w.run(verb)
            assert r.returncode == 0 and "── IgorLM" in r.stdout, (verb, r.stdout, r.stderr)
            assert w.calls("systemctl") == [["--user", verb, DAEMON], *STATUS_CALLS], \
                (verb, w.calls("systemctl"))
            r = w.run(verb, "now")
            assert r.returncode == 2 and "takes no arguments" in r.stderr, (verb, r.stderr)
            assert len(w.calls("systemctl")) == 3, "a refused word reached the manager"


def u3_logs_follows_the_units_journal():
    needs_systemd()
    with tempfile.TemporaryDirectory(prefix="igorlm-units-") as tmp:
        w = World(tmp, "systemctl", "journalctl", **DEFAULT_NAMES)
        r = w.run("logs")
        assert r.returncode == 0 and "-- a journal line --" in r.stdout, (r.stdout, r.stderr)
        assert w.calls("journalctl") == [["--user", "-u", DAEMON, "-f"]], w.calls("journalctl")
        assert w.calls("systemctl") == [], "logs asks the journal, not the manager"


def u4_register_retires_the_old_entries_and_adds_the_http_one():
    with tempfile.TemporaryDirectory(prefix="igorlm-units-") as tmp:
        w = World(tmp, "claude")
        r = w.run("register")
        assert r.returncode == 0, r.stdout + r.stderr
        assert "registered with Claude Code (user scope" in r.stdout, r.stdout
        assert w.calls("claude") == [
            ["mcp", "remove", "igorlm", "-s", "project"],
            ["mcp", "remove", "igorlm", "-s", "user"],
            ["mcp", "add", "--transport", "http", "-s", "user", "igorlm", URL]], w.calls("claude")


def u4b_register_says_so_and_exits_1_when_claude_refuses():
    """`igorlmctl register` exits 1 when `claude mcp add` fails (the owner's decision,
    2026-12-20: it exited 0 either way, so a script could not tell). The stand-in is the
    recorder with an `add` that fails."""
    refusing = RECORDER + 'if name == "claude" and args[:2] == ["mcp", "add"]:\n    sys.exit(1)\n'
    with tempfile.TemporaryDirectory(prefix="igorlm-units-") as tmp:
        w = World(tmp)
        standin.program(w.bin, "claude", refusing)
        r = w.run("register")
        assert r.returncode == 1, r.stdout + r.stderr
        assert "ERROR: claude mcp add failed" in r.stdout + r.stderr, r.stdout + r.stderr
        assert "registered with Claude Code" not in r.stdout, r.stdout
        assert w.calls("claude")[-1][:2] == ["mcp", "add"], w.calls("claude")


def u5_uninstall_outside_skip_mode_retires_the_units_in_order():
    needs_systemd()
    with tempfile.TemporaryDirectory(prefix="igorlm-units-") as tmp:
        w = World(tmp, "systemctl", "claude", **DEFAULT_NAMES)
        units = os.path.join(w.home, ".config", "systemd", "user")
        os.makedirs(units)
        names = (DAEMON, BALANCER, "igorlm-report.service", "igorlm-report.timer")
        for name in names:
            with open(os.path.join(units, name), "w") as f:
                f.write("[Unit]\nDescription=x\n")
        r = w.run("uninstall")
        assert r.returncode == 0, r.stdout + r.stderr
        assert w.calls("systemctl") == [
            ["--user", "disable", "--now", DAEMON],
            ["--user", "disable", "--now", BALANCER],
            ["--user", "disable", "--now", "igorlm-report.timer"],
            ["--user", "stop", "igorlm-report.service"],
            ["--user", "daemon-reload"]], w.calls("systemctl")
        assert w.calls("claude") == [["mcp", "remove", "igorlm", "-s", "user"]], w.calls("claude")
        assert os.listdir(units) == [], f"unit files survived: {os.listdir(units)}"
        assert f"uninstalled {DAEMON} + {BALANCER}" in r.stdout, r.stdout
        assert "IGORLM_SKIP_SERVICES" not in r.stdout, r.stdout


# ---- Windows: real throwaway tasks -------------------------------------------------------------
def u_tasks_the_whole_life_of_a_unit_through_igorlmctl():
    """U-1, U-2, U-3 and U-5 against a real scheduled task and its supervisor (module
    docstring): status of a unit that is down, start, restart (another main process), logs,
    stop, and an uninstall after which the task no longer exists."""
    if not TASKS:
        raise fx.Skip("the units are not scheduled tasks on this system: its side of these "
                      "verbs is the cases with the recorded systemctl calls above")
    import service_fixture
    from igorlm.hostos import services as hostservices
    stage = service_fixture.Stage()
    try:
        with tempfile.TemporaryDirectory(prefix="igorlm-units-", ignore_cleanup_errors=True) as tmp:
            unit = stage.register("ctl", "sleep", at_logon=False)
            balancer = stage.unit("ctl-balancer")                    # named, never registered
            report = stage.unit("ctl-report").replace(".service", ".timer")
            w = World(tmp, "claude", IGORLM_DAEMON_UNIT=unit, IGORLM_BALANCER_UNIT=balancer,
                      IGORLM_REPORT_UNIT=report, IGORLM_SERVICE_DIR=stage.services)

            r = w.run("status")
            assert r.returncode == 0 and service_line(r.stdout) == "inactive (disabled)", r.stdout
            assert f"  claude    : registered ({URL})" in r.stdout, r.stdout

            r = w.run("start")
            assert r.returncode == 0 and service_line(r.stdout).startswith("active "), \
                r.stdout + r.stderr
            first = stage.started("ctl", 1)[0]["pid"]
            assert hostprocs.alive(first), "start reported a unit that does not run"

            r = w.run("restart")
            assert r.returncode == 0 and service_line(r.stdout).startswith("active "), \
                r.stdout + r.stderr
            second = stage.started("ctl", 2)[1]["pid"]
            assert second != first and not hostprocs.alive(first), (first, second)

            r = w.run("start", "now")
            assert r.returncode == 2 and "takes no arguments" in r.stderr, r.stderr
            assert len(stage.events("ctl", "start")) == 2, "a refused word started the unit"

            # the launcher and the command behind it are one tree of processes: started and
            # ended as one (hostprocs.start_tree), so nothing keeps following afterwards
            follow = hostprocs.start_tree(ctl_fixture.argv(ROOT, "logs"),
                                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                          stdin=subprocess.DEVNULL, env=w.env, cwd=w.home)
            try:
                time.sleep(4.0)
                assert follow.poll() is None, "logs ended by itself: it must keep following"
            finally:
                hostprocs.stop_tree(follow)
                seen = follow.communicate(timeout=30)[0].decode("utf-8", "replace")
            assert "standin ctl sleep says hello" in seen, f"logs did not show the unit's log:\n{seen}"

            r = w.run("stop")
            assert r.returncode == 0 and service_line(r.stdout).startswith("inactive"), \
                r.stdout + r.stderr
            assert not hostprocs.alive(second), "stop left the unit's process running"

            assert w.run("start").returncode == 0
            third = stage.started("ctl", 3)[2]["pid"]
            r = w.run("uninstall")
            assert r.returncode == 0, r.stdout + r.stderr
            assert f"uninstalled {unit} + {balancer}" in r.stdout, r.stdout
            assert "IGORLM_SKIP_SERVICES" not in r.stdout, r.stdout
            assert hostservices.definition(unit)[0] is None, "uninstall left the task registered"
            assert not hostprocs.alive(third), "uninstall left the unit's process running"
            assert ["mcp", "remove", "igorlm", "-s", "user"] in w.calls("claude"), w.calls("claude")
            r = w.run("status")
            assert service_line(r.stdout) == "inactive (not-found)", r.stdout
    finally:
        stage.close()


def u6_a_state_file_being_replaced_still_reads_as_a_record():
    import threading
    from igorlm.hostos import files as hostfiles
    from igorlm.hostos import supervise
    with tempfile.TemporaryDirectory(prefix="igorlm-units-") as folder:
        path, done = supervise.state_path(folder, "replaced"), threading.Event()
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"state": "active", "n": -1}, f)

        def replace_it():
            n = 0
            while not done.is_set():
                with open(path + ".tmp", "w", encoding="utf-8") as f:
                    json.dump({"state": "active", "n": n}, f)
                hostfiles.replace(path + ".tmp", path)
                n += 1
        writer = threading.Thread(target=replace_it)
        writer.start()
        try:
            reads = lost = 0
            end = time.monotonic() + 2.0
            while time.monotonic() < end:
                reads += 1
                lost += supervise.read(folder, "replaced") is None
        finally:
            done.set()
            writer.join(30)
        assert reads > 100 and lost == 0, f"{lost} of {reads} reads found no record"
        assert supervise.read(folder, "never-written") is None, "a missing file is no record"


def u7_without_a_claude_command_the_status_reads_claude_codes_own_file():
    """Claude Code installed as an editor extension only has no `claude` command to ask or to
    run. Measured 2026-12-20 on such a Windows machine, after a real install: `igorlmctl
    status` said "NOT registered — run: igorlmctl register", which cannot work there. The
    status now reads ~/.claude.json (read only, the installer's rule), and where the server
    is not in it names the way that works: the /mcp dialog. `register` says the same and
    exits 1. The PATH is sealed (ctl_fixture.sealed_path): no claude, real or stand-in."""
    with tempfile.TemporaryDirectory(prefix="igorlm-units-") as tmp:
        home = os.path.join(tmp, "home")
        env = ctl_fixture.env(home, ctl_fixture.sealed_path(tmp))

        def run(*args):
            return subprocess.run(ctl_fixture.argv(ROOT, *args), capture_output=True, text=True,
                                  encoding="utf-8", timeout=120, stdin=subprocess.DEVNULL,
                                  env=env, cwd=home)

        r = run("status")
        line = [ln for ln in r.stdout.splitlines() if ln.startswith("  claude    : ")]
        assert len(line) == 1 and "NOT registered" in line[0] and "/mcp" in line[0], r.stdout
        assert "igorlmctl register" not in line[0] and URL in line[0], line
        r = run("register")
        assert r.returncode == 1 and "/mcp" in r.stdout + r.stderr, r.stdout + r.stderr
        with open(os.path.join(home, ".claude.json"), "w", encoding="utf-8") as f:
            json.dump({"mcpServers": {"igorlm": {"type": "http", "url": URL}}, "other": 1}, f)
        before = open(os.path.join(home, ".claude.json"), "rb").read()
        r = run("status")
        assert f"  claude    : registered ({URL}; read from ~/.claude.json" in r.stdout, r.stdout
        assert open(os.path.join(home, ".claude.json"), "rb").read() == before, "read only"
        with open(os.path.join(home, ".claude.json"), "w", encoding="utf-8") as f:
            json.dump({"mcpServers": {"igorlm": {"type": "http", "url": "http://x/mcp"}}}, f)
        assert "NOT registered" in run("status").stdout, "another URL is not this server"


def u8_start_and_restart_wait_until_the_daemon_listens():
    """After a start or restart the status is shown once the daemon listens, not the moment
    its process runs (measured 2026-12-20 on Windows 11: 2 to 5 s apart, and the status said
    "endpoint : DOWN" over a daemon starting fine). The wait ends as soon as it listens, and
    gives up after its limit. The wait itself is the function under test; its clock is real."""
    from igorlm import ctl
    answers = iter([False, False, True])
    start = time.monotonic()
    assert ctl.wait_for_endpoint(up=lambda: next(answers), limit=30.0) is True
    assert time.monotonic() - start < 5.0, "it returned as soon as the daemon listened"
    start = time.monotonic()
    assert ctl.wait_for_endpoint(up=lambda: False, limit=0.5) is False
    assert 0.4 <= time.monotonic() - start < 5.0
    assert ctl.wait_for_endpoint(up=lambda: False, limit=0.0) is False, "0 does not wait"
    src = ctl_fixture.function_source("unit_verb")
    assert 'verb != "stop"' in src and "wait_for_endpoint()" in src, src


def u9_status_and_register_use_the_editor_extensions_own_claude_program():
    """With no `claude` on PATH and a Claude Code editor extension that ships its own copy
    of the program, `igorlmctl status` asks that program and `igorlmctl register` registers
    through it (claude_config.claude_program, the installer's rule). The PATH is sealed; the
    stand-in is this suite's recorder, in the extension's folder."""
    from igorlm import claude_config
    with tempfile.TemporaryDirectory(prefix="igorlm-units-") as tmp:
        home = os.path.join(tmp, "home")
        folder = os.path.join(home, ".vscode", "extensions",
                              "anthropic.claude-code-9.9.9-test", *claude_config.BUNDLED_PROGRAM)
        os.makedirs(folder)
        standin.program(folder, "claude", RECORDER)
        env = ctl_fixture.env(home, ctl_fixture.sealed_path(tmp))

        def run(*args):
            return subprocess.run(ctl_fixture.argv(ROOT, *args), capture_output=True, text=True,
                                  encoding="utf-8", timeout=120, stdin=subprocess.DEVNULL,
                                  env=env, cwd=home)

        r = run("status")
        assert f"  claude    : registered ({URL})" in r.stdout, r.stdout + r.stderr
        r = run("register")
        assert r.returncode == 0 and "registered with Claude Code" in r.stdout, \
            r.stdout + r.stderr
        assert recorded(folder, "claude")[-1] == [
            "mcp", "add", "--transport", "http", "-s", "user", "igorlm", URL]


TESTS = [u1_status_prints_the_managers_words_and_the_registration,
         u2_start_stop_restart_act_on_the_daemon_unit_and_show_the_status,
         u3_logs_follows_the_units_journal,
         u4_register_retires_the_old_entries_and_adds_the_http_one,
         u4b_register_says_so_and_exits_1_when_claude_refuses,
         u5_uninstall_outside_skip_mode_retires_the_units_in_order,
         u_tasks_the_whole_life_of_a_unit_through_igorlmctl,
         u6_a_state_file_being_replaced_still_reads_as_a_record,
         u7_without_a_claude_command_the_status_reads_claude_codes_own_file,
         u8_start_and_restart_wait_until_the_daemon_listens,
         u9_status_and_register_use_the_editor_extensions_own_claude_program]

if __name__ == "__main__":
    fx.run(TESTS)
