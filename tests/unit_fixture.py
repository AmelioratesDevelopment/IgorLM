"""IgorLM's two units under the REAL Windows service manager, for the suites that stop, restart
or start IgorLM through its units (not a suite: no TESTS list).

Those suites may never touch the user's units. On Linux a test cannot make units of its own
either (they are the user manager's), so there each suite runs the real daemon against its
approved stand-in for `systemctl` (TM-1, TM-3, TM-5, TM-6: named in the suite). On Windows a
unit is a supervisor (igorlm/hostos/supervise.py) that keeps one command, under a name and
in a state directory, and a scheduled task that starts it; a test can have real ones of its
own. So on Windows the same rules are checked with NO stand-in for the manager:

    Units(tag)               two unit names of this suite's own (tests/service_fixture.py:
                             `IgorLM-test-p<pid>-<random>-<tag>-dmn|bal.service`), exported
                             as IGORLM_DAEMON_UNIT and IGORLM_BALANCER_UNIT, in a throwaway
                             service directory (IGORLM_SERVICE_DIR)
    .supervise(unit, argv)   a real supervisor of `unit` around `argv`, started by this
                             process and so in this process's (staged) environment
    .sleeper(unit)           the same around a stand-in that only sleeps: the balancer's
                             unit (never IgorLM's balancer, which no suite here talks to),
                             or "the unit's main process is another program"
    .daemon(port)            the daemon's unit: the real igorlm/server.py on `port`
    .register(unit, argv)    a real scheduled task for `unit` (start at login, `schtasks
                             /Run`); its command runs in the staged environment (env_argv)
    .asked(unit)             what the unit's supervisor was asked since it started, in
                             order ("stop", "restart"): its own lines in the unit's log,
                             which is what the recorded systemctl calls are on Linux
    .started(unit)           the pids its supervisor started, in order
    .main_pid(unit)          the unit's MainPID now, or None
    .down(*units)            wait until none of them is active and no supervisor is left
    .close()                 stop and delete everything made here, and check that nothing
                             is left (service_fixture.Stage.close)

What a supervisor started HERE differs in from an installed unit: Task Scheduler did not
start it (so it has this process's environment, which is what keeps the staged daemon in its
throwaway home), and it has no task unless register() made one. Everything a stop, a restart,
managed_self() and unit_facts() touch is the same: the state file, the named events, the Job
Object, the log.

A task Task Scheduler starts (register(), then service_control.start()) gets the user's LOGON
environment, not this process's. A daemon started that way would serve the real home, so
its command is env_argv(): tests/unit_env.py puts the staged environment back (read from a
file the suite wrote) and only then runs the program, in its own process. With no readable
environment file it exits 2 and runs nothing.

MOCKING (RULE 5): none. The supervisors, the scheduled tasks, the daemon and every process
are real; sleeper() is the fixture's stand-in program for a unit whose command is not under
test. Windows only: Units() raises on any other system (NOT_HERE says what runs there).
"""
import json
import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))
import service_fixture as sf  # noqa: E402
from igorlm import service_control  # noqa: E402
from igorlm.hostos import procs as hostprocs  # noqa: E402
from igorlm.hostos import services as hostservices  # noqa: E402
from igorlm.hostos import supervise  # noqa: E402

TASKS = service_control.manager() == hostservices.TASK_SCHEDULER
SYSTEMD = service_control.manager() == hostservices.SYSTEMD

NOT_HERE = ("a test can have real units of its own only where the service manager is Task "
            "Scheduler; this system's side of the rule is the case beside it that runs the "
            "daemon against the approved stand-in for systemctl")
NOT_SYSTEMD = ("this case drives the approved stand-in for `systemctl`, and the units are "
               "not systemd's on this system: the rule is checked here by the case beside "
               "it, on real supervised units")
SERVER = os.path.join(ROOT, "igorlm", "server.py")
ENV_PROGRAM = os.path.join(ROOT, "tests", "unit_env.py")
_NOTE = re.compile(r"^\d{4}-\d\d-\d\d \d\d:\d\d:\d\d igorlm-supervise\[[^\]]*\]: (.*)$")
_ASKED = re.compile(r"^(stop|restart) requested$")
_STARTED = re.compile(r"^started pid (\d+): ")
_ENDED = re.compile(r"^ended \(\w+\)$")


def env_argv(env_file, program, *args):
    """The command of a scheduled task that must run `program` (a Python file) in the staged
    environment written to `env_file` (write_env): this interpreter, tests/unit_env.py, then
    the program and its arguments. Its words are paths in this tree, so the launcher takes
    the unit for this tree's own."""
    return (sys.executable, ENV_PROGRAM, env_file, program, *args)


def write_env(path, env=None):
    """Write `env` (default: this process's environment as it is NOW) for env_argv()."""
    with open(path, "w", encoding="utf-8") as f:
        json.dump(dict(os.environ if env is None else env), f)
    return path


class Units:
    """This suite's two real units (module docstring)."""

    def __init__(self, tag):
        assert TASKS, NOT_HERE
        self.stage = sf.Stage()
        self.daemon_unit = self.stage.unit(tag + "-dmn")
        self.balancer_unit = self.stage.unit(tag + "-bal")
        os.environ[service_control.DAEMON_UNIT_ENV] = self.daemon_unit
        os.environ[service_control.BALANCER_UNIT_ENV] = self.balancer_unit
        self._count = 0

    # ---- start -------------------------------------------------------------------------
    def supervise(self, unit, argv, *, cwd=None, restart=supervise.NO, restart_sec=1.0,
                  wait_s=sf.WAIT_S, **options):
        """Start a real supervisor of `unit` around `argv` and return the command's pid
        once the supervisor reports it running."""
        name = hostservices.task_name(sf._test_name(unit))
        line = supervise.command_line(supervise.windowless(sys.executable), name,
                                      self.stage.services, [str(a) for a in argv],
                                      restart=restart, restart_sec=restart_sec, **options)
        self.stage.procs.append(subprocess.Popen(
            line, cwd=cwd, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL, creationflags=supervise.CREATE_NO_WINDOW))
        pid = sf.wait_for(lambda: self.main_pid(unit), wait_s)
        assert pid, f"{unit}: its supervisor reported no running command in {wait_s} s\n" \
                    f"{self.log(unit)}"
        return pid

    def sleeper(self, unit):
        """`unit` running the fixture's stand-in that only sleeps; its pid."""
        self._count += 1
        return self.supervise(unit, self.stage.command(f"sleeper{self._count}", "sleep"))

    def daemon_argv(self, port):
        return (sys.executable, SERVER, "--transport", "http", "--host", "127.0.0.1",
                "--port", str(port))

    def daemon(self, port, **options):
        """The daemon's unit running the real daemon on `port` (the caller waits until it
        answers); the pid of the unit's main process. Restart=always, as the unit file has
        it, so that a restart request is kept."""
        options.setdefault("restart", supervise.ALWAYS)
        return self.supervise(self.daemon_unit, self.daemon_argv(port),
                              cwd=os.path.expanduser("~"), **options)

    def register(self, unit, argv, **spec):
        """A real scheduled task for `unit` running `argv` (not started). Not at login
        unless asked: a task a killed suite left behind must start nothing at a logon."""
        spec.setdefault("at_logon", False)
        spec.setdefault("restart_sec", 1.0)
        made = hostservices.register(hostservices.ServiceSpec(
            unit=sf._test_name(unit), argv=tuple(str(a) for a in argv),
            description="IgorLM test service (safe to delete)", **spec),
            service_dir=self.stage.services)
        assert made.ok, made
        return unit

    def unregister(self, unit):
        if hostservices.definition(sf._test_name(unit))[0] is not None:
            done = hostservices.unregister(unit)
            assert done.ok, done

    # ---- read --------------------------------------------------------------------------
    def log(self, unit):
        return self.stage.log(unit)

    def notes(self, unit):
        """The lines of the unit's LAST supervisor in the unit's log, oldest first, without
        the stamp. An earlier supervisor of the same name (an earlier case's) closed its
        own lines with "ended (<state>)"; those are left out."""
        found = (_NOTE.match(line) for line in self.log(unit).splitlines())
        notes = [m.group(1) for m in found if m]
        ends = [i for i, note in enumerate(notes) if _ENDED.match(note)]
        last = len(notes) - 1
        if ends and ends[-1] == last:               # the last supervisor is over: its lines
            ends.pop()
        return notes[ends[-1] + 1:] if ends else notes

    def asked(self, unit):
        """What the unit's supervisor was asked, in order: "stop" and "restart"."""
        found = (_ASKED.match(note) for note in self.notes(unit))
        return [m.group(1) for m in found if m]

    def started(self, unit):
        """The pids the unit's supervisor started, in order."""
        found = (_STARTED.match(note) for note in self.notes(unit))
        return [int(m.group(1)) for m in found if m]

    def main_pid(self, unit):
        return hostservices.main_pid(unit)[0]

    def active(self, unit):
        return service_control.unit_facts(unit).active

    def down(self, *units, seconds=20.0):
        """Wait until none of `units` is active and none has a supervisor left."""
        return sf.wait_for(lambda: not any(self.active(u) or self.stage.state(u).live
                                           for u in units), seconds)

    def gone(self, *pids, seconds=20.0):
        """Wait until none of `pids` is a living process."""
        return sf.wait_for(lambda: not any(hostprocs.alive(p) for p in pids), seconds)

    # ---- the end -----------------------------------------------------------------------
    def stop(self, *units):
        """Stop `units` (default: both) and wait for them, as a case's own cleanup."""
        units = units or (self.balancer_unit, self.daemon_unit)
        for unit in units:
            hostservices.stop(sf._test_name(unit))
        assert self.down(*units), [self.stage.state(u) for u in units]

    def close(self):
        self.stage.close()
