#!/usr/bin/env python3
"""Tests for igorlm/hostos/services.py and igorlm/hostos/supervise.py: IgorLM's services on
Windows (per-user Task Scheduler tasks, each running a supervisor that keeps the systemd
unit's promises), and the parts of both modules that are the same on every system.

On every system (pure, no process but this one):

  * P-1  manager(): systemd on Linux, Task Scheduler on Windows, none elsewhere; a platform
         that is not this host's is "unsupported" and nothing runs for it,
  * P-2  a unit's task name is the unit without .service/.timer, and is never a path,
  * P-3  split_command_line() is the inverse of subprocess.list2cmdline(),
  * P-4  the restart rule: Restart=always restarts after every exit code but one named by
         RestartPreventExitStatus; Restart=no never; SuccessExitStatus makes a code a success,
  * P-5  a supervisor's command line reads back (parse_args) to what was asked, and the
         command after `--` is what supervised() and task_argv() report as ExecStart,
  * P-6  task_xml(): well-formed; one logon trigger for the user, enabled as asked; the
         user's ordinary rights; none of Task Scheduler's own limits (no 72 h execution
         limit, runs on battery, normal priority, one instance); the action is the
         supervisor around the command, with special characters intact,
  * P-7  with_logon() switches the logon trigger and nothing else,
  * P-8  unit_spec() reads the REAL systemd/igorlm.service, igorlm-balancer.service and
         igorlm-report.{service,timer}: the Windows tasks say what the unit files say,
  * P-9  view(): what a supervisor's state record means now (live; ended; a supervisor that
         was killed reads "failed"; a collected run reads as never there),
  * P-10 Log: a service's log stays under its bound by moving the full file to .1,
  * P-11 (not on Windows) every Task Scheduler call answers "unsupported" and runs nothing;
         the supervisor refuses to run,
  * P-12 what a virtual environment's redirector is, by its files alone: a python.exe in
         a venv that is not the interpreter itself (not a link to <home>'s python, not a
         copy of it); and which child of one is its interpreter: a python*.exe that is
         another file, whatever its command line (Python 3.13's redirector hands its own
         command line on; the one of 3.12 and earlier starts <home>'s python with the
         arguments, so the interpreter's first command line word is the base python).

On Windows only, with REAL processes (tests/service_fixture.py: throwaway units named
IgorLM-test-..., a stand-in command, everything removed and checked at the end). W-1..W-8
and W-12 W-14 run the supervisor directly; W-9..W-11 go through the real Task Scheduler:

  * W-1  Restart=always: a command that exits 1 is started again after RestartSec, again and
         again, and the unit reads "activating" in between,
  * W-2  RestartPreventExitStatus: an exit with 2 is NOT restarted; the unit ends "failed"
         with that code; the supervisor is gone,
  * W-3  a stop ends the command AND every process it started, including one in a process
         group of its own with no console, and returns in well under the stop timeout,
  * W-4  the polite stop: a command that handles SIGBREAK (CTRL_BREAK) gets to finish; one
         that ignores it is ended after TimeoutStopSec, not sooner and not much later,
  * W-5  when the supervisor itself is killed, Windows ends the whole service with it (the
         Job Object's kill-on-close), and the unit then reads "failed", not active,
  * W-6  a restart request ends the old command with its tree and starts a new one at
         once, and during the wait before a restart starts it now; a second
         supervisor of the same name refuses to run (EXIT_BUSY); a request made for
         another state directory does not reach the supervisor (a process with another
         home cannot stop this user's services by their name),
  * W-7  no console window: the supervisor has no console, the command and its child have
         one that is not visible; the command runs at normal priority, in the supervisor's
         directory setting,
  * W-8  the log: the command's output and the supervisor's own lines are in <unit>.log,
         and a small bound is kept (the older half in <unit>.log.1),
  * W-12 a command run by a virtual environment's python.exe (a redirector that runs the
         real interpreter as its child, which is how IgorLM's daemon runs): the unit's main
         pid is the interpreter; a stop ends the redirector, the interpreter and everything
         it started; the polite stop and the exit code pass through the redirector,
  * W-14 the same main-pid rule for the redirector of Python 3.12 and earlier, whose
         interpreter's command line starts with the BASE python (stood in for by the
         Python launcher py.exe, which starts its Python that way; said and passed over
         where py.exe is missing or picks another Python),
  * W-9  a registered task: facts() says loaded with the command; enabled() says the logon
         trigger; the task's XML read through schtasks equals the one read from Task
         Scheduler's store; set_enabled() switches it and back,
  * W-10 start() through Task Scheduler runs the command (main pid, start time); starting
         again changes nothing; set_enabled() while it runs leaves it running; stop();
         unregister() of a missing task is done already; start() of a unit that waits to
         restart runs it now; a task registered anew takes effect at the unit's next
         start, by restart() too, without a stop in between (as a reloaded unit file does),
  * W-11 environment() is the user's logon environment,
  * W-13 the safety net of these suites themselves: what a suite that was KILLED left
         behind (a registered task, a running supervisor and its command) is found by its
         name and removed by the next suite's sweep, and a suite that still runs is left
         alone.

MOCKING (RULE 5): none.

Run: python3 tests/test_hostos_services.py
"""
import os
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench_fixture as fx  # noqa: E402
import service_fixture as sf  # noqa: E402
from igorlm.hostos import WINDOWS  # noqa: E402
from igorlm.hostos import procs as hostprocs  # noqa: E402
from igorlm.hostos import services as hs  # noqa: E402
from igorlm.hostos import supervise as sv  # noqa: E402

ROOT = sf.ROOT
USER = "S-1-5-21-1111111111-2222222222-3333333333-1001"
PYW = r"C:\Program Files\Python313\pythonw.exe"
SCRIPT = r"C:\Apps\IgorLM\igorlm\hostos\supervise.py"
SERVICES = r"D:\State\igorlm\services"
NS = "{" + hs.TASK_NS + "}"
STAGE = None                    # the Windows cases' throwaway services (sf.Stage)


def _stage():
    """The suite's Stage, made at the first Windows case; Skip elsewhere."""
    global STAGE
    if not WINDOWS:
        raise fx.Skip(sf.NOT_HERE)
    if STAGE is None:
        STAGE = sf.Stage()
    return STAGE


def _close_stage():
    if STAGE is not None:
        STAGE.close()


def _gone(pids, seconds=10):
    return sf.wait_for(lambda: not any(hostprocs.alive(p) for p in pids), seconds)


# ---- on every system --------------------------------------------------------------------------
def p1_which_manager_and_where_it_is_unsupported():
    assert hs.manager("linux") == hs.SYSTEMD and hs.manager("win32") == hs.TASK_SCHEDULER
    assert hs.manager("darwin") is None and hs.manager("freebsd14") is None
    assert hs.manager() == (hs.TASK_SCHEDULER if WINDOWS else hs.manager(sys.platform))
    for platform in ("linux", "darwin"):
        assert hs.unsupported_reason(platform).startswith("unsupported"), platform
    here = hs.unsupported_reason("win32")
    if WINDOWS:
        assert here is None or "schtasks.exe not found" in here, here
    else:
        assert here.startswith("unsupported") and sys.platform in here, here


def p2_a_units_task_name_is_never_a_path():
    assert hs.task_name("igorlm.service") == "igorlm"
    assert hs.task_name("igorlm-balancer.service") == "igorlm-balancer"
    assert hs.task_name("igorlm-report.timer") == "igorlm-report"
    assert hs.task_name("igorlm-update-20261119-101500") == "igorlm-update-20261119-101500"
    assert sv.key("IgorLM-Test-AB") == "igorlm-test-ab", "one service whatever the case"
    for bad in ("", ".service", "a b.service", "..\\x", "x/y", "\\Microsoft\\x", "a:b", None,
                "x" * 200, ".hidden"):
        try:
            hs.task_name(bad)
        except ValueError:
            continue
        raise AssertionError(f"{bad!r} was taken for a unit name")
    assert sv.state_path("d", "A.b").endswith("a.b.json")
    # a state directory's id (part of its services' event names): one per directory,
    # however the directory is spelled
    with tempfile.TemporaryDirectory() as d:
        one = sv.directory_id(d)
        assert one == sv.directory_id(d + os.sep) == sv.directory_id(os.path.join(d, ".")), d
        assert one == sv.directory_id(os.path.join(d, "x", "..")) and len(one) == 12
        assert one != sv.directory_id(os.path.join(d, "other"))
        if WINDOWS:
            assert one == sv.directory_id(d.upper()) == sv.directory_id(d.lower())


NASTY = ["plain", "two words", "", 'quo"te', "back\\slash", "trail\\", "trail space\\",
         'a\\"b', "\\\\server\\share\\x y", "tab\there", "ünï cödé", "--port", "1235",
         "C:\\Program Files\\Python313\\python.exe", '""', "a\\\\\"b c", "%PATH%", "&|<>^"]


def p3_split_command_line_is_the_inverse_of_list2cmdline():
    assert hs.split_command_line(subprocess.list2cmdline(NASTY)) == NASTY
    for word in NASTY:
        assert hs.split_command_line(subprocess.list2cmdline([word])) == [word], word
    assert hs.split_command_line("") == [] and hs.split_command_line("   ") == []
    assert hs.split_command_line('a  "b c"\td') == ["a", "b c", "d"]
    if WINDOWS:                     # and it is what a real program receives
        code = "import json, sys; print(json.dumps(sys.argv[1:]))"
        out = subprocess.run(subprocess.list2cmdline([sys.executable, "-c", code, *NASTY]),
                             capture_output=True, text=True, encoding="utf-8",
                             env={**os.environ, "PYTHONUTF8": "1"}, check=True).stdout
        import json
        assert json.loads(out) == NASTY, out


def p4_the_restart_rule():
    always = sv.Policy(sv.ALWAYS, 5.0, frozenset({2}), frozenset())
    for code in (0, 1, 3, 137, sv.EXIT_EXEC, 0xC000013A):
        assert sv.after_exit(always, code) == sv.RESTART, code
    assert sv.after_exit(always, 2) == sv.STOP, "RestartPreventExitStatus=2"
    never = sv.Policy(sv.NO, 5.0, frozenset(), frozenset({3}))
    for code in (0, 1, 2):
        assert sv.after_exit(never, code) == sv.STOP, code
    assert sv.result_of(never, 0) == sv.SUCCESS and sv.result_of(never, 3) == sv.SUCCESS
    assert sv.result_of(never, 1) == sv.EXIT_CODE and sv.result_of(always, 3) == sv.EXIT_CODE
    assert sv.result_of(never, 0, timed_out=True) == sv.TIMEOUT


def p5_a_supervisor_command_line_reads_back():
    command = [r"C:\venv\Scripts\python.exe", r"C:\Apps\IgorLM\igorlm\server.py", "--port",
               "1236", "--", "odd"]
    line = sv.command_line(PYW, "igorlm", SERVICES, command, restart=sv.ALWAYS, restart_sec=5,
                           prevent=(2,), success=(3,), timeout_stop_sec=10,
                           runtime_max_sec=1800, collect=True, direct_log=r"C:\s\update.log",
                           log_max_bytes=4096, script=SCRIPT)
    assert line[:2] == [PYW, SCRIPT], line
    assert sv.supervised(line) == command, "the first -- ends the options; a later one is data"
    opts = sv.parse_args(line[2:])
    assert (opts.name, opts.dir, opts.restart) == ("igorlm", SERVICES, sv.ALWAYS), opts
    assert opts.restart_sec == 5 and opts.restart_prevent_exit_status == [2], opts
    assert opts.success_exit_status == [3] and opts.timeout_stop_sec == 10, opts
    assert opts.runtime_max_sec == 1800 and opts.collect and opts.log_max_bytes == 4096, opts
    assert opts.direct_log == r"C:\s\update.log" and opts.command == command, opts
    plain = sv.parse_args(sv.command_line(PYW, "x", "d", ["a", "b"])[2:])
    assert plain.restart == sv.NO and plain.command == ["a", "b"] and not plain.collect
    assert plain.log_max_bytes == sv.LOG_MAX_BYTES and plain.runtime_max_sec is None
    assert sv.supervised(["python", "other.py", "--", "x"]) is None
    assert sv.supervised([PYW, "/opt/igorlm/igorlm/hostos/supervise.py", "--", "x"]) == ["x"]


DAEMON = hs.ServiceSpec(
    unit="igorlm.service", description='IgorLM daemon <"local"> & more',
    argv=(r"C:\Apps\Igor LM\.venv\Scripts\python.exe", r"C:\Apps\Igor LM\igorlm\server.py",
          "--transport", "http", "--note", 'a "quoted" <&> ünï'),
    cwd=r"C:\Apps\Igor LM", restart_sec=5, restart_prevent_exit_status=(2,), after_sec=2)


def _xml(spec, **kw):
    return hs.task_xml(spec, user=USER, service_dir=SERVICES, python=PYW, script=SCRIPT, **kw)


def p6_the_task_xml_says_what_the_spec_says():
    text = _xml(DAEMON)
    assert text.startswith('<?xml version="1.0" encoding="UTF-16"?>'), text[:60]
    root = ET.fromstring(text.split("?>", 1)[1])
    find = lambda path: root.find("/".join(NS + p for p in path.split("/")))   # noqa: E731
    assert find("RegistrationInfo/Description").text == DAEMON.description
    logons = root.findall(f"{NS}Triggers/{NS}LogonTrigger")
    assert len(logons) == 1 and len(root.find(NS + "Triggers")) == 1, "one trigger: logon"
    assert [c.tag[len(NS):] for c in logons[0]] == ["Enabled", "UserId", "Delay"], "schema order"
    assert logons[0].find(NS + "UserId").text == USER
    assert logons[0].find(NS + "Enabled").text == "true"
    assert logons[0].find(NS + "Delay").text == "PT2S", "After=: ordered after logon"
    assert find("Principals/Principal/UserId").text == USER
    assert find("Principals/Principal/LogonType").text == "InteractiveToken"
    assert find("Principals/Principal/RunLevel").text == "LeastPrivilege", "no admin rights"
    for setting, want in (("ExecutionTimeLimit", "PT0S"), ("MultipleInstancesPolicy", "IgnoreNew"),
                          ("DisallowStartIfOnBatteries", "false"),
                          ("StopIfGoingOnBatteries", "false"), ("Enabled", "true"),
                          ("AllowStartOnDemand", "true"), ("RunOnlyIfIdle", "false"),
                          ("IdleSettings/StopOnIdleEnd", "false"), ("Hidden", "false"),
                          ("RunOnlyIfNetworkAvailable", "false"), ("Priority", "4")):
        assert find("Settings/" + setting).text == want, setting
    assert find("Settings/RestartOnFailure") is None, "the supervisor restarts, not the task"
    assert find("Actions/Exec/Command").text == PYW
    assert find("Actions/Exec/WorkingDirectory").text == DAEMON.cwd
    task = hs.parse_task(text)
    assert task.enabled and task.at_logon and task.command == PYW and task.cwd == DAEMON.cwd
    assert hs.task_argv(task) == DAEMON.argv, hs.task_argv(task)
    opts = sv.parse_args(hs.split_command_line(task.arguments)[1:])
    assert (opts.name, opts.dir) == ("igorlm", SERVICES), opts
    assert (opts.restart, opts.restart_sec, opts.restart_prevent_exit_status,
            opts.timeout_stop_sec) == (sv.ALWAYS, 5, [2], 10), opts
    assert not opts.collect and opts.direct_log is None, "a service: its log is kept, bounded"
    off = hs.parse_task(_xml(hs.ServiceSpec(unit="x.service", argv=("a",), at_logon=False)))
    assert off.enabled and not off.at_logon and off.cwd == "", off
    foreign = hs.parse_task(text.replace(SCRIPT, r"C:\other\thing.py"))
    assert hs.task_argv(foreign)[0] == PYW, "not a supervisor: the whole action is reported"
    for bad in (hs.ServiceSpec(unit="x.service", argv=()),
                hs.ServiceSpec(unit="x.service", argv=("a",), restart="on-failure"),
                hs.ServiceSpec(unit="a/b.service", argv=("a",))):
        try:
            _xml(bad)
        except ValueError:
            continue
        raise AssertionError(f"{bad} was rendered")
    try:
        hs.parse_task("<Other/>")
    except ValueError:
        pass
    else:
        raise AssertionError("XML that is no task was parsed as one")


def p6_a_timer_is_one_repeating_low_priority_task():
    spec = hs.ServiceSpec(unit="igorlm-report.timer", argv=("igorlmctl", "performance"),
                          restart=sv.NO, every_sec=900, after_sec=60, low_priority=True,
                          success_exit_status=(3,), runtime_max_sec=900)
    root = ET.fromstring(_xml(spec).split("?>", 1)[1])
    triggers = list(root.find(NS + "Triggers"))
    assert [t.tag[len(NS):] for t in triggers] == ["LogonTrigger", "RegistrationTrigger"]
    for trigger in triggers:
        assert trigger.find(f"{NS}Repetition/{NS}Interval").text == "PT15M", trigger.tag
        assert trigger.find(NS + "Delay").text == "PT1M", trigger.tag
    assert root.find(f"{NS}Settings/{NS}Priority").text == "7", "Nice=10: below normal"
    opts = sv.parse_args(hs.split_command_line(hs.parse_task(_xml(spec)).arguments)[1:])
    assert (opts.restart, opts.success_exit_status, opts.runtime_max_sec) == (sv.NO, [3], 900)


def p7_with_logon_switches_the_trigger_and_nothing_else():
    on = _xml(DAEMON)
    off = hs.with_logon(on, False)
    assert off.startswith('<?xml version="1.0" encoding="UTF-16"?>')
    assert not hs.parse_task(off).at_logon and hs.parse_task(off).enabled
    assert hs.parse_task(off)._replace(at_logon=True) == hs.parse_task(on)
    back = hs.with_logon(off, True)
    assert hs.parse_task(back) == hs.parse_task(on)
    canon = lambda text: ET.canonicalize(text.split("?>", 1)[1], strip_text=True)   # noqa: E731
    assert canon(back) == canon(on), "switching off and on again changes nothing"
    assert canon(off) == canon(on).replace("<Enabled>true</Enabled><UserId>",
                                            "<Enabled>false</Enabled><UserId>")
    # Task Scheduler's own XML may leave a trigger's Enabled out (it means true): it is put
    # first, where the schema wants it, and a task disabled as a whole is enabled again
    bare = on.replace("      <Enabled>true</Enabled>\n      <UserId>", "      <UserId>") \
             .replace("    <Enabled>true</Enabled>\n    <Hidden>",
                      "    <Enabled>false</Enabled>\n    <Hidden>")
    assert hs.parse_task(bare).at_logon and not hs.parse_task(bare).enabled
    fixed = ET.fromstring(hs.with_logon(bare, False).split("?>", 1)[1])
    trigger = fixed.find(f"{NS}Triggers/{NS}LogonTrigger")
    assert trigger[0].tag == NS + "Enabled" and trigger[0].text == "false"
    assert fixed.find(f"{NS}Settings/{NS}Enabled").text == "false", "off: the task is left"
    again = hs.parse_task(hs.with_logon(bare, True))
    assert again.at_logon and again.enabled, "on: start at logon really is on"
    timer = hs.with_logon(_xml(hs.ServiceSpec(unit="t.timer", argv=("a",), every_sec=60)), False)
    assert "<Enabled>true</Enabled>" not in timer.split("<Settings>")[0], "both triggers off"
    try:
        hs.with_logon(on.split("<Triggers>")[0] + "<Triggers/>" + on.split("</Triggers>")[1], 1)
    except ValueError as e:
        assert "no logon trigger" in str(e), e
    else:
        raise AssertionError("a task with no logon trigger was switched")


def _unit_file(name):
    with open(os.path.join(ROOT, "systemd", name), encoding="utf-8") as f:
        return f.read()


def p8_the_real_unit_files_become_the_windows_tasks():
    repo = os.path.join(tempfile.gettempdir(), "Igor LM")
    venv_python = os.path.join(repo, ".venv", "Scripts", "python.exe")
    daemon = hs.unit_spec(_unit_file("igorlm.service"), "igorlm.service", repo,
                          program=venv_python)
    assert daemon.argv == (venv_python, os.path.join(repo, "igorlm", "server.py"),
                           "--transport", "http", "--host", "127.0.0.1", "--port", "1236"), \
        daemon.argv
    assert daemon.description.startswith("IgorLM MCP daemon"), daemon.description
    assert (daemon.restart, daemon.restart_sec) == (sv.ALWAYS, 5.0), daemon
    assert daemon.restart_prevent_exit_status == (2,), "a refused command line is not looped on"
    assert daemon.timeout_stop_sec == 10.0 and daemon.runtime_max_sec is None, daemon
    assert daemon.after_sec == hs.AFTER_DELAY_S, "After=igorlm-balancer.service"
    assert daemon.at_logon and daemon.every_sec is None and not daemon.low_priority, daemon
    assert daemon.cwd == os.path.expanduser("~"), "where systemd's user manager runs a unit"
    there = hs.unit_spec("[Service]\nExecStart=/bin/x\nWorkingDirectory=__REPO__/work\n",
                         "x.service", repo)
    assert there.cwd == os.path.join(repo, "work") and there.restart == sv.NO, there
    assert there.restart_sec == 0.1 and there.argv == ("/bin/x",), there
    balancer = hs.unit_spec(_unit_file("igorlm-balancer.service"), "igorlm-balancer.service",
                            repo, program="python.exe")
    assert balancer.argv == ("python.exe", os.path.join(repo, "igorlm", "balancer.py"),
                             "--port", "1235"), balancer.argv
    assert (balancer.restart, balancer.restart_sec) == (sv.ALWAYS, 10.0), balancer
    assert balancer.restart_prevent_exit_status == () and balancer.after_sec == 0.0, balancer
    assert balancer.timeout_stop_sec == 10.0, balancer
    report = hs.unit_spec(_unit_file("igorlm-report.service"), "igorlm-report.timer", repo,
                          program=["bash.exe", os.path.join(repo, "bin", "igorlmctl")],
                          timer_text=_unit_file("igorlm-report.timer"))
    assert report.argv == ("bash.exe", os.path.join(repo, "bin", "igorlmctl"), "performance",
                           "--html", "--no-open", "--max-age", "10"), report.argv
    assert (report.restart, report.every_sec, report.after_sec) == (sv.NO, 900.0, 60.0), report
    assert report.success_exit_status == (3,) and report.runtime_max_sec == 900.0, report
    assert report.low_priority, "Nice=10"
    # the two specs an installer asks for read the same files of the tree it installs
    assert hs.daemon_spec(ROOT, venv_python).argv[1] == os.path.join(ROOT, "igorlm", "server.py")
    assert hs.balancer_spec(ROOT, "python.exe").restart_sec == 10.0
    ctl = ["bash.exe", os.path.join(ROOT, "bin", "igorlmctl")]
    assert hs.report_spec(ROOT, ctl).every_sec == 900.0
    assert hs.report_spec(ROOT, ctl).argv[:3] == (*ctl, "performance")
    hs.parse_task(_xml(daemon))                                  # and they render
    for text in ("[Service]\nExecStart=/bin/x\nRestart=on-failure\n", "[Service]\nRestart=no\n",
                 "[Service]\nExecStart=/bin/x\nRestartSec=1 fortnight\n"):
        try:
            hs.unit_spec(text, "x.service", repo)
        except ValueError:
            continue
        raise AssertionError(f"read without complaint: {text!r}")


def p9_what_a_state_record_means_now():
    assert sv.view(None) == sv.view({}) and not sv.view(None).found
    assert sv.view(None).state == sv.INACTIVE and sv.view(None).main_pid is None
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        me = {"pid": os.getpid(), "born": hostprocs.started(os.getpid())}
        main = {"main_pid": child.pid, "main_born": hostprocs.started(child.pid), "since": 5.0}
        live = sv.view({**me, **main, "state": sv.ACTIVE, "argv": ["a", "b"], "result": "success"})
        assert live.found and live.live and live.state == sv.ACTIVE, live
        assert (live.main_pid, live.since, live.argv) == (child.pid, 5.0, ("a", "b")), live
        other = sv.view({**me, **main, "main_born": 1, "state": sv.ACTIVE})
        assert other.live and other.main_pid is None, "a reused pid is not the main process"
        waiting = sv.view({**me, **main, "state": sv.ACTIVATING, "exit_status": 1,
                           "result": sv.EXIT_CODE})
        assert waiting.live and waiting.main_pid is None and waiting.exit_status == 1, waiting
        dead = {"pid": os.getpid(), "born": 1}           # that supervisor is gone
        ended = sv.view({**dead, "state": sv.FAILED, "result": sv.EXIT_CODE, "exit_status": 2})
        assert ended.found and not ended.live and ended.state == sv.FAILED, ended
        assert ended.exit_status == 2 and ended.result == sv.EXIT_CODE, ended
        killed = sv.view({**dead, **main, "state": sv.ACTIVE})
        assert killed.found and not killed.live and killed.state == sv.FAILED, killed
        assert killed.result == sv.SIGNAL and killed.main_pid is None and killed.error, killed
        collected = sv.view({**dead, "state": sv.ACTIVE, "collect": True})
        assert not collected.found and collected.state == sv.INACTIVE, collected
        junk = sv.view({"pid": "x", "born": None, "state": 7, "exit_status": True})
        assert not junk.live and junk.exit_status is None, junk
    finally:
        child.kill()
        child.wait()
    with tempfile.TemporaryDirectory() as d:
        assert sv.read(d, "none") is None
        with open(sv.state_path(d, "bad"), "w") as f:
            f.write("{half")
        assert sv.read(d, "bad") is None, "a torn file is no record"


def p10_a_log_is_kept_under_its_bound():
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "svc.log")
        log = sv.Log(path, max_bytes=1000)
        for i in range(100):
            log.write(b"%03d " % i + b"y" * 95 + b"\n")          # 100 bytes a line
        log.note("svc", "a line of the supervisor's own")
        log.close()
        sizes = [os.path.getsize(path), os.path.getsize(path + ".1")]
        assert all(0 < s <= 1000 for s in sizes), sizes
        assert sorted(os.listdir(d)) == ["svc.log", "svc.log.1"], os.listdir(d)
        with open(path + ".1", "rb") as f1, open(path, "rb") as f0:
            kept = f1.read() + f0.read()
        assert b"099 " in kept and b"000 " not in kept, "the newest lines are the ones kept"
        assert kept.endswith(b"igorlm-supervise[svc]: a line of the supervisor's own\n"), kept[-90:]
        with open(path + ".1", "rb") as f:
            assert f.read().endswith(b"\n"), "a file is cut after a whole line"
        big = sv.Log(os.path.join(d, "one.log"), max_bytes=10)
        big.write(b"z" * 55)                    # one write larger than the bound: still kept
        big.close()                             # under it (a line that long is cut)
        assert os.path.getsize(os.path.join(d, "one.log")) == 5
        assert os.path.getsize(os.path.join(d, "one.log.1")) == 10


def p11_off_windows_nothing_runs():
    if WINDOWS:
        raise fx.Skip("this host is Windows: the calls run for real in the W cases")
    unit = "igorlm-test-no-such-unit-hs.service"
    assert hs.facts(unit).error.startswith("unsupported") and not hs.facts(unit).loaded
    assert hs.main_pid(unit)[0] is None and hs.main_pid(unit)[1].startswith("unsupported")
    assert hs.is_main(unit, os.getpid())[1].startswith("unsupported")
    assert hs.enabled(unit).error.startswith("unsupported")
    assert hs.transient_status(unit).error.startswith("unsupported")
    assert hs.environment()[0] == {} and hs.environment()[1].startswith("unsupported")
    spec = hs.ServiceSpec(unit=unit, argv=("x",))
    for result in (hs.start(unit), hs.stop(unit), hs.restart(unit), hs.set_enabled(unit, True),
                   hs.unregister(unit), hs.register(spec, service_dir="/tmp/none"),
                   hs.run_transient(unit, ["x"], log_path="/tmp/none.log")):
        assert result.ok is False and result.message.startswith("unsupported"), result
    assert sv.main(["--name", "x", "--dir", "/tmp/none", "--", "true"]) == sv.EXIT_USAGE
    assert sv.windowless("/usr/bin/python3") == "/usr/bin/python3"


def p12_a_redirector_by_its_files_and_its_interpreter_by_its_name():
    with tempfile.TemporaryDirectory() as d:
        home, venv = os.path.join(d, "Python"), os.path.join(d, "venv")
        scripts = os.path.join(venv, "Scripts")
        os.makedirs(home), os.makedirs(scripts)

        def write(path, size):
            with open(path, "wb") as f:
                f.write(b"x" * size)
            return path
        base = write(os.path.join(home, "python.exe"), 1000)
        write(os.path.join(home, "pythonw.exe"), 1000)
        launcher = write(os.path.join(scripts, "python.exe"), 2500)
        assert sv.venv_home(base) is None and not sv.redirects(base), "no venv around it"
        with open(os.path.join(venv, "pyvenv.cfg"), "w", encoding="utf-8") as f:
            f.write(f"include-system-site-packages = false\nHome = {home}\nversion = 3.11.9\n")
        assert sv.venv_home(launcher) == home, sv.venv_home(launcher)
        assert sv.redirects(launcher), "a launcher: another file than <home>'s python"
        copy = write(os.path.join(scripts, "pythonw.exe"), 1000)
        assert not sv.redirects(copy), "as large as <home>'s: a copy of the interpreter"
        try:
            os.symlink(base, os.path.join(scripts, "python3.exe"))
        except OSError:                 # no right to make links here (Windows without it)
            pass
        else:
            assert not sv.redirects(os.path.join(scripts, "python3.exe")), "a link to it"
        orphan = write(os.path.join(scripts, "python_d.exe"), 2500)
        assert sv.redirects(orphan), "<home> has no file of that name: still a launcher"
        flat = os.path.join(d, "flat")          # pyvenv.cfg beside the program, not above
        os.makedirs(flat)
        with open(os.path.join(flat, "pyvenv.cfg"), "w", encoding="utf-8") as f:
            f.write("version = 3.11.9\n")
        beside = write(os.path.join(flat, "python.exe"), 2500)
        assert sv.venv_home(beside) == "" and sv.redirects(beside), "no home line: a launcher"
        # its interpreter: a Python that is another file, whatever its command line says
        assert sv.interpreter_of(launcher, base)
        assert sv.interpreter_of(launcher, os.path.join(home, "pythonw.exe"))
        assert sv.interpreter_of(launcher, os.path.join(home, "python3.13t.exe"))
        assert sv.interpreter_of(launcher, "C:\\Other Place\\x64\\PYTHON.EXE"), "any folder"
        assert not sv.interpreter_of(launcher, launcher), "not itself"
        assert not sv.interpreter_of(launcher, "C:\\Windows\\System32\\conhost.exe")
        assert not sv.interpreter_of(launcher, None) and not sv.interpreter_of(None, base)
    me = os.getpid()
    assert sv.main_process(me) == me and sv.is_main(me, me), "this process is its own main"
    assert not sv.is_main(me, os.getppid()) and not sv.is_main(0, me)
    assert f"main={me} pid={me} is_main=True" in sv.account(me, me), sv.account(me, me)


# ---- Windows: the supervisor, with real processes ---------------------------------------------
def w1_restart_always_starts_a_crashed_command_again_after_restart_sec():
    st = _stage()
    name, proc = st.supervise("crash", "exit", 1, 0.2, restart=sv.ALWAYS, restart_sec=1.0)
    starts = st.started("crash", 3)
    gaps = [b["at"] - a["at"] for a, b in zip(starts, starts[1:])]
    # each run lasts 0.2 s, then RestartSec=1 s, then a Python start
    assert all(1.1 <= g <= 4.0 for g in gaps), gaps
    assert len({s["pid"] for s in starts}) == 3, "three different processes"
    seen = set()
    sf.wait_for(lambda: seen.add(st.state(name).state) or sv.ACTIVATING in seen, 5)
    assert sv.ACTIVATING in seen, f"waiting to restart reads activating: {seen}"
    assert proc.poll() is None, "the supervisor stays: it is the one that restarts"
    assert sv.request(st.services, name, sv.STOP) is True
    assert proc.wait(10) == 0
    view = st.state(name)
    assert not view.live and view.state == sv.INACTIVE and view.result == sv.SUCCESS, view
    assert sv.request(st.services, name, sv.STOP) is False, "no supervisor, no event"
    count = len(st.events("crash", "start"))
    time.sleep(1.5)
    assert len(st.events("crash", "start")) == count, "a stopped service is not restarted"
    log = st.log(name)
    assert "exited with code 1" in log and "restarting in 1 s" in log, log
    assert "standin crash exit says hello" in log, "the command's own output is kept"


def w2_an_exit_code_in_the_prevent_set_is_not_restarted():
    st = _stage()
    name, proc = st.supervise("two", "exit", 2, 0.2, restart=sv.ALWAYS, restart_sec=0.5,
                              prevent=(2,))
    assert proc.wait(15) == 0, "the supervisor's own exit code is its own"
    view = st.state(name)
    assert view.found and not view.live and view.state == sv.FAILED, view
    assert (view.result, view.exit_status) == (sv.EXIT_CODE, 2), view
    time.sleep(1.5)
    assert len(st.events("two", "start")) == 1, "exit 2: never started again"
    assert "not restarted (result exit-code, code 2)" in st.log(name), st.log(name)
    # the same command with another code IS restarted: the rule is about the code
    _name, other = st.supervise("three", "exit", 3, 0.2, restart=sv.ALWAYS, restart_sec=0.5,
                                prevent=(2,))
    st.started("three", 2)
    assert other.poll() is None
    # and Restart=no ends after one run, success or not
    name, once = st.supervise("once", "exit", 0, 0.1, restart=sv.NO)
    assert once.wait(15) == 0
    assert st.state(name).state == sv.INACTIVE and st.state(name).exit_status == 0
    name, bad = st.supervise("oncebad", "exit", 5, 0.1, restart=sv.NO, success=(4,))
    assert bad.wait(15) == 0 and st.state(name).state == sv.FAILED, st.state(name)
    assert st.state(name).exit_status == 5
    assert len(st.events("once", "start")) == 1 and len(st.events("oncebad", "start")) == 1


def w3_a_stop_ends_the_command_and_everything_it_started():
    st = _stage()
    name, proc = st.supervise("tree", "tree", restart=sv.ALWAYS, timeout_stop_sec=10)
    start = st.started("tree")[0]
    subs = [st.started("tree-sub")[0], st.started("tree-loose")[0]]
    pids = [start["pid"], start["child"], start["loose"]]
    assert [s["pid"] for s in subs] == pids[1:], (subs, pids)
    assert all(hostprocs.alive(p) for p in pids), pids
    assert st.state(name).main_pid == start["pid"], "the main pid is the command, not a child"
    began = time.monotonic()
    assert sv.request(st.services, name, sv.STOP)
    assert proc.wait(10) == 0
    took = time.monotonic() - began
    assert _gone(pids, 2), [p for p in pids if hostprocs.alive(p)]
    assert took < 5.0, f"a command with no stop handler ends at once, not at the timeout: {took}"
    assert st.state(name).state == sv.INACTIVE


def w4_the_polite_stop_and_its_bound():
    st = _stage()
    name, proc = st.supervise("polite", "polite", restart=sv.ALWAYS, timeout_stop_sec=8)
    pid = st.started("polite")[0]["pid"]
    time.sleep(0.3)                             # its handler is installed before `start`
    began = time.monotonic()
    assert sv.request(st.services, name, sv.STOP) and proc.wait(10) == 0
    assert time.monotonic() - began < 4.0, "it left on its own, before the timeout"
    assert st.events("polite", "break"), "the command saw the stop request (SIGBREAK)"
    assert not hostprocs.alive(pid)
    name, proc = st.supervise("stubborn", "stubborn", restart=sv.ALWAYS, timeout_stop_sec=2)
    pid = st.started("stubborn")[0]["pid"]
    time.sleep(0.3)
    began = time.monotonic()
    assert sv.request(st.services, name, sv.STOP)
    seen = set()
    sf.wait_for(lambda: seen.add(st.state(name).state) or proc.poll() is not None, 10)
    took = time.monotonic() - began
    assert proc.wait(10) == 0 and not hostprocs.alive(pid)
    assert 1.8 <= took <= 6.0, f"ended at TimeoutStopSec=2, not before, not much after: {took}"
    assert st.events("stubborn", "break"), "it was asked first"
    assert sv.DEACTIVATING in seen, f"a unit being stopped reads deactivating: {seen}"
    assert "still running 2 s after the stop request" in st.log(name), st.log(name)


def w5_a_killed_supervisor_takes_the_whole_service_with_it():
    st = _stage()
    name, proc = st.supervise("orphan", "tree", restart=sv.ALWAYS)
    start = st.started("orphan")[0]
    st.started("orphan-sub"), st.started("orphan-loose")
    pids = [start["pid"], start["child"], start["loose"]]
    assert st.state(name).live
    proc.kill()
    proc.wait(10)
    assert _gone(pids, 5), [p for p in pids if hostprocs.alive(p)]
    view = st.state(name)
    assert view.found and not view.live and view.state == sv.FAILED, view
    assert view.result == sv.SIGNAL and view.main_pid is None, view


def w6_restart_start_now_and_single_instance():
    st = _stage()
    name, proc = st.supervise("again", "tree", restart=sv.ALWAYS, restart_sec=30)
    first = st.started("again")[0]
    st.started("again-sub"), st.started("again-loose")
    line = sv.command_line(sv.windowless(sys.executable), name, st.services,
                           [sys.executable, "-c", "pass"])
    second = subprocess.run(line, creationflags=sv.CREATE_NO_WINDOW, timeout=30)
    assert second.returncode == sv.EXIT_BUSY, second.returncode
    assert st.state(name).main_pid == first["pid"], "the first is untouched"
    elsewhere = os.path.join(st.dir, "another-home", "services")
    for what in (sv.STOP, sv.RESTART):
        assert sv.request(elsewhere, name, what) is False, what
    saved = os.environ[hs.DIR_ENV]
    os.environ[hs.DIR_ENV] = elsewhere          # service_control's view from another home
    try:
        assert hs.stop(name + ".service").message == hs.NOT_RUNNING
        assert hs.main_pid(name + ".service") == (None, None)
        assert hs.is_main(name + ".service", first["pid"]) == (False, None)
    finally:
        os.environ[hs.DIR_ENV] = saved
    time.sleep(0.5)
    assert st.state(name).main_pid == first["pid"] and hostprocs.alive(first["pid"]), \
        "a request for another state directory reached this supervisor"
    began = time.monotonic()
    assert sv.request(st.services, name, sv.RESTART)
    starts = st.started("again", 2)
    assert time.monotonic() - began < 10, "a restart does not wait RestartSec"
    assert _gone([first["pid"], first["child"], first["loose"]], 5), "the old tree is gone"
    assert sf.wait_for(lambda: st.state(name).main_pid == starts[1]["pid"], 5)
    assert sv.request(st.services, name, sv.STOP) and proc.wait(10) == 0
    # a restart request during the wait before a restart starts the command now
    name, proc = st.supervise("soon", "exit", 1, 0.1, restart=sv.ALWAYS, restart_sec=60)
    st.started("soon")
    assert sf.wait_for(lambda: st.state(name).state == sv.ACTIVATING, 10), st.state(name)
    assert sv.request(st.services, name, sv.RESTART)
    st.started("soon", 2, seconds=10)
    assert sv.request(st.services, name, sv.STOP) and proc.wait(10) == 0


def w7_no_console_window_normal_priority():
    st = _stage()
    name, proc = st.supervise("quiet", "tree", restart=sv.ALWAYS)
    st.started("quiet")
    # the stand-in's `sleep` mode records what it sees: both children of the command do
    plain, loose = st.started("quiet-sub")[0], st.started("quiet-loose")[0]
    subs = [plain, loose]
    assert plain["has_console"] and not loose["has_console"], \
        "the plain child shares the command's console; the detached one has none"
    assert not any(s["console_visible"] for s in subs), subs
    assert all(s["service_dir"] == st.services for s in subs), subs
    assert sv.windowless(sys.executable).lower().endswith("pythonw.exe"), \
        "this Python has a windowless interpreter, which is what runs the supervisor"
    assert hostprocs.exe(proc.pid).lower().endswith("pythonw.exe"), hostprocs.exe(proc.pid)
    assert sv.request(st.services, name, sv.STOP) and proc.wait(10) == 0


def w8_the_log_holds_the_output_and_stays_bounded():
    st = _stage()
    name, proc = st.supervise("chatty", "chatty", 400, restart=sv.ALWAYS, log_max_bytes=10000)
    st.started("chatty")
    path = sv.log_path(st.services, name)
    assert sf.wait_for(lambda: os.path.exists(path + ".1"), 10), "40 kB through a 10 kB bound"

    def settled():                  # all of the output has passed through the supervisor
        size = os.path.getsize(path)
        time.sleep(0.4)
        return os.path.getsize(path) == size
    assert sf.wait_for(settled, 15), "the output never stopped arriving"
    assert sv.request(st.services, name, sv.STOP) and proc.wait(10) == 0
    sizes = [os.path.getsize(path), os.path.getsize(path + ".1")]
    assert all(s <= 10000 for s in sizes), sizes
    assert sorted(os.listdir(st.services)).count(os.path.basename(path) + ".1") == 1
    with open(path + ".1", encoding="utf-8") as older, open(path, encoding="utf-8") as newest:
        text = older.read() + newest.read()
    assert "igorlm-supervise[" + name + "]: stop requested" in text, text[-300:]
    assert text.rstrip().endswith("ended (inactive)") and "x" * 99 in text, text[-300:]


def _the_interpreter_is_the_main_process(st, name, redirector, interpreter):
    """The unit `name`, whose supervisor started `redirector`, has `interpreter` (the
    redirector's child, which runs the command) as its main process, by every way of
    asking. A failure's LAST line is supervise.account(): the facts the rule decided on."""
    def facts():
        return sv.account(redirector, interpreter)
    assert sv.redirects(hostprocs.exe(redirector)), \
        f"the venv's python.exe was not taken for a redirector\n{facts()}"
    assert st.state(name).main_pid == redirector, (st.state(name), redirector)
    assert sv.main_process(redirector) == interpreter, \
        ("the unit's main process is the interpreter that runs the command, but "
         f"main_process({redirector}) is {sv.main_process(redirector)}\n{facts()}")
    assert hs.main_pid(name) == (interpreter, None), \
        (f"the unit's main process is the interpreter that runs the command, but main_pid "
         f"says {hs.main_pid(name)}\n{facts()}")
    assert sv.main_process(interpreter) == interpreter, \
        f"a child of the interpreter was taken for it\n{facts()}"
    assert sv.is_main(redirector, redirector), "what the supervisor started is main too"
    assert sv.is_main(redirector, interpreter), \
        f"is_main, looking the parent up, says no\n{facts()}"
    assert sv.is_main(redirector, interpreter, parent=redirector), \
        f"is_main, told the parent (as a process says os.getppid()), says no\n{facts()}"
    assert hs.is_main(name, interpreter) == (True, None), \
        f"services.is_main says {hs.is_main(name, interpreter)}\n{facts()}"


def w14_the_redirector_of_python_3_12_and_earlier():
    st = _stage()
    fake, why = st.legacy_redirector()
    if fake is None:
        print(f"  (not run here: {why}. Python 3.12 and earlier are covered where the "
              "suite itself runs on one: W-12)")
        return
    name, proc = st.supervise("legacy", "tree", python=fake, restart=sv.ALWAYS)
    start = st.started("legacy")[0]
    st.started("legacy-sub"), st.started("legacy-loose")
    redirector = start["parent"]
    assert hostprocs.same_exe(hostprocs.exe(redirector), fake), hostprocs.exe(redirector)
    assert sv.read(st.services, name)["main_pid"] == redirector
    mine, its = hostprocs.cmdline(start["pid"]), hostprocs.cmdline(redirector)
    assert mine[0] != its[0] and mine[1:] == its[1:], \
        f"this is not the older redirector's shape (first word differs, the rest not): {mine[0]}"
    _the_interpreter_is_the_main_process(st, name, redirector, start["pid"])
    assert sv.request(st.services, name, sv.STOP) and proc.wait(10) == 0
    assert _gone([redirector, start["pid"], start["child"], start["loose"]], 3)


def w12_a_command_run_by_a_virtual_environments_python():
    st = _stage()
    venv = st.venv_python()
    name, proc = st.supervise("venv", "tree", python=venv, restart=sv.ALWAYS,
                              timeout_stop_sec=10)
    start = st.started("venv")[0]
    sub, loose = st.started("venv-sub")[0], st.started("venv-loose")[0]
    redirector = start["parent"]
    assert hostprocs.same_exe(hostprocs.exe(redirector), venv), hostprocs.exe(redirector)
    assert not hostprocs.same_exe(hostprocs.exe(start["pid"]), venv), \
        "the interpreter is another program, started by the venv's python.exe"
    assert sv.read(st.services, name)["main_pid"] == redirector, "what the supervisor started"
    _the_interpreter_is_the_main_process(st, name, redirector, start["pid"])
    for other in (sub["pid"], sub["parent"], loose["pid"], os.getpid()):
        assert hs.is_main(name, other) == (False, None), \
            f"{other} was taken for the unit's main process\n{sv.account(redirector, other)}"
    pids = [redirector, start["pid"], sub["pid"], sub["parent"], loose["pid"], loose["parent"]]
    assert all(hostprocs.alive(p) for p in pids), pids
    assert sv.request(st.services, name, sv.STOP) and proc.wait(10) == 0
    assert _gone(pids, 3), [p for p in pids if hostprocs.alive(p)]
    # the polite stop reaches the interpreter behind the redirector
    name, proc = st.supervise("venv-polite", "polite", python=venv, restart=sv.ALWAYS,
                              timeout_stop_sec=8)
    seen = st.started("venv-polite")[0]
    time.sleep(0.3)
    began = time.monotonic()
    assert sv.request(st.services, name, sv.STOP) and proc.wait(10) == 0
    assert time.monotonic() - began < 4.0 and st.events("venv-polite", "break")
    assert _gone([seen["pid"], seen["parent"]], 3)
    # and its exit code comes back through it: 2 is not restarted
    name, proc = st.supervise("venv-two", "exit", 2, 0.1, python=venv, restart=sv.ALWAYS,
                              restart_sec=0.5, prevent=(2,))
    assert proc.wait(20) == 0
    view = st.state(name)
    assert (view.state, view.result, view.exit_status) == (sv.FAILED, sv.EXIT_CODE, 2), view
    time.sleep(1.0)
    assert len(st.events("venv-two", "start")) == 1


# ---- Windows: the real Task Scheduler ---------------------------------------------------------
def w15_a_units_command_runs_python_in_utf8_mode():
    """A unit's command runs Python in UTF-8 mode whatever environment its supervisor was
    started in. A scheduled task starts in the user's logon environment, which does not set
    it; the suites always did, so nothing here saw the difference. On the first real install
    (2026-12-23) the daemon read `lms`'s output in the legacy code page, one byte outside it
    ended the reader, and a benchmark session stopped before its run. A value the user set
    themselves is kept."""
    st = _stage()
    plain = {k: v for k, v in os.environ.items() if k.upper() != "PYTHONUTF8"}
    name, proc = st.supervise("utf8", "sleep", env=plain)
    try:
        (start,) = st.started("utf8")
        assert start["utf8"] == 1 and start["stdout"].lower().replace("-", "") == "utf8", start
    finally:
        sv.request(st.services, name, sv.STOP)
        proc.wait(15)
    name, proc = st.supervise("utf8off", "sleep", env=dict(plain, PYTHONUTF8="0"))
    try:
        (start,) = st.started("utf8off")
        assert start["utf8"] == 0, "what the user set is kept"
    finally:
        sv.request(st.services, name, sv.STOP)
        proc.wait(15)


def w9_a_registered_task_is_loaded_and_its_logon_trigger_is_what_enabled_says():
    st = _stage()
    missing = st.unit("missing")
    assert hs.definition(missing) == (None, None)
    facts = hs.facts(missing)
    assert facts.error is None and not facts.loaded and facts.load_state == "not-found", facts
    assert hs.enabled(missing) == hs.Login("not-found", False, None)
    assert hs.unregister(missing).ok, "a task that does not exist is deleted already"
    refused = hs.start(missing, wait_s=3)
    assert refused.ok is False and "schtasks.exe /Run" in refused.message, refused
    assert hs.set_enabled(missing, True).ok is False
    assert hs.stop(missing) == hs.Result(True, ("igorlm-supervise", "stop",
                                                missing[:-len(".service")]), hs.NOT_RUNNING)
    unit = st.register("reg", "sleep", cwd=st.dir)
    facts = hs.facts(unit)
    assert facts.loaded and facts.load_state == "loaded" and not facts.active, facts
    assert facts.state == sv.INACTIVE and facts.main_pid is None and facts.started is None
    assert facts.exec_argv == st.command("reg", "sleep"), facts.exec_argv
    assert hs.enabled(unit) == hs.Login("enabled", True, None), "registered to start at logon"
    asked, error = hs.definition(unit, stored=False)
    assert error is None and asked is not None, error
    task = hs.parse_task(asked)
    assert task.cwd == st.dir and task.command.lower().endswith("pythonw.exe"), task
    assert hostprocs.me() in asked, "the task and its trigger are this user's (by SID)"
    stored = hs._stored_xml(hs.task_name(unit))
    if stored is None:              # then every read goes through schtasks, as above
        print("  (Task Scheduler's store is not readable by this user here: schtasks is asked)")
    else:
        assert hs.parse_task(stored) == task, "both ways of reading agree"
        assert hs.definition(unit) == (stored, None), "the store is read first: no process"
    off = hs.set_enabled(unit, False)
    assert off.ok, off
    assert hs.enabled(unit) == hs.Login("disabled", False, None)
    assert hs.parse_task(hs.definition(unit)[0])._replace(at_logon=True) == task, "only that"
    assert hs.set_enabled(unit, False).ok and hs.enabled(unit).state == "disabled"
    assert hs.set_enabled(unit, True).ok and hs.enabled(unit).enabled
    assert hs.parse_task(hs.definition(unit, stored=False)[0]) == task
    assert hs.unregister(unit).ok and hs.definition(unit) == (None, None)
    # characters outside the console's code page survive every way of reading, and reach
    # the command; an After= delay is kept
    odd = "\u0416\u0443\u043a \u65e5\u672c \u00fcn\u00ef & <x>"
    unit = st.unit("uni")
    spec = hs.ServiceSpec(unit=unit, argv=st.command("uni", "sleep", odd), after_sec=2,
                          description="IgorLM test " + odd, restart_sec=1.0, at_logon=False)
    assert hs.register(spec, service_dir=st.services).ok
    assert hs.facts(unit).exec_argv == spec.argv, hs.facts(unit).exec_argv
    asked, error = hs.definition(unit, stored=False)
    assert error is None and hs.task_argv(hs.parse_task(asked)) == spec.argv, \
        "schtasks' answer is read without loss"
    assert "<Delay>PT2S</Delay>" in asked and odd.split(" & ")[0] in asked, asked[:400]
    assert hs.set_enabled(unit, True).ok and hs.facts(unit).exec_argv == spec.argv, \
        "registering again keeps the command"
    assert hs.start(unit).ok
    assert st.started("uni")[0]["rest"] == [odd], st.started("uni")[0]["rest"]
    assert hs.stop(unit).ok and sf.wait_for(lambda: not st.state(unit).live, 10)


def w9_the_real_unit_files_register_as_tasks():
    """The tasks an installer makes from systemd/*.service, registered under test names
    with start at logon off and NEVER started: Task Scheduler takes them as they are."""
    import dataclasses
    st = _stage()
    venv_python = os.path.join(ROOT, ".venv", "Scripts", "python.exe")
    specs = (hs.daemon_spec(ROOT, venv_python), hs.balancer_spec(ROOT, sys.executable),
             hs.report_spec(ROOT, ["bash.exe", os.path.join(ROOT, "bin", "igorlmctl")]))
    for real in specs:
        unit = st.unit("real-" + hs.task_name(real.unit))
        spec = dataclasses.replace(real, unit=unit, at_logon=False)
        made = hs.register(spec, service_dir=st.services)
        assert made.ok, (real.unit, made)
        task = hs.parse_task(hs.definition(unit, stored=False)[0])
        assert hs.task_argv(task) == real.argv and task.enabled and not task.at_logon, task
        assert task.cwd == os.path.expanduser("~"), task.cwd
        opts = sv.parse_args(hs.split_command_line(task.arguments)[1:])
        assert (opts.restart, opts.restart_sec, opts.timeout_stop_sec) == \
            (real.restart, real.restart_sec, real.timeout_stop_sec), (real.unit, opts)
        assert tuple(opts.restart_prevent_exit_status) == real.restart_prevent_exit_status
        assert hs.enabled(unit).state == "disabled" and not hs.facts(unit).active
        assert hs.unregister(unit).ok
    assert specs[0].restart_prevent_exit_status == (2,) and specs[0].after_sec > 0


def w10_start_stop_and_the_switch_through_task_scheduler():
    st = _stage()
    unit = st.register("svc", "sleep", at_logon=False)
    assert hs.enabled(unit).state == "disabled", hs.enabled(unit)
    before = time.time()
    began = time.monotonic()
    started = hs.start(unit)
    took = time.monotonic() - began
    assert started.ok and started.argv[:2] == ("schtasks.exe", "/Run"), started
    facts = hs.facts(unit)
    assert facts.active and facts.state == sv.ACTIVE and facts.loaded, facts
    start = st.started("svc")[0]
    assert facts.main_pid == start["pid"] and hs.main_pid(unit) == (start["pid"], None), \
        (facts, hs.main_pid(unit), start)
    assert before - 1 <= facts.started <= time.time(), facts
    assert start["priority"] == 0x20, "a task's default priority is below normal: not here"
    assert not start["console_visible"] and start["service_dir"] == st.services, start
    assert took < 10, f"start took {took:.1f} s"
    again = hs.start(unit)
    assert again.ok and hs.main_pid(unit)[0] == start["pid"], "start of a running unit: no-op"
    switched = hs.set_enabled(unit, True)
    assert switched.ok and hs.enabled(unit).enabled, (switched, hs.enabled(unit))
    time.sleep(0.5)
    assert hs.main_pid(unit)[0] == start["pid"] and hostprocs.alive(start["pid"]), \
        "switching start at logon does not touch the running service"
    assert len(st.events("svc", "start")) == 1, st.events("svc", "start")
    stopped = hs.stop(unit)
    assert stopped.ok and stopped.message == hs.QUEUED, stopped
    assert sf.wait_for(lambda: not hs.facts(unit).active, 10), hs.facts(unit)
    assert _gone([start["pid"]], 5) and hs.main_pid(unit) == (None, None), hs.main_pid(unit)
    assert sf.wait_for(lambda: not st.state(unit).live, 10), "the supervisor ends too"
    assert hs.facts(unit).state == sv.INACTIVE and hs.facts(unit).loaded, hs.facts(unit)
    # restart() of a unit that is down starts it; of one that runs, replaces its process
    restarted = hs.restart(unit)
    assert restarted.ok, restarted
    second = st.started("svc", 2)[1]
    assert sf.wait_for(lambda: hs.main_pid(unit)[0] == second["pid"], 5), \
        (hs.main_pid(unit), second)
    assert hs.restart(unit) == hs.Result(True, ("igorlm-supervise", "restart",
                                                hs.task_name(unit)), hs.QUEUED)
    third = st.started("svc", 3)[2]
    assert sf.wait_for(lambda: hs.main_pid(unit)[0] == third["pid"], 5), hs.main_pid(unit)
    assert _gone([second["pid"]], 5), "the process before the restart is gone"
    assert hs.stop(unit).ok and sf.wait_for(lambda: not st.state(unit).live, 10), \
        st.state(unit)
    # a unit whose command exits with a code that is never restarted: start() says so
    # a command that exits with a code that is never restarted WAS started (as systemctl
    # reports a simple unit); what became of it is the unit's state
    bad = st.register("refused", "exit", 2, 0, restart_prevent_exit_status=(2,))
    began_bad = hs.start(bad)
    assert began_bad.ok, began_bad
    assert sf.wait_for(lambda: hs.facts(bad).state == sv.FAILED, 10), hs.facts(bad)
    assert not hs.facts(bad).active and len(st.events("refused", "start")) == 1, \
        (hs.facts(bad), st.events("refused", "start"))
    # a unit waiting out a long RestartSec: start() runs it now
    slow = st.register("slow", "exit", 1, 0.1, restart_sec=60)
    assert hs.start(slow).ok
    st.started("slow")
    assert sf.wait_for(lambda: hs.facts(slow).state == sv.ACTIVATING, 10), hs.facts(slow)
    began = time.monotonic()
    assert hs.start(slow).ok
    assert len(st.started("slow", 2, seconds=10)) >= 2 and time.monotonic() - began < 10
    assert hs.stop(slow).ok and sf.wait_for(lambda: not st.state(slow).live, 10)
    # the task registered anew while its unit runs: the running command is left alone, and
    # the next start of the command (here a restart) is the new one
    unit = st.register("reload-old", "sleep")
    assert hs.start(unit).ok
    old = st.started("reload-old")[0]
    again = hs.register(hs.ServiceSpec(unit=unit, argv=st.command("reload-new", "sleep"),
                                       restart_sec=1.0, cwd=st.out), service_dir=st.services)
    assert again.ok and hs.facts(unit).exec_argv == st.command("reload-new", "sleep")
    time.sleep(0.3)
    assert hs.main_pid(unit)[0] == old["pid"], "registering does not touch what runs"
    assert hs.restart(unit).message == hs.QUEUED
    new = st.started("reload-new")[0]
    assert _gone([old["pid"]], 5) and sf.wait_for(lambda: hs.main_pid(unit)[0] == new["pid"], 5)
    assert os.path.normcase(new["cwd"]) == os.path.normcase(st.out), new["cwd"]
    assert len(st.events("reload-old", "start")) == 1
    assert "the task was registered anew" in st.log(unit), st.log(unit)
    assert hs.stop(unit).ok and sf.wait_for(lambda: not st.state(unit).live, 10)
    absent = st.register("absent", "sleep")
    assert hs.register(hs.ServiceSpec(unit=absent, argv=(os.path.join(st.dir, "no.exe"),),
                                      restart_sec=30), service_dir=st.services).ok
    failed = hs.start(absent)
    assert failed.ok is False and "could not start" in failed.message, failed
    assert hs.facts(absent).state == sv.ACTIVATING, \
        f"Restart=always keeps trying, as systemd: {hs.facts(absent)}"
    assert hs.stop(absent).ok and sf.wait_for(lambda: not st.state(absent).live, 10)


def w11_the_logon_environment():
    _stage()
    env, why = hs.environment()
    assert why is None and isinstance(env, dict) and len(env) > 10, (why, len(env))
    names = {k.upper() for k in env}
    assert {"SYSTEMROOT", "USERPROFILE", "PATH", "TEMP"} <= names, sorted(names)
    assert not any(k.startswith("=") or not k for k in env), "no drive-letter pseudo entries"
    marker = "IGORLM_TEST_NOT_IN_THE_LOGON_ENVIRONMENT"
    os.environ[marker] = "1"
    try:
        assert marker not in hs.environment()[0], "not this process's own environment"
    finally:
        del os.environ[marker]


KILLED_SUITE = r'''
import sys, time
sys.path.insert(0, sys.argv[1])
import service_fixture as sf
from igorlm.hostos import services as hs
stage = sf.Stage()
unit = stage.register("killed", "tree")
assert hs.start(unit).ok
start = stage.started("killed")[0]
stage.started("killed-sub"), stage.started("killed-loose")
print(unit, start["pid"], start["child"], start["loose"], stage.dir, flush=True)
time.sleep(300)
'''


def w13_what_a_killed_suite_left_is_swept_by_the_next():
    st = _stage()
    other = subprocess.Popen([sys.executable, "-c", KILLED_SUITE, os.path.dirname(
        os.path.abspath(__file__))], stdout=subprocess.PIPE, text=True)
    try:
        words = other.stdout.readline().split(None, 4)
        assert len(words) == 5, f"the other suite did not get going: {words}"
        unit, pids, its_dir = words[0], [int(w) for w in words[1:4]], words[4].strip()
        task = hs.task_name(unit)
        assert task in sf.test_tasks() and task in [n for n, _d in
                                                    sf.test_supervisors().values()]
        assert sf.sweep() == [], "a suite that still runs is not swept"
        assert task in sf.test_tasks() and all(hostprocs.alive(p) for p in pids)
    finally:
        other.kill()                # the suite dies with its services still up
        other.wait(30)
        other.stdout.close()
    assert all(hostprocs.alive(p) for p in pids), "a service outlives the suite that made it"
    removed = sf.sweep()
    assert f"task {task}" in removed and any(r.startswith(f"supervisor {task} ")
                                             for r in removed), removed
    assert task not in sf.test_tasks(), sf.test_tasks()
    assert task not in [n for n, _d in sf.test_supervisors().values()]
    assert _gone(pids, 5), [p for p in pids if hostprocs.alive(p)]
    assert sf.wait_for(lambda: not os.path.exists(its_dir), 5), "its temporary directory too"
    assert os.path.isdir(st.services) or not os.path.exists(st.services), "ours is untouched"
    assert os.path.isfile(st.standin)


TESTS = [p1_which_manager_and_where_it_is_unsupported, p2_a_units_task_name_is_never_a_path,
         p3_split_command_line_is_the_inverse_of_list2cmdline, p4_the_restart_rule,
         p5_a_supervisor_command_line_reads_back, p6_the_task_xml_says_what_the_spec_says,
         p6_a_timer_is_one_repeating_low_priority_task,
         p7_with_logon_switches_the_trigger_and_nothing_else,
         p8_the_real_unit_files_become_the_windows_tasks, p9_what_a_state_record_means_now,
         p10_a_log_is_kept_under_its_bound, p11_off_windows_nothing_runs,
         p12_a_redirector_by_its_files_and_its_interpreter_by_its_name,
         w1_restart_always_starts_a_crashed_command_again_after_restart_sec,
         w2_an_exit_code_in_the_prevent_set_is_not_restarted,
         w3_a_stop_ends_the_command_and_everything_it_started,
         w4_the_polite_stop_and_its_bound,
         w5_a_killed_supervisor_takes_the_whole_service_with_it,
         w6_restart_start_now_and_single_instance, w7_no_console_window_normal_priority,
         w8_the_log_holds_the_output_and_stays_bounded,
         w15_a_units_command_runs_python_in_utf8_mode,
         w12_a_command_run_by_a_virtual_environments_python,
         w14_the_redirector_of_python_3_12_and_earlier,
         w9_a_registered_task_is_loaded_and_its_logon_trigger_is_what_enabled_says,
         w9_the_real_unit_files_register_as_tasks,
         w10_start_stop_and_the_switch_through_task_scheduler, w11_the_logon_environment,
         w13_what_a_killed_suite_left_is_swept_by_the_next]

if __name__ == "__main__":
    fx.run(TESTS, cleanup=[_close_stage])
