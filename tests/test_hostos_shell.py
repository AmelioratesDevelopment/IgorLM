#!/usr/bin/env python3
"""Tests for what the Claude Code hooks ask the host layer: igorlm/hostos/shell.py (how a
script is started, which file a shell path names, the temp directory) and
igorlm/hostos/ports.py (is a loopback port open, at a hook's speed). One contract on Linux
and Windows.

Every test runs on both systems against real files, real processes and real sockets, and
asserts the same thing on both. Pinned:

  shell
  * script_argv() starts a real Python script, and PYTHON is a Python 3.11+ on PATH (the
    interpreter every hook runs on: `python3` on Linux, `python` on Windows, which has no
    `python3`),
  * native_path() names the same file the shell does: for every spelling of a path that
    this system's bash accepts (the system's own, forward slashes, Git Bash's `/c/...`, a
    name under `/tmp`), bash reads the file by that spelling and Python reads the same bytes
    through native_path(); a native or relative path comes back unchanged,
  * temp_dir() is an existing directory, and the one bash calls /tmp where bash has one.

  ports
  * port_open() is True for a socket listening on 127.0.0.1 or on every address, False for a
    closed port, for a socket that is bound but not listening and for one that listens on
    IPv6 loopback only, and False for anything that is no port,
  * the closed answer costs a hook nothing: under 50 ms at the median (Windows takes 2 s to
    refuse a loopback connection, and 250 ms even with the probe's timeout),
  * importing the module loads neither `socket` nor `ctypes`, and hostos.net's port_open is
    this one function,
  * both modules, and igorlm/gates/launch.py which states the hooks' commands from them,
    parse as Python 3.11 and import nothing but the stdlib and the host layer.

  launch (igorlm/gates/launch.py, the hooks' commands stated once)
  * every hook's settings.json entry is its argv: `command` is argv[0], `args` the rest and
    present only in exec form; the argv starts the hook's own script, in any checkout; where
    a script starts by its path the Read hook is the registered shim, read_gate.sh,
  * the plugin's command is one text for every system, with the placeholder in double quotes.

Nothing is mocked. The bash is hostos.tools.bash() (Git for Windows' on Windows).

Run: python3 tests/test_hostos_shell.py
"""
import os
import socket
import statistics
import subprocess
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))
import gate_stubs  # noqa: E402  (bash_spelling, free_port)
from igorlm.gates import launch  # noqa: E402
from igorlm.hostos import net  # noqa: E402
from igorlm.hostos import ports  # noqa: E402
from igorlm.hostos import shell  # noqa: E402
from igorlm.hostos import tools  # noqa: E402

CLOSED_BUDGET_MS = 50


# ---- shell ----------------------------------------------------------------------------------
def script_argv_starts_a_python_script():
    with tempfile.TemporaryDirectory() as d:
        script = os.path.join(d, "hook with space.py")
        with open(script, "w", encoding="utf-8", newline="\n") as f:
            f.write(f"#!/usr/bin/env {shell.PYTHON}\nimport sys\n"
                    "print('started', sys.version_info >= (3, 11), sys.stdin.read())\n")
        os.chmod(script, 0o755)
        argv = shell.script_argv(script)
        assert argv[-1] == script and len(argv) <= 2, argv
        r = subprocess.run(argv, input="in", capture_output=True, text=True, timeout=60)
        assert (r.returncode, r.stdout.strip()) == (0, "started True in"), (r.stdout, r.stderr)


def python_is_the_systems_python_on_path():
    r = subprocess.run([shell.PYTHON, "-c", "import sys; print(sys.version_info >= (3, 11))"],
                       capture_output=True, text=True, timeout=60)
    assert (r.returncode, r.stdout.strip()) == (0, "True"), (shell.PYTHON, r.stdout, r.stderr)


def _bash_reads(bash, name):
    """What this system's bash reads from the file a command names `name`."""
    r = subprocess.run([bash, "-c", 'cat "$1"', "bash", name], capture_output=True, timeout=60)
    assert r.returncode == 0, (name, r.stderr)
    return r.stdout


def native_path_names_the_file_the_shell_names():
    bash = tools.bash()
    assert bash, tools.BASH_FIX
    with tempfile.TemporaryDirectory() as d:
        d = os.path.realpath(d)
        path = os.path.join(d, "my dir", "f.c")
        os.makedirs(os.path.dirname(path))
        with open(path, "wb") as f:
            f.write(b"one file\n")
        spellings = {path, path.replace(os.sep, "/"), gate_stubs.bash_spelling(path)}
        for name in sorted(spellings):
            assert _bash_reads(bash, name) == b"one file\n", name
            with open(shell.native_path(name), "rb") as f:
                assert f.read() == b"one file\n", (name, shell.native_path(name))
        assert shell.native_path(path) == path, "the system's own spelling is left alone"
        for same in ("f.c", "sub/f.c", "./f.c", "../f.c", "", "~/f.c", "//server/share/f.c"):
            assert shell.native_path(same) == same, same
        folder = shell.native_path(gate_stubs.bash_spelling(d))
        assert os.path.samefile(folder, d), (folder, d)


def the_shells_tmp_is_the_temp_directory():
    bash = tools.bash()
    assert bash, tools.BASH_FIX
    assert os.path.isdir(shell.temp_dir()), shell.temp_dir()
    fd, path = tempfile.mkstemp(prefix="igorlm-shell-", suffix=".c", dir=shell.temp_dir())
    try:
        os.write(fd, b"in tmp\n")
        os.close(fd)
        name = "/tmp/" + os.path.basename(path)
        r = subprocess.run([bash, "-c", 'cat "$1"', "bash", name], capture_output=True,
                           timeout=60)
        if r.returncode == 0:                # this bash's /tmp IS the temp directory
            assert r.stdout == b"in tmp\n", r.stdout
            assert os.path.samefile(shell.native_path(name), path), shell.native_path(name)
        else:                                # Linux with $TMPDIR elsewhere: /tmp is just /tmp
            assert shell.native_path(name) == name, shell.native_path(name)
    finally:
        os.remove(path)


# ---- ports ----------------------------------------------------------------------------------
def _socket(host="127.0.0.1", family=socket.AF_INET, listen=True):
    sock = socket.socket(family, socket.SOCK_STREAM)
    sock.bind((host, 0))
    if listen:
        sock.listen(8)
    return sock, sock.getsockname()[1]


def port_open_is_true_for_a_listener_and_false_for_anything_else():
    for host in ("127.0.0.1", "0.0.0.0"):
        sock, port = _socket(host)
        try:
            assert ports.port_open(port) is True, host
        finally:
            sock.close()
        assert ports.port_open(port) is False, f"{host}: closed again"
    sock, port = _socket(listen=False)
    try:
        assert ports.port_open(port) is False, "bound, not listening"
    finally:
        sock.close()
    for junk in (0, -1, 65536, 70000, None, True, "80", 1.5):
        assert ports.port_open(junk) is False, junk
    assert net.port_open is ports.port_open, "one probe, whoever imports it"
    assert net.PROBE_TIMEOUT_S == ports.PROBE_TIMEOUT_S


def an_ipv6_only_listener_is_not_open_on_ipv4_loopback():
    try:
        sock, port = _socket("::1", socket.AF_INET6)
    except OSError:
        print("  SKIPPED: this machine has no IPv6 loopback")
        return
    try:
        started = time.monotonic()
        assert ports.port_open(port) is False, "127.0.0.1 does not reach a [::1] listener"
        assert time.monotonic() - started < ports.PROBE_TIMEOUT_S + 1.0, "still bounded"
    finally:
        sock.close()


def a_closed_port_answers_at_a_hooks_speed():
    port = gate_stubs.free_port()
    ports.port_open(port)                        # the first call loads what a probe needs
    times = []
    for _ in range(9):
        started = time.perf_counter()
        assert ports.port_open(port) is False
        times.append((time.perf_counter() - started) * 1000)
    median = statistics.median(times)
    print(f"  a closed port: median {median:.2f} ms, max {max(times):.2f} ms")
    assert median < CLOSED_BUDGET_MS, f"median {median:.1f} ms"
    sock, port = _socket()
    try:
        times = []
        for _ in range(9):
            started = time.perf_counter()
            assert ports.port_open(port) is True
            times.append((time.perf_counter() - started) * 1000)
        median = statistics.median(times)
        print(f"  an open port:  median {median:.2f} ms, max {max(times):.2f} ms")
        assert median < CLOSED_BUDGET_MS, f"median {median:.1f} ms"
    finally:
        sock.close()


def importing_the_probe_loads_nothing_heavy():
    code = ("import sys; sys.path.insert(0, sys.argv[1]); "
            "import igorlm.hostos.ports, igorlm.hostos.shell; "
            "print(sorted(m for m in ('socket', 'ctypes', 're', 'shutil') if m in sys.modules))")
    r = subprocess.run([sys.executable, "-S", "-c", code, ROOT], capture_output=True, text=True,
                       timeout=60)
    assert (r.returncode, r.stdout.strip()) == (0, "[]"), (r.stdout, r.stderr)


def the_hook_side_modules_are_stdlib_only_and_parse_as_3_11():
    import ast
    for rel in ("igorlm/hostos/shell.py", "igorlm/hostos/ports.py", "igorlm/gates/launch.py"):
        with open(os.path.join(ROOT, *rel.split("/")), encoding="utf-8") as f:
            tree = ast.parse(f.read(), rel, feature_version=(3, 11))
        roots = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                roots.update(a.name for a in node.names)
            elif isinstance(node, ast.ImportFrom):
                roots.add(node.module or "")
        foreign = sorted(m for m in roots if m.split(".")[0] not in sys.stdlib_module_names
                         and not (m == "igorlm.hostos" or m.startswith("igorlm.hostos.")))
        assert not foreign, f"{rel} imports {foreign}"


def the_registered_commands_are_stated_once():
    other = os.path.join(os.path.abspath(os.sep), "elsewhere", "IgorLM")
    for gate, name in launch.GATES.items():
        script = launch.script(gate)
        assert os.path.isfile(script) and os.path.basename(script) == name, script
        argv, fields = launch.argv(gate), launch.settings_fields(gate)
        assert fields["command"] == argv[0] and fields.get("args", []) == argv[1:], fields
        assert ("args" in fields) == (len(argv) > 1), "no args key means shell form"
        by_path = len(shell.script_argv(script)) == 1      # this system starts a script itself
        started = argv[-1]
        if by_path and gate in launch.SHIMS:
            assert started == os.path.join(launch.gates_dir(), launch.SHIMS[gate]), argv
            assert os.path.isfile(started), started
        else:
            assert started == script, argv
        assert launch.argv(gate, other)[-1].startswith(os.path.join(other, "igorlm", "gates"))
    for hook in list(launch.GATES) + ["session-start"]:
        command = launch.plugin_command(hook)
        assert command.endswith('"${CLAUDE_PLUGIN_ROOT}/scripts/igorlm_hook.py" ' + hook), command
        assert "python3" in command and "python;" in command, command
    r = subprocess.run(gate_stubs.shell_form_argv(
        launch.PLUGIN_COMMAND.replace('"' + launch.PLUGIN_LAUNCHER + '" ', '-c "print(40 + 2)"'),
        ROOT), capture_output=True, text=True, timeout=60)
    assert (r.returncode, r.stdout.strip()) == (0, "42"), \
        f"the command's interpreter choice must start a Python here: {r.stdout!r} {r.stderr!r}"


TESTS = [script_argv_starts_a_python_script,
         python_is_the_systems_python_on_path,
         native_path_names_the_file_the_shell_names,
         the_shells_tmp_is_the_temp_directory,
         port_open_is_true_for_a_listener_and_false_for_anything_else,
         an_ipv6_only_listener_is_not_open_on_ipv4_loopback,
         a_closed_port_answers_at_a_hooks_speed,
         importing_the_probe_loads_nothing_heavy,
         the_hook_side_modules_are_stdlib_only_and_parse_as_3_11,
         the_registered_commands_are_stated_once]

if __name__ == "__main__":
    failed = 0
    for t in TESTS:
        try:
            t()
            print(f"PASS {t.__name__}")
        except Exception as e:                           # report every failure, keep going
            failed += 1
            print(f"FAIL {t.__name__}: {type(e).__name__}: {e}")
    print(f"{len(TESTS) - failed}/{len(TESTS)} passed")
    sys.exit(1 if failed else 0)
