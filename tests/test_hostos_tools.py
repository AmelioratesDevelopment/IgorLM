#!/usr/bin/env python3
"""Tests for igorlm/hostos/tools.py (external programs) and for the process functions the
daemon's own internals added to igorlm/hostos/procs.py: one contract on Linux and Windows.

Every test runs on both systems against real files and real processes (this one and children
it starts) and asserts the same thing on both. Pinned:

  tools
  * program() finds a program a test installed in a directory and starts it; a file that is
    no program there (no execute bit on Linux, no program extension on Windows) is not one;
    exe_name() is the name program() looks for,
  * is_program() is the system's own answer, on every Python: for each of a dozen real files
    (a plain file, scripts with and without what the system starts them by, the extension in
    other letter cases, files the shell opens but no process start runs, a directory) it
    says "program" exactly when starting the file by its path starts a process,
  * on_path() looks in the folders PATH names and nowhere else: a program lying in the
    current directory is not found by name (Python 3.11's shutil.which finds it on Windows,
    3.13's does not), a path to a file that is no program is not one (3.11's takes any
    existing file there), and what it finds starts,
  * bash() is a real bash on THIS machine's file system (it sees a temp file by the path
    Python gave it, which the WSL launcher a bare `bash` means on Windows would not),
    $IGORLM_BASH overrides it, and a wrong $IGORLM_BASH is "no bash", never another one,
  * find() finds grep on a machine that has one and nothing for a name that is no tool,
  * unix_env() lets grep's PCRE mode run and leaves a caller's own locale alone; slashed()
    keeps naming the same file with no backslash in it,
  * library_env() puts a directory first where the loader looks and mutates nothing;
    library_stem() reads Linux and Windows library names the same way.

  procs (the part appended for igorlm/server.py)
  * killed() tells a process this module stopped from one that exited by itself,
  * a program that called abort() has the return code ABORTED_EXIT, and died_of() names it;
    ordinary exit codes have no name,
  * running_since() is started() while a process runs and None once it has exited, also
    before anyone collected it,
  * environ() is a child's environment; orphaned() is False for a process whose parent
    lives and for a pid that is gone, and True once the process that started it has exited,
  * meminfo() is a /proc/meminfo text whose numbers agree with memory(),
  * lock_holders() never raises and names nobody for a file nobody locked,
  * end_group() stops a process and is silent for one that is gone,
  * stop_tree() stops a start_tree() child with everything it started, including a
    grandchild whose own parent has already exited, and leaves a kill's return code,
  * a detached_kwargs() child outlives the process that started it.

Real processes and files; nothing is mocked.

Run: python3 tests/test_hostos_tools.py
"""
import os
import subprocess
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))
import standin  # noqa: E402
from igorlm.hostos import procs  # noqa: E402
from igorlm.hostos import tools  # noqa: E402

WAIT_S = 20
START_S = 5                     # how long _starts() watches a program it started
SLEEP_CODE = "import time; time.sleep(120)"
SLEEP = [sys.executable, "-c", SLEEP_CODE]
# An expression that starts a sleeping process holding none of its starter's pipes.
SPAWN = (f"subprocess.Popen([sys.executable, '-c', {SLEEP_CODE!r}], stdin=subprocess.DEVNULL, "
         "stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)")
# Starts a grandchild, prints its pid, sleeps.
WITH_GRANDCHILD = [sys.executable, "-c",
                   f"import subprocess, sys, time; g = {SPAWN}; "
                   "print(g.pid, flush=True); time.sleep(120)"]
# Starts a grandchild, prints its pid, and exits at once.
LEAVES_ONE = [sys.executable, "-c", f"import subprocess, sys; print({SPAWN}.pid, flush=True)"]
# Runs LEAVES_ONE's code as a middle process (which EXITS, so the grandchild's own parent is
# gone), prints the grandchild's pid, then sleeps.
WITH_ORPHAN = [sys.executable, "-c",
               "import subprocess, sys, time; "
               "mid = subprocess.run([sys.executable, '-c', sys.argv[1]], "
               "capture_output=True, text=True); "
               "print(mid.stdout.strip(), flush=True); time.sleep(120)", LEAVES_ONE[2]]


def _gone(pid, seconds=WAIT_S):
    """Wait until `pid` is no longer running; whether it went."""
    deadline = time.monotonic() + seconds
    while procs.running_since(pid) is not None and time.monotonic() < deadline:
        time.sleep(0.05)
    return procs.running_since(pid) is None


def _reap(*started):
    """Stop what a test started: Popen objects (with their trees) and bare pids."""
    for item in started:
        if isinstance(item, int):
            procs.end_group(item, now=True)
            continue
        procs.stop_tree(item)
        try:
            item.kill()
        except OSError:
            pass
        item.wait(timeout=WAIT_S)
        for stream in (item.stdout, item.stderr):
            if stream:
                stream.close()


def _started(proc):
    """A child's start time, once the system reports one."""
    deadline = time.monotonic() + WAIT_S
    while procs.started(proc.pid) is None and time.monotonic() < deadline:
        time.sleep(0.02)
    return procs.started(proc.pid)


# ---- tools: programs -------------------------------------------------------------------------
def a_program_is_found_by_name_and_started_by_path():
    """program() finds what a test installed (tests/standin.py: a script with a `#!` line
    and the execute bit on Linux, a `.cmd` shim on Windows) and the path it returns starts,
    with its arguments and its exit code. Nothing by another name is found."""
    with tempfile.TemporaryDirectory() as d:
        installed = standin.program(d, "fake-tool", (
            "import sys\nprint('ran:' + ','.join(sys.argv[1:]))\nsys.exit(7)\n"))
        found = tools.program(d, "fake-tool")
        assert found == installed and os.path.isfile(found), (found, installed)
        r = subprocess.run([found, "one", "two"], capture_output=True, text=True, timeout=WAIT_S)
        assert (r.returncode, r.stdout.strip()) == (7, "ran:one,two"), (r.returncode, r.stdout)
        assert tools.program(d, "other-tool") is None
        assert tools.program(os.path.join(d, "no-such-dir"), "fake-tool") is None


def a_file_that_cannot_be_started_is_no_program():
    """A plain file under the program's bare name (no execute bit; and on Windows no program
    extension) is not a program, and a directory of that name is not one either."""
    with tempfile.TemporaryDirectory() as d:
        with open(os.path.join(d, "llama-server"), "w") as f:
            f.write("not a program\n")
        os.chmod(os.path.join(d, "llama-server"), 0o644)
        assert tools.program(d, "llama-server") is None
        os.mkdir(os.path.join(d, "sub"))
        os.mkdir(os.path.join(d, "sub", tools.exe_name("lms")))
        assert tools.program(os.path.join(d, "sub"), "lms") is None, "a directory is no program"


def _starts(path):
    """Whether the system starts `path` as a program (the process is created; what it then
    does is not judged: one that is still running after a moment was started all the same.
    A bare Python 3.13 on a hosted Windows runner sat at its prompt for the whole wait)."""
    try:
        subprocess.run([path], stdin=subprocess.DEVNULL, capture_output=True, timeout=START_S)
    except subprocess.TimeoutExpired:
        return True
    except OSError:
        return False
    return True


def _candidate(directory, name, kind, exec_bit):
    """A real file `name`: a script with a `#!` line (kind "script"), or a one-line batch
    file ("batch"), with or without the execute bit (which only Linux has)."""
    path = os.path.join(directory, name)
    with open(path, "w", encoding="utf-8", newline="") as f:
        f.write("@exit /b 0\r\n" if kind == "batch" else f"#!{sys.executable}\npass\n")
    os.chmod(path, 0o755 if exec_bit else 0o644)
    return path


def is_program_is_the_systems_own_answer():
    """A file is a program exactly when the system starts it by its path. Linux goes by the
    execute bit, Windows by the extension in any letter case, and neither by anything
    else: not by os.access (True for every file on Windows), not by %PATHEXT% (which lists
    `.vbs`, `.js` and often `.py`: files a process start refuses), not by the Python
    version. Each candidate is really started to learn the system's answer."""
    with tempfile.TemporaryDirectory() as d:
        files = [_candidate(d, name, kind, exec_bit) for name, kind, exec_bit in (
            ("plain", "script", False), ("runs-by-its-bit", "script", True),
            ("notes.txt", "script", True), ("tool.cmd", "batch", False),
            ("Tool2.BAT", "batch", False), ("tool3.CmD", "batch", False),
            ("script.vbs", "script", False), ("script.js", "script", False),
            ("mod.py", "script", False), ("data.json", "script", False))]
        os.makedirs(os.path.join(d, "folder.exe"))
        files += [os.path.join(d, "folder.exe"), os.path.join(d, "absent.exe"),
                  standin.program(d, "fake-tool", "pass\n"), sys.executable]
        answers = {os.path.basename(p): tools.is_program(p) for p in files}
        for path in files:
            assert tools.is_program(path) == _starts(path), (path, answers)
        assert answers[os.path.basename(sys.executable)] is True, answers
        assert answers["plain"] is False and answers["folder.exe"] is False, answers
        assert sorted(set(answers.values())) == [False, True], answers
        # program() is is_program() of the file it names: also for a name given in full.
        installed = tools.program(d, "fake-tool")
        assert installed and tools.is_program(installed), installed
        assert tools.program(d, os.path.basename(installed)) == installed
        assert tools.program(d, "plain") is None and tools.program(d, "folder") is None


def on_path_looks_in_the_folders_path_names_and_nowhere_else():
    """A program is found by name in the first PATH folder that holds one, and it starts.
    A program lying in the current directory, which PATH does not name, is not found; a
    path instead of a name is that file only when it is a program."""
    with tempfile.TemporaryDirectory() as d:
        bin_dir, here, empty = (os.path.join(d, n) for n in ("bin", "here", "empty"))
        for folder in (bin_dir, here, empty):
            os.makedirs(folder)
        on_it = standin.program(bin_dir, "path-tool", "print('path-tool ran')\n")
        standin.program(here, "cwd-tool", "print('cwd-tool ran')\n")
        plain = _candidate(here, "plain-tool", "script", False)
        env = {"PATH": os.pathsep.join([empty, bin_dir])}
        cwd = os.getcwd()
        os.chdir(here)
        try:
            found = tools.on_path("path-tool", env)
            assert found == on_it, (found, on_it)
            r = subprocess.run([found], capture_output=True, text=True, timeout=WAIT_S)
            assert (r.returncode, r.stdout.strip()) == (0, "path-tool ran"), r
            assert tools.on_path("cwd-tool", env) is None, "the current directory is not PATH"
            assert tools.find("cwd-tool", env) is None
            assert tools.on_path("plain-tool", {"PATH": here}) is None, "no program by that name"
            assert tools.on_path("no-such-tool", env) is None
            assert tools.on_path(on_it, env) == on_it, "a path to a program is that program"
            assert tools.on_path(plain, env) is None, "a path to a plain file is no program"
            assert tools.on_path(os.path.join(here, "absent"), env) is None
        finally:
            os.chdir(cwd)


def exe_name_is_the_name_program_looks_for():
    """exe_name(name) is a file name program() accepts for `name`: a real program copied
    under it is found. (The interpreter itself is the program: a copy of a real executable
    cannot be told from one, and nothing has to be started.)"""
    name = tools.exe_name("lms")
    assert name in ("lms", "lms.exe") and tools.exe_name(name) == name, name
    with tempfile.TemporaryDirectory() as d:
        target = os.path.join(d, name)
        with open(sys.executable, "rb") as src, open(target, "wb") as dst:
            dst.write(src.read(4096))
        os.chmod(target, 0o755)
        assert tools.program(d, "lms") == target


# ---- tools: bash, grep, paths, locale --------------------------------------------------------
def bash_is_a_real_bash_on_this_machines_file_system():
    """bash() names a bash that runs a script and sees THIS machine's files by the path
    Python uses for them. (On Windows a bare `bash` is the WSL launcher: it would answer,
    and not find the file.) It is never under the Windows folder."""
    shell = tools.bash()
    assert shell and os.path.isabs(shell) and os.path.isfile(shell), shell
    root = os.environ.get("SystemRoot")
    assert not (root and os.path.normcase(os.path.realpath(shell)).startswith(
        os.path.normcase(root) + os.sep)), f"the system's bash launcher was chosen: {shell}"
    with tempfile.TemporaryDirectory() as d:
        marker = os.path.join(d, "marker.txt")
        with open(marker, "w") as f:
            f.write("here\n")
        script = f"echo $((6 * 7)); test -f '{tools.slashed(marker)}' && cat '{tools.slashed(marker)}'"
        r = subprocess.run([shell, "-c", script], capture_output=True, text=True, timeout=WAIT_S)
    assert r.returncode == 0 and r.stdout.split() == ["42", "here"], (r.returncode, r.stdout,
                                                                      r.stderr)


def igorlm_bash_overrides_and_a_wrong_one_is_no_bash():
    """$IGORLM_BASH is taken as given: the file it names is the bash; a file that is not
    there means "no bash" (the caller fails loud with BASH_FIX), never a fallback to another
    one. BASH_FIX names the variable."""
    real = tools.bash()
    env = dict(os.environ)
    env[tools.BASH_ENV] = real
    assert tools.bash(env) == real
    env[tools.BASH_ENV] = os.path.join(tempfile.gettempdir(), "no-such-dir", "bash")
    assert tools.bash(env) is None
    assert tools.BASH_ENV in tools.BASH_FIX and tools.find("bash", env) is None


def bash_is_found_without_path():
    """bash() does not depend on what PATH happens to hold beyond the system's own
    directories: with PATH cut down to the directory of the system's own tools, it is
    still found (Linux: /bin and /usr/bin are those directories; Windows: System32 holds
    only the WSL launcher, and Git for Windows is found from the registry or its standard
    folder)."""
    env = dict(os.environ)
    env.pop(tools.BASH_ENV, None)
    env["PATH"] = (os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "System32")
                   if os.environ.get("SystemRoot") else os.pathsep.join(["/usr/bin", "/bin"]))
    shell = tools.bash(env)
    assert shell and os.path.isfile(shell), shell
    r = subprocess.run([shell, "-c", "echo ok"], capture_output=True, text=True, timeout=WAIT_S)
    assert r.stdout.strip() == "ok", (r.stdout, r.stderr)


def find_gives_a_grep_that_runs_and_nothing_for_no_tool():
    """find("grep") is a grep that runs here (search's fallback engine; on Windows the one
    Git for Windows installs, which is not on PATH), also with PATH cut down as above;
    a name that is no tool gives None."""
    grep = tools.find("grep")
    assert grep and os.path.isfile(grep), grep
    r = subprocess.run([grep, "--version"], capture_output=True, text=True, timeout=WAIT_S,
                       env=tools.unix_env())
    assert r.returncode == 0 and "grep" in r.stdout.lower(), (r.returncode, r.stdout)
    env = dict(os.environ)
    env["PATH"] = (os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "System32")
                   if os.environ.get("SystemRoot") else os.pathsep.join(["/usr/bin", "/bin"]))
    assert tools.find("grep", env), "grep is found without the caller's PATH"
    assert tools.find("igorlm-no-such-tool-xyz") is None


def unix_env_lets_pcre_run_and_slashed_paths_come_back_whole():
    """What search() relies on: under unix_env() grep's PCRE mode runs (without a UTF-8
    locale it refuses), and a directory given as slashed(path) comes back with one separator
    in every printed path, each of which names the file. A caller's own locale is kept."""
    grep = tools.find("grep")
    with tempfile.TemporaryDirectory() as d:
        os.mkdir(os.path.join(d, "sub"))
        target = os.path.join(d, "sub", "a.txt")
        with open(target, "w", encoding="utf-8", newline="\n") as f:
            f.write("Needle one\nneedle two\n")
        given = tools.slashed(d)
        assert "\\" not in given and os.path.samefile(given, d)
        r = subprocess.run([grep, "-rnHP", "-e", "(?i)needle (?=one)", "--", given],
                           capture_output=True, text=True, encoding="utf-8", timeout=WAIT_S,
                           env=tools.unix_env())
        assert r.returncode == 0 and not r.stderr.strip(), (r.returncode, r.stderr)
        (line,) = r.stdout.splitlines()
        path = line[:line.index(":1:")]
        assert "\\" not in path and os.path.samefile(path, target), line
    assert tools.unix_env({"LANG": "de_DE.UTF-8", "X": "1"}) == {"LANG": "de_DE.UTF-8", "X": "1"}
    assert tools.unix_env({"LC_ALL": "C"})["LC_ALL"] == "C"
    base = {"X": "1"}
    assert tools.unix_env(base)["X"] == "1" and base == {"X": "1"}


AWKWARD_ARGUMENTS = [
    r"log\.error\(", r"x\*y", r'q\"r', "test_*", r"a\\b", "it's", "{a,b}", r"C:\dir\*.py", r"\[x\]",
    "", "~", "~/x", "@test_a.py", "a b", 'say "hi"', "trail\\", "trail\\\\", 'q"', '"', "'",
    "C:\\dir\\\\", 'C:\\a "b"\\ ', "D:", "c:rel", "line1\nline2", "tab\there", "ünï ¢ødé 日本",
    "%s%d", "$HOME `x` $(y)", "a;b|c&d>e<f", "^caret^", "100%", "!bang!", "\\\\server\\share\\*",
    "/c/x/*", "*", "?", "[a-z]", "(", ")", "{", "}", "\\\\", "\\", '\\"', '\\\\\\"',
    'a\\"b c']


def command_gives_a_unix_tool_exactly_the_arguments_given():
    """command(argv) starts a program that receives argv[1:], each argument as it was given.
    The Unix tools Git for Windows installs split their command line by rules of their own
    when a Windows program starts them: left to Python's quoting they expand `test_*` to the
    files it matches, split `{a,b}` in two, and drop quotes and the backslash before a
    character (measured 2026-12-20). Every awkward argument here goes through this machine's
    real `printf` and comes back byte for byte, in a directory holding files a pattern could
    expand to; and a script reaches `bash -c` with its backslashes. A program that is no
    such tool is given its list."""
    printf, bash = tools.find("printf"), tools.bash()
    assert printf and bash, (printf, bash)
    with tempfile.TemporaryDirectory() as d:
        for name in ("test_a.py", "test_b.py", "a", "b", "x"):
            with open(os.path.join(d, name), "w", encoding="utf-8") as f:
                f.write("@file\n")
        for arg in AWKWARD_ARGUMENTS:
            r = subprocess.run(tools.command([printf, "%s", arg]), capture_output=True, cwd=d,
                               timeout=WAIT_S, env=tools.unix_env())
            assert r.stdout.decode("utf-8") == arg, (arg, r.stdout, r.stderr)
        script = r"""printf '[%s]' 'a\\b' "c\\\\d" 'e\f' "q\"r" 'it'"'"'s' test_* '{a,b}' {a,b}"""
        r = subprocess.run(tools.command([bash, "-c", script]), capture_output=True, cwd=d,
                           timeout=WAIT_S)
        assert r.stdout.decode("utf-8") == (r"""[a\\b][c\\d][e\f][q"r][it's][test_a.py][test_b.py]"""
                                            "[{a,b}][a][b]"), (r.stdout, r.stderr)
    assert tools.command([sys.executable, "-c", "pass"]) == [sys.executable, "-c", "pass"]
    assert tools.command((os.path.join("no", "such", "program"), "x*")) == [
        os.path.join("no", "such", "program"), "x*"]


def library_env_puts_the_directory_first_and_mutates_nothing():
    """library_env(env, dir): `dir` is the first place the loader looks (LIBRARY_VAR), every
    other variable is kept, and the caller's mapping is not changed."""
    base = {"PATH": os.pathsep.join(["/x", "/y"]), "OTHER": "kept"}
    env = tools.library_env(base, "/b/d")
    assert env[tools.LIBRARY_VAR].split(os.pathsep)[0] == "/b/d", env
    assert env["OTHER"] == "kept" and base == {"PATH": os.pathsep.join(["/x", "/y"]),
                                               "OTHER": "kept"}
    assert {"/x", "/y"} <= set(env["PATH"].split(os.pathsep)), "the caller's PATH is kept"
    assert tools.library_env({}, "/b/d")[tools.LIBRARY_VAR] == "/b/d"
    assert tools.LIBRARY_VAR in ("LD_LIBRARY_PATH", "PATH")


def library_stem_reads_both_systems_names_the_same_way():
    """library_stem(): the name of a shared library without `lib`, `.so[.N]` or `.dll`, the
    same answer wherever a listing is read; None for a file that is no library."""
    cases = {"libggml-cuda.so": "ggml-cuda", "libggml-cuda.so.1.2": "ggml-cuda",
             "ggml-cuda.dll": "ggml-cuda", "GGML-Vulkan.DLL": "ggml-vulkan",
             "libggml-cpu-haswell.so": "ggml-cpu-haswell", "libggml_llamacpp.so": "ggml_llamacpp",
             "llama.dll": "llama", "libomp.dll": "omp", "VCRUNTIME140_1.dll": "vcruntime140_1"}
    for name, stem in cases.items():
        assert tools.library_stem(name) == stem, (name, tools.library_stem(name))
    for name in ("llama-server", "llama-server.exe", "backend-manifest.json", "x.so.txt",
                 "llm_engine.node", "", None):
        assert tools.library_stem(name) is None, name


# ---- procs: return codes ---------------------------------------------------------------------
def killed_tells_a_stopped_process_from_one_that_exited():
    """killed(returncode) is True for a process kill() stopped and False for one that left
    by itself with 0 or with 1 (the code Popen.kill() would leave on Windows)."""
    child = subprocess.Popen(SLEEP)
    try:
        assert _started(child) is not None
        procs.kill(child.pid)
        assert procs.killed(child.wait(timeout=WAIT_S)), child.returncode
    finally:
        _reap(child)
    for code in (0, 1):
        r = subprocess.run([sys.executable, "-c", f"import sys; sys.exit({code})"])
        assert r.returncode == code and not procs.killed(r.returncode), r.returncode
    assert not procs.killed(None)


def an_aborted_program_has_the_abort_code_and_a_name():
    """A program that calls abort() (as an engine's failed assertion does) leaves
    ABORTED_EXIT, and died_of() names it; ordinary exit codes and non-codes have no name."""
    r = subprocess.run([sys.executable, "-c", "import os; os.abort()"],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    assert r.returncode == procs.ABORTED_EXIT, (r.returncode, procs.ABORTED_EXIT)
    name = procs.died_of(r.returncode)
    assert name and name == name.upper() and " " not in name, name
    for code in (0, 1, 2, 137, None, True, "x"):
        assert procs.died_of(code) == "", code


# ---- procs: facts ----------------------------------------------------------------------------
def running_since_ends_when_the_process_does():
    """running_since() is started() while a process runs; once it has exited it is None,
    even before the parent collected it (a zombie on Linux), while its Popen is held."""
    child = subprocess.Popen(SLEEP)
    try:
        born = _started(child)
        assert born is not None and procs.running_since(child.pid) == born
        procs.kill(child.pid)
        assert _gone(child.pid), "an exited, uncollected process still counts as running"
        child.wait(timeout=WAIT_S)
        assert procs.running_since(child.pid) is None
    finally:
        _reap(child)
    for junk in (0, -1, None, True, "7"):
        assert procs.running_since(junk) is None, junk


def environ_is_the_childs_environment():
    """environ(pid) holds what the child was started with (a variable only it has), is None
    once it is gone, and None for what is no pid."""
    env = dict(os.environ, IGORLM_TEST_TOKEN="tok-\u00e9-42")
    child = subprocess.Popen(SLEEP, env=env)
    try:
        assert _started(child) is not None
        got = procs.environ(child.pid)
        assert got is not None and got.get("IGORLM_TEST_TOKEN") == "tok-\u00e9-42", \
            sorted(got or ())[:5]
        assert "IGORLM_TEST_TOKEN" not in (procs.environ(os.getpid()) or {})
        procs.kill(child.pid)
        child.wait(timeout=WAIT_S)
        assert procs.environ(child.pid) is None
    finally:
        _reap(child)
    for junk in (0, -1, None, True, "7"):
        assert procs.environ(junk) is None, junk


def a_process_whose_parent_lives_is_no_orphan():
    """orphaned() is False for our own child, for its grandchild while the child lives, and
    for a pid that is gone or is no pid: only a process whose starter has exited is one, and
    nothing is guessed."""
    child = subprocess.Popen(WITH_GRANDCHILD, stdout=subprocess.PIPE, text=True)
    grandchild = None
    try:
        grandchild = int(child.stdout.readline())
        assert procs.orphaned(child.pid) is False
        assert procs.orphaned(grandchild) is False
        procs.kill(grandchild)
        assert _gone(grandchild)
        assert procs.orphaned(grandchild) is False, "a process that is gone is no orphan"
    finally:
        _reap(child, *([grandchild] if grandchild else []))
    for junk in (0, -1, None, True, "7"):
        assert procs.orphaned(junk) is False, junk


def foreign_adopter(pid):
    """The name of the process a Linux orphan `pid` was handed to when that is neither init
    (pid 1) nor systemd: a subreaper of the environment the suite runs in (WSL's "Relay(n)",
    a container's init wrapper). IgorLM's orphan rule deliberately knows only init and
    systemd, so there an orphan does not read as one. None everywhere else, Windows included."""
    adopter = procs.parent(pid)
    if not adopter or adopter == 1 or not os.path.isdir("/proc"):
        return None
    try:
        with open(f"/proc/{adopter}/comm") as f:
            name = f.read().strip()
    except OSError:
        return None
    return None if name == "systemd" else name


def a_process_whose_starter_has_exited_is_an_orphan():
    """orphaned() is True for a grandchild once the middle process that started it has
    exited, though its grandparent (the child we hold) still runs. Where the environment
    hands Linux orphans to a subreaper of its own (see foreign_adopter) the case cannot be
    made, and the test says so instead of passing silently."""
    child = subprocess.Popen(WITH_ORPHAN, stdout=subprocess.PIPE, text=True)
    grandchild = None
    try:
        grandchild = int(child.stdout.readline())
        time.sleep(0.2)
        assert procs.running_since(grandchild) is not None
        home = foreign_adopter(grandchild)
        if home:
            print(f"SKIP a_process_whose_starter_has_exited_is_an_orphan: this environment "
                  f"hands orphans to {home!r}, not to init or systemd")
            return
        assert procs.orphaned(grandchild) is True
    finally:
        _reap(child, *([grandchild] if grandchild else []))


def meminfo_is_a_meminfo_text_that_agrees_with_memory():
    """meminfo() is `Key:  N kB` lines with the four keys IgorLM's memory rules read; total
    and available agree with memory() (two reads a moment apart), and free swap is at most
    the swap there is."""
    text = procs.meminfo()
    rows = dict(line.split(":", 1) for line in text.splitlines() if ":" in line)
    kb = {k: int(v.split()[0]) for k, v in rows.items() if v.split()[1:] == ["kB"]}
    for key in ("MemTotal", "MemAvailable", "SwapTotal", "SwapFree"):
        assert key in kb, (key, sorted(kb))
    assert 0 < kb["MemAvailable"] <= kb["MemTotal"], kb
    assert 0 <= kb["SwapFree"] <= kb["SwapTotal"], kb
    mem = procs.memory()
    assert abs(kb["MemTotal"] * 1024 - mem.total) <= mem.total // 100, (kb, mem)
    assert abs(kb["MemAvailable"] * 1024 - mem.available) <= mem.total // 4, (kb, mem)
    # Available is never more than the system would still let a program commit (Windows:
    # the commit limit bounds an allocation whatever physical memory is free).
    if procs.WINDOWS:
        import ctypes
        status = procs._MemoryStatus()
        status.dwLength = ctypes.sizeof(status)
        assert procs._k32.GlobalMemoryStatusEx(ctypes.byref(status))
        slack = mem.total // 20                     # two reads a moment apart
        assert kb["MemAvailable"] * 1024 <= status.ullAvailPageFile + slack, (kb, status.ullAvailPageFile)
        assert kb["MemAvailable"] * 1024 <= status.ullAvailPhys + slack, (kb, status.ullAvailPhys)


def lock_holders_never_raises_and_names_nobody_for_an_unlocked_file():
    """lock_holders() is a set of pids; a file nobody locked, and a path that is not there,
    have no holder ("not known" and "nobody" are both the empty set)."""
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "x.lock")
        open(path, "w").close()
        assert procs.lock_holders(path) == set()
        assert procs.lock_holders(os.path.join(d, "absent")) == set()
    assert isinstance(procs.lock_holders(), set)


# ---- procs: stops ----------------------------------------------------------------------------
def end_group_stops_a_process_and_is_silent_for_one_that_is_gone():
    """end_group(pid) stops a running process (asked, then with now=True at once) and raises
    nothing for a process that has already gone."""
    for now in (False, True):
        child = subprocess.Popen(SLEEP, **procs.group_kwargs())
        try:
            assert _started(child) is not None
            procs.end_group(child.pid, now)
            child.wait(timeout=WAIT_S)
            assert _gone(child.pid)
            procs.end_group(child.pid, now)             # gone: no error
        finally:
            _reap(child)


def stop_tree_stops_a_child_with_everything_it_started():
    """stop_tree() ends a start_tree() child and its grandchild, and the child's return code
    is a kill's."""
    child = procs.start_tree(WITH_GRANDCHILD, stdout=subprocess.PIPE, text=True)
    grandchild = None
    try:
        grandchild = int(child.stdout.readline())
        assert procs.running_since(grandchild) is not None
        procs.stop_tree(child)
        assert procs.killed(child.wait(timeout=WAIT_S)), child.returncode
        assert _gone(grandchild), "the grandchild outlived the tree's stop"
    finally:
        _reap(child, *([grandchild] if grandchild else []))


def stop_tree_reaches_a_grandchild_whose_own_parent_has_exited():
    """The case parent links alone cannot follow (a shell script's background jobs look like
    this, on Windows under Git Bash and on Linux alike): the middle process that started the
    grandchild is already gone when the tree is stopped. The grandchild is stopped too."""
    child = procs.start_tree(WITH_ORPHAN, stdout=subprocess.PIPE, text=True)
    grandchild = None
    try:
        grandchild = int(child.stdout.readline())
        assert procs.running_since(grandchild) is not None, "the grandchild runs"
        procs.stop_tree(child)
        child.wait(timeout=WAIT_S)
        assert _gone(grandchild), "a grandchild whose parent had exited outlived the stop"
    finally:
        _reap(child, *([grandchild] if grandchild else []))


def a_finished_tree_leaves_what_it_left_running():
    """A start_tree() child that ends by itself is not a stop: what it left running keeps
    running (as a script's background job does), until the test ends it."""
    child = procs.start_tree(LEAVES_ONE, stdout=subprocess.PIPE, text=True)
    left = None
    try:
        left = int(child.stdout.readline())
        assert child.wait(timeout=WAIT_S) == 0
        time.sleep(0.3)
        assert procs.running_since(left) is not None, "a finished tree's leftover was stopped"
    finally:
        _reap(child, *([left] if left else []))


def a_detached_child_outlives_the_process_that_started_it():
    """detached_kwargs(): the child of a short-lived starter is still running after the
    starter has exited (the CPU vision engine a `--doctor` run starts and the daemon adopts)."""
    starter = subprocess.run(
        [sys.executable, "-c",
         "import subprocess, sys; sys.path.insert(0, sys.argv[1]); "
         "from igorlm.hostos import procs; "
         f"p = subprocess.Popen([sys.executable, '-c', {SLEEP_CODE!r}], "
         "stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, "
         "**procs.detached_kwargs()); print(p.pid)", ROOT],
        capture_output=True, text=True, timeout=WAIT_S)
    assert starter.returncode == 0, starter.stderr
    pid = int(starter.stdout)
    try:
        time.sleep(0.5)
        assert procs.running_since(pid) is not None, "the detached child died with its starter"
        assert procs.owner(pid) == procs.me()
    finally:
        procs.end_group(pid, now=True)
        assert _gone(pid)


TESTS = [a_program_is_found_by_name_and_started_by_path,
         a_file_that_cannot_be_started_is_no_program,
         is_program_is_the_systems_own_answer,
         on_path_looks_in_the_folders_path_names_and_nowhere_else,
         exe_name_is_the_name_program_looks_for,
         bash_is_a_real_bash_on_this_machines_file_system,
         igorlm_bash_overrides_and_a_wrong_one_is_no_bash,
         bash_is_found_without_path,
         find_gives_a_grep_that_runs_and_nothing_for_no_tool,
         unix_env_lets_pcre_run_and_slashed_paths_come_back_whole,
         command_gives_a_unix_tool_exactly_the_arguments_given,
         library_env_puts_the_directory_first_and_mutates_nothing,
         library_stem_reads_both_systems_names_the_same_way,
         killed_tells_a_stopped_process_from_one_that_exited,
         an_aborted_program_has_the_abort_code_and_a_name,
         running_since_ends_when_the_process_does,
         environ_is_the_childs_environment,
         a_process_whose_parent_lives_is_no_orphan,
         a_process_whose_starter_has_exited_is_an_orphan,
         meminfo_is_a_meminfo_text_that_agrees_with_memory,
         lock_holders_never_raises_and_names_nobody_for_an_unlocked_file,
         end_group_stops_a_process_and_is_silent_for_one_that_is_gone,
         stop_tree_stops_a_child_with_everything_it_started,
         stop_tree_reaches_a_grandchild_whose_own_parent_has_exited,
         a_finished_tree_leaves_what_it_left_running,
         a_detached_child_outlives_the_process_that_started_it]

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
