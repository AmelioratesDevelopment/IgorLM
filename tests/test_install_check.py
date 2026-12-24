#!/usr/bin/env python3
"""The installer's --check must be a real dry run: it reports what it WOULD do, changes
nothing, and refuses an unsupported interpreter before touching the system. On Linux and on
Windows: the installer is igorlm/installer.py, one program, which install.sh (install.cmd)
only starts.

bug_install_check_reads_live_host (RT-01..RT-06): the tests that ran the installer with the
caller's own HOME, PATH and environment now run it SEALED (release_install_fixture's
run_sealed_installer): a scratch HOME, scratch XDG directories and TMPDIR, a fixed locale, no
other variable of the caller, and a PATH that holds only what starts the installer. That PATH
has no systemctl (schtasks), claude, lms, uv or nvidia-smi, and the balancer's and LM
Studio's addresses are closed ports, so a sealed run cannot ask the service manager, a
loopback service, Claude Code or LM Studio, and its verdict is the same on every machine that
has a system Python of 3.11 or newer.

  * RT-01  without the claude CLI a `--check --claude-only` run reports no failure at all;
  * RT-02  the same run on a scratch copy of the installer whose soft line was made a hard one
           does report it (so RT-01 can fail);
  * RT-03  a REAL `--claude-only` run (no --check; owner decision D-2) finishes and writes the
           install pointer and nothing else;
  * RT-04  the full `--check` (what `igorlmctl update` runs) keeps the CLI soft; its only
           failures are the two things a tool-less machine truly lacks;
  * RT-05  no test here runs the installer outside the sealed helper, except the scratch-home
           helpers named in SCRATCH_HOME_HELPERS;
  * RT-06  `--check` and `--check --force` leave a staged home identical, file for file.

NOT sealed: the helpers in SCRATCH_HOME_HELPERS give the installer a scratch HOME but the
caller's PATH and environment, so their runs still ask this machine's service manager
whether a user session exists (step 1). They change nothing on the machine. Steps 10 and 11
are run on their own (tests/installer_steps.py), as a host with Claude Code runs them, so
they are exercised whether or not this machine has the claude CLI.

MOCKING (RULE 5): none. Every tool on the sealed PATH is the machine's real one. RT-02 edits a
scratch COPY of the installer (owner decision D-7: it replaces no collaborator). D-3 gives the
installer a stand-in `lms` that prints a recorded listing (the fake lms APPROVED 2026-11-23 for
tests/test_install_release.py's RTM-02: a real lms would wake LM Studio).
"""
import ast, glob, hashlib, inspect, json, os, re, shutil, subprocess, sys, tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(1, os.path.join(ROOT, "tests"))
import installer_steps  # noqa: E402
import release_install_fixture as rif  # noqa: E402
import standin  # noqa: E402
from igorlm import claude_config, ctl_link, installer, lms_variants  # noqa: E402
from igorlm import service_control as sc  # noqa: E402
from igorlm.hostos import WINDOWS  # noqa: E402
from igorlm.hostos import desktop as hostdesktop  # noqa: E402
from igorlm.hostos import install as hostinstall  # noqa: E402
from igorlm.hostos import launchers  # noqa: E402

INSTALL = os.path.join(ROOT, "install.sh")
INSTALLER_SOURCE = os.path.join(ROOT, "igorlm", "installer.py")
# Where the installer's code is: the program, its host half, and the two files that start it.
INSTALLER_FILES = [INSTALLER_SOURCE, os.path.join(ROOT, "igorlm", "hostos", "install.py"),
                   INSTALL, os.path.join(ROOT, "install.cmd")]
# feature_lmstudio_setup_assistant NFR-S3: the installer's closing summary runs the read-only
# LM Studio setup checklist, which asks this machine's LM Studio. Every installer run below
# inherits this opt-out, so none of them does; T-S17 alone turns the summary on, in an
# environment where LM Studio's address is a closed port and no `lms` exists.
os.environ["IGORLM_SKIP_SETUP_SUMMARY"] = "1"
# Whether a unit is a file under the home (systemd), which a test can stage and read. Where
# it is none (Windows: a scheduled task) the cases about unit FILES say so and are skipped;
# tests/test_hostos_install.py runs the same rules over real throwaway tasks.
UNIT_FILES = sc.unit_path("igorlm.service") is not None
NO_UNIT_FILES = ("a unit is a scheduled task on this system, not a file under the home "
                 "(tests/test_hostos_install.py covers the tasks)")

# Every path the installer's own description ("Touches, outside this repo") documents as
# writable outside the checkout, relative to HOME. RT-06 stages each one in a scratch home.
UNIT_PATHS = [
    ".config/systemd/user/igorlm.service",
    ".config/systemd/user/igorlm-balancer.service",
    ".config/systemd/user/igorlm-report.service",
    ".config/systemd/user/igorlm-report.timer",
    ".config/autostart/igorlm-tray.desktop",
]
GLOBAL_PATHS = [
    ".config/igorlm/backends.toml",
    ".claude/settings.json",
    ".claude/CLAUDE.md",
] + (UNIT_PATHS if UNIT_FILES else [])
CROSS, ARROW = "\u2717", "\u2192"                  # the installer's bad() and todo() marks
NO_CLI = "no claude CLI: skipping MCP registration"
PREREQUISITES_LINE = "hard prerequisites are missing"
_COLOUR = re.compile(r"\x1b\[[0-9;]*m")


def _marked(out, mark):
    """The text of every line the installer printed with `mark`, colour codes removed."""
    lines = (_COLOUR.sub("", ln).strip() for ln in out.splitlines())
    return [ln[1:].strip() for ln in lines if ln.startswith(mark)]


def _tree(root):
    """Everything under `root`: {relative path: (mode, mtime_ns, link text or sha256)}. A
    directory's own mtime is included, so a file made and removed again inside it shows."""
    snap = {}
    for d, dirs, files in os.walk(root):
        for name in dirs + files:
            path = os.path.join(d, name)
            st = os.lstat(path)
            if os.path.islink(path):
                what = "-> " + os.readlink(path)
            elif os.path.isdir(path):
                what = "dir"
            else:
                with open(path, "rb") as f:
                    what = hashlib.sha256(f.read()).hexdigest()
            snap[os.path.relpath(path, root)] = (st.st_mode, st.st_mtime_ns, what)
    return snap


def _files(root):
    return sorted(p for p, (_, _, what) in _tree(root).items() if what != "dir")


def _scratch_is_clean(tmp):
    """EC-10: the run left nothing in its TMPDIR or its XDG directories."""
    for sub in rif.SEALED_XDG.values():
        left = os.listdir(os.path.join(tmp, sub))
        assert left == [], f"the run left {left} in <scratch>/{sub}"


def _no_missing_tool(r):
    """EC-07: a tool the sealed PATH lacks must show here, not as a silently different branch."""
    for said in ("command not found", "No such file", "is not recognized", "Traceback"):
        assert said not in r.stderr, r.stderr


def _claude_steps_are_skipped(out):
    """Steps 9, 10 and 11 on a host without Claude Code: one skip line each (one per hook)."""
    arrows = _marked(out, ARROW)
    assert sum(ln.startswith("no claude CLI on this host") for ln in arrows) == 1, arrows
    hooks = [ln for ln in arrows if ln.endswith("hook skipped (no Claude Code on this host)")]
    assert len(hooks) == len(rif.HOOK_GATES) == 5, hooks
    assert arrows.count("doctrine skipped (no Claude Code on this host)") == 1, arrows


def _stage_home(home, other, entry_dir=None):
    """A home holding every path of GLOBAL_PATHS, the igorlmctl link and the app entry, as an
    installed machine has them: the daemon's unit, the app entry and one report unit belong
    to another checkout (`other`), the rest are this checkout's or the user's own. Unit
    files only where a unit is a file. `entry_dir` is where the app entry is kept when that
    is not under the home (Windows: the Start Menu under %APPDATA%)."""
    def unit(name, root):
        with open(os.path.join(ROOT, "systemd", name), encoding="utf-8") as f:
            return f.read().replace("__REPO__", root)

    with open(os.path.join(ROOT, "assets", "igorlm.desktop.in"), encoding="utf-8") as f:
        template = f.read()
    with open(os.path.join(ROOT, "docs", "claude-instructions.md"), encoding="utf-8") as f:
        doctrine = f.read()
    text = {
        ".config/igorlm/backends.toml": "# the user's own engine file\n",
        ".claude/CLAUDE.md": "# Machine-wide instructions\n\nThe user's own prose.\n\n" + doctrine,
    }
    if UNIT_FILES:
        text.update({
            ".config/systemd/user/igorlm.service": unit("igorlm.service", other),
            ".config/systemd/user/igorlm-balancer.service": unit("igorlm-balancer.service", ROOT),
            ".config/systemd/user/igorlm-report.service": unit("igorlm-report.service", other),
            ".config/systemd/user/igorlm-report.timer": unit("igorlm-report.timer", ROOT),
            ".config/autostart/igorlm-tray.desktop":      # the user's own entry of that name
                "[Desktop Entry]\nType=Application\nExec=/usr/bin/true\n",
        })
    for rel, body in text.items():
        os.makedirs(os.path.dirname(os.path.join(home, rel)), exist_ok=True)
        with open(os.path.join(home, rel), "w", encoding="utf-8", newline="\n") as f:
            f.write(body)
    rif.register_hooks(home, other)                            # .claude/settings.json
    env = {"APPDATA": entry_dir} if entry_dir else None
    entry = launchers.entry_path(home, env)
    launchers.write_entry(entry, template, other)              # another checkout's
    link = ctl_link.link_path(home)
    launchers.link_write(link, ctl_link.target(ROOT))          # this checkout's
    missing = [p for p in GLOBAL_PATHS if not os.path.lexists(os.path.join(home, p))]
    assert not missing and os.path.isfile(entry) and os.path.lexists(link), \
        f"the staged home lacks {missing}"
    return entry


def check_mode_changes_nothing_and_exits_zero():
    """RT-06: a dry run changes nothing. Sealed full-path `--check`, then `--check --force`,
    over a staged home: the whole home is identical afterwards (every path, its mode, its
    mtime and its content, not only the documented ones), and so is the folder of the app
    entry, nothing is left in the scratch directories, and each run exits 0 and says what it
    would do. The collisions it reports show that it read the staged files. What this does
    not show: that a dry run issues no changing call to the service manager (the sealed PATH
    has no tool to issue it to); nor that steps 10 and 11 leave .claude/settings.json and
    .claude/CLAUDE.md alone, because a sealed run has no claude, both steps skip, and neither
    staged file is read. Those two steps are covered, run on their own as a host with Claude
    Code runs them, by it1_check_reports_the_briefing_hook_and_writes_nothing (step 10) and
    by check_refuses_to_append_over_an_unmarked_doctrine and
    check_flags_an_unmarked_copy_beside_the_managed_block (step 11)."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp = os.path.realpath(tmp)
        home, other = os.path.join(tmp, "home"), os.path.join(tmp, "other", "IgorLM")
        os.makedirs(home)
        env = rif.sealed_env(tmp, home, rif.FULL_CHECK_TOOLS)
        entry = _stage_home(home, other, env.get("APPDATA"))
        watched = [home, os.path.dirname(entry)]
        before = [_tree(d) for d in watched]
        collision = "igorlm.service collision" if UNIT_FILES else f"{hostinstall.ENTRY_NAME} collision"
        for flags, said in ((("--check",), collision),
                            (("--check", "--force"), "--force: would replace it")):
            r = rif.run_sealed_installer(INSTALL, tmp, home, *flags)
            assert r.returncode == 0, (flags, r.stdout[-800:] + r.stderr[-800:])
            for was, now in zip(before, [_tree(d) for d in watched]):
                changed = sorted(p for p in set(was) | set(now) if was.get(p) != now.get(p))
                assert not changed, f"{flags} must not create, modify or remove: {changed}"
            assert "would: " in r.stdout and said in r.stdout, (flags, r.stdout[-1500:])
            assert hostinstall.ENTRY_NAME in r.stdout and "[check] complete — nothing changed" \
                in r.stdout, r.stdout[-400:]
            _scratch_is_clean(tmp)
            _no_missing_tool(r)


def installer_declares_the_python_floor():
    """The floor is checked where it can still be said: by each file that starts the
    installer, before Python 3.11 syntax is read, and by the installer's own first lines."""
    for path in (INSTALL, os.path.join(ROOT, "install.cmd"), INSTALLER_SOURCE):
        with open(path, encoding="utf-8") as f:
            text = f.read()
        assert "3.11" in text and "(3, 11)" in text, \
            f"{os.path.relpath(path, ROOT)} must enforce the Python >= 3.11 floor (tomllib)"
    with open(INSTALLER_SOURCE, encoding="utf-8") as f:
        head = f.read()
    guard, first_import = head.index("if sys.version_info < FLOOR"), head.index("\nimport glob")
    assert guard < first_import, "the floor is checked before anything newer is imported"


def installer_states_no_count_of_the_tools():
    """The server's tool list grows; a count written into the installer goes stale (its step 6
    comment said "8 of the 9" when the server registered 13)."""
    paths = INSTALLER_FILES + [os.path.join(ROOT, "bin", "igorlmctl")]
    paths += sorted(glob.glob(os.path.join(ROOT, "lib", "*.sh")))
    for path in paths:
        with open(path, encoding="utf-8") as f:
            stale = re.findall(r"\b\d+ of the \d+ (?:MCP )?tools\b|\b\d+ MCP tools\b", f.read())
        assert not stale, f"{os.path.relpath(path, ROOT)} counts the tools: {stale}"


NO_CHAT_MODEL_TOOLS = ("describe_image", "clew_build", "doctor", "savings_report", "cost_report")
CHAT_POST = "_post_chat"               # server.py's one POST to <base or the balancer>/chat/completions
VISION_POST = "_vision_post"           # describe_image's only way there, with the vision engine's base


def _server_call_graph():
    """(registered tool names, {function: names it calls}) of igorlm/server.py's module-level
    functions, read from its source with ast: nothing is imported and nothing runs."""
    with open(os.path.join(ROOT, "igorlm", "server.py"), encoding="utf-8") as f:
        tree = ast.parse(f.read())
    funcs = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
    tools = {f.name for f in funcs for d in f.decorator_list
             if isinstance(d, ast.Call) and getattr(d.func, "id", "") == "_tool"}
    graph = {f.name: {c.func.id for c in ast.walk(f)
                      if isinstance(c, ast.Call) and isinstance(c.func, ast.Name)}
             for f in funcs}
    return tools, graph


def _reaches(graph, start, goal, without=()):
    """True when `goal` is reachable from `start` by calls, never passing through `without`."""
    seen, stack = set(without), [start]
    while stack:
        name = stack.pop()
        if name == goal:
            return True
        if name not in seen:
            seen.add(name)
            stack.extend(graph.get(name, ()))
    return False


def port_conflict_message_names_the_tools_that_ask_no_chat_model():
    """Step 6's port-conflict line said "every tool except describe_image will fail", but the
    balancer serves the chat model only. The line must say which calls fail (those that ask
    the chat model) and name as exceptions exactly the registered tools that never post a
    chat completion to the balancer: by server.py's own call graph, the tools that cannot
    reach its chat POST at all, and describe_image, which reaches it only through the vision
    engine's own address. A new or renamed tool therefore fails here until the line is right."""
    line = installer.PORT_CONFLICT
    source = inspect.getsource(installer.Installer.step_6)
    assert source.count("self.bad(PORT_CONFLICT.format(") == 1, \
        "step 6 prints the port-conflict line as a failure, once"
    assert line.startswith("port conflict:") and "{hint}" in line, line
    assert "every tool except describe_image" not in line, line
    assert "every tool call that asks the chat model will fail" in line, line
    named = re.search(r"will fail \(([^)]*) do not ask it\)", line)
    assert named, f"the line names no tool that still works: {line}"
    tools = tuple(re.findall(r"[a-z_]+(?=,| and | *$)", named.group(1)))
    assert tools == NO_CHAT_MODEL_TOOLS, tools
    registered, graph = _server_call_graph()
    assert len(registered) >= 13 and CHAT_POST in graph and VISION_POST in graph, sorted(registered)
    no_chat = {t for t in registered if not _reaches(graph, t, CHAT_POST, without=(VISION_POST,))}
    assert no_chat == set(tools), (sorted(no_chat), sorted(tools))
    assert _reaches(graph, "describe_image", CHAT_POST), "describe_image posts to the vision engine"


def missing_claude_cli_is_not_a_hard_prerequisite():
    """RT-01. A headless engine host has no Claude Code installed. Treating its CLI as a hard
    prerequisite makes `igorlmctl update` impossible there, because update runs
    install.sh — which is exactly what happened on the second host (2026-09-21). The
    daemon serves any MCP client over http://127.0.0.1:1236/mcp; registering it with
    Claude Code is a client-side convenience, so its absence must degrade, not abort.

    Sealed `--check --claude-only`: the claude branch of step 1 does not depend on the mode,
    and with this flag the only other hard prerequisite a run can reach is Python itself,
    which the sealed PATH holds. So "no cross mark at all" is a statement about the CLI."""
    with tempfile.TemporaryDirectory() as tmp:
        home = os.path.join(tmp, "home")
        os.makedirs(home)
        tools = rif.tools_path(os.path.join(tmp, "bin"), rif.CLAUDE_ONLY_TOOLS)
        assert shutil.which("claude", path=tools) is None, "EC-02: the sealed PATH has no CLI"
        r = rif.run_sealed_installer(INSTALL, tmp, home, "--check", "--claude-only",
                                     tools=rif.CLAUDE_ONLY_TOOLS)
        out = r.stdout
        assert r.returncode == 0, out[-800:] + r.stderr[-800:]
        step1 = out[out.index("[1/11]"):out.index("steps 2-8b skipped")]
        assert sum(ln.startswith(NO_CLI) for ln in _marked(step1, ARROW)) == 1, step1
        assert _marked(out, CROSS) == [], "claude must be SOFT, and nothing else may fail:\n" + out
        assert PREREQUISITES_LINE not in out + r.stderr, \
            "a host without Claude Code must not be blocked from installing/updating:\n" + out
        _claude_steps_are_skipped(out)
        assert os.listdir(home) == [], f"--check wrote into the home: {_files(home)}"
        _scratch_is_clean(tmp)
        _no_missing_tool(r)


def rt02_a_hard_claude_prerequisite_fails_the_sealed_check():
    """RT-02: RT-01 can fail. In a scratch copy of the shipped tree the soft line of the claude
    branch is made a hard one (the defect of 2026-09-21); the RT-01 command then prints a
    cross-mark line that names the CLI, and the closing prerequisites line."""
    with tempfile.TemporaryDirectory() as tmp:
        home, tree = os.path.join(tmp, "home"), os.path.join(tmp, "tree")
        os.makedirs(home)
        rif.copy_runtime(tree)
        script = os.path.join(tree, "install.sh")
        source = os.path.join(tree, "igorlm", "installer.py")
        with open(source, encoding="utf-8") as f:
            text = f.read()
        soft = f'self.todo("{NO_CLI}'
        assert text.count(soft) == 1, f"the installer has {text.count(soft)} soft claude lines"
        with open(source, "w", encoding="utf-8", newline="\n") as f:
            f.write(text.replace(soft, f'self.bad("{NO_CLI}'))
        r = rif.run_sealed_installer(script, tmp, home, "--check", "--claude-only",
                                     tools=rif.CLAUDE_ONLY_TOOLS)
        assert r.returncode == 0, r.stdout[-800:] + r.stderr[-800:]
        crosses = _marked(r.stdout, CROSS)
        assert len(crosses) == 1 and crosses[0].startswith(NO_CLI), crosses
        assert PREREQUISITES_LINE in r.stdout, r.stdout[-600:]
        _no_missing_tool(r)


def rt03_a_real_claude_only_run_without_the_cli_finishes():
    """RT-03 (owner decision D-2): the 2026-09-21 failure itself was a REAL run that stopped at
    step 1. A sealed real `--claude-only` run of a scratch copy of the shipped tree ends
    "done.", exits 0, and writes exactly one file: the install pointer (step 8c). Steps 2-8b,
    which start and restart user units, are skipped by the flag, and the sealed PATH has no
    systemctl either."""
    with tempfile.TemporaryDirectory() as tmp:
        home, tree = os.path.join(tmp, "home"), os.path.join(tmp, "tree")
        os.makedirs(home)
        rif.copy_runtime(tree)
        r = rif.run_sealed_installer(os.path.join(tree, "install.sh"), tmp, home,
                                     "--claude-only", tools=rif.CLAUDE_ONLY_TOOLS)
        out = r.stdout
        assert r.returncode == 0, out[-800:] + r.stderr[-800:]
        assert "missing hard prerequisites" not in out + r.stderr, out[-600:]
        assert _marked(out, CROSS) == [], out
        assert [ln for ln in out.splitlines() if ln.startswith("done.")], out[-400:]
        assert "steps 2-8b skipped" in out and "[2/11]" not in out, "the daemon half ran"
        _claude_steps_are_skipped(out)
        pointer = os.path.join(".local", "state", "igorlm", "install.json")
        assert _files(home) == [pointer], _files(home)
        with open(os.path.join(home, pointer), encoding="utf-8") as f:
            assert json.load(f)["root"] == os.path.realpath(tree), "the pointer names the tree"
        _scratch_is_clean(tmp)
        _no_missing_tool(r)


def rt04_the_full_check_keeps_the_claude_cli_soft():
    """RT-04: the path `igorlmctl update` takes is the full installer. Sealed full `--check`:
    the CLI's line is the soft one, no cross-mark line names it (the checkout's and the scratch
    directory's own paths set aside: either may hold the word), steps 9-11 skip, and the home
    stays empty. A sealed machine truly has no systemd session and no LM Studio, so those two
    cross marks are expected, and the closing prerequisites line is not asserted either way.
    (The first is the service manager's user session, in this system's words.)"""
    with tempfile.TemporaryDirectory() as tmp:
        home = os.path.join(tmp, "home")
        os.makedirs(home)
        r = rif.run_sealed_installer(INSTALL, tmp, home, "--check")
        out = r.stdout
        assert r.returncode == 0, out[-800:] + r.stderr[-800:]
        for path, name in ((tmp, "<scratch>"), (os.path.realpath(tmp), "<scratch>"),
                           (ROOT, "<checkout>"), (os.path.realpath(ROOT), "<checkout>")):
            out = out.replace(path, name)
        step1 = out[out.index("[1/11]"):out.index("[2/11]")]
        assert sum(ln.startswith(NO_CLI) for ln in _marked(step1, ARROW)) == 1, step1
        crosses = _marked(out, CROSS)
        assert not [ln for ln in crosses if "claude" in ln.lower()], crosses
        lacks = (hostinstall.SESSION_MISSING.split(" (")[0], "LM Studio was not found on this machine")
        assert sorted(ln.split(" (")[0] for ln in crosses) == sorted(lacks), crosses
        _claude_steps_are_skipped(out)
        assert os.listdir(home) == [], f"--check wrote into the home: {_files(home)}"
        _scratch_is_clean(tmp)
        _no_missing_tool(r)


# The helpers below that still run the installer with the caller's PATH and environment (a
# scratch home only): step 8b's decision reads the caller's desktop, and the closing summary
# runs igorlmctl. Everything else goes through the sealed helper or runs one step on its own.
SCRATCH_HOME_HELPERS = {
    "_step_8b",                                               # step 8b under the desktop rule
    "t_s17_check_prints_the_setup_summary_and_runs_no_lms",   # the closing summary
}


def rt05_no_installer_run_here_inherits_the_callers_home():
    """RT-05: the guard against the defect coming back. Read from this file's own syntax tree:
    a function that names install.sh (the literal, or a module name bound to it) and also
    calls subprocess is one of SCRATCH_HOME_HELPERS, so every other installer run goes
    through the sealed helper; and nothing here expands the caller's home directory."""
    with open(os.path.abspath(__file__), encoding="utf-8") as f:
        module = ast.parse(f.read())

    def names_installer(node, bound=()):
        return any((isinstance(n, ast.Constant) and isinstance(n.value, str)
                    and "install.sh" in n.value) or (isinstance(n, ast.Name) and n.id in bound)
                   for n in ast.walk(node))

    def calls_subprocess(node):
        return any(isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name)
                   and n.value.id == "subprocess" for n in ast.walk(node))

    bound = {t.id for stmt in module.body if isinstance(stmt, ast.Assign)
             and names_installer(stmt.value) for t in stmt.targets if isinstance(t, ast.Name)}
    assert "INSTALL" in bound, bound
    functions = [n for n in module.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
    rest = ast.Module(body=[n for n in module.body if n not in functions], type_ignores=[])
    assert not calls_subprocess(rest), "an installer run at module level"
    runs = {f.name for f in functions if names_installer(f, bound) and calls_subprocess(f)}
    assert runs <= SCRATCH_HOME_HELPERS, \
        f"run the installer through rif.run_sealed_installer: {sorted(runs - SCRATCH_HOME_HELPERS)}"
    assert SCRATCH_HOME_HELPERS <= runs, \
        f"no longer an unsealed run, take it off the list: {sorted(SCRATCH_HOME_HELPERS - runs)}"
    homes = sorted({n.lineno for n in ast.walk(module)
                    if (isinstance(n, ast.Attribute) and n.attr in ("expanduser", "home"))
                    or (isinstance(n, ast.Name) and n.id == "expanduser")})
    assert not homes, f"the caller's home directory is expanded at line(s) {homes}"


# ---- doctrine (bug_update_tray_doctrine: FR-6, FR-7, FR-9) ---------------------------
# The marker text is HARD-CODED here on purpose: every installed host already carries it
# in ~/.claude/CLAUDE.md, so igorlm/claude_config.py changing it would orphan every managed
# block.
SRC = os.path.join(ROOT, "docs", "claude-instructions.md")
BEGIN = "<!-- IGORLM:BEGIN (managed by install.sh — do not hand-edit between these markers) -->"
END = "<!-- IGORLM:END -->"
PROSE = "# Machine-wide instructions\n\nSome operator prose that is not ours.\n\n"
UNMARKED = "## Prefer Igorlm for token-heavy work\n\nA hand-pasted doctrine body.\n"


def _src_text():
    with open(SRC, encoding="utf-8", newline="") as f:
        return f.read()


def _block(body):
    """A managed block exactly as the installer writes it: BEGIN, body, END, one per line."""
    return BEGIN + "\n" + body + ("" if body.endswith("\n") else "\n") + END + "\n"


def _write(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        f.write(text)


def _read(path):
    with open(path, encoding="utf-8", newline="") as f:
        return f.read()


def _sha(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def _doctrine_state(doc):
    """The classifier step 11 asks (igorlm/claude_config.py; lib/doctrine.sh runs the same
    function for `igorlmctl update`, which tests/test_claude_config.py pins)."""
    assert BEGIN == claude_config.BEGIN_MARK and END == claude_config.END_MARK, \
        "the marker text every installed host carries was changed"
    return claude_config.doctrine_state(doc, SRC)


def doctrine_state_classifies_every_case():
    """T-2 (FR-6, FR-9): one classifier, over real temp files, for every state."""
    assert re.search(r"(?im)^##\s+prefer igorlm for token-heavy work", _src_text()), \
        "the doctrine source must itself carry the signature heading, or 'inside the markers' proves nothing"
    stale = _block("## Prefer IgorLM for token-heavy work\n\nAn older doctrine.\n")
    cases = {
        "none: prose only": (PROSE, "none"),
        "none: the phrase in prose, not a heading":
            (PROSE + "I prefer igorlm for token-heavy work on most days.\n", "none"),
        "unmanaged: ## any case": (PROSE + UNMARKED, "unmanaged"),
        "unmanaged: ### upper case": (PROSE + "### PREFER IGORLM FOR TOKEN-HEAVY WORK\nbody\n", "unmanaged"),
        "unmanaged: source spelling": (PROSE + "## Prefer IgorLM for token-heavy work\nbody\n", "unmanaged"),
        "managed-current (heading only inside the markers)": (PROSE + _block(_src_text()), "managed-current"),
        "managed-stale (heading only inside the markers)": (PROSE + stale, "managed-stale"),
        "duplicate: unmarked copy above a current block": (PROSE + UNMARKED + "\n" + _block(_src_text()), "duplicate"),
        "duplicate: unmarked copy below a stale block": (PROSE + stale + "\n" + UNMARKED, "duplicate"),
    }
    with tempfile.TemporaryDirectory() as tmp:
        assert _doctrine_state(os.path.join(tmp, "missing.md")) == "absent"
        bad = []
        for name, (text, want) in cases.items():
            doc = os.path.join(tmp, "CLAUDE.md")
            _write(doc, text)
            got = _doctrine_state(doc)
            if got != want:
                bad.append(f"{name}: want {want}, got {got!r}")
        assert not bad, "\n".join(bad)


def _check_in_home(home, *flags):
    """Step 11 under --check in a throwaway home, as a host with Claude Code runs it
    (installer_steps: the real step, on its own); returns its lines."""
    named = {f.lstrip("-").replace("-", "_"): True for f in flags}
    rc, out = installer_steps.run(["step_11"], home, check=True, **named)
    assert rc == 0 and "[11/11]" in out and "MISSING=0" in out, out[-1500:]
    return out[out.index("[11/11]"):out.index("MISSING=")]


def check_refuses_to_append_over_an_unmarked_doctrine():
    """RT-1 (FR-6): an unmarked copy is refused, not duplicated, with exact remediation;
    --force does not override it, and --check changes nothing."""
    with tempfile.TemporaryDirectory() as home:
        doc = os.path.join(home, ".claude", "CLAUDE.md")
        _write(doc, PROSE + UNMARKED)
        before = _sha(doc)
        for flags in ((), ("--force",)):
            step = _check_in_home(home, *flags)
            assert "append the doctrine" not in step, f"{flags}: must not append:\n{step}"
            refusal = [ln for ln in step.splitlines() if "back up" in ln and "igorlmctl install" in ln]
            assert len(refusal) == 1, f"{flags}: want one refusal todo:\n{step}"
            assert "unmanaged" in refusal[0], refusal[0]
        assert _sha(doc) == before, "--check must leave CLAUDE.md byte-identical"


def check_flags_an_unmarked_copy_beside_the_managed_block():
    """T-3 (FR-7): a current managed block plus an unmarked copy above it is still managed
    ("present") and the duplicate is named, with remediation; nothing is appended."""
    with tempfile.TemporaryDirectory() as home:
        doc = os.path.join(home, ".claude", "CLAUDE.md")
        _write(doc, PROSE + UNMARKED + "\n" + _block(_src_text()))
        before = _sha(doc)
        step = _check_in_home(home)
        assert "append the doctrine" not in step, step
        assert "doctrine present" in step, f"the managed block is current:\n{step}"
        dup = [ln for ln in step.splitlines() if "duplicate" in ln and "igorlmctl install" in ln]
        assert len(dup) == 1, f"want one duplicate todo:\n{step}"
        assert _sha(doc) == before


def step11_writes_refreshes_and_leaves_the_block_as_the_installer_always_did():
    """Step 11's edits, run for real in a throwaway home (what the shell step did, kept): an
    absent CLAUDE.md gets exactly the block; a file of the user's gets one blank line and the
    block appended, its own bytes untouched; a second run changes nothing; a stale block is
    replaced after a backup, with the user's text before and after it kept; --refresh never
    appends; --no-doctrine and a host without Claude Code skip."""
    block = _block(_src_text())
    with tempfile.TemporaryDirectory() as home:
        doc = os.path.join(home, ".claude", "CLAUDE.md")
        rc, out = installer_steps.run(["step_11"], home)
        assert rc == 0 and "doctrine installed" in out and "MISSING=0" in out, out
        assert _read(doc) == block, "an absent CLAUDE.md gets exactly the block"
        _write(doc, PROSE)
        rc, out = installer_steps.run(["step_11"], home)
        assert rc == 0 and "doctrine installed" in out, out
        assert _read(doc) == PROSE + "\n" + block
        mtime = os.stat(doc).st_mtime_ns
        rc, out = installer_steps.run(["step_11"], home)
        assert rc == 0 and "doctrine present" in out and os.stat(doc).st_mtime_ns == mtime, out
        _write(doc, PROSE + _block("## Prefer IgorLM for token-heavy work\n\nolder\n") + "## Mine\n")
        rc, out = installer_steps.run(["step_11"], home)
        assert rc == 0 and "doctrine updated" in out and "backed up CLAUDE.md" in out, out
        assert _read(doc) == PROSE + "## Mine\n" + "\n" + block
        backups = os.listdir(os.path.join(home, ".local", "state", "igorlm", "backups"))
        assert len(backups) == 1 and backups[0].startswith("CLAUDE.md."), backups
        rc, out = installer_steps.run(["step_11"], home, refresh=True)
        assert "doctrine present" in out, out
        os.remove(doc)
        rc, out = installer_steps.run(["step_11"], home, refresh=True)
        assert "--refresh never appends it" in out and not os.path.exists(doc), out
        rc, out = installer_steps.run(["step_11"], home, no_doctrine=True)
        assert "doctrine skipped (--no-doctrine)" in out and not os.path.exists(doc), out
        rc, out = installer_steps.run(["step_11"], home, have_claude=False)
        assert "doctrine skipped (no Claude Code on this host)" in out, out


# ---- subagent briefing hook (feature_subagent_briefing: FR-5, FR-6) -------------------
def _step10_in_home(home, *flags):
    """Step 10 under --check in a throwaway home, as a host with Claude Code runs it;
    returns its lines."""
    named = {f.lstrip("-").replace("-", "_"): True for f in flags}
    rc, out = installer_steps.run(["step_10"], home, check=True, **named)
    assert rc == 0 and "[10/11]" in out and "MISSING=0" in out, out[-1500:]
    return out[out.index("[10/11]"):out.index("MISSING=")]


def _brief_lines(step):
    return [ln for ln in step.splitlines() if "SubagentStart" in ln]


def it1_check_reports_the_briefing_hook_and_writes_nothing():
    """IT-1 (FR-5) + IT-2's install half (FR-6): in a temp HOME, --check says it WOULD
    register the SubagentStart hook, also under --no-doctrine (what `igorlmctl update`
    passes); --no-hook says skipped; a pre-registered hook says registered. Nothing is
    written to the temp settings.json in any case."""
    with tempfile.TemporaryDirectory() as home:
        for flags in ((), ("--no-doctrine",)):
            lines = _brief_lines(_step10_in_home(home, *flags))
            assert len(lines) == 1 and "would: register SubagentStart hook" in lines[0], \
                f"{flags}: {lines}"
        assert not os.path.exists(os.path.join(home, ".claude", "settings.json"))
        lines = _brief_lines(_step10_in_home(home, "--no-hook"))
        assert len(lines) == 1 and "skipped (--no-hook)" in lines[0], lines
        settings = os.path.join(home, ".claude", "settings.json")
        brief = next(h for h in claude_config.hook_table(ROOT) if h.event == "SubagentStart")
        claude_config.ensure_hook(settings, os.path.join(home, "bak"), brief.event,
                                  brief.matcher, brief.argv, brief.timeout, brief.label)
        before = _sha(settings)
        lines = _brief_lines(_step10_in_home(home))
        assert len(lines) == 1 and "registered" in lines[0] and "would" not in lines[0], lines
        assert _sha(settings) == before


def step10_keeps_one_copy_of_settings_json_the_file_as_it_was_before_the_run():
    """Step 10 run for real in a throwaway home that has a settings.json of the user's: every
    row of the hook table is registered, and the backups directory holds ONE copy of the file,
    byte for byte what it was before the run (the first real Windows install left five, one a
    hook: four of them of a file the run had already edited). A second run adds nothing and
    copies nothing."""
    with tempfile.TemporaryDirectory() as home:
        settings = os.path.join(home, ".claude", "settings.json")
        _write(settings, '{\n  "model": "mine",\n  "hooks": {"Stop": []}\n}\n')
        mine = _read(settings)
        rows = claude_config.hook_table(ROOT)
        rc, out = installer_steps.run(["step_10"], home)
        assert rc == 0 and "MISSING=0" in out, out[-1500:]
        assert out.count("registered (review with /hooks)") == len(rows) > 1, out
        assert all(claude_config.has_hook(settings, h.event, h.argv) for h in rows), out
        bdir = os.path.join(home, ".local", "state", "igorlm", "backups")
        copies = os.listdir(bdir)
        assert len(copies) == 1 and copies[0].startswith("settings.json."), copies
        assert _read(os.path.join(bdir, copies[0])) == mine, "the copy is the user's own file"
        assert out.count("backed up settings.json") == 1, out
        after = _sha(settings)
        rc, out = installer_steps.run(["step_10"], home)
        assert rc == 0 and "backed up" not in out and _sha(settings) == after, out
        assert os.listdir(bdir) == copies


# ---- the three layers: check, install, verify then connect -----------------------------
def layer1_lm_studio_is_asked_for_before_anything_is_changed():
    """LM Studio is a hard prerequisite of step 1, like Python and the service manager. With
    no `lms` (this suite's safe default) a real run names it with where to get it and ends
    there, exit 1, before the first change; a dry run reports it once and goes on;
    IGORLM_SKIP_LMSTUDIO=1 (engines on other machines), --refresh and --claude-only do not
    ask."""
    with tempfile.TemporaryDirectory() as home:
        rc, out = installer_steps.run(["step_1", "step_2"], home)
        assert "STOPPED=1" in out and "MISSING=1" in out, out[-1500:]
        assert "✗\x1b[0m LM Studio was not found on this machine" in out, out
        assert "1. Download LM Studio: https://lmstudio.ai/download" in out, out
        assert "open it once" in out and "3. Run the same command again." in out, out
        assert "left behind" not in out, "there is no lms here at all"
        assert "missing hard prerequisites" in out, out
        assert "nothing was installed or changed" in out and "[2/11]" not in out, out
        assert os.listdir(home) == [], os.listdir(home)
        rc, out = installer_steps.run(["step_1", "step_4"], home, check=True)
        assert "STOPPED" not in out and out.count("LM Studio was not found") == 1, out
        assert "skipping model/API checks until lms is installed" in out, out
        for how in ({"env": {"IGORLM_SKIP_LMSTUDIO": "1"}}, {"refresh": True},
                    {"claude_only": True}):
            rc, out = installer_steps.run(["step_1"], home, **how)
            assert "LM Studio was not found" not in out, (how, out)
            assert ("LM Studio not asked for" in out) == ("env" in how), (how, out)


def layer3_claude_code_is_not_connected_after_a_step_that_failed():
    """Steps 9-11 point Claude Code at IgorLM: the registration, the gates, the doctrine. A
    real run takes them only when every step before them worked (on 2026-12-24 a first
    install went on past a dead LM Studio and left every session gated to an engine that was
    not there). After a ✗: one line that says so, and neither file is written. Without one,
    all three run. A dry run reports all three whatever came before."""
    with tempfile.TemporaryDirectory() as home:
        failed = [["bad", "the engine did not come up"], "claude_steps"]
        rc, out = installer_steps.run(failed, home)
        assert rc == 0 and "MISSING=1" in out, out[-1500:]
        assert "[9-11/11]" in out and "skipped: a step above did not complete" in out, out
        assert "[10/11]" not in out and "[11/11]" not in out, out
        assert not os.path.exists(os.path.join(home, ".claude")), os.listdir(home)
        rc, out = installer_steps.run(failed, home, check=True)
        assert all(f"[{n}/11]" in out for n in (9, 10, 11)), out
        assert not os.path.exists(os.path.join(home, ".claude")), os.listdir(home)
        rc, out = installer_steps.run(["claude_steps"], home)
        assert rc == 0 and "MISSING=0" in out, out[-1500:]
        assert all(f"[{n}/11]" in out for n in (9, 10, 11)) and "skipped: a step" not in out, out
        settings = os.path.join(home, ".claude", "settings.json")
        assert all(claude_config.has_hook(settings, h.event, h.argv)
                   for h in claude_config.hook_table(ROOT)), out
        # What was written is read back (layer three's second half).
        rc, out = installer_steps.run(["verify_claude"], home)
        assert f"Claude Code has the {len(claude_config.hook_table(ROOT))} hooks" in out, out
        os.remove(settings)
        rc, out = installer_steps.run(["verify_claude"], home)
        assert "MISSING=1" in out and "does not hold the" in out, out


def layer3_nothing_is_asked_where_nothing_can_answer_and_the_last_lines_say_where_it_stands():
    """verify_engine says why it asks nothing (a failed step; no service started), and the
    closing verdict lists every ✗ of the run in order, or says it works and what is left
    for the user. --refresh and --claude-only, which programs run, print neither."""
    with tempfile.TemporaryDirectory() as home:
        rc, out = installer_steps.run(["verify_engine"], home)
        assert "not verified (IGORLM_SKIP_SERVICES=1" in out and "MISSING=0" in out, out
        rc, out = installer_steps.run([["bad", "first"], "verify_engine"], home)
        assert "not verified: a step above did not complete" in out, out
        rc, out = installer_steps.run(
            [["bad", "first"], ["bad", "it broke", "second: do this"], ["verdict", False]], home)
        tail = out[out.index("IgorLM is NOT ready yet"):]
        assert tail.index("1. first") < tail.index("2. second: do this"), tail
        assert "it broke" not in tail, "a ✗ with a fix is listed by what to do"
        assert "run the same command again" in tail, tail
        rc, out = installer_steps.run([["phase", 2, "Installing"], ["verdict", True]], home)
        assert "2 of 3 · Installing" in out and "IgorLM is installed and working" in out, out
        assert "start a NEW Claude Code session" in out, out
        rc, out = installer_steps.run([["phase", 2, "Installing"], ["verdict", True]], home,
                                      refresh=True)
        assert "of 3" not in out and "installed and working" not in out, out


def layer1_asks_about_path_and_step_3_adds_the_folder_only_on_a_yes():
    """igorlmctl's folder is not on PATH. With the answer yes (IGORLM_ADD_TO_PATH=yes, what a
    y at the prompt gives) step 3 adds it to the user's own PATH and says every new terminal
    finds igorlmctl; with no, and with nobody to ask (this suite's stdin is nothing), nothing
    is written and the line that adds it is shown. The "user's PATH" here is a registry key of
    this test's own (IGORLM_PATH_KEY), never the user's. Where a system keeps no such setting
    (Linux) the line is shown whatever the answer."""
    def path_of(key):
        import winreg
        try:
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, key) as handle:
                return winreg.QueryValueEx(handle, "Path")[0]
        except OSError:
            return None

    key = rf"Software\IgorLM-test-{os.getpid()}-path\Environment"
    bare = os.pathsep.join(p for p in os.environ.get("PATH", "").split(os.pathsep)
                           if ".local" not in p)
    try:
        for answer in ("no", "ask", "yes"):
            with tempfile.TemporaryDirectory() as home:
                rc, out = installer_steps.run(
                    ["path_question", "step_3"], home,
                    env={"IGORLM_ADD_TO_PATH": answer, "IGORLM_PATH_KEY": key, "PATH": bare})
                assert rc == 0, out[-1500:]
                folder = os.path.join(home, ".local", "bin")
                added = answer == "yes" and hostinstall.PATH_SETTABLE
                assert ("every terminal opened from now on finds igorlmctl" in out) == added, \
                    (answer, out)
                assert ("~/.local/bin is not on PATH" in out) == (not added), (answer, out)
                if WINDOWS:
                    assert path_of(key) == (folder if added else None), (answer, path_of(key))
    finally:
        if WINDOWS:
            import winreg
            for sub in (key, key.rsplit("\\", 1)[0]):
                try:
                    winreg.DeleteKey(winreg.HKEY_CURRENT_USER, sub)
                except OSError:
                    pass


# ---- the report refresh timer (feature_headless_report_refresh: FR-7, FR-8, step 8b) -------
# `--check` runs against a throwaway HOME with IGORLM_SKIP_SERVICES=1 and a display/ssh
# environment pinned per case (the installer decides headless from the caller's own shell, so
# a test's outcome must never depend on where it runs). Nothing here starts, enables or stops
# a unit: the installer's service calls are skipped, and --check never makes them.
#
# Where the system itself says whether a process is on a desktop (Windows: its window
# station), no environment can pin "headless": there the cases that need a headless host ask
# for the timer with IGORLM_REPORT_TIMER=on, and the desktop case is this desktop's own answer
# when the suite runs on one (tests/test_hostos_desktop.py pins that answer itself).
RULE_VARS = ("DISPLAY", "WAYLAND_DISPLAY", "SSH_CONNECTION", "SSH_TTY", "XDG_SESSION_TYPE",
             "IGORLM_REPORT_TIMER")
ENVIRONMENT_DECIDES = hostdesktop.session() is None
HEADLESS = {} if ENVIRONMENT_DECIDES else {"IGORLM_REPORT_TIMER": "on"}
DESKTOP = {"DISPLAY": ":0"}
UNIT_DIR = os.path.join(".config", "systemd", "user")
SERVICE_SRC = os.path.join(ROOT, "systemd", "igorlm-report.service")
TIMER_SRC = os.path.join(ROOT, "systemd", "igorlm-report.timer")
NO_TIMER = hostinstall.DESKTOP_NO_TIMER.split(" (")[0]      # "desktop host: no timer"
WOULD_WRITE = "would: write" if UNIT_FILES else "would: register"


def _rt_env(home, extra=None):
    env = {k: v for k, v in os.environ.items()
           if k not in RULE_VARS and not k.startswith("IGORLM_")}
    env.update(rif.home_vars(home))
    env.update(rif.safe_vars(home))
    env.update({name: "" for name in RULE_VARS})   # empty reads as unset: each case says
    env.update(extra or {})
    return env


def _step_8b(home, extra=None, *flags):
    """The installer's --check in `home`; returns (step 8b's text, the whole output)."""
    r = subprocess.run([*rif.installer_argv(INSTALL), "--check", *flags],
                       capture_output=True, text=True, encoding="utf-8", timeout=180,
                       env=_rt_env(home, extra), stdin=subprocess.DEVNULL)
    assert r.returncode == 0, r.stdout[-800:] + r.stderr[-800:]
    out = r.stdout
    assert "[8b/11]" in out, "the installer has no step 8b:\n" + out[-600:]
    return out[out.index("[8b/11]"):out.index("[8c/11]")], out


def _no_units_written(home):
    for name in ("igorlm-report.service", "igorlm-report.timer"):
        assert not os.path.lexists(os.path.join(home, UNIT_DIR, name)), name
    assert not os.path.exists(os.path.join(home, "services")), "a task was registered"


def check_would_write_the_report_timer_on_a_headless_host():
    """T-16 (FR-7): headless env, --check: says it WOULD write both units, writes nothing,
    exits 0."""
    with tempfile.TemporaryDirectory() as home:
        step, _ = _step_8b(home, HEADLESS)
        lines = [ln for ln in step.splitlines() if WOULD_WRITE in ln]
        assert len(lines) == 1, step
        if UNIT_FILES:
            assert "igorlm-report.timer" in lines[0] and "igorlm-report.service" in lines[0], step
        else:
            assert "the scheduled task" in lines[0], step
        _no_units_written(home)
        assert not os.path.exists(os.path.join(home, ".config", "systemd")), \
            "--check must not even create the unit directory"


def check_report_timer_opt_outs_and_desktop_hosts():
    """T-17 (FR-7, FR-8): a desktop host gets no timer; `on` forces it; `off`, the flag and a
    masked unit (symlink to /dev/null) each skip it, with a line saying why; none writes."""
    with tempfile.TemporaryDirectory() as home:
        if ENVIRONMENT_DECIDES or hostdesktop.session():
            step, _ = _step_8b(home, DESKTOP)
            assert NO_TIMER in step and WOULD_WRITE not in step, step
        else:
            print("  (this process is not on a desktop: the desktop host's line is not checked)")
        step, _ = _step_8b(home, {**DESKTOP, "IGORLM_REPORT_TIMER": "on"})
        assert WOULD_WRITE in step and "report" in step, step
        step, _ = _step_8b(home, {**HEADLESS, "IGORLM_REPORT_TIMER": "off"})
        assert "skipped" in step and "IGORLM_REPORT_TIMER=off" in step, step
        assert WOULD_WRITE not in step
        step, _ = _step_8b(home, HEADLESS, "--no-report-timer")
        assert "skipped" in step and "--no-report-timer" in step, step
        assert WOULD_WRITE not in step
        step, _ = _step_8b(home, {"IGORLM_REPORT_TIMER": "maybe"})
        assert "unknown IGORLM_REPORT_TIMER" in step, step
        if ENVIRONMENT_DECIDES:                    # "maybe" is read as auto: headless here
            assert WOULD_WRITE in step, step
        _no_units_written(home)
        if not UNIT_FILES:
            print(f"  (the mask case is not run: {NO_UNIT_FILES})")
            return
        masked = os.path.join(home, UNIT_DIR, "igorlm-report.timer")
        os.makedirs(os.path.dirname(masked))
        os.symlink("/dev/null", masked)
        for extra in (HEADLESS, {**HEADLESS, "IGORLM_REPORT_TIMER": "on"}):
            step, _ = _step_8b(home, extra)
            assert "masked by you" in step and "would: write" not in step, step
        assert os.readlink(masked) == "/dev/null", "a mask is the user's, never rewritten"


def report_timer_units_are_valid_and_the_service_outruns_the_timer_never():
    """T-18 (FR-7): both unit files, `__REPO__` substituted, pass systemd-analyze verify; the
    numbers are the decided ones; the service's --max-age is shorter than the timer's
    interval (else the timer would skip its own output)."""
    service, timer = _read(SERVICE_SRC), _read(TIMER_SRC)
    for text in (service, timer):
        assert "__REPO__" in text, "each unit names its checkout (the foreign-unit rule)"
    for want in ("Type=oneshot", "SuccessExitStatus=3", "TimeoutStartSec=15min", "Nice=10",
                 "ExecStart=__REPO__/bin/igorlmctl performance --html --no-open --max-age 10"):
        assert want in service, want
    assert "[Install]" not in service
    for want in ("OnActiveSec=1min", "OnUnitActiveSec=15min", "AccuracySec=30s",
                 "WantedBy=timers.target"):
        assert want in timer, want
    interval = int(re.search(r"^OnUnitActiveSec=(\d+)min$", timer, re.M).group(1))
    max_age = float(re.search(r"--max-age (\d+(?:\.\d+)?)", service).group(1))
    assert max_age < interval, (max_age, interval)
    if shutil.which("systemd-analyze") is None:
        print("  (no systemd-analyze on PATH — verify SKIPPED; the content checks above ran)")
        return
    with tempfile.TemporaryDirectory() as tmp:
        for name, text in (("igorlm-report.service", service), ("igorlm-report.timer", timer)):
            _write(os.path.join(tmp, name), text.replace("__REPO__", ROOT))
        r = subprocess.run(["systemd-analyze", "--user", "verify",
                            os.path.join(tmp, "igorlm-report.timer"),
                            os.path.join(tmp, "igorlm-report.service")],
                           capture_output=True, text=True, timeout=60,
                           env={**os.environ, "HOME": tmp})
        # Other units on the machine may warn too; only these two are ours to answer for.
        ours = [ln for ln in (r.stdout + r.stderr).splitlines() if "igorlm-report" in ln]
        assert r.returncode == 0 and not ours, (r.returncode, ours)


def check_refuses_a_report_timer_from_another_checkout_without_force():
    """EC-04 (FR-7): a unit pointing into another checkout is a collision, refused without
    --force and reported as "would replace" with it; --check writes nothing either way."""
    if not UNIT_FILES:
        print(f"  SKIPPED: {NO_UNIT_FILES}")
        return
    with tempfile.TemporaryDirectory() as home:
        foreign = os.path.join(home, UNIT_DIR, "igorlm-report.timer")
        _write(foreign, "[Unit]\nDocumentation=file:///opt/elsewhere/IgorLM/README.md\n")
        before = _sha(foreign)
        step, out = _step_8b(home, HEADLESS)
        assert "collision" in step and "--force" in step and "would: write" not in step, step
        step, out = _step_8b(home, HEADLESS, "--force")
        assert "would replace" in step and "would: write" in step, step
        assert _sha(foreign) == before, "--check must leave the foreign unit as it is"
        os.remove(foreign)
        _write(os.path.join(home, UNIT_DIR, "igorlm-report.service"),
               "[Service]\nExecStart=/opt/elsewhere/IgorLM/bin/igorlmctl performance\n")
        step, _ = _step_8b(home, HEADLESS)
        assert "collision" in step and "would: write" not in step, step


def _lib_step(home, extra=None, check=0, force=0, flag=0):
    """Step 8b's own work (decide, write, enable) run for real in `home`, with the caller's
    environment pinned as _rt_env pins it; its output, ending in WARNINGS=0|1."""
    rc, out = installer_steps.run(["report_timer_step"], home, check=bool(check),
                                  force=bool(force), no_report_timer=bool(flag),
                                  env=_rt_env(home, extra))
    assert rc == 0, out
    return out


def report_timer_step_writes_idempotently_and_respects_collisions():
    """FR-7 (the write half of step 8b, run for real in a throwaway HOME under
    IGORLM_SKIP_SERVICES=1, which skips every call to the service manager): the units are
    written with the checkout substituted, a second run says up to date and changes nothing,
    a foreign unit is a warning refused without --force and replaced with it."""
    if not UNIT_FILES:
        print(f"  SKIPPED: {NO_UNIT_FILES}")
        return
    with tempfile.TemporaryDirectory() as home:
        d = os.path.join(home, UNIT_DIR)
        out = _lib_step(home, {"IGORLM_REPORT_TIMER": "on"})
        for name, src in (("igorlm-report.service", SERVICE_SRC),
                          ("igorlm-report.timer", TIMER_SRC)):
            want = _read(src).replace("__REPO__", ROOT).rstrip("\n")
            assert _read(os.path.join(d, name)).rstrip("\n") == want, name
        assert "WARNINGS=0" in out and "IGORLM_SKIP_SERVICES" in out, out
        stats = {n: os.stat(os.path.join(d, n)).st_mtime_ns for n in os.listdir(d)}
        out = _lib_step(home, {"IGORLM_REPORT_TIMER": "on"})
        assert "up to date" in out and "WARNINGS=0" in out, out
        assert {n: os.stat(os.path.join(d, n)).st_mtime_ns for n in os.listdir(d)} == stats
        timer = os.path.join(d, "igorlm-report.timer")
        _write(timer, "[Unit]\nDocumentation=file:///opt/elsewhere/IgorLM/README.md\n")
        out = _lib_step(home, {"IGORLM_REPORT_TIMER": "on"})
        assert "collision" in out and "WARNINGS=1" in out, out
        assert "elsewhere" in _read(timer), "refused: left as it was"
        out = _lib_step(home, {"IGORLM_REPORT_TIMER": "on"}, force=1)
        assert "replacing" in out and "WARNINGS=0" in out, out
        assert ROOT in _read(timer) and "elsewhere" not in _read(timer)
    with tempfile.TemporaryDirectory() as home:
        assert NO_TIMER in _lib_step(home, DESKTOP)
        assert "skipped" in _lib_step(home, {**HEADLESS, "IGORLM_REPORT_TIMER": "off"})
        assert "skipped" in _lib_step(home, HEADLESS, flag=1)
        _no_units_written(home)
        out = _lib_step(home, HEADLESS)                    # auto + headless installs
        assert "up to date" not in out and os.path.exists(
            os.path.join(home, UNIT_DIR, "igorlm-report.timer")), out


def report_timer_step_never_changes_linger_or_forces_systemctl():
    """FR-7 (static): the step only warns about a missing linger (naming the command for the
    user), keeps every call to the service manager behind IGORLM_SKIP_SERVICES and --check,
    and leaves the exit status alone (a → line, never a ✗ or an exit)."""
    step = installer.Installer
    text = "\n".join(inspect.getsource(getattr(step, name)) for name in (
        "step_8b", "report_timer_step", "report_timer_decide", "report_timer_units",
        "report_timer_enable", "headless"))
    enable = inspect.getsource(step.report_timer_enable)
    assert "sc.linger(" in enable, "the step reads linger"
    linger = enable[enable.index("sc.linger("):]
    assert linger.count("self.todo(") == 1 and "enable-linger" in linger \
        and "self.bad(" not in linger, f"linger may only be advised:\n{linger}"
    code = [ln.split("#", 1)[0] for ln in text.splitlines()]
    assert not [ln for ln in code if re.search(r"self\.bad\(|raise |sys\.exit|Stop\(", ln)], \
        "step 8b must not fail the install"
    assert enable.index("self.flags.check") < enable.index("self.skip_services") \
        < enable.index("hostinstall.report_enable("), \
        "the service manager is asked only after the --check and SKIP_SERVICES guards"
    assert "linger" not in inspect.getsource(hostinstall.report_enable).lower(), \
        "enabling the timer never touches linger"
    with open(os.path.join(ROOT, "igorlm", "service_control.py"), encoding="utf-8") as f:
        assert "enable-linger" not in f.read(), "no code runs loginctl enable-linger"


# ---- T-S17 (feature_lmstudio_setup_assistant FR-S7): the read-only setup summary ------------
# A throwaway HOME, IGORLM_LMS at a path that does not exist (so neither step 4 nor the
# summary can run `lms`), and IGORLM_LMSTUDIO on a closed port (so the summary never asks
# the real LM Studio). The summary is printed by `igorlmctl setup --summary --no-write`,
# which needs the checkout's venv: without one it says so in one line instead.
def t_s17_check_prints_the_setup_summary_and_runs_no_lms():
    src = inspect.getsource(installer.Installer.closing)
    assert '"setup", "--summary"' in src, "the end-of-run summary calls igorlmctl setup --summary"
    assert '"--no-write"' in src, "--check must not write the summary file"
    with tempfile.TemporaryDirectory() as tmp:
        home = os.path.join(tmp, "home")
        os.makedirs(home)
        env = {**_rt_env(home, {"IGORLM_REPORT_TIMER": "off"}),
               "IGORLM_SKIP_SETUP_SUMMARY": "0",
               "IGORLM_LMS": os.path.join(tmp, "absent", "lms"),
               "IGORLM_NVIDIA_SMI": os.path.join(tmp, "absent", "nvidia-smi"),
               "IGORLM_LMSTUDIO": rif.closed_url() + "/v1",
               "IGORLM_LMSTUDIO_HOME": os.path.join(tmp, "lms-home"),
               "IGORLM_LMS_WAKE_GATE": "1",
               "IGORLM_BALANCER": rif.closed_url() + "/v1",
               "IGORLM_BACKENDS": os.path.join(tmp, "absent", "backends.toml"),
               "IGORLM_MODELS_FILE": os.path.join(tmp, "absent", "models.json"),
               "IGORLM_AUTORESOLVE": "0"}
        r = subprocess.run([*rif.installer_argv(INSTALL), "--check"], capture_output=True,
                           text=True, encoding="utf-8", timeout=180, env=env,
                           stdin=subprocess.DEVNULL)
        assert r.returncode == 0, r.stdout[-800:] + r.stderr[-800:]
        out = r.stdout
        assert "LM Studio setup (read-only" in out, out[-1200:]
        block = out[out.index("LM Studio setup (read-only"):]
        assert "[check] complete" in block, "the summary comes before the closing lines"
        if os.path.isfile(installer.release_tree.venv_python(ROOT)):
            assert re.search(r"LM Studio setup: \d+ of \d+ checks ok", block), block
            assert re.search(r"✗ S2 +LM Studio is installed", block), block
        else:
            assert "LM Studio setup: not checked" in block, block
        assert not os.path.exists(env["IGORLM_LMS"]), "there was no lms to run"
        state = os.path.join(home, ".local", "state", "igorlm", "setup-summary.json")
        assert not os.path.exists(state), "--check wrote the setup summary"
        assert "lms server start" not in block and "lms get" not in block, block
        quiet = subprocess.run([*rif.installer_argv(INSTALL), "--check"], capture_output=True,
                               text=True, encoding="utf-8", timeout=180,
                               env={**env, "IGORLM_SKIP_SETUP_SUMMARY": "1"},
                               stdin=subprocess.DEVNULL)
        assert quiet.returncode == 0 and "LM Studio setup" not in quiet.stdout, "the opt-out"


# ---- D-3: which `lms ls` rows are a local copy ------------------------------------------------
LISTING_LMS = r"""
import sys
with open(__file__ + ".rows", encoding="utf-8") as f:
    rows = f.read()
if sys.argv[1:] == ["ls", "--json"]:
    sys.stdout.write(rows)
else:
    with open(__file__ + ".calls", "a", encoding="utf-8") as f:
        f.write(" ".join(sys.argv[1:]) + "\n")
"""


def _local_keys(rows, key):
    """modelKeys the installer's rule selects from `rows` for model `key` (the rule step 4
    asks, igorlm/lms_variants.py; no lms is run)."""
    return [row["modelKey"] for row in lms_variants.local_variants(rows, key)]


def _installer_local_copy(tmp, rows, key):
    """What the installer itself answers for `key` over an `lms ls --json` listing of `rows`
    (a text is given as it is), through the stand-in lms: (answer, the stand-in's other
    calls)."""
    folder = os.path.join(tmp, "lms-bin")
    os.makedirs(folder, exist_ok=True)
    lms = standin.program(folder, "lms", LISTING_LMS)
    source = standin.source_path(folder, "lms")
    with open(source + ".rows", "w", encoding="utf-8") as f:
        f.write(rows if isinstance(rows, str) else json.dumps(rows))
    saved = os.environ.get("IGORLM_LMS")
    os.environ["IGORLM_LMS"] = lms
    try:
        answer = installer.Installer(ROOT).local_copy(key)
    finally:
        os.environ.pop("IGORLM_LMS", None)
        if saved is not None:
            os.environ["IGORLM_LMS"] = saved
    calls = _read(source + ".calls") if os.path.exists(source + ".calls") else ""
    return answer, calls


def d3_have_model_sees_a_local_variant_and_never_a_peer_copy():
    """bug_vision_two_variants D-3 (blast radius #23): the installer's have_model() used
    `.modelKey==$k`, so with two quantizations on disk (V-1: `key@q4_k_m`, `key@q8_0`, and the
    LM Link peer's bare-key row) it saw no copy and ran `lms get` for a file already there.
    The installer's rule is run over the recorded V-1 rows, and the installer's own
    local_copy() over the same listings through a stand-in lms."""
    with open(os.path.join(ROOT, "tests", "fixtures", "lms_ls_vision_two_variants.json")) as f:
        rows = json.load(f)["rows"]
    key = "qwen3-vl-4b-instruct"
    assert _local_keys(rows, key) == [f"{key}@q4_k_m", f"{key}@q8_0"], _local_keys(rows, key)
    assert _local_keys(rows[2:], key) == [], "the peer's bare-key copy is not local"
    assert _local_keys(rows, f"{key}@q8_0") == [f"{key}@q8_0"]
    assert _local_keys(rows, f"{key}@Q8_0") == [f"{key}@q8_0"]
    with open(os.path.join(ROOT, "tests", "fixtures", "lms_ls_vision.json")) as f:
        one = json.load(f)
    assert _local_keys(one, key) == [key], "one bare-key variant: as before"
    similar = [dict(rows[0], modelKey=k) for k in ("qwen3-vl-4b-instruct-abliterated",
                                                   "qwen3-vl-4b-instruct-abliterated@q4_k_m",
                                                   "qwen3-vl-8b-instruct")]
    assert _local_keys(similar, key) == [], "prefix-similar keys never match"
    with tempfile.TemporaryDirectory() as tmp:
        for listing, want in ((rows, "yes"), (rows[2:], "no"), (similar, "no"), (one, "yes"),
                              ('{"rows": []}', "unknown"), ("not json", "unknown")):
            answer, calls = _installer_local_copy(tmp, listing, key)
            assert answer == want and calls == "", (str(listing)[:60], answer, calls)
    source = inspect.getsource(installer.Installer.local_copy)
    assert "lms_variants.local_variants(" in source, "the installer asks the one rule"
    with open(INSTALLER_SOURCE, encoding="utf-8") as f:
        text = f.read()
    assert ".modelKey==$k" not in text and '.get("modelKey") ==' not in text, \
        "no bare-key equality is left in the installer"
    assert "already downloaded" in text, "an 'already downloaded' answer is named as such"


CLAUDE_RECORDER = r'''
import json, os, sys
here = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(here, "claude.log"), "a", encoding="utf-8") as f:
    f.write(json.dumps(sys.argv[1:]) + "\n")
if sys.argv[1:3] == ["mcp", "get"]:
    print("No MCP server named igorlm")
    sys.exit(1)
'''


def step9_registers_through_the_editor_extensions_own_claude_program():
    """Claude Code installed as an editor extension only has no `claude` on PATH; the first
    real Windows install (2026-12-20) left the MCP registration to the user for that reason.
    The extension ships its own copy of the program, and the installer uses it: step 1 says
    so, and step 9 asks it whether the server is registered and adds it. The stand-in is a
    recorder in the extension's own folder (the PATH is sealed: no claude, real or stand-in);
    the two steps are the real ones, run on their own (installer_steps)."""
    import ctl_fixture
    with tempfile.TemporaryDirectory() as tmp:
        home = os.path.join(tmp, "home")
        folder = os.path.join(home, ".vscode", "extensions",
                              "anthropic.claude-code-9.9.9-test", *claude_config.BUNDLED_PROGRAM)
        os.makedirs(folder)
        program = standin.program(folder, "claude", CLAUDE_RECORDER)
        sealed = {"PATH": ctl_fixture.sealed_path(tmp)}
        rc, out = installer_steps.run(["find_claude", "step_9"], home, have_claude=False,
                                      env=sealed)
        assert rc == 0 and "MISSING=0" in out, out
        assert "its own claude program is used" in out and os.path.isfile(program), out
        assert "registered with Claude Code (user scope" in out, out
        assert "yours to add" not in out, out
        with open(os.path.join(folder, "claude.log"), encoding="utf-8") as f:
            calls = [json.loads(line) for line in f]
        assert calls[0] == ["mcp", "get", installer.MCP_NAME], calls
        assert calls[-1] == ["mcp", "add", "--transport", "http", "-s", "user",
                             installer.MCP_NAME, installer.MCP_URL], calls
        dry, out = installer_steps.run(["find_claude", "step_9"], home, check=True,
                                       have_claude=False, env=sealed)
        assert dry == 0 and "would" in out and "mcp add" in out, out
        with open(os.path.join(folder, "claude.log"), encoding="utf-8") as f:
            assert [json.loads(line)[:2] for line in f][len(calls):] == [["mcp", "get"]], \
                "a dry run asks and adds nothing"


TESTS = [check_mode_changes_nothing_and_exits_zero, installer_declares_the_python_floor,
         step9_registers_through_the_editor_extensions_own_claude_program,
         installer_states_no_count_of_the_tools,
         port_conflict_message_names_the_tools_that_ask_no_chat_model,
         missing_claude_cli_is_not_a_hard_prerequisite,
         rt02_a_hard_claude_prerequisite_fails_the_sealed_check,
         rt03_a_real_claude_only_run_without_the_cli_finishes,
         rt04_the_full_check_keeps_the_claude_cli_soft,
         rt05_no_installer_run_here_inherits_the_callers_home,
         doctrine_state_classifies_every_case,
         check_refuses_to_append_over_an_unmarked_doctrine,
         check_flags_an_unmarked_copy_beside_the_managed_block,
         step11_writes_refreshes_and_leaves_the_block_as_the_installer_always_did,
         it1_check_reports_the_briefing_hook_and_writes_nothing,
         step10_keeps_one_copy_of_settings_json_the_file_as_it_was_before_the_run,
         layer1_lm_studio_is_asked_for_before_anything_is_changed,
         layer1_asks_about_path_and_step_3_adds_the_folder_only_on_a_yes,
         layer3_claude_code_is_not_connected_after_a_step_that_failed,
         layer3_nothing_is_asked_where_nothing_can_answer_and_the_last_lines_say_where_it_stands,
         check_would_write_the_report_timer_on_a_headless_host,
         check_report_timer_opt_outs_and_desktop_hosts,
         report_timer_units_are_valid_and_the_service_outruns_the_timer_never,
         check_refuses_a_report_timer_from_another_checkout_without_force,
         report_timer_step_writes_idempotently_and_respects_collisions,
         report_timer_step_never_changes_linger_or_forces_systemctl,
         t_s17_check_prints_the_setup_summary_and_runs_no_lms,
         d3_have_model_sees_a_local_variant_and_never_a_peer_copy]

if __name__ == "__main__":
    failed = 0
    for t in TESTS:
        try:
            t(); print(f"PASS {t.__name__}")
        except Exception as e:
            failed += 1; print(f"FAIL {t.__name__}: {type(e).__name__}: {e}")
    print(f"{len(TESTS) - failed}/{len(TESTS)} passed")
    sys.exit(1 if failed else 0)
