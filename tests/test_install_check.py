#!/usr/bin/env python3
"""install.sh --check must be a real dry run: it reports what it WOULD do, changes
nothing, and refuses an unsupported interpreter before touching the system.

bug_install_check_reads_live_host (RT-01..RT-06): the tests that ran the installer with the
caller's own HOME, PATH and environment now run it SEALED (release_install_fixture's
run_sealed_installer): a scratch HOME, scratch XDG directories and TMPDIR, a fixed locale, no
other variable of the caller, and a PATH directory that holds only symlinks to named real
tools. That PATH has no systemctl, curl, claude, lms, uv or nvidia-smi, so a sealed run cannot
ask the systemd user manager, a loopback port, Claude Code or LM Studio, and its verdict is
the same on every machine that has bash, jq and a system python3 of 3.11 or newer.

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

NOT sealed yet (a separate plan, after the release): the helpers in SCRATCH_HOME_HELPERS give
the installer a scratch HOME but the caller's PATH and environment, so their runs still ask
this machine's systemd user manager (step 1) and port 1235 (step 6), and run the claude CLI
at step 9 when it is on PATH. They change nothing on the machine.

MOCKING (RULE 5): none. Every tool on the sealed PATH is the machine's real one. RT-02 edits a
scratch COPY of install.sh (owner decision D-7: it replaces no collaborator).
"""
import ast, glob, hashlib, json, os, re, shutil, subprocess, sys, tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tests"))
import release_install_fixture as rif  # noqa: E402

INSTALL = os.path.join(ROOT, "install.sh")
# feature_lmstudio_setup_assistant NFR-S3: install.sh's closing summary runs the read-only
# LM Studio setup checklist, which asks this machine's LM Studio. Every install.sh run below
# inherits this opt-out, so none of them does; T-S17 alone turns the summary on, in an
# environment where LM Studio's address is a closed port and no `lms` exists.
os.environ["IGORLM_SKIP_SETUP_SUMMARY"] = "1"

# Every path install.sh's own header ("Touches, outside this repo") documents as writable
# outside the checkout, relative to HOME. RT-06 stages each one in a scratch home.
GLOBAL_PATHS = [
    ".local/bin/igorlmctl",
    ".config/igorlm/backends.toml",
    ".config/systemd/user/igorlm.service",
    ".config/systemd/user/igorlm-balancer.service",
    ".config/systemd/user/igorlm-report.service",
    ".config/systemd/user/igorlm-report.timer",
    ".config/autostart/igorlm-tray.desktop",
    ".local/share/applications/igorlm.desktop",
    ".claude/settings.json",
    ".claude/CLAUDE.md",
]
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
    assert "command not found" not in r.stderr and "No such file" not in r.stderr, r.stderr


def _claude_steps_are_skipped(out):
    """Steps 9, 10 and 11 on a host without Claude Code: one skip line each (one per hook)."""
    arrows = _marked(out, ARROW)
    assert sum(ln.startswith("no claude CLI on this host") for ln in arrows) == 1, arrows
    hooks = [ln for ln in arrows if ln.endswith("hook skipped (no Claude Code on this host)")]
    assert len(hooks) == len(rif.HOOK_GATES) == 5, hooks
    assert arrows.count("doctrine skipped (no Claude Code on this host)") == 1, arrows


def _stage_home(home, other):
    """A home holding every path of GLOBAL_PATHS, as an installed machine has them: the two
    units, the launcher and one report unit belong to another checkout (`other`), the rest
    are this checkout's or the user's own."""
    def unit(name, root):
        with open(os.path.join(ROOT, "systemd", name), encoding="utf-8") as f:
            return f.read().replace("__REPO__", root)

    with open(os.path.join(ROOT, "assets", "igorlm.desktop.in"), encoding="utf-8") as f:
        launcher = f.read().replace("__REPO__", other)
    with open(os.path.join(ROOT, "docs", "claude-instructions.md"), encoding="utf-8") as f:
        doctrine = f.read()
    text = {
        ".config/igorlm/backends.toml": "# the user's own engine file\n",
        ".config/systemd/user/igorlm.service": unit("igorlm.service", other),
        ".config/systemd/user/igorlm-balancer.service": unit("igorlm-balancer.service", ROOT),
        ".config/systemd/user/igorlm-report.service": unit("igorlm-report.service", other),
        ".config/systemd/user/igorlm-report.timer": unit("igorlm-report.timer", ROOT),
        ".config/autostart/igorlm-tray.desktop":      # the user's own entry of that name
            "[Desktop Entry]\nType=Application\nExec=/usr/bin/true\n",
        ".local/share/applications/igorlm.desktop": launcher,
        ".claude/CLAUDE.md": "# Machine-wide instructions\n\nThe user's own prose.\n\n" + doctrine,
    }
    for rel, body in text.items():
        os.makedirs(os.path.dirname(os.path.join(home, rel)), exist_ok=True)
        with open(os.path.join(home, rel), "w", encoding="utf-8") as f:
            f.write(body)
    rif.register_hooks(home, other)                            # .claude/settings.json
    os.makedirs(os.path.join(home, ".local", "bin"))
    os.symlink(os.path.join(ROOT, "bin", "igorlmctl"),
               os.path.join(home, ".local", "bin", "igorlmctl"))
    missing = [p for p in GLOBAL_PATHS if not os.path.lexists(os.path.join(home, p))]
    assert not missing, f"the staged home lacks {missing}"


def check_mode_changes_nothing_and_exits_zero():
    """RT-06: a dry run changes nothing. Sealed full-path `--check`, then `--check --force`,
    over a staged home: the whole home is identical afterwards (every path, its mode, its
    mtime and its content, not only the ten documented ones), nothing is left in the scratch
    directories, and each run exits 0 and says what it would do. The collisions it reports
    show that it read the staged files. What this does not show: that a dry run issues no
    changing systemctl verb (the sealed PATH has no systemctl to issue it to); nor that steps
    10 and 11 leave .claude/settings.json and .claude/CLAUDE.md alone, because a sealed run
    has no claude, both steps skip, and neither staged file is read. Those two steps are
    covered, unsealed and only where the CLI is installed, by
    it1_check_reports_the_briefing_hook_and_writes_nothing (step 10) and by
    check_refuses_to_append_over_an_unmarked_doctrine and
    check_flags_an_unmarked_copy_beside_the_managed_block (step 11)."""
    with tempfile.TemporaryDirectory() as tmp:
        home, other = os.path.join(tmp, "home"), os.path.join(tmp, "other", "IgorLM")
        os.makedirs(home)
        _stage_home(home, other)
        before = _tree(home)
        for flags, said in ((("--check",), "igorlm.service collision"),
                            (("--check", "--force"), "--force: would replace it")):
            r = rif.run_sealed_installer(INSTALL, tmp, home, *flags)
            assert r.returncode == 0, (flags, r.stdout[-800:] + r.stderr[-800:])
            after = _tree(home)
            changed = sorted(p for p in set(before) | set(after) if before.get(p) != after.get(p))
            assert not changed, f"{flags} must not create, modify or remove: {changed}"
            assert "would: " in r.stdout and said in r.stdout, (flags, r.stdout[-1500:])
            assert "[check] complete — nothing changed" in r.stdout, r.stdout[-400:]
            _scratch_is_clean(tmp)
            _no_missing_tool(r)


def installer_declares_the_python_floor():
    text = open(os.path.join(ROOT, "install.sh")).read()
    assert "3.11" in text, "install.sh must enforce the Python >= 3.11 floor (tomllib)"


def installer_states_no_count_of_the_tools():
    """The server's tool list grows; a count written into the installer goes stale (its step 6
    comment said "8 of the 9" when the server registered 13)."""
    paths = [INSTALL, os.path.join(ROOT, "bin", "igorlmctl")]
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
    with open(INSTALL, encoding="utf-8") as f:
        lines = [ln for ln in f if "port conflict:" in ln and ln.lstrip().startswith("bad ")]
    assert len(lines) == 1, f"expected one port-conflict line in install.sh, found {len(lines)}"
    line = lines[0]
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
    and with this flag the only other hard prerequisites a run can reach are python3 and jq,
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
        with open(script, encoding="utf-8") as f:
            text = f.read()
        soft = f'todo "{NO_CLI}'
        assert text.count(soft) == 1, f"install.sh has {text.count(soft)} soft claude lines"
        with open(script, "w", encoding="utf-8") as f:
            f.write(text.replace(soft, f'bad "{NO_CLI}'))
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
    cross marks are expected, and the closing prerequisites line is not asserted either way."""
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
        lacks = ("systemd --user session", "LM Studio + lms CLI")
        assert sorted(ln.split(" (")[0] for ln in crosses) == sorted(lacks), crosses
        _claude_steps_are_skipped(out)
        assert os.listdir(home) == [], f"--check wrote into the home: {_files(home)}"
        _scratch_is_clean(tmp)
        _no_missing_tool(r)


# The helpers below that still run the installer with the caller's PATH and environment (a
# scratch HOME only). Sealing them needs a stand-in claude CLI or a product switch, which is
# the follow-up plan's decision (bug_install_check_reads_live_host Task 3.1), not this file's.
SCRATCH_HOME_HELPERS = {
    "_check_in_home",                                         # step 11 with the real claude CLI
    "_step10_in_home",                                        # step 10, the same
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
# in ~/.claude/CLAUDE.md, so lib/doctrine.sh changing it would orphan every managed block.
LIB = os.path.join(ROOT, "lib", "doctrine.sh")
SRC = os.path.join(ROOT, "docs", "claude-instructions.md")
BEGIN = "<!-- IGORLM:BEGIN (managed by install.sh — do not hand-edit between these markers) -->"
END = "<!-- IGORLM:END -->"
PROSE = "# Machine-wide instructions\n\nSome operator prose that is not ours.\n\n"
UNMARKED = "## Prefer Igorlm for token-heavy work\n\nA hand-pasted doctrine body.\n"


def _src_text():
    with open(SRC) as f:
        return f.read()


def _block(body):
    """A managed block exactly as install.sh writes it: BEGIN, body, END, one per line."""
    return BEGIN + "\n" + body + ("" if body.endswith("\n") else "\n") + END + "\n"


def _write(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(text)


def _sha(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def _doctrine_state(doc):
    r = subprocess.run(["bash", "-c", 'source "$1" && doctrine_state "$2" "$3"', "_", LIB, doc, SRC],
                       capture_output=True, text=True, timeout=30)
    assert r.returncode == 0, f"doctrine_state failed rc={r.returncode}: {r.stderr[-400:]}"
    return r.stdout.strip()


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
    """install.sh --check against a throwaway HOME; returns step 11's lines."""
    env = {**os.environ, "HOME": home}
    r = subprocess.run([os.path.join(ROOT, "install.sh"), "--check", *flags],
                       capture_output=True, text=True, timeout=180, env=env)
    assert r.returncode == 0, r.stdout[-800:] + r.stderr[-800:]
    out = r.stdout
    step = out[out.index("[11/11]"):]
    return step[:step.index("─" * 10)]


def _needs_claude():
    if shutil.which("claude") is None:
        print("  SKIPPED: no claude CLI on PATH, so install.sh step 11 skips the doctrine entirely")
        return False
    return True


def check_refuses_to_append_over_an_unmarked_doctrine():
    """RT-1 (FR-6): an unmarked copy is refused, not duplicated, with exact remediation;
    --force does not override it, and --check changes nothing."""
    if not _needs_claude():
        return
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
    if not _needs_claude():
        return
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


# ---- subagent briefing hook (feature_subagent_briefing: FR-5, FR-6) -------------------
BRIEF = os.path.join(ROOT, "igorlm", "gates", "subagent_brief.py")


def _step10_in_home(home, *flags):
    """install.sh --check against a throwaway HOME; returns step 10's lines."""
    env = {**os.environ, "HOME": home}
    r = subprocess.run([os.path.join(ROOT, "install.sh"), "--check", *flags],
                       capture_output=True, text=True, timeout=180, env=env)
    assert r.returncode == 0, r.stdout[-800:] + r.stderr[-800:]
    out = r.stdout
    return out[out.index("[10/11]"):out.index("[11/11]")]


def _brief_lines(step):
    return [ln for ln in step.splitlines() if "SubagentStart" in ln]


def it1_check_reports_the_briefing_hook_and_writes_nothing():
    """IT-1 (FR-5) + IT-2's install half (FR-6): in a temp HOME, --check says it WOULD
    register the SubagentStart hook, also under --no-doctrine (what `igorlmctl update`
    passes); --no-hook says skipped; a pre-registered hook says registered. Nothing is
    written to the temp settings.json in any case."""
    if not _needs_claude():
        return
    with tempfile.TemporaryDirectory() as home:
        for flags in ((), ("--no-doctrine",)):
            lines = _brief_lines(_step10_in_home(home, *flags))
            assert len(lines) == 1 and "would: register SubagentStart hook" in lines[0], \
                f"{flags}: {lines}"
        assert not os.path.exists(os.path.join(home, ".claude", "settings.json"))
        lines = _brief_lines(_step10_in_home(home, "--no-hook"))
        assert len(lines) == 1 and "skipped (--no-hook)" in lines[0], lines
        settings = os.path.join(home, ".claude", "settings.json")
        hook = {"type": "command", "command": BRIEF, "timeout": 5}
        _write(settings, json.dumps({"hooks": {"SubagentStart": [{"hooks": [hook]}]}}) + "\n")
        before = _sha(settings)
        lines = _brief_lines(_step10_in_home(home))
        assert len(lines) == 1 and "registered" in lines[0] and "would" not in lines[0], lines
        assert _sha(settings) == before


# ---- the report refresh timer (feature_headless_report_refresh: FR-7, FR-8, step 8b) -------
# `--check` runs against a throwaway HOME with IGORLM_SKIP_SERVICES=1 and a display/ssh
# environment pinned per case (the installer decides headless from the caller's own shell, so
# a test's outcome must never depend on where it runs). Nothing here starts, enables or stops
# a unit: the installer's systemctl calls are skipped, and --check never makes them.
RULE_VARS = ("DISPLAY", "WAYLAND_DISPLAY", "SSH_CONNECTION", "SSH_TTY", "XDG_SESSION_TYPE",
             "IGORLM_REPORT_TIMER")
HEADLESS = {}
DESKTOP = {"DISPLAY": ":0"}
UNIT_DIR = os.path.join(".config", "systemd", "user")
SERVICE_SRC = os.path.join(ROOT, "systemd", "igorlm-report.service")
TIMER_SRC = os.path.join(ROOT, "systemd", "igorlm-report.timer")


def _rt_env(home, extra=None):
    env = {k: v for k, v in os.environ.items() if k not in RULE_VARS}
    env.update({"HOME": home, "IGORLM_SKIP_SERVICES": "1"}, **(extra or {}))
    return env


def _step_8b(home, extra=None, *flags):
    """install.sh --check in `home`; returns (step 8b's text, the whole output)."""
    r = subprocess.run([os.path.join(ROOT, "install.sh"), "--check", *flags],
                       capture_output=True, text=True, encoding="utf-8", timeout=180,
                       env=_rt_env(home, extra))
    assert r.returncode == 0, r.stdout[-800:] + r.stderr[-800:]
    out = r.stdout
    assert "[8b/11]" in out, "install.sh has no step 8b:\n" + out[-600:]
    return out[out.index("[8b/11]"):out.index("[9/11]")], out


def _no_units_written(home):
    for name in ("igorlm-report.service", "igorlm-report.timer"):
        assert not os.path.lexists(os.path.join(home, UNIT_DIR, name)), name


def check_would_write_the_report_timer_on_a_headless_host():
    """T-16 (FR-7): headless env, --check: says it WOULD write both units, writes nothing,
    exits 0."""
    with tempfile.TemporaryDirectory() as home:
        step, _ = _step_8b(home, HEADLESS)
        lines = [ln for ln in step.splitlines() if "would: write" in ln]
        assert len(lines) == 1 and "igorlm-report.timer" in lines[0] \
            and "igorlm-report.service" in lines[0], step
        _no_units_written(home)
        assert not os.path.exists(os.path.join(home, ".config", "systemd")), \
            "--check must not even create the unit directory"


def check_report_timer_opt_outs_and_desktop_hosts():
    """T-17 (FR-7, FR-8): a desktop host gets no timer; `on` forces it; `off`, the flag and a
    masked unit (symlink to /dev/null) each skip it, with a line saying why; none writes."""
    with tempfile.TemporaryDirectory() as home:
        step, _ = _step_8b(home, DESKTOP)
        assert "no timer" in step and "would: write" not in step, step
        step, _ = _step_8b(home, {**DESKTOP, "IGORLM_REPORT_TIMER": "on"})
        assert "would: write" in step and "igorlm-report.timer" in step, step
        step, _ = _step_8b(home, {**HEADLESS, "IGORLM_REPORT_TIMER": "off"})
        assert "skipped" in step and "IGORLM_REPORT_TIMER=off" in step, step
        assert "would: write" not in step
        step, _ = _step_8b(home, HEADLESS, "--no-report-timer")
        assert "skipped" in step and "--no-report-timer" in step, step
        assert "would: write" not in step
        step, _ = _step_8b(home, {**HEADLESS, "IGORLM_REPORT_TIMER": "maybe"})
        assert "unknown IGORLM_REPORT_TIMER" in step and "would: write" in step, step
        _no_units_written(home)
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
    service, timer = open(SERVICE_SRC).read(), open(TIMER_SRC).read()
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


def _lib_script(body):
    """bash source that defines install.sh's own reporters (extracted from it, so the real
    ones run), loads lib/report_timer.sh and runs `body`."""
    with open(os.path.join(ROOT, "install.sh")) as f:
        reporters = re.findall(r"^(?:ok|todo|bad|collision|act)\(\).*$", f.read(), re.M)
    assert len(reporters) == 5, reporters
    return "\n".join(["set -u", *reporters, f'. "{ROOT}/lib/report_timer.sh"',
                      'WARNINGS=0', body])


def _lib_step(home, extra=None, check=0, force=0, flag=0):
    env = _rt_env(home, extra)
    script = _lib_script(f'REPO="{ROOT}" CHECK={check} FORCE={force} NO_REPORT_TIMER={flag}\n'
                         'report_timer_step\necho "WARNINGS=$WARNINGS"')
    r = subprocess.run(["bash", "-c", script], capture_output=True, text=True, encoding="utf-8",
                       timeout=60, env=env)
    assert r.returncode == 0, r.stdout + r.stderr
    return r.stdout


def report_timer_step_writes_idempotently_and_respects_collisions():
    """FR-7 (the write half of step 8b, run for real in a throwaway HOME under
    IGORLM_SKIP_SERVICES=1, which skips every systemctl call): the units are written with
    the checkout substituted, a second run says up to date and changes nothing, a foreign
    unit is a warning refused without --force and replaced with it."""
    with tempfile.TemporaryDirectory() as home:
        d = os.path.join(home, UNIT_DIR)
        out = _lib_step(home, {"IGORLM_REPORT_TIMER": "on"})
        for name, src in (("igorlm-report.service", SERVICE_SRC),
                          ("igorlm-report.timer", TIMER_SRC)):
            with open(src) as f:
                want = f.read().replace("__REPO__", ROOT).rstrip("\n")
            assert open(os.path.join(d, name)).read().rstrip("\n") == want, name
        assert "WARNINGS=0" in out and "IGORLM_SKIP_SERVICES" in out, out
        stats = {n: os.stat(os.path.join(d, n)).st_mtime_ns for n in os.listdir(d)}
        out = _lib_step(home, {"IGORLM_REPORT_TIMER": "on"})
        assert "up to date" in out and "WARNINGS=0" in out, out
        assert {n: os.stat(os.path.join(d, n)).st_mtime_ns for n in os.listdir(d)} == stats
        timer = os.path.join(d, "igorlm-report.timer")
        _write(timer, "[Unit]\nDocumentation=file:///opt/elsewhere/IgorLM/README.md\n")
        out = _lib_step(home, {"IGORLM_REPORT_TIMER": "on"})
        assert "collision" in out and "WARNINGS=1" in out, out
        assert "elsewhere" in open(timer).read(), "refused: left as it was"
        out = _lib_step(home, {"IGORLM_REPORT_TIMER": "on"}, force=1)
        assert "replacing" in out and "WARNINGS=0" in out, out
        assert ROOT in open(timer).read() and "elsewhere" not in open(timer).read()
    with tempfile.TemporaryDirectory() as home:
        assert "no timer" in _lib_step(home, DESKTOP)
        assert "skipped" in _lib_step(home, {**HEADLESS, "IGORLM_REPORT_TIMER": "off"})
        assert "skipped" in _lib_step(home, HEADLESS, flag=1)
        _no_units_written(home)
        out = _lib_step(home, HEADLESS)                    # auto + headless installs
        assert "up to date" not in out and os.path.exists(
            os.path.join(home, UNIT_DIR, "igorlm-report.timer")), out


def report_timer_step_never_changes_linger_or_forces_systemctl():
    """FR-7 (static): the step only warns about a missing linger (naming the command for the
    user), keeps every systemctl call behind IGORLM_SKIP_SERVICES and --check, and leaves
    the exit status alone (todo, never bad)."""
    text = open(os.path.join(ROOT, "lib", "report_timer.sh")).read()
    assert "Linger" in text
    for line in text.splitlines():
        code = line.split("#", 1)[0]
        if "enable-linger" in code:
            assert code.lstrip().startswith("todo "), f"linger may only be advised: {line}"
    code = [ln.strip() for ln in text.splitlines() if not ln.strip().startswith("#")]
    assert not [ln for ln in code if re.match(r"(bad|exit)\b", ln)], \
        "step 8b must not fail the install"
    body = text[text.index("report_timer_enable()"):]
    assert body.index("IGORLM_SKIP_SERVICES") < body.index("systemctl"), \
        "systemctl must come after the SKIP_SERVICES guard"


# ---- T-S17 (feature_lmstudio_setup_assistant FR-S7): the read-only setup summary ------------
# A throwaway HOME, IGORLM_LMS at a path that does not exist (so neither step 4 nor the
# summary can run `lms`), and IGORLM_LMSTUDIO on a closed port (so the summary never asks
# the real LM Studio). The summary is printed by `igorlmctl setup --summary --no-write`,
# which needs the checkout's venv: without one it says so in one line instead.
def _closed_url():
    import socket
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return f"http://127.0.0.1:{s.getsockname()[1]}"


def t_s17_check_prints_the_setup_summary_and_runs_no_lms():
    with open(os.path.join(ROOT, "install.sh")) as f:
        src = f.read()
    assert "setup --summary" in src, "the end-of-run summary calls igorlmctl setup --summary"
    assert "--no-write" in src, "--check must not write the summary file"
    with tempfile.TemporaryDirectory() as tmp:
        home = os.path.join(tmp, "home")
        os.makedirs(home)
        env = {**os.environ, "HOME": home, "IGORLM_SKIP_SERVICES": "1",
               "IGORLM_SKIP_SETUP_SUMMARY": "0",
               "IGORLM_LMS": os.path.join(tmp, "absent", "lms"),
               "IGORLM_NVIDIA_SMI": os.path.join(tmp, "absent", "nvidia-smi"),
               "IGORLM_LMSTUDIO": _closed_url() + "/v1",
               "IGORLM_LMSTUDIO_HOME": os.path.join(tmp, "lms-home"),
               "IGORLM_LMS_WAKE_GATE": "1",
               "IGORLM_BALANCER": _closed_url() + "/v1",
               "IGORLM_BACKENDS": os.path.join(tmp, "absent", "backends.toml"),
               "IGORLM_MODELS_FILE": os.path.join(tmp, "absent", "models.json"),
               "IGORLM_AUTORESOLVE": "0"}
        r = subprocess.run([os.path.join(ROOT, "install.sh"), "--check"],
                           capture_output=True, text=True, timeout=180, env=env)
        assert r.returncode == 0, r.stdout[-800:] + r.stderr[-800:]
        out = r.stdout
        assert "LM Studio setup (read-only" in out, out[-1200:]
        block = out[out.index("LM Studio setup (read-only"):]
        assert "[check] complete" in block, "the summary comes before the closing lines"
        if os.access(os.path.join(ROOT, ".venv", "bin", "python"), os.X_OK):
            assert re.search(r"LM Studio setup: \d+ of \d+ checks ok", block), block
            assert re.search(r"✗ S2 +LM Studio is installed", block), block
        else:
            assert "LM Studio setup: not checked" in block, block
        assert not os.path.exists(env["IGORLM_LMS"]), "there was no lms to run"
        state = os.path.join(home, ".local", "state", "igorlm", "setup-summary.json")
        assert not os.path.exists(state), "--check wrote the setup summary"
        assert "lms server start" not in block and "lms get" not in block, block
        quiet = subprocess.run([os.path.join(ROOT, "install.sh"), "--check"],
                               capture_output=True, text=True, timeout=180,
                               env={**env, "IGORLM_SKIP_SETUP_SUMMARY": "1"})
        assert quiet.returncode == 0 and "LM Studio setup" not in quiet.stdout, "the opt-out"


def _installer_model_filter():
    """install.sh's own jq filter for "a local lms ls row of model $k", read from the file."""
    with open(os.path.join(ROOT, "install.sh"), encoding="utf-8") as f:
        m = re.search(r"^\s*LMS_LOCAL_MODEL_JQ='([^']*)'", f.read(), re.M)
    assert m, "install.sh defines LMS_LOCAL_MODEL_JQ"
    return m.group(1)


def _jq_keys(rows, key):
    """modelKeys the installer's filter selects from `rows` for model `key` (real jq, real
    filter; no lms is run)."""
    r = subprocess.run(["jq", "-c", "--arg", "k", key, _installer_model_filter() + " | .modelKey"],
                       input=json.dumps(rows), capture_output=True, text=True, timeout=30)
    assert r.returncode == 0, r.stderr
    return [json.loads(line) for line in r.stdout.splitlines()]


def d3_have_model_sees_a_local_variant_and_never_a_peer_copy():
    """bug_vision_two_variants D-3 (blast radius #23): install.sh's have_model() used
    `.modelKey==$k`, so with two quantizations on disk (V-1: `key@q4_k_m`, `key@q8_0`, and the
    LM Link peer's bare-key row) it saw no copy and ran `lms get` for a file already there.
    The filter is run with the real jq over the recorded V-1 rows; skipped without jq."""
    if not shutil.which("jq"):
        print("  (jq not installed: D-3 filter check skipped)")
        return
    with open(os.path.join(ROOT, "tests", "fixtures", "lms_ls_vision_two_variants.json")) as f:
        rows = json.load(f)["rows"]
    key = "qwen3-vl-4b-instruct"
    assert _jq_keys(rows, key) == [f"{key}@q4_k_m", f"{key}@q8_0"], _jq_keys(rows, key)
    assert _jq_keys(rows[2:], key) == [], "the peer's bare-key copy is not local"
    assert _jq_keys(rows, f"{key}@q8_0") == [f"{key}@q8_0"]
    assert _jq_keys(rows, f"{key}@Q8_0") == [f"{key}@q8_0"]
    with open(os.path.join(ROOT, "tests", "fixtures", "lms_ls_vision.json")) as f:
        one = json.load(f)
    assert _jq_keys(one, key) == [key], "one bare-key variant: as before"
    similar = [dict(rows[0], modelKey=k) for k in ("qwen3-vl-4b-instruct-abliterated",
                                                   "qwen3-vl-4b-instruct-abliterated@q4_k_m",
                                                   "qwen3-vl-8b-instruct")]
    assert _jq_keys(similar, key) == [], "prefix-similar keys never match"
    with open(os.path.join(ROOT, "install.sh"), encoding="utf-8") as f:
        text = f.read()
    assert ".modelKey==$k" not in text, "no bare-key equality is left in install.sh"
    assert "already downloaded" in text, "an 'already downloaded' answer is named as such"


TESTS = [check_mode_changes_nothing_and_exits_zero, installer_declares_the_python_floor,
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
         it1_check_reports_the_briefing_hook_and_writes_nothing,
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
