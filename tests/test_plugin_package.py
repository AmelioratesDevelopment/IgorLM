#!/usr/bin/env python3
"""feature_claude_code_plugin Phase 3: the plugin package, its launcher and the marketplace.

claude-plugin/ is a Claude Code plugin that carries no gate code: hooks/hooks.json runs the
system's Python on `${CLAUDE_PLUGIN_ROOT}/scripts/igorlm_hook.py <hook>` (python3 on Linux,
python on Windows: one shell-form command that picks it, igorlm/gates/launch.py states it and
why exec form cannot serve both systems), and that stdlib launcher finds
the installed checkout through ~/.local/state/igorlm/install.json and hands the hook to its
igorlm/gates/plugin_entry.py in-process. .claude-plugin/marketplace.json at the repo root
makes a clone of the repo a marketplace. The properties pinned here:

  * T-11  no pointer: session-start says how to install, the other hooks print nothing,
  * T-12  a pointer to a missing checkout: the same, naming the stale path,
  * T-13  a contract mismatch: inert, the message names the side to update,
  * T-14  exit 0 whatever the entry does (raises, sys.exit(1), sys.exit(2)),
  * T-15  hooks.json matches lib/hooks.sh's hooks_table (event, matcher, gate, timeout,
          statusMessage), plus the plugin-only SessionStart hook,
  * T-16  static package checks: manifest and marketplace fields, every hook the one
          shell-form command of igorlm/gates/launch.py with ${CLAUDE_PLUGIN_ROOT} in double
          quotes and `"onFailure": "continue"` (no exec form: no one name is Python on Linux
          and on Windows), no bin/, no MCP server, a stdlib launcher that parses as
          Python 3.8, no write to Claude Code's own files from the plugin side,
  * T-17  the launcher's pointer path is integration's (the launcher half of row 1.1),
  * T-23  timing: launcher -> entry -> read gate adds at most 50 ms at p50 and 120 ms at p95
          over the read gate run directly (50 runs each, daemon port closed, both on this
          interpreter); it also prints, without judging it, what the two registered commands
          cost as Claude Code starts them (the plugin's goes through a shell),
  * T-24  attribution: the credit (igorlm/credit.py) opens plugin.json's description and
          the marketplace's own description (`claude plugin validate --strict` wants
          one), author is Blake Azuela, claude-plugin/LICENSE is the root
          LICENSE byte for byte, and claude-plugin/README.md carries the credit,
  * IT-1  the launcher invoked exactly as hooks.json says (its command run by the shell
          Claude Code gives a hook on this system, with ${CLAUDE_PLUGIN_ROOT} substituted), in
          plugin mode, for all five hooks: the gates deny or brief exactly as they do when
          run as settings.json runs them, session-start injects the doctrine; also run
          in-process the way the launcher runs the entry.

(T-18 and T-25 extend tests/test_repo_layout.py.)

MOCKING (RULE 5): IT-1's daemon-up half uses tests/gate_stubs.py's daemon and balancer stubs
(TM-1) and its session-start-with-the-daemon-up check the daemon stub (TM-3), both APPROVED by
the user 2026-11-14. T-14 runs damaged temp copies of the real checkout
(a plugin_entry.py that raises or exits first), not stand-ins. Every run has its own temp
HOME; the real ~/.claude, ~/.local/state/igorlm, daemon and balancer are never touched.

Run: python3 tests/test_plugin_package.py
"""
import ast
import atexit
import contextlib
import importlib.util
import io
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(1, os.path.join(ROOT, "tests"))
import gate_stubs                     # noqa: E402  TM-1 (approved) for IT-1, and free_port
import test_plugin_entry as tpe       # noqa: E402  TM-1's fixtures and payloads
from igorlm.credit import CREDIT      # noqa: E402  the credit's one definition
from igorlm.gates import launch as hook_launch    # noqa: E402  the hooks' commands, stated once
from igorlm.hostos import tools as hosttools      # noqa: E402  bash(), slashed()

PY = sys.executable or "python3"
PLUGIN = os.path.join(ROOT, "claude-plugin")
MANIFEST = os.path.join(PLUGIN, ".claude-plugin", "plugin.json")
HOOKS_JSON = os.path.join(PLUGIN, "hooks", "hooks.json")
LAUNCHER = os.path.join(PLUGIN, "scripts", "igorlm_hook.py")
MARKETPLACE = os.path.join(ROOT, ".claude-plugin", "marketplace.json")
HOOKS_LIB = os.path.join(ROOT, "lib", "hooks.sh")
DOCTRINE = os.path.join(ROOT, "docs", "claude-instructions.md")
DEAD = gate_stubs.free_port()
SCRATCH = tempfile.mkdtemp(prefix="plugin-package-")   # every temp dir below; removed at exit
atexit.register(shutil.rmtree, SCRATCH, True)
atexit.register(shutil.rmtree, tpe.SCRATCH, True)
HOOK_OF_GATE = {"read_gate": "read", "bash_gate": "bash", "powershell_gate": "powershell",
                "clew_gate": "clew", "subagent_brief": "subagent"}


def load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def home_with(pointer=None, mode="plugin"):
    """A temp HOME with the wiring mode and, when given, an install.json holding `pointer`."""
    home = tempfile.mkdtemp(prefix="home-", dir=SCRATCH)
    state = os.path.join(home, ".local", "state", "igorlm")
    os.makedirs(state)
    with open(os.path.join(state, "claude-integration"), "w") as f:
        f.write(mode + "\n")
    if pointer is not None:
        with open(os.path.join(state, "install.json"), "w") as f:
            f.write(pointer if isinstance(pointer, str) else json.dumps(pointer))
    return home


def pointer_to(root, contract=1):
    return {"schema": 1, "root": root, "contract": contract}


def launch(hook, home, stdin="{}", launcher=LAUNCHER, cwd=None, **env):
    """The launcher as hooks.json runs it: (rc, stdout, stderr)."""
    e = tpe.env_for(home, **{"daemon": DEAD, "balancer": DEAD, **env})
    e["CLAUDE_PLUGIN_ROOT"] = os.path.dirname(os.path.dirname(launcher))
    r = subprocess.run([PY, launcher, hook], input=stdin, capture_output=True, text=True,
                       timeout=60, env=e, cwd=cwd)
    return r.returncode, r.stdout, r.stderr


def system_message(out):
    data = json.loads(out)
    assert list(data) == ["systemMessage"], data
    return data["systemMessage"]


def checkout_copy():
    """A temp copy of the checkout's igorlm/, docs/ and lib/ (tests damage it on purpose)."""
    root = tempfile.mkdtemp(prefix="copy-", dir=SCRATCH)
    for d in ("igorlm", "docs", "lib"):
        shutil.copytree(os.path.join(ROOT, d), os.path.join(root, d),
                        ignore=shutil.ignore_patterns("__pycache__"))
    return root


# ---- T-11 .. T-14: the launcher on its own ---------------------------------------------------
def t11_no_pointer_is_inert_and_says_how_to_install():
    """T-11 (FR-2, EC-1)."""
    home = home_with(None)
    rc, out, err = launch("session-start", home)
    assert rc == 0 and err == "", (rc, err)
    assert "./install.sh --plugin" in system_message(out), out
    for hook in ("read", "bash", "clew", "subagent"):
        assert launch(hook, home) == (0, "", ""), hook


def t12_a_pointer_to_a_missing_checkout_names_it():
    """T-12 (FR-2, EC-2); and an unreadable pointer is inert the same way."""
    gone = os.path.join(SCRATCH, "moved-away", "IgorLM")
    home = home_with(pointer_to(gone))
    rc, out, err = launch("session-start", home)
    message = system_message(out)
    assert rc == 0 and gone in message and "./install.sh" in message, message
    assert launch("read", home) == (0, "", "")
    for junk in ("{ not json", "[]", '{"schema": 1, "root": 5, "contract": 1}'):
        home = home_with(junk)
        rc, out, err = launch("session-start", home)
        assert rc == 0 and "install.json" in system_message(out), (junk, out, err)
        assert launch("bash", home) == (0, "", ""), junk


def t13_a_contract_mismatch_names_the_side_to_update():
    """T-13 (FR-3, EC-3)."""
    newer = home_with(pointer_to(ROOT, contract=2))
    rc, out, _ = launch("session-start", newer)
    message = system_message(out)
    assert rc == 0 and "/plugin marketplace update igorlm" in message, message
    assert "/plugin update igorlm@igorlm" in message, message
    older = home_with(pointer_to(ROOT, contract=0))
    rc, out, _ = launch("session-start", older)
    assert rc == 0 and "igorlmctl update" in system_message(out), out
    assert launch("read", newer) == (0, "", "") and launch("read", older) == (0, "", "")


def load_launcher():
    """The launcher as a module (its constants and functions), not run."""
    spec = importlib.util.spec_from_file_location("igorlm_hook", LAUNCHER)
    launcher = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(launcher)
    return launcher


def t11b_an_old_python3_is_inert_before_the_pointer_is_read():
    """FR-2, EC-21, NFR-4 (quality gate M3): below 3.11 the launcher stays inert and says
    which interpreter, before it reads any pointer. MIN_PYTHON is raised in a loaded copy of
    the module (a constant of the code under test, not a collaborator)."""
    launcher = load_launcher()
    launcher.MIN_PYTHON = (99,)
    launcher.pointer_path = None        # reading the pointer now would raise TypeError
    entry, message = launcher.locate()
    assert entry is None and "3.11" in message and sys.executable in message, message
    saved = sys.argv
    for hook, want in (("session-start", json.dumps({"systemMessage": message}) + "\n"),
                       ("read", "")):
        out = io.StringIO()
        sys.argv = [LAUNCHER, hook]
        try:
            with contextlib.redirect_stdout(out):
                assert launcher.main() == 0
        finally:
            sys.argv = saved
        assert out.getvalue() == want, (hook, out.getvalue())


def t14_the_launcher_always_exits_zero():
    """T-14 (NFR-2, row 3.3): whatever the entry does, the launcher exits 0 (a hook that
    exits 2 would block the tool)."""
    for first_line in ("raise RuntimeError('entry broke')", "import sys; sys.exit(1)",
                       "import sys; sys.exit(2)", "import os; os.chdir('/'); 1/0"):
        root = checkout_copy()
        entry = os.path.join(root, "igorlm", "gates", "plugin_entry.py")
        with open(entry) as f:
            body = f.read()
        with open(entry, "w") as f:
            f.write(first_line + "\n" + body)
        home = home_with(pointer_to(root))
        for hook in ("read", "session-start"):
            rc, out, err = launch(hook, home)
            assert (rc, out, err) == (0, "", ""), (first_line, hook, rc, out, err)
    # Quality gate M1: a reader that closed stdout before the systemMessage was written.
    read_end, write_end = os.pipe()
    os.close(read_end)
    try:
        r = subprocess.run([PY, LAUNCHER, "session-start"], stdin=subprocess.DEVNULL,
                           stdout=write_end, stderr=subprocess.PIPE, text=True, timeout=60,
                           env=tpe.env_for(home_with(None)))
    finally:
        os.close(write_end)
    assert (r.returncode, r.stderr) == (0, ""), (r.returncode, r.stderr)


# ---- T-15 / T-16: the package, statically ----------------------------------------------------
def hooks_table():
    """lib/hooks.sh's hooks_table for this checkout, read in the bash IgorLM's scripts run in
    on this system (Git Bash on Windows, which takes its paths with forward slashes)."""
    bash = hosttools.bash()
    assert bash, hosttools.BASH_FIX
    r = subprocess.run([bash, "-c", '. "$0" && hooks_table "$1"', hosttools.slashed(HOOKS_LIB),
                        hosttools.slashed(ROOT)], capture_output=True, text=True, timeout=30)
    assert r.returncode == 0, r.stderr
    return [line.split("|") for line in r.stdout.splitlines()]


def plugin_hooks():
    """(event, matcher, hook name, timeout, statusMessage, entry) for every hooks.json hook."""
    rows = []
    for event, groups in load(HOOKS_JSON)["hooks"].items():
        for group in groups:
            for h in group["hooks"]:
                rows.append((event, group.get("matcher", ""), h["command"].split()[-1],
                             h["timeout"], h["statusMessage"], h))
    return rows


def t15_hooks_json_matches_the_settings_hook_table():
    """T-15 (FR-1, row 3.2)."""
    want = set()
    for event, matcher, command, _name, label, timeout in hooks_table():
        stem = os.path.splitext(os.path.basename(command))[0]
        want.add((event, matcher, HOOK_OF_GATE[stem], int(timeout), label))
    got = {row[:5] for row in plugin_hooks()}
    session = {r for r in got if r[0] == "SessionStart"}
    assert session == {("SessionStart", "startup|clear|compact", "session-start", 5,
                        "igorlm doctrine")}, session
    assert got - session == want, f"hooks.json {sorted(got - session)}\ntable {sorted(want)}"
    assert len(plugin_hooks()) == len(got) == 6, "a hook is listed twice"
    shells = sorted(row[1] for row in got if row[2] in ("bash", "powershell"))
    assert shells == ["Bash", "PowerShell"], f"the shell gate covers both shell tools: {shells}"


def _string_values(obj):
    if isinstance(obj, dict):
        for v in obj.values():
            yield from _string_values(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from _string_values(v)
    elif isinstance(obj, str):
        yield obj


def t16_static_package_checks():
    """T-16 (FR-1, FR-9, NFR-4, NFR-5)."""
    manifest, market = load(MANIFEST), load(MARKETPLACE)
    assert manifest["name"] == "igorlm" and "version" in manifest, manifest
    # Quality gate M2: a copied plugin updates only when its version moves, so a contract bump
    # must come with a new major version (1.x is contract 1).
    assert int(manifest["version"].split(".")[0]) == load_launcher().CONTRACT, manifest["version"]
    assert "mcpServers" not in manifest and "hooks" not in manifest, manifest
    assert market["name"] == "igorlm" and market["owner"] == {"name": "Blake Azuela"}
    assert set(market) == {"name", "owner", "description", "plugins"}, sorted(market)
    assert market["plugins"] == [{"name": manifest["name"], "source": "./claude-plugin"}], \
        "the marketplace entry carries only name and source (F-22, D-6)"
    hooks = load(HOOKS_JSON)
    assert list(hooks) == ["hooks"], "hooks.json needs the top-level hooks wrapper (F-23)"
    for event, matcher, name, timeout, label, h in plugin_hooks():
        # Shell form, the one command of launch.py: python3, or python on Windows, runs the
        # launcher. Not exec form (F-9 as it was): its `command` must be one real executable
        # on PATH, and no name is Python on both systems.
        assert h["type"] == "command" and h["command"] == hook_launch.plugin_command(name), h
        assert '"${CLAUDE_PLUGIN_ROOT}/scripts/igorlm_hook.py" ' + name in h["command"], \
            f"the placeholder in double quotes, as Claude Code's plugin reference asks: {h}"
        assert "python3" in h["command"] and "py=python;" in h["command"], h
        # onFailure "continue": where Claude Code finds no Git Bash on Windows it runs shell
        # form in PowerShell, which cannot read this command, and a failed PreToolUse hook
        # there blocks the tool unless the hook says to continue. No args, async or shell.
        assert h["onFailure"] == hook_launch.PLUGIN_ON_FAILURE == "continue", h
        assert set(h) == {"type", "command", "onFailure", "timeout", "statusMessage"}, \
            f"no args, async or shell (F-6): {h}"
    for absent in ("bin", ".mcp.json", "skills", "agents", "commands", "CLAUDE.md",
                   "settings.json"):
        assert not os.path.exists(os.path.join(PLUGIN, absent)), f"claude-plugin/{absent}"
    with open(LAUNCHER, encoding="utf-8") as f:
        source = f.read()
    tree = ast.parse(source, LAUNCHER, feature_version=(3, 8))
    roots = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            roots.update(a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            roots.add((node.module or "").split(".")[0])
    assert roots <= set(sys.stdlib_module_names), f"launcher imports {roots}"
    side = [source] + list(_string_values(manifest)) + list(_string_values(hooks)) + \
        list(_string_values(market))
    for text in side:
        for banned in ("settings.json", "CLAUDE.md", ".claude.json"):
            assert banned not in text, f"the plugin side names {banned} (NFR-5)"
    assert os.access(LAUNCHER, os.R_OK)


def t17_launcher_and_integration_agree_on_the_pointer():
    """T-17 (row 1.1, launcher half): for a given HOME, the launcher's pointer path (imported
    from its file) is igorlm.integration's, under briefing_log.state_dir()."""
    from igorlm import briefing_log, integration
    launcher = load_launcher()
    saved = {name: os.environ.get(name) for name in ("HOME", "USERPROFILE")}
    home = tempfile.mkdtemp(dir=SCRATCH)
    os.environ.update(HOME=home, USERPROFILE=home)        # the home, on either system
    try:
        assert launcher.pointer_path() == integration.pointer_path() == \
            os.path.join(briefing_log.state_dir(), "install.json")
        assert integration.pointer_path().startswith(home + os.sep)
        assert launcher.CONTRACT == integration.CONTRACT
    finally:
        for name, value in saved.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


# ---- T-24: attribution -----------------------------------------------------------------------
def t24_the_plugin_carries_the_credit():
    """T-24 (FR-13, D-5): the credit text is igorlm/credit.py's; JSON and Markdown cannot
    import it, so this test is what keeps those copies equal to it."""
    manifest = load(MANIFEST)
    assert manifest["description"].startswith(CREDIT), manifest["description"]
    assert manifest["author"] == {"name": "Blake Azuela"}, manifest["author"]
    assert load(MARKETPLACE)["description"].startswith(CREDIT), "the marketplace describes it too"
    with open(os.path.join(ROOT, "LICENSE"), "rb") as a, \
            open(os.path.join(PLUGIN, "LICENSE"), "rb") as b:
        assert a.read() == b.read(), "claude-plugin/LICENSE must be the root LICENSE"
    assert not os.path.islink(os.path.join(PLUGIN, "LICENSE")), "a byte copy, not a link"
    with open(os.path.join(PLUGIN, "README.md"), encoding="utf-8") as f:
        assert CREDIT in f.read(), "claude-plugin/README.md must carry the credit"


# ---- T-23: timing ----------------------------------------------------------------------------
def t23_the_launcher_adds_little_latency():
    """T-23 (NFR-1): 50 runs each, interleaved, of read_gate.py directly and of launcher ->
    entry -> read gate, daemon port closed (the gate passes)."""
    work = tempfile.mkdtemp(dir=SCRATCH)
    target = os.path.join(work, "a.c")
    with open(target, "w") as f:
        f.write("x\n" * 500)
    stdin = json.dumps({"session_id": "s", "tool_name": "Read",
                        "tool_input": {"file_path": target}, "cwd": work})
    home = home_with(pointer_to(ROOT))
    env = tpe.env_for(home, daemon=DEAD, balancer=DEAD)
    direct = [PY, os.path.join(ROOT, "igorlm", "gates", "read_gate.py")]
    via = [PY, LAUNCHER, "read"]
    times = {"direct": [], "via": []}
    for _ in range(50):
        for key, argv in (("direct", direct), ("via", via)):
            start = time.perf_counter()
            r = subprocess.run(argv, input=stdin, capture_output=True, text=True, env=env,
                               timeout=30)
            times[key].append((time.perf_counter() - start) * 1000)
            assert (r.returncode, r.stdout) == (0, ""), (key, r.stdout, r.stderr)
    p50 = statistics.median(times["via"]) - statistics.median(times["direct"])
    q = statistics.quantiles
    p95 = q(times["via"], n=20)[-1] - q(times["direct"], n=20)[-1]
    print(f"  T-23: p50 delta {p50:.1f} ms, p95 delta {p95:.1f} ms "
          f"(direct p50 {statistics.median(times['direct']):.1f} ms)")
    # Not judged, printed: the two commands as Claude Code starts them on this system. The
    # plugin's is shell form, so it also pays for the shell (`sh` on Linux; Git Bash on
    # Windows, about 50 ms there), which the settings.json command does not.
    registered = {"settings": gate_stubs.hook_argv("read"), "plugin": argv_from_hooks_json("read")}
    env["CLAUDE_PLUGIN_ROOT"] = PLUGIN
    as_started = {key: [] for key in registered}
    for _ in range(15):
        for key, argv in registered.items():
            start = time.perf_counter()
            r = subprocess.run(argv, input=stdin, capture_output=True, text=True, env=env,
                               timeout=30)
            as_started[key].append((time.perf_counter() - start) * 1000)
            assert (r.returncode, r.stdout) == (0, ""), (key, r.stdout, r.stderr)
    print("  T-23: as registered, p50 " + ", ".join(
        f"{key} {statistics.median(as_started[key]):.1f} ms" for key in registered))
    assert p50 <= gate_stubs.budget_ms(50) and p95 <= gate_stubs.budget_ms(120), (p50, p95)


# ---- IT-1: as Claude Code runs it ------------------------------------------------------------
def argv_from_hooks_json(name, slashed=False):
    """The argv Claude Code runs hook `name` of hooks.json with on this system: shell form,
    so its command in `sh -c` (Linux) or Git Bash (Windows), ${CLAUDE_PLUGIN_ROOT} put in
    (`slashed`: with forward slashes, the other way Claude Code may spell it on Windows)."""
    for _event, _matcher, hook, _t, _l, h in plugin_hooks():
        if hook == name:
            return gate_stubs.shell_form_argv(h["command"], PLUGIN, slashed)
    raise AssertionError(f"no {name} hook in hooks.json")


def it1_the_launcher_as_hooks_json_runs_it():
    """IT-1 (FR-2, FR-8). Daemon-up half: TM-1 stubs (APPROVED 2026-11-14)."""
    sock, daemon = gate_stubs.start_stub_daemon()
    httpd, balancer = gate_stubs.start_stub_balancer()
    work, big, indexed, clew_home = tpe.fixtures()
    try:
        ports = dict(daemon=daemon, balancer=balancer, clew_home=clew_home)
        for hook, direct, payload, cwd in tpe.cases(work, big, indexed):
            stdin = json.dumps(payload)
            r = subprocess.run(direct, input=stdin, capture_output=True, text=True,
                               timeout=60, cwd=cwd, env=tpe.env_for(home_with(None), **ports))
            want = r.stdout
            for slashed in (False, True):         # either spelling of the plugin's directory
                argv = argv_from_hooks_json(hook, slashed)
                env = tpe.env_for(home_with(pointer_to(ROOT)), **ports)
                env["CLAUDE_PLUGIN_ROOT"] = PLUGIN
                r = subprocess.run(argv, input=stdin, capture_output=True, text=True,
                                   timeout=60, cwd=cwd, env=env)
                assert r.returncode == 0 and want.strip() and r.stdout == want, \
                    f"{hook}:\nplugin {r.stdout!r}\ndirect {want!r}\n{r.stderr}"
        env = tpe.env_for(home_with(pointer_to(ROOT)), **ports)
        env["CLAUDE_PLUGIN_ROOT"] = PLUGIN
        r = subprocess.run(argv_from_hooks_json("session-start"), input="{}", text=True,
                           capture_output=True, timeout=60, env=env)
        data = json.loads(r.stdout)
        with open(DOCTRINE, encoding="utf-8") as f:
            assert data["hookSpecificOutput"]["additionalContext"] == f.read()
        assert r.returncode == 0 and "systemMessage" not in data, data
        # The quality gate's L8 for Phase 2: the entry run in-process, as the launcher does.
        code = ("import runpy, sys; sys.argv = [sys.argv[1], 'session-start']; "
                "runpy.run_path(sys.argv[0], run_name='__main__')")
        entry = os.path.join(ROOT, "igorlm", "gates", "plugin_entry.py")
        r = subprocess.run([PY, "-c", code, entry], input="{}", text=True,
                           capture_output=True, timeout=60, env=env, cwd=SCRATCH)
        assert r.returncode == 0 and "additionalContext" in r.stdout, (r.stdout, r.stderr)
    finally:
        sock.close()
        httpd.shutdown()
        httpd.server_close()


TESTS = [t11_no_pointer_is_inert_and_says_how_to_install,
         t11b_an_old_python3_is_inert_before_the_pointer_is_read,
         t12_a_pointer_to_a_missing_checkout_names_it,
         t13_a_contract_mismatch_names_the_side_to_update,
         t14_the_launcher_always_exits_zero,
         t15_hooks_json_matches_the_settings_hook_table,
         t16_static_package_checks,
         t17_launcher_and_integration_agree_on_the_pointer,
         t24_the_plugin_carries_the_credit,
         t23_the_launcher_adds_little_latency,
         it1_the_launcher_as_hooks_json_runs_it]

if __name__ == "__main__":
    failed = 0
    for test in TESTS:
        try:
            test()
            print(f"PASS {test.__name__}")
        except Exception as e:
            failed += 1
            print(f"FAIL {test.__name__}: {type(e).__name__}: {e}")
    print(f"{len(TESTS) - failed}/{len(TESTS)} passed")
    sys.exit(1 if failed else 0)
