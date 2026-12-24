#!/usr/bin/env python3
"""feature_claude_code_plugin Phase 2: igorlm/gates/plugin_entry.py, the plugin's entry
inside the install.

The plugin's launcher (claude-plugin/scripts/igorlm_hook.py, Phase 3) finds this checkout and
hands each hook to plugin_entry.py with the hook name as argv[1] and the hook JSON on stdin.
The entry asks igorlm/integration.py for the wiring mode. In `settings` it defers (the
settings.json hooks and the CLAUDE.md doctrine do the work). In `plugin` it runs the existing
gate in-process, unchanged, or renders the SessionStart doctrine. The properties pinned here:

  * T-7   session-start, plugin mode, daemon port closed: the doctrine as additionalContext
          and a systemMessage pointing at `igorlmctl doctor`,
  * T-8   settings mode: session-start prints only the deferral systemMessage; the four gate
          hooks print nothing; exit 0,
  * T-9   never breaks a hook: an unknown name, empty or non-JSON stdin, a broken or missing
          gate file all exit 0 with nothing on stdout; a doctrine over the 10,000-character
          SessionStart cap or missing is not injected, a systemMessage says why,
  * T-22  session-start in plugin mode writes the heartbeat (time and CLAUDE_PLUGIN_ROOT); in
          settings mode it does not,
  * TM-1  for one deny-worthy payload per gate (read, bash, clew, subagent), the entry's
          stdout in plugin mode equals the gate's own stdout run as settings.json runs it on
          this system (igorlm/gates/launch.py: on Linux each script by its path, read through
          read_gate.sh; on Windows `python <script>`); in settings mode the entry prints
          nothing,
  * TM-3  session-start with the daemon up: the doctrine and no daemon-down systemMessage.

(T-10, the doctrine's 9,900-character budget, is tests/test_doctrine_budget.py.)

MOCKING (RULE 5): TM-1 uses tests/gate_stubs.py's daemon and balancer stubs, TM-3 its daemon
stub (a listening socket), both APPROVED by the user 2026-11-14 for feature_claude_code_plugin.
Everything else runs with the daemon and balancer ports pointed at a port nothing listens on.
Every run has its own temp HOME and CLEW_STATE_HOME; the real daemon, balancer, ~/.claude and
~/.local/state/igorlm are never touched. T-9's broken gates are a damaged copy of the
checkout in a temp directory (a truncated and a deleted gate file), not stand-ins; T-9b's
gates that print and then raise or exit are the same kind of damaged copy (the quality gate
judged them fixtures), and the real entry runs them.

Run: python3 tests/test_plugin_entry.py
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tests"))
import gate_stubs  # noqa: E402  TM-1 / TM-3 (approved), and free_port

PY = sys.executable or "python3"
ENTRY = os.path.join(ROOT, "igorlm", "gates", "plugin_entry.py")
GATES = os.path.join(ROOT, "igorlm", "gates")
DOCTRINE = os.path.join(ROOT, "docs", "claude-instructions.md")
DEAD = gate_stubs.free_port()
GATE_HOOKS = ("read", "bash", "powershell", "clew", "subagent")
GATE_FILES = {"read": "read_gate.py", "bash": "bash_gate.py", "powershell": "powershell_gate.py",
              "clew": "clew_gate.py", "subagent": "subagent_brief.py"}
SCRATCH = tempfile.mkdtemp(prefix="plugin-entry-")   # every temp dir below; removed at the end


def new_home(mode=None):
    home = tempfile.mkdtemp(prefix="home-", dir=SCRATCH)
    if mode:
        state = os.path.join(home, ".local", "state", "igorlm")
        os.makedirs(state, exist_ok=True)
        with open(os.path.join(state, "claude-integration"), "w") as f:
            f.write(mode + "\n")
    return home


def env_for(home, daemon=DEAD, balancer=DEAD, **extra):
    env = {k: v for k, v in os.environ.items()
           if k not in ("IGORLM_CLAUDE_INTEGRATION", "CLAUDE_PLUGIN_ROOT")}
    env = gate_stubs.home_env(home, env)      # HOME, and USERPROFILE for Windows
    env.update(IGORLM_DAEMON_PORT=str(daemon), IGORLM_BALANCER_PORT=str(balancer),
               CLEW_STATE_HOME=extra.pop("clew_home", os.path.join(home, "clew-state")))
    env.update(extra)
    return env


def run(argv, stdin="", env=None, cwd=None):
    r = subprocess.run(argv, input=stdin, capture_output=True, text=True, timeout=60,
                       env=env, cwd=cwd)
    return r.returncode, r.stdout, r.stderr


def entry(hook, home, stdin="", entry_path=ENTRY, **env):
    return run([PY, entry_path, hook], stdin, env_for(home, **env))


def doctrine_text():
    with open(DOCTRINE, encoding="utf-8") as f:
        return f.read()


def heartbeat(home):
    path = os.path.join(home, ".local", "state", "igorlm", "plugin-heartbeat.json")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def damaged_copy():
    """A copy of the checkout's igorlm/ and docs/ in a temp dir: tests break it on purpose."""
    root = tempfile.mkdtemp(prefix="copy-", dir=SCRATCH)
    for d in ("igorlm", "docs", "lib"):
        shutil.copytree(os.path.join(ROOT, d), os.path.join(root, d),
                        ignore=shutil.ignore_patterns("__pycache__"))
    return root


# ---- T-7 / TM-3: SessionStart ---------------------------------------------------------------
def t7_session_start_injects_the_doctrine_and_flags_a_down_daemon():
    """T-7 (FR-8, EC-7)."""
    home = new_home("plugin")
    rc, out, err = entry("session-start", home)
    assert rc == 0 and err == "", (rc, err)
    data = json.loads(out)
    assert data["hookSpecificOutput"] == {"hookEventName": "SessionStart",
                                          "additionalContext": doctrine_text()}
    assert "igorlmctl doctor" in data["systemMessage"], data["systemMessage"]


def tm3_session_start_with_the_daemon_up_has_no_warning():
    """TM-3 (FR-8). Mock: gate_stubs' daemon stub (APPROVED 2026-11-14)."""
    sock, port = gate_stubs.start_stub_daemon()
    try:
        rc, out, err = entry("session-start", new_home("plugin"), daemon=port)
    finally:
        sock.close()
    assert rc == 0, err
    data = json.loads(out)
    assert data["hookSpecificOutput"]["additionalContext"] == doctrine_text()
    assert "systemMessage" not in data, data.get("systemMessage")


# ---- T-8: settings mode defers --------------------------------------------------------------
def t8_settings_mode_defers():
    """T-8 (FR-7, EC-4): the default mode (no state file) is settings."""
    for home in (new_home(), new_home("settings")):
        rc, out, err = entry("session-start", home)
        assert rc == 0, err
        data = json.loads(out)
        assert list(data) == ["systemMessage"], data
        assert "igorlmctl integration plugin" in data["systemMessage"], data
        for hook in GATE_HOOKS:
            payload = json.dumps({"tool_name": "Read", "tool_input": {"file_path": DOCTRINE},
                                  "session_id": "s", "cwd": ROOT, "agent_type": "x"})
            rc, out, err = entry(hook, home, payload)
            assert (rc, out) == (0, ""), (hook, rc, out, err)


# ---- T-9: never breaks a hook ---------------------------------------------------------------
def t9_failures_are_silent_and_exit_zero():
    """T-9 (NFR-2, EC-8)."""
    home = new_home("plugin")
    for argv in (["no-such-hook"], [], ["read", "extra"]):
        rc, out, err = run([PY, ENTRY, *argv], "{}", env_for(home))
        assert (rc, out) == (0, ""), (argv, rc, out, err)
    for stdin in ("", "not json", "[1, 2]"):
        for hook in GATE_HOOKS:
            rc, out, err = entry(hook, home, stdin)
            assert (rc, out) == (0, ""), (hook, stdin, rc, out, err)
    copy = damaged_copy()
    try:
        gates = os.path.join(copy, "igorlm", "gates")
        with open(os.path.join(gates, "read_gate.py"), encoding="utf-8") as f:
            text = f.read()
        with open(os.path.join(gates, "read_gate.py"), "w", encoding="utf-8") as f:
            f.write(text[:len(text) // 2] + "\n)\n")           # a half-written file
        os.unlink(os.path.join(gates, "bash_gate.py"))           # a missing one
        copy_entry = os.path.join(gates, "plugin_entry.py")
        for hook in ("read", "bash"):
            rc, out, err = entry(hook, home, '{"tool_input": {}}', entry_path=copy_entry)
            assert (rc, out) == (0, ""), (hook, rc, out, err)
        with open(os.path.join(copy, "docs", "claude-instructions.md"), "w") as f:
            f.write("x" * 10_001)
        rc, out, err = entry("session-start", home, entry_path=copy_entry)
        data = json.loads(out)
        assert rc == 0 and "hookSpecificOutput" not in data, data
        assert "10,000" in data["systemMessage"], data
        os.unlink(os.path.join(copy, "docs", "claude-instructions.md"))
        rc, out, err = entry("session-start", home, entry_path=copy_entry)
        data = json.loads(out)
        assert rc == 0 and "hookSpecificOutput" not in data, data
        assert "claude-instructions.md" in data["systemMessage"], data
        with open(os.path.join(copy, "docs", "claude-instructions.md"), "w") as f:
            f.write("\n  \n")
        rc, out, err = entry("session-start", home, entry_path=copy_entry)
        data = json.loads(out)
        assert "hookSpecificOutput" not in data and "empty" in data["systemMessage"], data
    finally:
        shutil.rmtree(copy, ignore_errors=True)


def t9b_whole_or_nothing_and_the_exit_code_rule():
    """T-9 sub-cases (quality gate M2, L1), in a damaged copy of the checkout: a gate that
    prints and then raises prints nothing; a gate that prints and exits non-zero prints
    nothing (Claude Code ignores a non-zero hook's JSON), except read, whose settings.json
    command read_gate.sh always exits 0; exit 0 keeps the output; and an integration.py that
    raises on import silences every hook."""
    home = new_home("plugin")
    copy = damaged_copy()
    gates = os.path.join(copy, "igorlm", "gates")
    copy_entry = os.path.join(gates, "plugin_entry.py")

    def gate_body(name, body):
        with open(os.path.join(gates, GATE_FILES[name]), "w") as f:
            f.write("import sys\nprint('partial')\n" + body + "\n")

    try:
        for name, body, want in (("clew", "raise RuntimeError('mid-output')", ""),
                                 ("bash", "sys.exit(3)", ""),
                                 ("subagent", "sys.exit(1)", ""),
                                 ("read", "sys.exit(3)", "partial\n"),
                                 ("bash", "sys.exit(0)", "partial\n"),
                                 ("clew", "pass", "partial\n")):
            gate_body(name, body)
            rc, out, err = entry(name, home, "{}", entry_path=copy_entry)
            assert (rc, out) == (0, want), (name, body, rc, out, err)
        with open(os.path.join(copy, "igorlm", "integration.py"), "a") as f:
            f.write("\nraise RuntimeError('a broken checkout')\n")
        for hook in GATE_HOOKS + ("session-start",):
            rc, out, err = entry(hook, home, "{}", entry_path=copy_entry)
            assert (rc, out, err) == (0, "", ""), (hook, rc, out, err)
    finally:
        shutil.rmtree(copy, ignore_errors=True)


# ---- T-22: heartbeat ------------------------------------------------------------------------
def t22_session_start_records_the_heartbeat_in_plugin_mode_only():
    """T-22 (FR-8, FR-10)."""
    home = new_home("plugin")
    before = time.time()
    rc, _, err = entry("session-start", home, CLAUDE_PLUGIN_ROOT="/cache/igorlm/1.0.0")
    assert rc == 0, err
    beat = heartbeat(home)
    assert beat and beat["plugin_root"] == "/cache/igorlm/1.0.0", beat
    assert before - 1 <= beat["ts"] <= time.time() + 1, beat
    home = new_home("settings")
    entry("session-start", home, CLAUDE_PLUGIN_ROOT="/cache/igorlm/1.0.0")
    assert heartbeat(home) is None, "settings mode wrote a heartbeat"
    for hook in GATE_HOOKS:                 # the gate hooks never write it
        home = new_home("plugin")
        entry(hook, home, "{}")
        assert heartbeat(home) is None, hook


# ---- TM-1: parity with the gates run directly -----------------------------------------------
def _aged(path):
    old = time.time() - 3600              # past view_policy's 20-minute "being edited" window
    os.utime(path, (old, old))


def fixtures():
    """A work tree with a 500-line source file, a components/ tree for a recursive grep, and a
    clew-indexed checkout registered in its own CLEW_STATE_HOME (the shape clew writes)."""
    work = os.path.realpath(tempfile.mkdtemp(prefix="work-", dir=SCRATCH))
    big = os.path.join(work, "components", "power", "src", "power_manager.c")
    os.makedirs(os.path.dirname(big))
    with open(big, "w", newline="\n") as f:          # the same bytes on every system
        f.write("// synthetic fixture line for gate size-threshold tests\n" * 500)
    _aged(big)
    indexed = os.path.join(work, "indexed")
    os.makedirs(os.path.join(indexed, ".git"))
    os.makedirs(os.path.join(indexed, "src"))
    clew_home = os.path.join(work, "clew-state")
    db = os.path.join(clew_home, "targets", "r0", "clew.db")
    os.makedirs(os.path.dirname(db))
    open(db, "w").close()
    with open(os.path.join(clew_home, "targets.json"), "w") as f:
        json.dump({"r0": {"db_path": db, "repo_path": indexed, "slug": "r0"}}, f)
    return work, big, indexed, clew_home


def cases(work, big, indexed):
    """(hook, direct argv, stdin, cwd): one deny-worthy (or briefing) payload per gate. The
    direct argv is the hook as settings.json registers it on this system."""
    direct = gate_stubs.hook_argv
    return [
        ("read", direct("read"),
         {"session_id": "s-1", "tool_name": "Read", "tool_input": {"file_path": big},
          "cwd": work}, work),
        ("bash", direct("bash"),
         {"session_id": "s-1", "tool_name": "Bash",
          "tool_input": {"command": 'grep -rn "clock_trust" components/'}, "cwd": work}, work),
        ("powershell", direct("powershell"),      # the same sweep in the PowerShell tool
         {"session_id": "s-1", "tool_name": "PowerShell",
          "tool_input": {"command": "Get-ChildItem components -Recurse | "
                                    "Select-String 'clock_trust'"}, "cwd": work}, work),
        ("clew", direct("clew"),
         {"session_id": "s-1", "tool_name": "mcp__plugin_clew_clew__dossier",
          "tool_input": {"subject": "power_mgr_tick"}, "cwd": os.path.join(indexed, "src"),
          "hook_event_name": "PreToolUse"}, os.path.join(indexed, "src")),
        ("subagent", direct("subagent"),
         {"session_id": "s-1", "hook_event_name": "SubagentStart", "agent_id": "a-1",
          "agent_type": "general-purpose"}, work),
    ]


def tm1_plugin_mode_output_equals_the_gate_run_directly():
    """TM-1 (FR-8, row 2.1). Mocks: gate_stubs' daemon and balancer stubs (APPROVED
    2026-11-14). Each run gets its own HOME, so one run's gate journal (a repeat within two
    minutes passes) cannot change the other's decision."""
    sock, daemon = gate_stubs.start_stub_daemon()
    httpd, balancer = gate_stubs.start_stub_balancer()
    work, big, indexed, clew_home = fixtures()
    try:
        for hook, direct, payload, cwd in cases(work, big, indexed):
            stdin = json.dumps(payload)
            ports = dict(daemon=daemon, balancer=balancer, clew_home=clew_home)
            rc, want, err = run(direct, stdin, env_for(new_home(), **ports), cwd)
            assert rc == 0 and want.strip(), f"{hook}: the gate itself did not fire:\n{want}{err}"
            rc, got, err = run([PY, ENTRY, hook], stdin, env_for(new_home("plugin"), **ports),
                               cwd)
            assert rc == 0 and got == want, f"{hook}:\nentry  {got!r}\ndirect {want!r}\n{err}"
            rc, got, err = run([PY, ENTRY, hook], stdin, env_for(new_home("settings"), **ports),
                               cwd)
            assert (rc, got) == (0, ""), (hook, got, err)
    finally:
        sock.close()
        httpd.shutdown()
        httpd.server_close()


TESTS = [t7_session_start_injects_the_doctrine_and_flags_a_down_daemon,
         tm3_session_start_with_the_daemon_up_has_no_warning,
         t8_settings_mode_defers,
         t9_failures_are_silent_and_exit_zero,
         t9b_whole_or_nothing_and_the_exit_code_rule,
         t22_session_start_records_the_heartbeat_in_plugin_mode_only,
         tm1_plugin_mode_output_equals_the_gate_run_directly]

if __name__ == "__main__":
    failed = 0
    try:
        for test in TESTS:
            try:
                test()
                print(f"PASS {test.__name__}")
            except Exception as e:
                failed += 1
                print(f"FAIL {test.__name__}: {type(e).__name__}: {e}")
    finally:
        shutil.rmtree(SCRATCH, ignore_errors=True)
    print(f"{len(TESTS) - failed}/{len(TESTS)} passed")
    sys.exit(1 if failed else 0)
