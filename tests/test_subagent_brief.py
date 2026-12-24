#!/usr/bin/env python3
"""Tests for the SubagentStart briefing hook and its firing log (feature_subagent_briefing,
Phase 1).

Subagents use IgorLM at about half the main-session rate, and they do about 90% of all
direct reads. igorlm/gates/subagent_brief.py injects docs/subagent-briefing.md into every
subagent at launch, and igorlm/briefing_log.py records every firing so the effectiveness
report can split briefed from unbriefed agents. The properties pinned here:

  * the briefing text is one ~300-word source, consistent with the doctrine, and carves out
    code that will be edited or quoted (T-1, T-2),
  * the hook prints exactly the documented JSON and nothing else, and never breaks a launch:
    any error, bad input, missing or oversized doc, or unwritable state exits 0 (T-3, T-4,
    EC-1..4, EC-9),
  * every firing is one intact, private JSONL line; the log rotates to one `.1` generation
    past 512 KiB; the deploy date is written once and never rewritten (T-5, T-6, EC-5),
  * the hook is fast: median wall time <= 100 ms over 20 runs (T-17).

Every test runs the hook as a real subprocess with JSON on stdin and a temp HOME, so nothing
here reads or writes the real ~/.local/state/igorlm. No test binds 1235 or 1236. The only
test double is TM-1 (see _start_stub_daemon), approved by the user on 2026-10-13.

Run: python3 tests/test_subagent_brief.py
"""
import ast
import importlib.util
import json
import os
import re
import shutil
import socket
import statistics
import subprocess
import sys
import tempfile
import threading
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))
import gate_stubs  # noqa: E402  (script_argv, home_env, unusable_dir; its stubs are not used here)
from igorlm.hostos import files as hostfiles  # noqa: E402
HOOK = os.path.join(ROOT, "igorlm", "gates", "subagent_brief.py")
DOC = os.path.join(ROOT, "docs", "subagent-briefing.md")
DOCTRINE = os.path.join(ROOT, "docs", "claude-instructions.md")
SEVEN_TOOLS = ("locate", "digest", "search", "run_and_digest", "clew_digest", "clew_explore",
               "describe_image")
FIELDS = {"ts", "agent_type", "agent_id", "session_id", "briefed", "why"}
STDLIB_OK = {"collections", "datetime", "errno", "fcntl", "json", "os", "socket", "sys", "time",
             "msvcrt", "_winapi",       # these two: the host layer's Windows half (stdlib)
             "ctypes"}                  # the port probe's, on Windows (the table of listeners)
# The part of igorlm/hostos the hook and its log module import: what differs between Linux and
# Windows (file locks and private files for the log, the bounded port probe for the hook).
HOST_LAYER = ("igorlm/hostos/__init__.py", "igorlm/hostos/files.py", "igorlm/hostos/locks.py",
              "igorlm/hostos/ports.py")


def _start_stub_daemon():
    """TM-1 (approved by the user 2026-10-13): a bare listening socket on an ephemeral port
    standing in for the IgorLM daemon, the same technique as the bash-gate suite's
    _start_stub_daemon. The hook only probes liveness (a TCP connect), so this is all it can
    see. Tests must never depend on or touch the real daemon on 1236. (That suite runs its
    cases at import time, so the helper is repeated here rather than imported.)"""
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind(("127.0.0.1", 0))
    sock.listen(64)
    port = sock.getsockname()[1]

    def _accept_loop():
        while True:
            try:
                conn, _ = sock.accept()
            except OSError:
                return
            conn.close()

    threading.Thread(target=_accept_loop, daemon=True).start()
    return sock, port


def _free_port():
    """A port nothing listens on: bound once to learn a free number, then released."""
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    assert port not in (1235, 1236)
    return port


def _hook_input(agent_type="Explore", agent_id="a1b2c3", session="s-1"):
    return json.dumps({"session_id": session, "transcript_path": "/x/s-1.jsonl", "cwd": "/w",
                       "hook_event_name": "SubagentStart", "agent_id": agent_id,
                       "agent_type": agent_type})


def _argv(hook=HOOK):
    """The hook as Claude Code starts it on this system: its own path on Linux, `python
    <script>` on Windows (igorlm/gates/launch.py; the same form for a copy in a temp layout)."""
    return gate_stubs.script_argv(hook)


def _env(home, port):
    return gate_stubs.home_env(home, IGORLM_DAEMON_PORT=str(port))


def _run(home, port, stdin, hook=HOOK):
    """The hook as Claude Code runs it: JSON on stdin, a temp home."""
    return subprocess.run(_argv(hook), input=stdin, capture_output=True, text=True, timeout=20,
                          env=_env(home, port))


def _state(home):
    return os.path.join(home, ".local", "state", "igorlm")


def _log_lines(home, gen=""):
    path = os.path.join(_state(home), "subagent-briefing.log" + gen)
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return [json.loads(line) for line in f]


def _doc_text():
    with open(DOC, encoding="utf-8") as f:
        return f.read()


def _load_hook_module():
    spec = importlib.util.spec_from_file_location("subagent_brief_under_test", HOOK)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _layout(tmp, doc_text):
    """A throwaway checkout holding the real hook and log module and a doc of our choice,
    so the missing/empty/oversized-doc paths run the real code (EC-2, EC-9)."""
    for rel in ("igorlm/__init__.py", "igorlm/briefing_log.py", *HOST_LAYER,
                "igorlm/gates/subagent_brief.py"):
        dst = os.path.join(tmp, rel)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copy2(os.path.join(ROOT, rel), dst)
    if doc_text is not None:
        os.makedirs(os.path.join(tmp, "docs"), exist_ok=True)
        with open(os.path.join(tmp, "docs", "subagent-briefing.md"), "w", encoding="utf-8") as f:
            f.write(doc_text)
    return os.path.join(tmp, "igorlm", "gates", "subagent_brief.py")


# --- the briefing text (FR-1) ---------------------------------------------------------------
def t1_the_briefing_is_one_short_role_aware_source():
    """T-1 / T-A50: 200-350 words; all seven tools, locate first; the escape hatch, the
    repeat-Read escape, the error rule, the locate-then-cited-ranges rule and the edit/quote
    carve-out are all stated."""
    text = _doc_text()
    words = len(text.split())
    assert 200 <= words <= 350, f"briefing is {words} words, want 200-350"
    for tool in SEVEN_TOOLS:
        assert f"mcp__igorlm__{tool}(" in text, f"briefing must name mcp__igorlm__{tool}"
    assert text.index("mcp__igorlm__locate(") < text.index("mcp__igorlm__digest("), \
        "locate is taught first"
    for phrase in ("# direct: <reason>", "IGORLM ERROR", "Read only the cited ranges",
                   "never a recursive grep", "locate first", "Repeat the same",
                   "a bare `# direct` is refused",
                   # the gate reads Claude Code's PowerShell tool too: a subagent on Windows
                   # runs its commands there, and the escape is the same comment
                   "In Bash or PowerShell (gated alike), append `# direct: <reason>`"):
        assert phrase in text, f"briefing must say {phrase!r}"
    assert re.search(r"edit,? or (quote|cite) verbatim.{0,80}Read (it )?directly", text, re.S), \
        "briefing must say code you will edit or quote verbatim is Read directly"
    assert len(text) <= 3000, f"briefing is {len(text)} chars, over the 3,000 cap (NFR-2)"


def t2_every_tool_named_in_the_briefing_is_in_the_doctrine():
    """T-2: no drift — each mcp__igorlm__ name the briefing uses exists in the doctrine."""
    with open(DOCTRINE, encoding="utf-8") as f:
        doctrine = f.read()
    names = set(re.findall(r"mcp__igorlm__\w+", _doc_text()))
    assert names, "the briefing names no IgorLM tool"
    missing = sorted(n for n in names if n not in doctrine)
    assert not missing, f"named in the briefing but not in the doctrine: {missing}"


def t2b_the_doctrine_teaches_locate_and_stays_machine_generic():
    """T-A51 (feature_igorlm_share_boost FR-13): the doctrine names locate, says how the
    view gates behave, and holds no absolute home path and no host name."""
    with open(DOCTRINE, encoding="utf-8") as f:
        doctrine = f.read()
    assert "mcp__igorlm__locate(" in doctrine
    for phrase in ("120 lines", "repeat the identical", "20 minutes",
                   "a bare `# direct` is refused",
                   # the same hooks on the PowerShell tool (Windows runs commands there), in
                   # the forms Claude writes, and what a redirected run's script must be
                   "The PowerShell tool is gated", "`Get-Content`/`gc`/`type`",
                   "`Get-ChildItem -Recurse | Select-String`", "`script` is bash",
                   "If a Bash or PowerShell redirect is wrong for the job"):
        assert phrase in doctrine, f"the doctrine's hooks paragraph must say {phrase!r}"
    assert not re.search(r"/home/|/Users/|/root/", doctrine), "an absolute home path"
    host = re.compile(r"(?i)\b(?:home" + r"server\w*|[a-z0-9-]+\.(?:local|lan|internal))\b"
                      r"|\b(?!127\.0\.0\.1\b)\d{1,3}(?:\.\d{1,3}){3}\b")
    assert not host.search(doctrine), host.search(doctrine)


# --- the hook (FR-2, FR-3) ------------------------------------------------------------------
def t3_payload_is_exactly_the_documented_json():
    """T-3: payload(text) is the documented JSON, compact, and round-trips."""
    mod = _load_hook_module()
    text = 'line one\nline "two" — three'
    out = mod.payload(text)
    want = ('{"hookSpecificOutput":{"hookEventName":"SubagentStart","additionalContext":'
            + json.dumps(text) + "}}")
    assert out == want, out
    assert json.loads(out)["hookSpecificOutput"]["additionalContext"] == text


def t4_daemon_down_briefs_nothing_and_logs_why():
    """T-4: with nothing listening on the daemon port, exit 0, empty stdout, why=daemon-down."""
    with tempfile.TemporaryDirectory() as home:
        r = _run(home, _free_port(), _hook_input())
        assert r.returncode == 0 and r.stdout == "", (r.returncode, r.stdout, r.stderr)
        lines = _log_lines(home)
        assert len(lines) == 1 and lines[0]["why"] == "daemon-down", lines
        assert lines[0]["briefed"] is False
        assert not os.path.exists(os.path.join(_state(home), "subagent-briefing.since")), \
            "an unbriefed firing must not date the deploy"


def tm1_daemon_up_prints_the_briefing_end_to_end():
    """TM-1 (mock approved by the user 2026-10-13: a throwaway listening socket stands in
    for the daemon): the hook prints exactly payload(doc), logs briefed=true, dates the
    deploy, and keeps both state files private."""
    sock, port = _start_stub_daemon()
    try:
        with tempfile.TemporaryDirectory() as home:
            r = _run(home, port, _hook_input(agent_id="agent-a9f"))
            assert r.returncode == 0, r.stderr
            assert r.stdout.rstrip("\n") == _load_hook_module().payload(_doc_text()), r.stdout
            got = json.loads(r.stdout)["hookSpecificOutput"]
            assert got["hookEventName"] == "SubagentStart"
            line = _log_lines(home)[0]
            assert line["briefed"] is True and line["why"] == "ok", line
            assert line["agent_id"] == "agent-a9f", "the log keeps the raw id (MC-1 compares it)"
            for name in ("subagent-briefing.log", "subagent-briefing.since"):
                mode = os.stat(os.path.join(_state(home), name)).st_mode & 0o777
                if hostfiles.MODES_ENFORCED:      # Windows: private by its place, no mode
                    assert mode == 0o600, f"{name} mode {oct(mode)}, want 0o600"
    finally:
        sock.close()


def tm1b_a_session_without_the_server_gets_no_briefing():
    """A subagent is briefed about the `mcp__igorlm__*` tools only where Claude Code has
    IgorLM's server (igorlm/gates/client.py, the gates' own rule): a file of Claude Code's
    that names no server at the daemon's port means the tools are not there to use, and the
    briefing would only mislead. With the server in it, the briefing is printed. Uses TM-1's
    stub daemon."""
    sock, port = _start_stub_daemon()
    try:
        for servers, briefed in (({}, False),
                                 ({"igorlm": {"type": "http",
                                              "url": f"http://127.0.0.1:{port}/mcp"}}, True)):
            with tempfile.TemporaryDirectory() as home:
                with open(os.path.join(home, ".claude.json"), "w", encoding="utf-8") as f:
                    json.dump({"mcpServers": servers}, f)
                r = _run(home, port, _hook_input())
                assert r.returncode == 0, r.stderr
                assert bool(r.stdout.strip()) is briefed, (servers, r.stdout)
                assert _log_lines(home)[0]["briefed"] is briefed, _log_lines(home)
    finally:
        sock.close()


def ec1_bad_stdin_exits_zero_silently():
    """EC-1: empty, non-JSON or array stdin -> exit 0, no stdout."""
    with tempfile.TemporaryDirectory() as home:
        for stdin in ("", "not json", "[1, 2]", '"a string"', "{",
                      json.dumps({"agent_type": ["odd"], "agent_id": {"x": 1}})):
            r = _run(home, _free_port(), stdin)
            assert r.returncode == 0 and r.stdout == "", (stdin, r.returncode, r.stdout)
        assert len(_log_lines(home)) == 6, "every firing, even a malformed one, is one line"


def ec2_a_missing_or_empty_doc_briefs_nothing():
    """EC-2: doc missing or empty -> no stdout, why=no-doc (the real hook in a temp layout)."""
    for doc in (None, "", "   \n"):
        with tempfile.TemporaryDirectory() as tmp, tempfile.TemporaryDirectory() as home:
            r = _run(home, _free_port(), _hook_input(), hook=_layout(tmp, doc))
            assert r.returncode == 0 and r.stdout == "", (doc, r.stdout, r.stderr)
            assert [x["why"] for x in _log_lines(home)] == ["no-doc"], _log_lines(home)


def ec3_an_unwritable_state_dir_still_briefs():
    """EC-3 (uses TM-1, approved 2026-10-13): a state dir that cannot be written loses the
    log line, never the briefing; exit 0. Two ways to be unwritable: a regular file where
    the directory should be (every system, root too), and a read-only directory where a mode
    can refuse this user (not on Windows, not for root)."""
    sock, port = _start_stub_daemon()
    try:
        with tempfile.TemporaryDirectory() as home:
            gate_stubs.unusable_dir(_state(home))
            r = _run(home, port, _hook_input())
            assert (r.returncode, r.stderr) == (0, ""), r.stderr
            assert json.loads(r.stdout)["hookSpecificOutput"]["additionalContext"] == _doc_text()
            assert os.path.isfile(_state(home)), "nothing was written"
        if not gate_stubs.CHMOD_BINDS:
            return
        with tempfile.TemporaryDirectory() as home:
            state = _state(home)
            os.makedirs(state)
            os.chmod(state, 0o500)
            try:
                r = _run(home, port, _hook_input())
            finally:
                os.chmod(state, 0o700)
            assert r.returncode == 0, r.stderr
            assert json.loads(r.stdout)["hookSpecificOutput"]["additionalContext"] == _doc_text()
            assert _log_lines(home) == []
    finally:
        sock.close()


def ec4_agents_without_mcp_tools_are_not_briefed():
    """EC-4: statusline-setup and claude-code-guide have no MCP tools -> no-mcp-tools."""
    with tempfile.TemporaryDirectory() as home:
        for kind in ("statusline-setup", "claude-code-guide"):
            r = _run(home, _free_port(), _hook_input(agent_type=kind))
            assert r.returncode == 0 and r.stdout == "", (kind, r.stdout)
        assert [x["why"] for x in _log_lines(home)] == ["no-mcp-tools"] * 2


def ec9_an_oversized_doc_is_never_truncated():
    """EC-9 (uses TM-1, approved 2026-10-13, so only the size can stop it): a doc over
    3,000 chars injects nothing and logs why=oversize."""
    sock, port = _start_stub_daemon()
    try:
        with tempfile.TemporaryDirectory() as tmp, tempfile.TemporaryDirectory() as home:
            r = _run(home, port, _hook_input(), hook=_layout(tmp, "word " * 700))
            assert r.returncode == 0 and r.stdout == "", r.stdout[:200]
            assert [x["why"] for x in _log_lines(home)] == ["oversize"]
    finally:
        sock.close()


def ec10_a_closed_stdout_still_exits_zero():
    """FR-3 (uses TM-1, approved 2026-10-13, so the hook has a payload to write): when
    Claude Code has already closed the pipe, the write fails, the line is still logged,
    and the hook exits 0, not 120 from Python's shutdown flush."""
    sock, port = _start_stub_daemon()
    try:
        with tempfile.TemporaryDirectory() as home:
            read_end, write_end = os.pipe()
            os.close(read_end)
            try:
                r = subprocess.run(_argv(), input=_hook_input().encode(), stdout=write_end,
                                   stderr=subprocess.PIPE, timeout=20, env=_env(home, port))
            finally:
                os.close(write_end)
            assert r.returncode == 0, (r.returncode, r.stderr)
            assert [x["why"] for x in _log_lines(home)] == ["ok"]
    finally:
        sock.close()


def ec11_a_malformed_environment_exits_zero_silently():
    """FR-3 (independent gate Q-M1): the environment the hook reads cannot fail a launch.
    IGORLM_DAEMON_PORT that is not a port (ValueError, or OverflowError from the socket
    layer, which is not an OSError) is caught only by main()'s catch-all; a HOME that is a
    regular file makes the state dir uncreatable. Each: exit 0, empty stdout, no traceback.
    Real subprocess, temp HOME; no daemon is involved (nothing is stubbed)."""
    with tempfile.TemporaryDirectory() as tmp:
        home = os.path.join(tmp, "home")
        os.makedirs(home)
        not_a_dir = os.path.join(tmp, "home-is-a-file")
        open(not_a_dir, "w").close()
        cases = [(home, port) for port in ("abc", "99999", "-1", "1.5")]
        cases.append((not_a_dir, str(_free_port())))
        for env_home, port in cases:
            r = subprocess.run(_argv(), input=_hook_input(), capture_output=True, text=True,
                               timeout=20, env=_env(env_home, port))
            assert (r.returncode, r.stdout, r.stderr) == (0, "", ""), (env_home, port, r)


# --- the firing log (FR-4) ------------------------------------------------------------------
def t5_every_firing_is_one_full_line_and_the_deploy_date_is_written_once():
    """T-5: 3 firings -> 3 parseable lines carrying every field; the since file is created
    by the first briefed firing and never rewritten."""
    from igorlm import briefing_log as bl
    with tempfile.TemporaryDirectory() as home:
        state = _state(home)
        inp = json.loads(_hook_input())
        bl.append(bl.record(inp, False, "daemon-down"), state)
        assert not os.path.exists(bl.since_path(state))
        bl.append(bl.record(inp, True, "ok"), state)
        with open(bl.since_path(state)) as f:
            first = f.read()
        assert re.fullmatch(r"\d{4}-\d{2}-\d{2}\n", first), first
        with open(bl.since_path(state), "w") as f:
            f.write("2026-01-01\n")                     # an older deploy date stays put
        bl.append(bl.record(inp, True, "ok"), state)
        with open(bl.since_path(state)) as f:
            assert f.read() == "2026-01-01\n"
        lines = _log_lines(home)
        assert len(lines) == 3 and all(set(x) == FIELDS for x in lines), lines
        assert [x["briefed"] for x in lines] == [False, True, True]
        assert lines[0]["agent_type"] == "Explore" and lines[0]["session_id"] == "s-1"


def _seed(path, size):
    """Fill a log with valid lines up to about `size` bytes; returns the line count."""
    line = json.dumps({"ts": "2026-10-01T00:00:00+00:00", "agent_type": "Explore",
                       "agent_id": "seed", "session_id": "s", "briefed": True,
                       "why": "ok"}) + "\n"
    n = max(1, size // len(line))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(line * n)
    return n


def t5b_impossible_dates_are_ignored_not_fatal():
    """M1 (quality gate): a well-shaped but impossible ts or since date reads as no date,
    so one bad line can never take the effectiveness report down."""
    from igorlm import briefing_log as bl
    with tempfile.TemporaryDirectory() as home:
        state = _state(home)
        good = bl.record(json.loads(_hook_input()), True, "ok")
        _seed(bl.log_path(state), 10)
        with open(bl.log_path(state) + ".1", "w") as f:
            f.write(json.dumps(dict(good, ts="2026-00-00T00:00:00+0000")) + "\n")
            f.write(json.dumps(dict(good, ts="2026-10-01T00:00:00+0000")) + "\n")
        with open(bl.since_path(state), "w") as f:
            f.write("2026-13-45\n")
        got = bl.load(state)
        assert got.since is None and got.covered == "2026-10-02", got


def t6_past_512_kib_the_log_rotates_to_one_generation():
    """T-6: a log seeded past 512 KiB rotates to `.1`; the new log holds the new line."""
    from igorlm import briefing_log as bl
    with tempfile.TemporaryDirectory() as home:
        state = _state(home)
        n = _seed(bl.log_path(state), bl.ROTATE_BYTES + 4096)
        bl.append(bl.record(json.loads(_hook_input(agent_id="new")), False, "daemon-down"),
                  state)
        assert len(_log_lines(home, ".1")) == n
        assert [x["agent_id"] for x in _log_lines(home)] == ["new"]
        _seed(bl.log_path(state), bl.ROTATE_BYTES + 4096)
        bl.append(bl.record(json.loads(_hook_input(agent_id="newer")), False, "x"), state)
        assert sorted(os.listdir(state)) == ["subagent-briefing.log", "subagent-briefing.log.1"], \
            "exactly one old generation is kept"


def ec5_concurrent_firings_keep_every_line_intact():
    """EC-5 (uses TM-1, approved 2026-10-13): 20 hooks at once, starting just under the
    rotation size, leave seed + 20 intact lines across both generations and one since file."""
    sock, port = _start_stub_daemon()
    try:
        with tempfile.TemporaryDirectory() as home:
            from igorlm import briefing_log as bl
            seeded = _seed(bl.log_path(_state(home)), bl.ROTATE_BYTES - 300)
            env = _env(home, port)
            procs = [subprocess.Popen(_argv(), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                      stderr=subprocess.PIPE, text=True, env=env)
                     for _ in range(20)]
            outs = [p.communicate(_hook_input(agent_id=f"c{k}"), timeout=30)
                    for k, p in enumerate(procs)]
            assert all(p.returncode == 0 for p in procs), [o[1] for o in outs]
            assert all(o[0].startswith('{"hookSpecificOutput"') for o in outs)
            lines = _log_lines(home, ".1") + _log_lines(home)
            assert len(lines) == seeded + 20, (len(lines), seeded)
            assert sorted(x["agent_id"] for x in lines if x["agent_id"] != "seed") == \
                sorted(f"c{k}" for k in range(20))
            names = os.listdir(_state(home))
            assert sum(1 for n in names if n.endswith(".since")) == 1, names
            assert not [n for n in names if n.endswith(".tmp")], names
    finally:
        sock.close()


# --- speed and footprint (NFR-1) ------------------------------------------------------------
def _imports(path):
    with open(path, encoding="utf-8") as f:
        tree = ast.parse(f.read())
    out = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            out |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            out |= {f"{node.module}.{a.name}" for a in node.names}
    return out


def t17_the_hook_is_fast_and_imports_only_the_stdlib_and_its_log():
    """T-17 (the daemon-up path, via TM-1 approved 2026-10-13): median wall time <= 100 ms
    over 20 subprocess runs, each under 500 ms; the hook imports the stdlib and
    igorlm.briefing_log only, and that module the stdlib only."""
    hook_imports = _imports(HOOK) - {"igorlm.briefing_log", "igorlm.hostos.ports",
                                     "igorlm.gates.client"}
    assert hook_imports <= STDLIB_OK, f"hook imports beyond the stdlib: {hook_imports - STDLIB_OK}"
    host = {"igorlm.hostos", "igorlm.hostos.files", "igorlm.hostos.locks",
            "igorlm.hostos.WINDOWS"}
    log_imports = _imports(os.path.join(ROOT, "igorlm", "briefing_log.py")) - host
    assert log_imports <= STDLIB_OK, f"briefing_log imports: {log_imports - STDLIB_OK}"
    for rel in HOST_LAYER:                           # the host layer itself: the stdlib only
        layer_imports = _imports(os.path.join(ROOT, rel)) - host
        assert layer_imports <= STDLIB_OK, f"{rel} imports: {layer_imports - STDLIB_OK}"
    sock, port = _start_stub_daemon()
    try:
        with tempfile.TemporaryDirectory() as home:
            times = []
            for k in range(20):
                t0 = time.perf_counter()
                r = _run(home, port, _hook_input(agent_id=f"p{k}"))
                times.append((time.perf_counter() - t0) * 1000)
                assert r.returncode == 0 and r.stdout, r.stderr
            med = statistics.median(times)
            print(f"  T-17 hook wall time: median {med:.1f} ms, max {max(times):.1f} ms "
                  f"over {len(times)} runs")
            assert max(times) < gate_stubs.budget_ms(500), f"a run took {max(times):.0f} ms"
            assert med <= gate_stubs.budget_ms(100), f"median {med:.1f} ms > 100 ms"
    finally:
        sock.close()


TESTS = [t1_the_briefing_is_one_short_role_aware_source,
         t2_every_tool_named_in_the_briefing_is_in_the_doctrine,
         t2b_the_doctrine_teaches_locate_and_stays_machine_generic,
         t3_payload_is_exactly_the_documented_json,
         t4_daemon_down_briefs_nothing_and_logs_why,
         tm1_daemon_up_prints_the_briefing_end_to_end,
         tm1b_a_session_without_the_server_gets_no_briefing,
         ec1_bad_stdin_exits_zero_silently,
         ec2_a_missing_or_empty_doc_briefs_nothing,
         ec3_an_unwritable_state_dir_still_briefs,
         ec4_agents_without_mcp_tools_are_not_briefed,
         ec9_an_oversized_doc_is_never_truncated,
         ec10_a_closed_stdout_still_exits_zero,
         ec11_a_malformed_environment_exits_zero_silently,
         t5_every_firing_is_one_full_line_and_the_deploy_date_is_written_once,
         t5b_impossible_dates_are_ignored_not_fatal,
         t6_past_512_kib_the_log_rotates_to_one_generation,
         ec5_concurrent_firings_keep_every_line_intact,
         t17_the_hook_is_fast_and_imports_only_the_stdlib_and_its_log]

if __name__ == "__main__":
    failed = 0
    for t in TESTS:
        try:
            t()
            print(f"PASS {t.__name__}")
        except Exception as e:
            failed += 1
            print(f"FAIL {t.__name__}: {type(e).__name__}: {e}")
    print(f"{len(TESTS) - failed}/{len(TESTS)} passed")
    sys.exit(1 if failed else 0)
