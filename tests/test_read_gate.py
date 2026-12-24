#!/usr/bin/env python3
"""Tests for the Read gate: igorlm/gates/read_gate.sh (the hook path registered on Linux, a
fail-open shim) and igorlm/gates/read_gate.py (the decision, which Windows starts directly).

Every case runs the gate as Claude Code does on the system the suite runs on (HOOK, from
igorlm/gates/launch.py: the shim's own path on Linux, `python read_gate.py` on Windows, where
no file starts by its path and the Read gate needs no bash), JSON on stdin, a temp home (so
the journal and the kill switch live in a throwaway state dir). Pinned
(feature_igorlm_share_boost Phase A):

  RT-A1 the whole-file rule's decisions are the shell gate's (characterized from its source:
        under 300 lines and 32 KB, over 300 lines, over 32 KB, over the window, an image, a
        missing file, daemon or balancer down); only its message changes, naming locate first,
  T-A8  garbage or empty stdin, a missing file, an unreadable state dir, a closed daemon
        port: exit 0 and no stdout,
  T-A9  20 runs on the allow paths: median <= 80 ms, p95 <= 250 ms,
  T-A20..T-A28, EC-A7, EC-A8, EC-A21: the ranged rule, its exemptions and its escapes,
  T-A29 the shim keeps the registered path and exits 0 even with no python3 on PATH (where
        the shim is what is registered); read_gate.py keeps the exit-0 promise itself (a
        closed stdout, the gate copied alone), which is all there is in front of it on Windows,
  and, for Linux and Windows alike: a path with non-ASCII characters arrives as UTF-8 and is
  judged; a proxy named in the environment is never asked for the balancer's status,
  TM-5A (feature_offset_gaps_phase5): the gate knob end to end (state file <state>/view-lines
        and view-bytes): a 61-line / 3.1 KB range is allowed at the defaults and denied at
        60 / 3072 with a text naming `excerpt=True` and the number; the identical Read repeated
        passes; a stub daemon that is down, a garbage knob and the whole-file text behave as
        specified.

MOCKING (RULE 5): TM-A1 and RTM-A1 APPROVED by the user 2026-10-19 (the plan's D-14), and
TM-5A APPROVED 2026-11-06 (the same stubs; the balancer payload gains inflight and waiting):
the stub daemon socket and balancer /status of tests/gate_stubs.py, so deny paths never touch
the real daemon. Everything else is real: files, mtimes, the journal, the subprocess.

Run: python3 tests/test_read_gate.py
"""
import json
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))
SHIM = os.path.join(ROOT, "igorlm", "gates", "read_gate.sh")
GATE_PY = os.path.join(ROOT, "igorlm", "gates", "read_gate.py")
if not os.path.exists(GATE_PY):
    # Red phase: never run the old shell gate's deny paths, which probe the REAL daemon.
    print("FAIL read_gate.py does not exist yet")
    sys.exit(1)

import gate_stubs  # noqa: E402  (TM-A1 / RTM-A1)
from igorlm import gate_journal as gj  # noqa: E402
from igorlm import gate_kinds as gk  # noqa: E402

HOOK = gate_stubs.hook_argv("read")              # the Read hook as settings.json registers it
DAEMON_SOCK, DAEMON = gate_stubs.start_stub_daemon()
BALANCER_HTTPD, BALANCER = gate_stubs.start_stub_balancer()
SMALL_HTTPD, SMALL_BALANCER = gate_stubs.start_stub_balancer(context_budget=20000)
DEAD = gate_stubs.free_port()
WORK = os.path.realpath(tempfile.mkdtemp(prefix="igorlm-read-gate-"))


def write(rel, text, age_s=3600):
    path = os.path.normpath(os.path.join(WORK, rel))     # one separator, the system's own
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:    # the same bytes everywhere
        f.write(text)
    old = time.time() - age_s
    os.utime(path, (old, old))
    return path


def lines(n, width=60):
    return "".join(f"{i:05d} " + "x" * (width - 7) + "\n" for i in range(1, n + 1))


def new_home():
    return tempfile.mkdtemp(prefix="home-", dir=WORK)


def state(home):
    return os.path.join(home, ".local", "state", "igorlm")


def run(tool_input, home=None, daemon=None, balancer=None, session="s-1", stdin=None,
        env_extra=None):
    """The hook as Claude Code runs it. Returns (decision, reason, completed process)."""
    env = gate_stubs.home_env(home or new_home(), IGORLM_DAEMON_PORT=str(daemon or DAEMON),
                              IGORLM_BALANCER_PORT=str(balancer or BALANCER))
    env.update(env_extra or {})
    data = stdin if stdin is not None else json.dumps(
        {"session_id": session, "tool_name": "Read", "tool_input": tool_input, "cwd": WORK},
        ensure_ascii=False)                       # Claude Code writes UTF-8, not \u escapes
    p = subprocess.run(HOOK, input=data, capture_output=True, text=True, encoding="utf-8",
                       env=env, timeout=20)
    if not p.stdout.strip():
        return "ALLOW", "", p
    out = json.loads(p.stdout)["hookSpecificOutput"]
    return out["permissionDecision"].upper(), out["permissionDecisionReason"], p


SMALL = write("src/small.c", lines(300, width=100))                   # 300 lines, 30 KB
LONG = write("src/long.c", lines(301))                                 # 301 lines, 18 KB
DENSE = write("src/dense.c", lines(100, width=400))                    # 100 lines, 40 KB
IMAGE = write("img/big.png", lines(1000))
BIG = write("src/big.c", lines(1000))                                  # 60 KB
HUGE = write("src/huge.c", lines(4000))                                # 240 KB, over the cap
FRESH = write("src/fresh.c", lines(400), age_s=60)                    # being edited
PLAN = write("repo/.claude/plans/big.md", lines(500))


def rt_a1_whole_file_rule_is_unchanged():
    """RT-A1 (FR-9; RTM-A1 for the daemon-up cases)."""
    cases = [("ALLOW", "300 lines / 30 KB", {"file_path": SMALL}, {}),
             ("DENY", "301 lines", {"file_path": LONG}, {}),
             ("DENY", "100 lines / 40 KB", {"file_path": DENSE}, {}),
             ("ALLOW", "over the window (16.5 KB budget)", {"file_path": DENSE},
              {"balancer": SMALL_BALANCER}),
             ("ALLOW", "image", {"file_path": IMAGE}, {}),
             ("ALLOW", "missing file", {"file_path": os.path.join(WORK, "nope.c")}, {}),
             ("ALLOW", "no path", {}, {}),
             ("ALLOW", "daemon down", {"file_path": LONG}, {"daemon": DEAD}),
             ("ALLOW", "balancer down", {"file_path": LONG}, {"balancer": DEAD}),
             # quality gate H1: 0 is SET (jq's `//` treats only null and false as unset), so
             # these are ranged Reads, never the whole-file rule
             ("ALLOW", "offset 0 on a file being edited", {"file_path": FRESH, "offset": 0}, {}),
             ("ALLOW", "offset 0 on an instruction path", {"file_path": PLAN, "offset": 0}, {}),
             ("ALLOW", "limit 0", {"file_path": LONG, "limit": 0}, {})]
    for want, label, ti, kw in cases:
        got, reason, p = run(ti, **kw)
        assert (got, p.returncode) == (want, 0), (label, got, p.returncode, p.stderr[-300:])
    _, reason, _ = run({"file_path": LONG})
    assert reason.startswith(f"{LONG} is 301 lines / {os.path.getsize(LONG) // 1024} KB."), \
        reason
    assert gk.GATE_MARK in reason and "understanding-reads" in reason, reason
    assert reason.index("mcp__igorlm__locate") < reason.index("mcp__igorlm__digest"), reason
    assert gk.gate_kind(reason) == gk.READ, gk.gate_kind(reason)


def t_a8_bad_input_never_breaks_a_read():
    """T-A8 / NFR-2: exit 0 and no stdout."""
    home, blocked = new_home(), new_home()
    os.makedirs(state(home))
    gate_stubs.unusable_dir(state(blocked))       # no state dir can exist: any system, any user
    if gate_stubs.CHMOD_BINDS:                    # and, where a mode can refuse, an unreadable one
        os.chmod(state(home), 0)
    try:
        ranged = {"file_path": BIG, "offset": 1, "limit": 300}
        cases = [("garbage stdin", {"stdin": "{not json"}), ("empty stdin", {"stdin": ""}),
                 ("list stdin", {"stdin": "[1, 2]"}),
                 ("missing file", {"tool_input": {"file_path": "/no/such/f.c", "limit": 500}}),
                 ("unusable state dir", {"tool_input": ranged, "home": blocked}),
                 ("closed daemon port", {"tool_input": {"file_path": BIG, "limit": 300},
                                         "daemon": DEAD})]
        if gate_stubs.CHMOD_BINDS:
            cases.append(("unreadable state dir", {"tool_input": ranged, "home": home}))
        for label, kw in cases:
            ti = kw.pop("tool_input", {})
            got, _, p = run(ti, **kw)
            assert (got, p.returncode, p.stdout) == ("ALLOW", 0, ""), (label, p.stdout,
                                                                       p.stderr[-300:])
    finally:
        os.chmod(state(home), 0o700)


def t_a9_allow_paths_are_fast():
    """T-A9 / NFR-3: 20 subprocess runs per allow path (daemon down, so no stubs)."""
    for ti in ({"file_path": BIG, "offset": 1, "limit": 300}, {"file_path": SMALL}):
        times = []
        for _ in range(20):
            t0 = time.monotonic()
            got, _, _ = run(ti, daemon=DEAD)
            times.append(time.monotonic() - t0)
            assert got == "ALLOW"
        times.sort()
        med, p95 = statistics.median(times) * 1000, times[18] * 1000
        print(f"  T-A9 {'ranged' if 'limit' in ti else 'whole '}: median {med:.0f} ms, "
              f"p95 {p95:.0f} ms")
        assert med <= gate_stubs.budget_ms(80) and p95 <= gate_stubs.budget_ms(250), \
            f"{ti}: median {med:.0f} ms, p95 {p95:.0f}"


def _ranged(path, offset=1, limit=300):
    return {"file_path": path, "offset": offset, "limit": limit}


def rt_c1_a_session_without_the_server_is_not_sent_to_its_tools():
    """A gate redirects to `mcp__igorlm__*` tools only where Claude Code has IgorLM's server
    (igorlm/gates/client.py). Measured 2026-12-21 in a real session on Windows, after a real
    install on a machine with Claude Code as an editor extension only: the hooks were live,
    the server was still the user's to add, and every large read was denied with advice to
    call a tool the session did not have. Claude Code's own file, read only, decides: one
    that names no server at the daemon's port lets the read through; the server at user
    scope, under a project, in the project's .mcp.json, or declared, is gated as before; and
    a home without the file (every other case in this suite) is gated as before too."""
    url = f"http://127.0.0.1:{DAEMON}/mcp"
    server = {"igorlm": {"type": "http", "url": url}}

    def home_with(doc):
        home = new_home()
        if doc is not None:
            with open(os.path.join(home, ".claude.json"), "w", encoding="utf-8") as f:
                json.dump(doc, f)
        return home

    whole = {"file_path": LONG}
    assert run(whole, home=home_with(None))[0] == "DENY", "no file: gated as before"
    none = home_with({"numStartups": 7, "mcpServers": {}, "projects": {WORK: {}}})
    before = open(os.path.join(none, ".claude.json"), "rb").read()
    got, reason, p = run(whole, home=none)
    assert got == "ALLOW" and not p.stderr.strip(), (got, reason, p.stderr)
    assert open(os.path.join(none, ".claude.json"), "rb").read() == before, "read only"
    assert not os.path.exists(os.path.join(state(none), "gate-journal.jsonl")), \
        "a read that was let through for this reason is no denial"
    other = home_with({"mcpServers": {"x": {"type": "http", "url": "http://127.0.0.1:9/mcp"}}})
    assert run(whole, home=other)[0] == "ALLOW", "another server is not IgorLM's"
    assert run(whole, home=home_with({"mcpServers": server}))[0] == "DENY", "user scope"
    assert run(whole, home=home_with({"projects": {WORK: {"mcpServers": server}}}))[0] == \
        "DENY", "project or local scope"
    assert run(whole, home=none, env_extra={"IGORLM_GATES_REGISTERED": "1"})[0] == "DENY"
    moved = home_with(None)
    config = os.path.join(moved, "claude-config")
    os.makedirs(config)
    with open(os.path.join(config, ".claude.json"), "w", encoding="utf-8") as f:
        json.dump({"mcpServers": {}}, f)
    assert run(whole, home=moved, env_extra={"CLAUDE_CONFIG_DIR": config})[0] == "ALLOW", \
        "the file is read where Claude Code keeps it"


def t_a20_ranged_read_with_the_daemon_down_is_allowed():
    """T-A20: fail open."""
    assert run(_ranged(BIG, 1, 121), daemon=DEAD)[0] == "ALLOW"


def t_a21_a_large_uncited_range_is_denied_to_locate():
    """T-A21 (TM-A1): the message, its kind marker and the deny record."""
    home = new_home()
    got, reason, _ = run(_ranged(BIG, 1, 121), home=home, session="sess-21")
    assert got == "DENY", reason
    assert gk.GATE_MARK in reason and gk.gate_kind(reason) == gk.READ_RANGE, reason
    assert f'mcp__igorlm__locate(paths: [{json.dumps(BIG)}]' in reason, reason
    assert "select:mcp__igorlm__locate" in reason and "Repeat this same Read" in reason
    recs = gj.tail_records(state(home))
    assert [r["k"] for r in recs] == [gj.DENY] and recs[0]["p"] == BIG, recs
    assert recs[0]["h"] == gj.input_key("sess-21", BIG, 1, 121), recs


def t_a22_a_range_at_the_threshold_passes():
    """T-A22: 120 lines, or 121 lines totalling at most 6 KB."""
    short = write("src/short.c", lines(400, width=40))
    assert run(_ranged(BIG, 1, 120))[0] == "ALLOW"
    assert run(_ranged(short, 1, 121))[0] == "ALLOW", "121 x 40 B = 4.8 KB"


def t_a23_a_file_being_edited_passes():
    """T-A23 / EC-A21: mtime 5 or 19 minutes ago passes; 21 minutes ago is denied."""
    assert run(_ranged(write("src/m5.c", lines(400), age_s=300)))[0] == "ALLOW"
    assert run(_ranged(write("src/m19.c", lines(400), age_s=19 * 60)))[0] == "ALLOW"
    assert run(_ranged(write("src/m21.c", lines(400), age_s=21 * 60)))[0] == "DENY"


def t_a24_t_a25_cited_and_granted_ranges_pass():
    """T-A24 / T-A25: a cite covering the range (±20) from 10 minutes ago, a grant on the
    file's directory from 5 minutes ago."""
    home, now = new_home(), time.time()
    gj.write([gj.record(gj.CITE, BIG, 20, 280, now=now - 600)], state=state(home))
    assert run(_ranged(BIG, 1, 300), home=home)[0] == "ALLOW"
    assert run(_ranged(BIG, 1, 400), home=home)[0] == "DENY", "past the cite's slack"
    home = new_home()
    gj.write([gj.record(gj.GRANT, os.path.dirname(BIG), now=now - 300)], state=state(home))
    assert run(_ranged(BIG, 1, 400), home=home)[0] == "ALLOW"


def t_a26_the_identical_read_repeated_passes():
    """T-A26: insist. The same input again (a model turn later) passes; another offset is
    denied; another session's identical Read is denied."""
    home = new_home()
    assert run(_ranged(BIG, 100, 300), home=home, session="a")[0] == "DENY"
    time.sleep(gj.INSIST_MIN_AGE_S + 0.1)          # a repeat comes a model turn later
    assert run(_ranged(BIG, 100, 300), home=home, session="a")[0] == "ALLOW"
    assert run(_ranged(BIG, 101, 300), home=home, session="a")[0] == "DENY"
    assert run(_ranged(BIG, 100, 300), home=home, session="b")[0] == "DENY"


def ec_a8_two_identical_parallel_reads_are_both_denied_and_both_repeats_pass():
    """EC-A8."""
    home = new_home()
    env = gate_stubs.home_env(home, IGORLM_DAEMON_PORT=str(DAEMON),
                              IGORLM_BALANCER_PORT=str(BALANCER))
    data = json.dumps({"session_id": "p", "tool_input": _ranged(BIG, 5, 400), "cwd": WORK})
    for want in ("deny", ""):
        if not want:
            time.sleep(gj.INSIST_MIN_AGE_S + 0.1)
        procs = [subprocess.Popen(HOOK, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  text=True, env=env) for _ in range(2)]
        outs = [p.communicate(data, timeout=20)[0] for p in procs]
        for out in outs:
            assert (want in out) if want else out == "", (want, outs)


def t_a27_t_a28_cap_and_balancer_down_pass():
    """T-A27: over locate's 200 KB input cap. T-A28: balancer /status unreachable."""
    assert run(_ranged(HUGE, 1, 400))[0] == "ALLOW"
    assert run(_ranged(BIG, 1, 400), balancer=DEAD)[0] == "ALLOW"


def ec_a7_an_unwritable_deny_record_means_allow():
    """EC-A7: no escape could be offered, so the Read passes. A state dir that cannot be
    made (a file stands in its place: every system, root too), and, where a mode can refuse
    this user, a read-only one."""
    home = new_home()
    gate_stubs.unusable_dir(state(home))
    got, _, p = run(_ranged(BIG, 1, 400), home=home)
    assert (got, p.returncode, p.stdout) == ("ALLOW", 0, ""), (got, p.stdout, p.stderr[-300:])
    assert os.path.isfile(state(home)), "nothing was written"
    if not gate_stubs.CHMOD_BINDS:
        return
    home = new_home()
    os.makedirs(state(home))
    os.chmod(state(home), 0o500)
    try:
        assert run(_ranged(BIG, 1, 400), home=home)[0] == "ALLOW"
    finally:
        os.chmod(state(home), 0o700)


def t_a28b_exempt_paths_and_the_kill_switch_pass():
    """FR-11: an instruction path and gates.off pass, the whole-file rule included."""
    plan = write("repo/.claude/plans/x.md", lines(800))
    assert run(_ranged(plan, 1, 500))[0] == "ALLOW"
    home = new_home()
    os.makedirs(state(home))
    open(os.path.join(state(home), "gates.off"), "w").close()
    assert run(_ranged(BIG, 1, 400), home=home)[0] == "ALLOW"
    assert run({"file_path": LONG}, home=home)[0] == "ALLOW"


def t_a29_the_shim_keeps_its_path_and_fails_open():
    """T-A29 / FR-14 / NFR-2: where a script is started by its path (Linux), the registered
    path is still read_gate.sh, and with no python3 on PATH it exits 0 with no output. Where
    an interpreter is named instead (Windows), what it starts is read_gate.py itself."""
    assert os.path.isfile(SHIM), "the shim stays in the checkout on every system"
    if len(HOOK) > 1:                             # interpreter + script: no shim in front
        assert HOOK[-1] == GATE_PY and not HOOK[0].endswith((".sh", "bash", "bash.exe")), HOOK
        return
    assert HOOK == [SHIM] and os.access(SHIM, os.X_OK), "the shim must stay executable"
    env = gate_stubs.home_env(new_home(), PATH="/nonexistent", IGORLM_DAEMON_PORT=str(DAEMON),
                              IGORLM_BALANCER_PORT=str(BALANCER))
    p = subprocess.run([SHIM], input=json.dumps({"tool_input": {"file_path": LONG}}),
                       capture_output=True, text=True, env=env, timeout=20)
    assert (p.returncode, p.stdout) == (0, ""), (p.returncode, p.stdout, p.stderr)


def t_a29b_the_gate_itself_always_exits_zero():
    """NFR-2 without the shim (all that Windows has in front of read_gate.py, and true on
    Linux too): a deny whose reader already closed stdout exits 0, not 120 from Python's exit
    flush, and prints nothing to stderr; the gate copied alone (its package unimportable)
    decides nothing and exits 0."""
    env = gate_stubs.home_env(new_home(), IGORLM_DAEMON_PORT=str(DAEMON),
                              IGORLM_BALANCER_PORT=str(BALANCER))
    data = json.dumps({"session_id": "c", "tool_input": {"file_path": LONG}, "cwd": WORK})
    direct = gate_stubs.script_argv(GATE_PY)
    p = subprocess.run(direct, input=data, capture_output=True, text=True, env=env, timeout=20)
    assert p.returncode == 0 and '"deny"' in p.stdout, "the payload does deny"
    read_end, write_end = os.pipe()
    os.close(read_end)
    try:
        p = subprocess.run(direct, input=data.encode(), stdout=write_end,
                           stderr=subprocess.PIPE, env=env, timeout=20)
    finally:
        os.close(write_end)
    assert (p.returncode, p.stderr) == (0, b""), (p.returncode, p.stderr)
    p = subprocess.run(direct, input=b'{"tool_input": {"file_path": "\xff\xfe"}}',
                       capture_output=True, env=env, timeout=20)
    assert (p.returncode, p.stdout, p.stderr) == (0, b"", b""), "bytes that are not UTF-8"
    alone = os.path.join(tempfile.mkdtemp(prefix="alone-", dir=WORK), "read_gate.py")
    shutil.copy2(GATE_PY, alone)
    p = subprocess.run(gate_stubs.script_argv(alone), input=data, capture_output=True,
                       text=True, env=env, timeout=20)
    assert (p.returncode, p.stdout, p.stderr) == (0, "", ""), (p.returncode, p.stdout, p.stderr)


def t_a30_the_input_is_utf8_and_a_proxy_is_never_asked():
    """The hook's stdin is UTF-8 on every system (Python on Windows would otherwise decode a
    pipe with the ANSI code page and the gate would judge a path that does not exist): a file
    whose name is not ASCII is denied like any other. And the balancer's status is asked of
    this machine directly: a proxy named in the environment is not used (it would fail the
    call and every gate would read IgorLM as down)."""
    odd = write("src/größe_日本.c", lines(400))
    got, reason, p = run(_ranged(odd, 1, 300))
    assert (got, p.returncode) == ("DENY", 0), (got, p.stderr[-300:])
    assert json.dumps(odd) in reason, reason
    dead_proxy = f"http://127.0.0.1:{DEAD}"
    got, _, p = run(_ranged(BIG, 1, 300), env_extra={
        "http_proxy": dead_proxy, "HTTP_PROXY": dead_proxy, "all_proxy": dead_proxy,
        "no_proxy": "", "NO_PROXY": ""})
    assert (got, p.returncode) == ("DENY", 0), (got, p.stderr[-300:])


def knob_home(lines_=None, nbytes=None):
    """A temp HOME whose state dir holds the gate knob's files (feature_offset_gaps_phase5)."""
    home = new_home()
    os.makedirs(state(home), exist_ok=True)
    for name, value in (("view-lines", lines_), ("view-bytes", nbytes)):
        if value is not None:
            with open(os.path.join(state(home), name), "w") as f:
                f.write(f"{value}\n")
    return home


def tm_5a_the_knob_denies_a_61_line_range_with_the_excerpt_text():
    """TM-5A (FR-1, FR-2): 61 lines x 52 B = 3.1 KB. At the defaults the range passes; at the
    knob 60 / 3072 it is denied, and the text names excerpt=True and the number 60, not 120;
    60 lines still pass; a 100-line range passes by default and a 130-line one is denied."""
    k61 = write("src/k61.c", lines(400, width=52))
    assert run(_ranged(k61, 1, 61))[0] == "ALLOW", "defaults: 61 lines pass"
    knob = knob_home(60, 3072)
    got, reason, p = run(_ranged(k61, 1, 61), home=knob)
    assert (got, p.returncode) == ("DENY", 0), (got, reason)
    assert gk.gate_kind(reason) == gk.READ_RANGE and "excerpt=True" in reason, reason
    assert "up to 60 lines" in reason and "120" not in reason, reason
    assert reason.index("excerpt=True") < reason.index("Repeat this same Read"), reason
    assert run(_ranged(k61, 1, 60), home=knob)[0] == "ALLOW", "60 lines is at the knob"
    assert run(_ranged(BIG, 1, 100))[0] == "ALLOW", "default: 100 lines pass"
    got, reason, _ = run(_ranged(BIG, 1, 130))
    assert got == "DENY" and "excerpt=True" in reason and "up to 120 lines" in reason, reason
    assert run(_ranged(BIG, 1, 70), home=knob)[0] == "DENY", "70 x 60 B = 4.1 KB at the knob"


def tm_5a_the_insist_repeat_passes_at_the_knob():
    """TM-5A: the identical Read after a knob denial passes a model turn later."""
    k61 = write("src/k61b.c", lines(400, width=52))
    knob = knob_home(60, 3072)
    assert run(_ranged(k61, 1, 61), home=knob, session="k")[0] == "DENY"
    time.sleep(gj.INSIST_MIN_AGE_S + 0.1)
    assert run(_ranged(k61, 1, 61), home=knob, session="k")[0] == "ALLOW"


def tm_5a_a_down_daemon_and_a_garbage_knob_fail_open_to_the_defaults():
    """TM-5A / NFR-2: with the stub daemon down a knob-60 range passes; a garbage knob is the
    default (121 lines denied, 120 pass), and the gate still exits 0."""
    k61 = write("src/k61c.c", lines(400, width=52))
    knob = knob_home(60, 3072)
    got, _, p = run(_ranged(k61, 1, 61), home=knob, daemon=DEAD)
    assert (got, p.returncode, p.stdout) == ("ALLOW", 0, ""), (got, p.stdout)
    for bad in ("0", "-5", "abc", "1e9"):
        junk = knob_home(bad, bad)
        got, _, p = run(_ranged(BIG, 1, 121), home=junk)
        assert (got, p.returncode) == ("DENY", 0), (bad, got, p.stderr[-200:])
        got, _, p = run(_ranged(BIG, 1, 120), home=junk)
        assert (got, p.returncode) == ("ALLOW", 0), (bad, got, p.stderr[-200:])


def tm_5a_the_whole_file_text_quotes_the_threshold_for_the_exact_text_reread():
    """TM-5A (FR-1, FR-2): the whole-file redirect names excerpt=True before its EXACT-text
    escape, and the region it allows is the threshold in force."""
    got, reason, _ = run({"file_path": LONG}, home=knob_home(77, 3072))
    assert got == "DENY" and gk.gate_kind(reason) == gk.READ, reason
    assert "excerpt=True" in reason and "(up to 77 lines)" in reason and "120" not in reason, reason
    assert reason.index("excerpt=True") < reason.index("EXACT text"), reason


TESTS = [rt_a1_whole_file_rule_is_unchanged, t_a8_bad_input_never_breaks_a_read,
         rt_c1_a_session_without_the_server_is_not_sent_to_its_tools,
         t_a9_allow_paths_are_fast, t_a20_ranged_read_with_the_daemon_down_is_allowed,
         t_a21_a_large_uncited_range_is_denied_to_locate, t_a22_a_range_at_the_threshold_passes,
         t_a23_a_file_being_edited_passes, t_a24_t_a25_cited_and_granted_ranges_pass,
         t_a26_the_identical_read_repeated_passes,
         ec_a8_two_identical_parallel_reads_are_both_denied_and_both_repeats_pass,
         t_a27_t_a28_cap_and_balancer_down_pass, ec_a7_an_unwritable_deny_record_means_allow,
         t_a28b_exempt_paths_and_the_kill_switch_pass, t_a29_the_shim_keeps_its_path_and_fails_open,
         t_a29b_the_gate_itself_always_exits_zero,
         t_a30_the_input_is_utf8_and_a_proxy_is_never_asked,
         tm_5a_the_knob_denies_a_61_line_range_with_the_excerpt_text,
         tm_5a_the_insist_repeat_passes_at_the_knob,
         tm_5a_a_down_daemon_and_a_garbage_knob_fail_open_to_the_defaults,
         tm_5a_the_whole_file_text_quotes_the_threshold_for_the_exact_text_reread]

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
    BALANCER_HTTPD.shutdown()
    SMALL_HTTPD.shutdown()
    DAEMON_SOCK.close()
    sys.exit(1 if failed else 0)
