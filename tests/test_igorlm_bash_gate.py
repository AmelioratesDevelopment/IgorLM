#!/usr/bin/env python3
"""Tests for igorlm/gates/bash_gate.py — the PreToolUse Bash redirect hook.

CWD/BIG in the original pointed at a real developer firmware checkout under a
company-specific path that has no business shipping in a redistributable repo.
Here a throwaway fixture tree is built under tempfile.mkdtemp() instead, using the
SAME relative directory/file names the original commands reference (components/,
main/, .claude/, docs/, app_specific/, power_manager.c) so the CASES table below is
otherwise unchanged from the source — only the machine-specific CWD is swapped for
a portable, hermetic one. See igorlm-bash-gate.py's own docstring for the rules
these cases exercise (bounded pipes, recursive grep, big cat, git log, build runs).

The gate fail-opens (allow()) the instant it cannot see an IgorLM daemon on
IGORLM_DAEMON_PORT — deliberately, so a dead daemon never blocks the user's
shell. That means these DENY assertions are meaningless unless SOMETHING is
listening. Rather than depend on the machine's real production daemon (which may
not be running, may not be this checkout, and must never be touched by a test —
see host-safety notes), this suite stands up its own throwaway stub daemon and
balancer on ephemeral (port-0) ports and points the gate at them via
IGORLM_DAEMON_PORT / IGORLM_BALANCER_PORT — the same override mechanism
igorlm/server.py already uses for every comparable setting. This exercises the
gate's actual RULES instead of the network conditions of whoever runs the suite.
MUST NOT bind 1235 or 1236: a real daemon/balancer may be holding those.

feature_igorlm_share_boost Phase A (RTM-A1 and TM-A1, APPROVED by the user 2026-10-19):
the same stubs keep the existing CASES/CLEW_CASES as the refactor's characterization (RT-A2),
and VIEW_CASES pin the new rule G (T-A30..T-A38, EC-A9). HOME points at a throwaway dir, so
the gate's journal and kill switch are never the user's; the fixture files are aged past the
20-minute "being edited" window, which a freshly written file would otherwise fall into.

feature_igorlm_share_boost Phase C (RTM-C1, APPROVED by the user 2026-10-19): with the same
stubs up, a bare `# direct` is no longer a bypass but a one-line fix-it (T-C11), so the old
"ESCAPE HATCH" case flips deliberately; DIRECT_CASES pin that a reasoned `# direct: <reason>`
(or `- reason`, `(reason)`) still bypasses every rule (RT-C4), that `# directory` is not the
marker, and that a bare marker passes while the daemon is down (EC-C2, no stub needed).

Linux and Windows. The gate is started as Claude Code starts it on the system the suite runs
on (tests/gate_stubs.py hook_argv: the script's own path on Linux, `python <script>` on
Windows), with a throwaway home on both. On Windows the Bash tool is Git Bash, so a command
may name a file as `C:\\dir\\f.c`, `C:/dir/f.c` or `/c/dir/f.c`: PATH_CASES run rule G, rule A
and rule B with every spelling this system's shell accepts (on Linux they are one spelling).
"""
import http.server, json, os, shutil, socket, subprocess, sys, tempfile, threading, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tests"))
import gate_stubs  # noqa: E402  (hook_argv, home_env, bash_spelling; its stubs are not used here)
GATE = os.path.join(ROOT, "igorlm", "gates", "bash_gate.py")
BIG = "components/app_specific/power/src/power_manager.c"
HUGE = "components/app_specific/power/src/huge_table.c"       # a source file over 200 KB


def _start_stub_daemon():
    """A bare listening socket on an ephemeral port — enough for the gate's
    port_up() TCP probe to see "daemon reachable". Accepts and drops connections
    in the background for as long as the test needs it."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind(("127.0.0.1", 0))
    sock.listen(5)
    port = sock.getsockname()[1]

    def _accept_loop():
        while True:
            try:
                conn, _ = sock.accept()
            except OSError:
                return
            conn.close()

    t = threading.Thread(target=_accept_loop, daemon=True)
    t.start()
    return sock, port


def _start_stub_balancer():
    """A tiny HTTP stub for GET /status, shaped like the real balancer's reply,
    on an ephemeral port. context_budget mirrors docs/backends.example.toml
    (172032) so the derived BUDGET comfortably clears BIG's ~84 KB — the same
    order-of-magnitude relationship the real deployment has."""
    payload = json.dumps({"backends": [
        {"name": "local", "context_budget": 172032, "limit": 1, "healthy": True}
    ]}).encode()

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            if self.path == "/status":
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
            else:
                self.send_response(404)
                self.end_headers()

    httpd = http.server.HTTPServer(("127.0.0.1", 0), Handler)
    port = httpd.server_address[1]
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    return httpd, port


DAEMON_SOCK, DAEMON_PORT = _start_stub_daemon()
BALANCER_HTTPD, BALANCER_PORT = _start_stub_balancer()


def _make_clew_fixture():
    """Real files, not a mock: fixture repos (a `.git` dir is all the gate's walk looks
    for) plus a throwaway CLEW_STATE_HOME whose targets.json registers some of them —
    so the gate's "is this repo clew-indexed" decision is exercised against the SAME
    rule clew_digest uses (igorlm/clew_state.lookup), never the machine's real registry.
      built/            registered, clew.db present           -> clew_digest redirect
      x.2nd/c/d_lib/    registered, clew.db present           (the collision's twin)
      x/c/d_lib/        NOT registered, same basename         -> no clew_digest
      nodb/             registered, clew.db missing (esp-idf) -> no clew_digest"""
    d = os.path.realpath(tempfile.mkdtemp(prefix="igorlm-bash-gate-clew-"))
    repos = {k: os.path.join(d, *k.split("/")) for k in
             ("built", "x.2nd/c/d_lib", "x/c/d_lib", "nodb")}
    for r in repos.values():
        os.makedirs(os.path.join(r, ".git"))
        os.makedirs(os.path.join(r, "src"))
    home = os.path.join(d, "clew-state")
    table = {}
    for key, slug, built in (("built", "built-aaa111", True),
                             ("x.2nd/c/d_lib", "d_lib-97c997", True),
                             ("nodb", "nodb-bbb222.first-party", False)):
        db = os.path.join(home, "targets", slug, "clew.db")
        os.makedirs(os.path.dirname(db))
        if built:
            open(db, "w").close()
        table[slug] = {"db_path": db, "repo_path": repos[key], "slug": slug}
    table["nodb-bbb222.first-party"].update(name="first-party", derived=["first-party"])
    with open(os.path.join(home, "targets.json"), "w") as f:
        json.dump(table, f)
    return d, repos, home


CLEW_DIR, CLEW_REPOS, CLEW_HOME = _make_clew_fixture()
GATE_HOME = tempfile.mkdtemp(prefix="igorlm-bash-gate-home-")
GATE_ENV = gate_stubs.home_env(GATE_HOME, IGORLM_DAEMON_PORT=str(DAEMON_PORT),
                               IGORLM_BALANCER_PORT=str(BALANCER_PORT),
                               CLEW_STATE_HOME=CLEW_HOME)


def _age(path, seconds=3600):
    """Push a fixture's mtime past the 20-minute "being edited" window (view_policy)."""
    old = time.time() - seconds
    os.utime(path, (old, old))


def _make_fixture():
    """A throwaway directory tree the gate can stat/isdir against — no dependency on
    any real developer checkout. power_manager.c only needs to sit between the gate's
    32 KB floor and the (live, queried) context-budget ceiling; ~75 KB matches the
    original fixture's order of magnitude with comfortable margin either side."""
    d = os.path.realpath(tempfile.mkdtemp(prefix="igorlm-bash-gate-test-"))
    os.makedirs(os.path.join(d, "components", "app_specific", "power", "src"))
    os.makedirs(os.path.join(d, ".claude"))
    with open(os.path.join(d, BIG), "w", newline="\n") as f:      # the same bytes everywhere
        f.write("// synthetic fixture line for gate size-threshold tests\n" * 1500)
    _age(os.path.join(d, BIG))
    with open(os.path.join(d, HUGE), "w", newline="\n") as f:
        f.write("// synthetic fixture line for gate size-threshold tests\n" * 4000)
    _age(os.path.join(d, HUGE))
    return d


CWD = _make_fixture()

CASES = [
 # (expect, label, command)
 ("DENY",  "session failure #1: recursive grep piped to head",
  'grep -rlniE "sntp|ntp_" --include=*.c components/ main/ 2>/dev/null | head -30'),
 ("DENY",  "session failure #2: recursive grep over .claude and docs",
  'grep -rln "S-0" .claude/ docs/ 2>/dev/null | head -30'),
 ("DENY",  "recursive grep, no pipe (was already denied)",
  'grep -rn "clock_trust" components/'),
 ("DENY",  "rg is always recursive",
  'rg "ClockTrust" components/ | head -20'),
 ("DENY",  "recursive grep after a cd",
  'cd components && grep -rn "battery" app_specific/ | head -5'),
 ("ALLOW", "ranged sed (the sanctioned way to read part of a file)",
  'sed -n 330,370p ' + BIG),
 ("ALLOW", "non-recursive grep on one file",
  'grep -n "wifi_enabled" ' + BIG),
 ("ALLOW", "REGRESSION: big cat bounded by head must still pass",
  'cat ' + BIG + ' | head -50'),
 ("DENY",  "REGRESSION: unbounded big cat still denied",
  'cat ' + BIG),
 ("ALLOW", "REGRESSION: git log bounded by head still passes",
  'git log | head -20'),
 ("DENY",  "REGRESSION: unbounded git log still denied",
  'git log'),
 ("ALLOW", "REGRESSION: build bounded by tail still passes",
  'invoke build 2>&1 | tail -20'),
 ("DENY",  "REGRESSION: unbounded build still denied",
  'invoke build'),
 ("DENY",  "RTM-C1: a bare # direct is no longer an escape hatch (fix-it)",
  'grep -rn "clock_trust" components/ # direct'),
 ("ALLOW", "ESCAPE HATCH: # direct: <reason> still wins (RT-C4)",
  'grep -rn "clock_trust" components/ # direct: need every raw hit'),
 ("ALLOW", "grep -c is a counter, not a sweep dump",
  'grep -rc "foo" components/ | head -3'),
 ("DENY",  "REGRESSION (quality gate H2): cat of a source file over locate's cap -> digest",
  'cat ' + HUGE),
]


def _gate(cmd, cwd, gate=GATE, env=None):
    """The gate as Claude Code starts it here: the registered command for the checkout's own
    gate, the same form for a copy of it elsewhere."""
    argv = gate_stubs.hook_argv("bash") if gate == GATE else gate_stubs.script_argv(gate)
    return subprocess.run(argv, input=json.dumps(
        {"tool_input": {"command": cmd}, "cwd": cwd}),
        capture_output=True, text=True, env=env or GATE_ENV)


# The gate copied ALONE (T-21): `igorlm.clew_state` is unimportable from there, so the
# gate must treat every repo as not indexed — and still exit 0 (a gate that raises
# blocks Bash outright).
LONE_DIR = tempfile.mkdtemp(prefix="igorlm-bash-gate-lone-")
LONE_GATE = os.path.join(LONE_DIR, "bash_gate.py")
shutil.copy(GATE, LONE_GATE)

# (expect, label, command, cwd, gate). CLEW = a deny naming clew_digest; NOCLEW = exit 0
# and no clew_digest redirect (the recursive grep then falls through to `search`).
CLEW_CASES = [
 ("CLEW",   "T-18 registered + built git root: symbol grep -> clew_digest",
  "grep -rn some_ident .", CLEW_REPOS["built"], GATE),
 ("NOCLEW", "T-19 basename collision with another checkout's index",
  "grep -rn some_ident .", CLEW_REPOS["x/c/d_lib"], GATE),
 ("NOCLEW", "T-20 registered but no clew.db (a build never finished)",
  "grep -rn some_ident .", CLEW_REPOS["nodb"], GATE),
 ("NOCLEW", "T-21 gate alone, clew_state unimportable, registered fixture",
  "grep -rn some_ident .", CLEW_REPOS["built"], LONE_GATE),
]

fails = 0
for expect, label, cmd in CASES:
    p = _gate(cmd, CWD)
    got = "DENY" if '"deny"' in p.stdout else "ALLOW"
    ok = got == expect
    fails += (not ok)
    print(f"  [{'ok ' if ok else 'FAIL'}] {got:5s} (want {expect:5s})  {label}")
for expect, label, cmd, cwd, gate in CLEW_CASES:
    p = _gate(cmd, cwd, gate)
    got = "CLEW" if (p.returncode == 0 and "clew_digest" in p.stdout) else "NOCLEW"
    ok = got == expect and p.returncode == 0
    fails += (not ok)
    print(f"  [{'ok ' if ok else 'FAIL'}] {got:6s} (want {expect:6s}, rc={p.returncode})  {label}"
          + ("" if ok else f"\n      stderr: {p.stderr.strip()[-300:]}"))


# --- rule G: large views of a single SOURCE file -> locate (T-A30..T-A38, EC-A9) ----------
def _make_view_fixture():
    """big.c: 600 lines / ~20 KB of source, under rule A's 32 KB; notes.md: the same text as
    a doc; sub/big.c for the `cd` case. All aged past the being-edited window."""
    d = os.path.realpath(tempfile.mkdtemp(prefix="igorlm-bash-gate-view-"))
    text = "".join(f"int line_{i:04d} = {i};  /* fixture */\n" for i in range(1, 601))
    for rel in ("big.c", "notes.md", "sub/big.c", "fresh/big.c", "cited/big.c", "granted/big.c"):
        os.makedirs(os.path.dirname(os.path.join(d, rel)), exist_ok=True)
        with open(os.path.join(d, rel), "w", newline="\n") as f:
            f.write(text)
        if not rel.startswith("fresh/"):
            _age(os.path.join(d, rel))
    return d


VIEW_DIR = _make_view_fixture()
EXEMPT_HOME = tempfile.mkdtemp(prefix="igorlm-bash-gate-exempt-home-")
sys.path.insert(0, ROOT)
from igorlm import gate_journal, gate_kinds  # noqa: E402
_EXEMPT_STATE = os.path.join(EXEMPT_HOME, ".local", "state", "igorlm")
gate_journal.write([gate_journal.record(gate_journal.CITE, os.path.join(VIEW_DIR, "cited/big.c"),
                                        90, 410, now=time.time() - 600),
                    gate_journal.record(gate_journal.GRANT, os.path.join(VIEW_DIR, "granted"),
                                        now=time.time() - 300)], state=_EXEMPT_STATE)
EXEMPT_ENV = gate_stubs.home_env(EXEMPT_HOME, GATE_ENV)

# (expect, label, command, cwd, env). VIEW = a deny of kind bash:view naming locate.
VIEW_CASES = [
 ("VIEW",  "T-A30 sed -n range over a source file", "sed -n '100,400p' big.c", VIEW_DIR, None),
 ("VIEW",  "T-A31 head -n 300", "head -n 300 big.c", VIEW_DIR, None),
 ("VIEW",  "T-A31 tail -n 300", "tail -n 300 big.c", VIEW_DIR, None),
 ("VIEW",  "T-A31 tail -n +100", "tail -n +100 big.c", VIEW_DIR, None),
 ("VIEW",  "T-A32 cat of a 20 KB source file (rule G, under rule A)", "cat big.c", VIEW_DIR,
  None),
 ("VIEW",  "T-A32 nl -ba", "nl -ba big.c", VIEW_DIR, None),
 ("VIEW",  "T-A33 awk NR range", "awk 'NR>=10 && NR<=400' big.c", VIEW_DIR, None),
 ("ALLOW", "T-A34 narrowed to 60 lines", "cat -n big.c | sed -n '1,60p'", VIEW_DIR, None),
 ("ALLOW", "T-A35 # direct: <reason>", "sed -n '100,400p' big.c # direct: need exact lines",
  VIEW_DIR, None),
 ("ALLOW", "T-A36 not source (D-4)", "sed -n '100,400p' notes.md", VIEW_DIR, None),
 ("ALLOW", "T-A37 being edited", "sed -n '100,400p' fresh/big.c", VIEW_DIR, None),
 ("ALLOW", "T-A37 cited", "sed -n '100,400p' cited/big.c", VIEW_DIR, EXEMPT_ENV),
 ("ALLOW", "T-A37 granted", "sed -n '100,400p' granted/big.c", VIEW_DIR, EXEMPT_ENV),
 ("VIEW",  "T-A38 relative path after cd", "cd sub && sed -n '1,300p' big.c", VIEW_DIR, None),
 ("VIEW",  "EC-A9 two sed ranges sum to 251", "sed -n '1,50p;200,400p' big.c", VIEW_DIR, None),
 ("ALLOW", "a small sed range", "sed -n '1,100p' big.c", VIEW_DIR, None),
 ("ALLOW", "a pipe into anything else is not a view", "cat big.c | grep line_0042",
  VIEW_DIR, None),
]
for expect, label, cmd, cwd, env in VIEW_CASES:
    p = _gate(cmd, cwd, env=env)
    reason = ""
    if '"deny"' in p.stdout:
        reason = json.loads(p.stdout)["hookSpecificOutput"]["permissionDecisionReason"]
    got = "ALLOW" if not reason else (
        "VIEW" if gate_kinds.gate_kind(reason) == gate_kinds.BASH_VIEW else "DENY")
    ok = got == expect and p.returncode == 0
    if ok and got == "VIEW":
        ok = ("mcp__igorlm__locate(paths: [" in reason and "# direct: <reason>" in reason
              and gate_kinds.GATE_MARK in reason)
    if ok and label.startswith("T-A38"):
        ok = json.dumps(os.path.join(VIEW_DIR, "sub", "big.c")) in reason
    fails += (not ok)
    print(f"  [{'ok ' if ok else 'FAIL'}] {got:5s} (want {expect:5s})  {label}"
          + ("" if ok else f"\n      reason: {reason[:300]}\n      stderr: {p.stderr[-300:]}"))


# --- the `# direct` grammar: reasoned bypasses, the bare fix-it (FR-25, T-C10..C14) ----------
def _free_port():
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    assert port not in (1235, 1236)
    return port


DOWN_ENV = dict(GATE_ENV, IGORLM_DAEMON_PORT=str(_free_port()))
# (expect, label, command, env). FIXIT = the one-line bare-direct fix-it, never a redirect.
DIRECT_CASES = [
 ("FIXIT", "T-C11 a bare # direct on a command no rule redirects", "ls -la # direct", None),
 ("FIXIT", "RTM-C1 a bare # direct on a redirected sweep", 'grep -rn "x" components/ # direct',
  None),
 ("FIXIT", "T-C13 a two-letter reason is bare", "ls # direct: ok", None),
 ("FIXIT", "T-C13 the placeholder is not a reason", "ls # direct: <reason>", None),
 ("ALLOW", "RT-C4 `- reason` bypasses rule A", "cat " + BIG + " # direct - piping to a parser",
  None),
 ("ALLOW", "RT-C4 `(reason)` bypasses rule D", "git log # direct (exact history)", None),
 ("ALLOW", "RT-C4 a reasoned bypass of rule F", "invoke build # direct: watching it live", None),
 ("ALLOW", "RT-C4 a reason after nothing", "git log # direct need full history", None),
 ("DENY",  "T-C12 # directory is not the marker", 'grep -rn "x" components/ # directory scan',
  None),
 ("ALLOW", "EC-C2 a bare # direct while the daemon is down", "ls -la # direct", DOWN_ENV),
 ("ALLOW", "IGORLM_BYPASS stays a bypass", 'IGORLM_BYPASS=1 grep -rn "x" components/',
  None),
]
for expect, label, cmd, env in DIRECT_CASES:
    p = _gate(cmd, CWD, env=env)
    reason = ""
    if '"deny"' in p.stdout:
        reason = json.loads(p.stdout)["hookSpecificOutput"]["permissionDecisionReason"]
    got = "ALLOW" if not reason else ("FIXIT" if gate_kinds.FIXIT_MARK in reason else "DENY")
    ok = got == expect and p.returncode == 0
    if ok and got == "FIXIT":
        ok = ("\n" not in reason and gate_kinds.GATE_MARK not in reason
              and reason == gate_kinds.bare_direct_fixit())
    if ok and got == "DENY":
        ok = gate_kinds.GATE_MARK in reason and "`# direct: <reason>`" in reason
    fails += (not ok)
    print(f"  [{'ok ' if ok else 'FAIL'}] {got:5s} (want {expect:5s})  {label}"
          + ("" if ok else f"\n      reason: {reason[:300]}\n      stderr: {p.stderr[-300:]}"))


# --- the gate knob (feature_offset_gaps_phase5, TM-5A) ---------------------------------------
def _knob_home(lines_, nbytes):
    home = tempfile.mkdtemp(prefix="igorlm-bash-gate-knob-")
    state = os.path.join(home, ".local", "state", "igorlm")
    os.makedirs(state)
    for name, value in (("view-lines", lines_), ("view-bytes", nbytes)):
        with open(os.path.join(state, name), "w") as f:
            f.write(f"{value}\n")
    return home


KNOB_HOME, JUNK_HOME = _knob_home(60, 1024), _knob_home("abc", "-5")
KNOB_ENV = gate_stubs.home_env(KNOB_HOME, GATE_ENV)
KNOB_DOWN_ENV = gate_stubs.home_env(KNOB_HOME, DOWN_ENV)
JUNK_ENV = gate_stubs.home_env(JUNK_HOME, GATE_ENV)
# (expect, label, command, env). VIEW = a bash:view deny that names excerpt=True and the
# threshold in force; the fixture's lines are ~36 B, so 70 lines are 2.5 KB (over 1024).
KNOB_CASES = [
 ("VIEW60",  "TM-5A a 70-line view at the knob 60 / 1024", "sed -n '1,70p' big.c", KNOB_ENV),
 ("ALLOW",   "TM-5A a 50-line view at the knob", "sed -n '1,50p' big.c", KNOB_ENV),
 ("ALLOW",   "TM-5A the same 70-line view at the defaults", "sed -n '1,70p' big.c", None),
 ("VIEW120", "TM-5A a 200-line view at the defaults names 120", "sed -n '1,200p' big.c", None),
 ("ALLOW",   "TM-5A the knob with the daemon down", "sed -n '1,70p' big.c", KNOB_DOWN_ENV),
 ("ALLOW",   "TM-5A a garbage knob is the default: 100 lines pass", "sed -n '1,100p' big.c",
  JUNK_ENV),
 ("VIEW120", "TM-5A a garbage knob is the default: 200 lines denied", "sed -n '1,200p' big.c",
  JUNK_ENV),
]
for expect, label, cmd, env in KNOB_CASES:
    p = _gate(cmd, VIEW_DIR, env=env)
    reason = ""
    if '"deny"' in p.stdout:
        reason = json.loads(p.stdout)["hookSpecificOutput"]["permissionDecisionReason"]
    got = "ALLOW" if not reason else "DENY"
    if reason and gate_kinds.gate_kind(reason) == gate_kinds.BASH_VIEW:
        number = "60" if "up to 60 lines" in reason else "120" if "up to 120 lines" in reason \
            else "?"
        got = f"VIEW{number}"
    ok = got == expect and p.returncode == 0
    if ok and expect.startswith("VIEW"):
        ok = ("excerpt=True" in reason and "up to 40" in reason
              and reason.index("excerpt=True") < reason.index("# direct: <reason>")
              and (expect == "VIEW60") == ("120" not in reason))
    fails += (not ok)
    print(f"  [{'ok ' if ok else 'FAIL'}] {got:7s} (want {expect:7s})  {label}"
          + ("" if ok else f"\n      reason: {reason[:300]}\n      stderr: {p.stderr[-300:]}"))


# --- every spelling of a path this system's shell takes (rule G, rule A, rule B) ----------------
def _spellings(path):
    """`path` as a Bash command may name it here: the system's own way, with forward slashes,
    and the way Git Bash spells it on Windows. One spelling on Linux."""
    return sorted({path, path.replace(os.sep, "/"), gate_stubs.bash_spelling(path)})


_VIEW_FILE = os.path.join(VIEW_DIR, "big.c")
_CAT_FILE = os.path.join(CWD, *HUGE.split("/"))       # over locate's cap: rule A's, not G's
_GREP_DIR = os.path.join(CWD, "components")
# (label, command, the redirect's tool, the path its call must name: the system's spelling).
PATH_CASES = []
for _name in _spellings(_VIEW_FILE):
    PATH_CASES.append((f"rule G, the file as {_name}", f"sed -n '100,400p' '{_name}'",
                       "locate", _VIEW_FILE))
for _name in _spellings(VIEW_DIR):
    PATH_CASES.append((f"rule G after cd '{_name}'", f"cd '{_name}' && head -n 300 big.c",
                       "locate", _VIEW_FILE))
for _name in _spellings(_CAT_FILE):
    PATH_CASES.append((f"rule A, the file as {_name}", f"cat '{_name}'", "digest", _CAT_FILE))
for _name in _spellings(_GREP_DIR):
    PATH_CASES.append((f"rule B, the directory as {_name}", f"grep -rn clock_trust '{_name}'",
                       "search", _GREP_DIR))
for label, cmd, tool, named in PATH_CASES:
    p = _gate(cmd, ROOT)                          # a cwd that is none of the fixtures
    reason = ""
    if '"deny"' in p.stdout:
        reason = json.loads(p.stdout)["hookSpecificOutput"]["permissionDecisionReason"]
    ok = (p.returncode == 0 and f"mcp__igorlm__{tool}(" in reason
          and json.dumps(named) in reason)
    fails += (not ok)
    print(f"  [{'ok ' if ok else 'FAIL'}] {'DENY' if reason else 'ALLOW':5s} (want DENY )  {label}"
          + ("" if ok else f"\n      reason: {reason[:300]}\n      stderr: {p.stderr[-300:]}"))


total = (len(CASES) + len(CLEW_CASES) + len(VIEW_CASES) + len(KNOB_CASES) + len(DIRECT_CASES)
         + len(PATH_CASES))
print(f"\n{total-fails}/{total} passed")
shutil.rmtree(CWD, ignore_errors=True)
shutil.rmtree(VIEW_DIR, ignore_errors=True)
shutil.rmtree(GATE_HOME, ignore_errors=True)
shutil.rmtree(EXEMPT_HOME, ignore_errors=True)
shutil.rmtree(CLEW_DIR, ignore_errors=True)
shutil.rmtree(LONE_DIR, ignore_errors=True)
shutil.rmtree(KNOB_HOME, ignore_errors=True)
shutil.rmtree(JUNK_HOME, ignore_errors=True)
BALANCER_HTTPD.shutdown()
DAEMON_SOCK.close()
sys.exit(1 if fails else 0)
