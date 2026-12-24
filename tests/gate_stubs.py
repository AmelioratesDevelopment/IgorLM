"""TM-A1 / RTM-A1 (APPROVED by the user 2026-10-19, feature_igorlm_share_boost D-14) and
TM-5A (APPROVED 2026-11-06, feature_offset_gaps_phase5: the payload gains inflight and waiting):
a throwaway stand-in for the IgorLM daemon and the balancer, for the gate suites.

Every gate denies only while "the daemon and balancer are up". A test must never depend on
or touch the real daemon on 1236 or the balancer on 1235, so the gates are pointed at these
stubs through IGORLM_DAEMON_PORT / IGORLM_BALANCER_PORT, the same override the bash-gate
suite has used since its first version (tests/test_igorlm_bash_gate.py:32-83):

  * the daemon stub is a bare listening socket that accepts and drops connections (the gates
    only probe liveness with a TCP connect),
  * the balancer stub answers GET /status with the real balancer's shape, one backend with a
    chosen context_budget by default, or the backends a test lists; each carries `inflight`
    and the payload a top-level `waiting` count (feature_offset_gaps_phase5, TM-5A: the
    capacity footer reads them).

The gate suites also share, from here, what makes one test the same on Linux and on Windows:

  * hook_argv(gate) / script_argv(path): the argument vector that starts a hook the way
    Claude Code starts it on this system (igorlm/gates/launch.py, the one statement of the
    registered commands: the script's own path on Linux, `python <script>` on Windows, where
    no file starts by its path),
  * shell_form_argv(command, plugin_root): the argument vector Claude Code runs a shell-form
    hook `command` with (the plugin's hooks.json): `sh -c` on Linux, Git Bash on Windows,
    with ${CLAUDE_PLUGIN_ROOT} already substituted as Claude Code substitutes it,
  * home_env(home): an environment whose home directory is `home` (HOME on Linux,
    USERPROFILE on Windows; both are set, so one call serves both),
  * bash_spelling(path): a path as Git Bash spells it on Windows (`/c/dir/f.c`), which is the
    path itself on Linux,
  * budget_ms(ms): a hook's wall-time budget on this machine: the budget itself on a
    workstation, on Linux and on Windows alike, times IGORLM_TEST_CPU_SCALE where a workflow
    declares its machines slower (tests/run_all.py and .github/workflows/tests.yml: the one
    factor, which tests/test_bench_compare.py reads too),
  * unusable_dir(path): a place where no directory can be made and no file written, on
    either system and for root too (a regular file stands there). Windows has no permission
    bits to take away, so the read-only-directory cases of these suites keep their chmod
    where modes are enforced and use this everywhere.

Not a suite: run-tests.sh runs tests/test_*.py only.
"""
import http.server
import json
import os
import shutil
import socket
import sys
import threading

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from igorlm.gates import launch  # noqa: E402
from igorlm.hostos import files as hostfiles  # noqa: E402
from igorlm.hostos import shell  # noqa: E402
from igorlm.hostos import tools  # noqa: E402

# True where a test can take a directory's or a file's permission away with chmod and see the
# system refuse: modes are enforced (not on Windows) and this user is not root.
CHMOD_BINDS = hostfiles.MODES_ENFORCED and getattr(os, "geteuid", lambda: 1)() != 0


CPU_SCALE_ENV = "IGORLM_TEST_CPU_SCALE"


def budget_ms(ms):
    """The wall-time budget `ms` as this machine must meet it: unchanged unless the
    environment declares the machine slower than a workstation by a factor."""
    return ms * float(os.environ.get(CPU_SCALE_ENV) or 1)


def hook_argv(gate, root=ROOT):
    """The argument vector that starts hook `gate` ("read", "bash", "clew", "subagent") of
    the checkout at `root` as settings.json registers it on this system."""
    return launch.argv(gate, root)


def script_argv(path):
    """The argument vector that starts the hook script at `path` (a copy of one in a
    throwaway checkout) as Claude Code starts a script on this system."""
    return shell.script_argv(path)


def shell_form_argv(command, plugin_root, slashed=False):
    """The argument vector Claude Code runs the shell-form hook `command` with on this system
    (its hooks reference: "`sh -c` on macOS and Linux, Git Bash on Windows"; measured on
    Windows with Claude Code 2.1.353: `<Git>\\bin\\bash.exe -c <command>`), after it put the
    plugin's directory where the command says ${CLAUDE_PLUGIN_ROOT}. On Windows that directory
    arrived with backslashes in the measured run (a plugin loaded with --plugin-dir), while
    the plugins reference says "most substituted paths use forward slashes": `slashed` picks
    the second spelling, and a command has to work with both. `sh` is whatever this system
    calls sh (dash on Ubuntu), so a command that needs bash fails here as it would there."""
    sh = shutil.which("sh") or tools.bash()
    assert sh, tools.BASH_FIX
    root = tools.slashed(plugin_root) if slashed else plugin_root
    return [sh, "-c", command.replace("${CLAUDE_PLUGIN_ROOT}", root)]


# What would point a gate at the real Claude Code configuration of whoever runs the suites
# (igorlm/gates/client.py reads both): a test's home starts without them.
CLIENT_VARS = ("CLAUDE_CONFIG_DIR", "IGORLM_GATES_REGISTERED")


def home_env(home, base=None, **extra):
    """A copy of `base` (default: this process's environment) whose home directory is
    `home` on either system, plus `extra`."""
    env = dict(os.environ if base is None else base)
    env.update(HOME=home, USERPROFILE=home)
    for name in CLIENT_VARS:        # Claude Code's own files are looked for under `home`
        env.pop(name, None)
    env.update(extra)
    return env


def bash_spelling(path):
    """`path` as Claude Code's Bash tool may spell it on this system besides the native way:
    `/c/dir/f.c` for `C:\\dir\\f.c` on Windows (Git Bash); the path itself where it has no
    drive letter."""
    drive, rest = os.path.splitdrive(path)
    if len(drive) == 2 and drive[1] == ":":
        return "/" + drive[0].lower() + rest.replace("\\", "/")
    return path


def unusable_dir(path):
    """Put a regular file at `path`, so that nothing can be created under it and it cannot be
    made a directory, whatever the system and the user. Returns `path`."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write("a file where a directory is wanted\n")
    return path


def start_stub_daemon():
    """(socket, port): a listening socket on an ephemeral port, accepting in the background."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind(("127.0.0.1", 0))
    sock.listen(64)

    def _accept_loop():
        while True:
            try:
                conn, _ = sock.accept()
            except OSError:
                return
            conn.close()

    threading.Thread(target=_accept_loop, daemon=True).start()
    return sock, sock.getsockname()[1]


def stub_backend(name="local", context_budget=172032, limit=1, healthy=True, inflight=0):
    """One backend entry as the real balancer's /status lists it (the fields the daemon and the
    gates read: context_budget, limit, healthy, inflight)."""
    return {"name": name, "context_budget": context_budget, "limit": limit, "healthy": healthy,
            "inflight": inflight}


def start_stub_balancer(context_budget=172032, backends=None, waiting=0):
    """(server, port): GET /status -> {"backends": [{... context_budget, limit, healthy,
    inflight}], "waiting": N}, the real balancer's shape (feature_offset_gaps_phase5 adds
    `inflight` and `waiting`, TM-5A). `backends` replaces the one default engine; the payload
    is `server.payload`, a dict a test may change between requests (`waiting` None drops the
    key, as a balancer older than the field answers); `server.requests` lists the paths it was
    asked, so a test can say a call did or did not reach it."""
    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            self.server.requests.append(self.path)
            if self.path != "/status":
                self.send_response(404)
                self.end_headers()
                return
            body = dict(self.server.payload)
            if body.get("waiting") is None:
                body.pop("waiting", None)
            raw = json.dumps(body).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    httpd.payload = {"backends": backends or [stub_backend(context_budget=context_budget)],
                     "waiting": waiting}
    httpd.requests = []                       # the paths asked of it, in order
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd, httpd.server_address[1]


def free_port():
    """A port nothing listens on (bound once to learn a free number, then released)."""
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    assert port not in (1235, 1236)
    return port
