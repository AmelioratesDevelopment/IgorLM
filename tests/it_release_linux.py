#!/usr/bin/env python3
"""feature_release_updates IT-2, IT-3, IT-4 and IT-10: a release install's lifecycle on Linux,
end to end, on a scratch HOME and app root (FR-6..FR-9, FR-12, FR-14, FR-15, FR-18, NFR-3).

  * IT-2  adopt release A (FR-14), register it (`install.sh --refresh` through <app>/current),
          start IgorLM in the foreground on test ports, `check` says "available B", `update`
          stages B, builds its venv from requirements.lock, switches, refreshes, health-checks:
          current -> B, previous A, every registration names <app>/current, the daemon answers.
  * IT-3  the same with release C, whose daemon exits at start: the health check fails and the
          update rolls back by itself ("rolled back to B: ..."), current -> B, the daemon answers.
  * IT-4  `igorlmctl rollback` (the real CLI): current -> A with no request to the channel.
  * IT-10 `igorlmctl migrate --to-release` on a git checkout (FR-15's success path; the plan's
          IT-7 does it by hand on the laptop and was never run): versions/B + current, every
          registration moved from the checkout to <app>/current, the checkout untouched,
          `igorlmctl version` says kind=release, the daemon answers from <app>/current.

Every release is REAL: a scratch git clone of this work tree's HEAD (committed code only; your
uncommitted edits are not in it) gets a throwaway release key and three tagged versions, and
the real `tools/release/release.py keygen/build/sign/verify` make the zips and signed
manifests. The key is generated in the scratch directory: the production key, the release tokens
file and the real Forgejo are never read. The venvs are built from the real requirements.lock by
igorlm.release.venv (pip --require-hashes) from a local wheelhouse: `pip download` fills it
once from PyPI (the only network use; IGORLM_IT_WHEELHOUSE=<dir> reuses a filled one offline).

The installed versions run as a user runs them: the manual ServiceOps (it stops and starts
nothing; its refresh runs the target tree's real install.sh --refresh with the scratch HOME and
IGORLM_SKIP_SERVICES=1), and an `Operator` that does what ManualOps.note asks of the person
("restart IgorLM yourself"): when <app>/current names another version it starts that tree's
balancer and daemon in the foreground, with the units' ExecStart command lines and test ports.
Before each update or rollback the operator stops IgorLM, as the systemd ServiceOps would,
so the health check can only see the version the switch made current.

MOCKING (RULE 5): none. The channel is a real loopback HTTP server over a real directory (the
plan's Test Environment: "a real server, not a mock"); release C is a real release whose
server.py exits at start (IT-3's row); the health probe is the real port probe on the test
ports; the update client, activate, layout, venv, installer and igorlmctl run unchanged. The
Operator stands in for no production object: ManualOps has no start; the operator is the person.

SAFETY: before anything runs, this process's HOME and XDG dirs move into the scratch directory,
its IGORLM_* settings are dropped, and XDG_RUNTIME_DIR and DBUS_SESSION_BUS_ADDRESS are
removed, so no child can reach the live systemd user manager (`systemctl --user` fails rather
than touching a live unit); git and the release tooling run with that environment. Everything
the installed versions run (installer, igorlmctl, balancer, daemon) gets a per-host scratch
HOME, XDG and clew state dirs, IGORLM_SKIP_SERVICES=1 (no ServiceOps is systemd), LM Studio
autostart off, and the system PATH only (no `claude`, `lms` or `uv`). Test ports are ephemeral,
never 1234-1237. Nothing under the operator's ~/.lmstudio, ~/.config/igorlm, ~/.local/state,
~/.claude or the live systemd units is read or written.

NOT HERE: IT-5 (the dashboard's Update / Roll back buttons) is not automated in this file; it
passed by hand on the laptop on 2026-11-24 (the plan's test results).

OPT-IN: runs only with IGORLM_IT_RELEASE=1 (it builds four venvs and downloads ~30 MB the first
time; about two to three minutes); otherwise it says SKIP and passes. It needs the venv this
suite runs in (cryptography for signing; its interpreter is the release venvs' base).

Run: IGORLM_IT_RELEASE=1 <venv>/bin/python tests/it_release_linux.py
     (IGORLM_IT_KEEP=1 keeps the scratch directory and prints where it is)
"""
from __future__ import annotations

import contextlib
import io
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass, field

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import release_install_fixture as rif  # noqa: E402
from release_client_fixture import StaticServer, free_port  # noqa: E402
from release_fixture import GIT_ENV, ROOT  # noqa: E402

from igorlm import update_result as ur  # noqa: E402
from igorlm.release import __main__ as cli  # noqa: E402
from igorlm.release import (  # noqa: E402
    health, migrate, service_ops, stage, state, updater, verify)
from igorlm.release import layout as lo  # noqa: E402

OPT_IN = "IGORLM_IT_RELEASE"
KEEP_ENV = "IGORLM_IT_KEEP"
WHEELHOUSE_ENV = "IGORLM_IT_WHEELHOUSE"
LIVE_PORTS = range(1234, 1238)                  # LM Studio, balancer, daemon, vision: never used
A, B, C = "0.99.1", "0.99.2", "0.99.3"          # above every real release; min_version 0.9.0
CHANNEL = "pilot"
PASSPHRASE = "it-release-linux throwaway key"
FAILING_HEALTH_WAIT_S = 30.0                    # IT-3's probe wait: its failure takes all of it
ANSWER_WAIT_S = 90.0                            # a daemon start, imports included
STOP_WAIT_S = 20.0
POLL_S = 0.05
CMD_TIMEOUT_S = 900
SERVER = "igorlm/server.py"
SYSTEM_PYTHON = "/usr/bin/python3"              # the balancer unit's ExecStart interpreter
# What reaches the live systemd user manager (and its D-Bus): never in this run's environment.
SESSION_BUS_VARS = ("XDG_RUNTIME_DIR", "DBUS_SESSION_BUS_ADDRESS")
MAIN_GUARD = '\nif __name__ == "__main__":\n'
C_MARK = "it_release_linux: release C's daemon exits at start (IT-3)"


def _skip_reason() -> str | None:
    if os.environ.get(OPT_IN) != "1":
        return f"{OPT_IN}=1 not set (opt-in: builds four venvs, first run downloads ~30 MB)"
    if not sys.platform.startswith("linux"):
        return "Linux only (IT-8/IT-9 cover Windows and macOS by hand)"
    if sys.prefix == sys.base_prefix:
        return "not running in a venv (run it with <venv>/bin/python)"
    try:
        import cryptography  # noqa: F401
    except ImportError:
        return "cryptography is not importable (release.py sign needs it)"
    if not shutil.which("git"):
        return "no git on PATH"
    if not os.access(SYSTEM_PYTHON, os.X_OK):
        return f"no {SYSTEM_PYTHON} (the balancer unit's interpreter)"
    return None


def _port() -> int:
    """An ephemeral loopback port, never one of the live IgorLM/LM Studio ports."""
    while True:
        p = free_port()
        if p not in LIVE_PORTS:
            return p


# ---- the scratch world -------------------------------------------------------------------
@dataclass
class Host:
    """One scratch user: HOME, app root, test ports and the environment every child gets."""

    home: str
    app: str
    daemon_port: int = field(default_factory=_port)
    balancer_port: int = field(default_factory=_port)

    def __post_init__(self) -> None:
        while self.balancer_port == self.daemon_port:
            self.balancer_port = _port()

    @property
    def current(self) -> str:
        return os.path.join(self.app, "current")

    @property
    def config_dir(self) -> str:
        return os.path.join(self.home, ".config", "igorlm")

    @property
    def state_dir(self) -> str:
        return os.path.join(self.home, ".local", "state", "igorlm")

    def env(self, **extra: str) -> dict[str, str]:
        """The child environment: rif.installer_env (scratch HOME, system PATH, no IGORLM_*
        but IGORLM_SKIP_SERVICES=1), this host's app root, XDG and clew state dirs, LM Studio
        autostart off and no session bus; checked before every use."""
        home = self.home
        env = rif.installer_env(
            home, IGORLM_APP_DIR=self.app, XDG_STATE_HOME=os.path.join(home, ".local", "state"),
            XDG_CACHE_HOME=os.path.join(home, ".cache"),
            XDG_DATA_HOME=os.path.join(home, ".local", "share"),
            CLEW_STATE_HOME=os.path.join(home, ".local", "state", "clew"),
            IGORLM_LMSTUDIO_AUTOSTART="0", IGORLM_LMS=os.path.join(home, "no-lms"), **extra)
        for var in SESSION_BUS_VARS:
            env.pop(var, None)
        assert env["IGORLM_SKIP_SERVICES"] == "1" and env["HOME"] == home, env
        assert not any(v in env for v in SESSION_BUS_VARS), env
        return env


def make_host(tmp: str, name: str) -> Host:
    """A scratch HOME with an engine config naming a dead port (nothing reaches LM Studio) and
    an empty settings.json (so the installer's refresh registers hooks there)."""
    home = os.path.join(tmp, name, "home")
    host = Host(home=home, app=os.path.join(tmp, name, "app"))
    os.makedirs(host.config_dir)
    with open(os.path.join(host.config_dir, "backends.toml"), "w", encoding="utf-8") as f:
        f.write(f'[engine.local]\nurl = "http://127.0.0.1:{_port()}/v1"\n'
                'model = "it-model"\ncontext_budget = 8192\n')
    os.makedirs(os.path.join(home, ".claude"))
    with open(os.path.join(home, ".claude", "settings.json"), "w", encoding="utf-8") as f:
        f.write("{}\n")
    return host


def isolate_this_process(tmp: str) -> None:
    """Point this process's HOME (and what reads it) into the scratch dir before anything runs:
    the in-process update client and every pip it starts then see only scratch paths."""
    home = os.path.join(tmp, "runner-home")
    os.makedirs(home)
    for key in [k for k in os.environ if k in SESSION_BUS_VARS or k.startswith("CLEW_")
                or (k.startswith("IGORLM_") and not k.startswith("IGORLM_IT_"))]:
        os.environ.pop(key)
    os.environ.update(HOME=home, XDG_CONFIG_HOME=os.path.join(home, ".config"),
                      XDG_STATE_HOME=os.path.join(home, ".local", "state"),
                      XDG_CACHE_HOME=os.path.join(home, ".cache"),
                      XDG_DATA_HOME=os.path.join(home, ".local", "share"),
                      IGORLM_SKIP_SERVICES="1", PIP_NO_CACHE_DIR="1")


def git(repo: str, *args: str) -> str:
    """git in `repo` with release_fixture's throwaway identity and no global or system config,
    in this (isolated) process's environment; stdout stripped."""
    identity = {k: v for k, v in GIT_ENV.items() if k.startswith("GIT_")}
    return subprocess.run(["git", *args], cwd=repo, env={**os.environ, **identity}, check=True,
                          capture_output=True, text=True, timeout=CMD_TIMEOUT_S,
                          stdin=subprocess.DEVNULL).stdout.strip()


# ---- releases: the real release tooling over a scratch clone ----------------------------------
def release_tool(*args: str, stdin: str | None = None) -> str:
    """`python -m tools.release.release ARGS` from this work tree; its output (asserted ok)."""
    p = subprocess.run([sys.executable, "-m", "tools.release.release", *args], cwd=ROOT,
                       input=stdin, capture_output=True, text=True, timeout=CMD_TIMEOUT_S,
                       stdin=None if stdin is not None else subprocess.DEVNULL)
    assert p.returncode == 0, f"release.py {args[0]} exit {p.returncode}: {p.stdout}{p.stderr}"
    return p.stdout


def scratch_source(tmp: str, channel_url: str) -> tuple[str, str]:
    """A clone of HEAD with a throwaway key in its keyring and the loopback static channel in
    tools/release/release.json, committed. Returns (repo, secret key path)."""
    src = os.path.join(tmp, "src")
    head = git(ROOT, "rev-parse", "HEAD")
    git(ROOT, "clone", "-q", "--shared", "--no-checkout", ROOT, src)
    git(src, "checkout", "-q", "-b", "it-release", head)
    secret = os.path.join(tmp, "keys", "it-release.key")
    os.makedirs(os.path.dirname(secret))
    release_tool("keygen", "--secret-key", secret, "--repo", src, "--passphrase-fd", "0",
                 stdin=PASSPHRASE + "\n")
    cfg_path = os.path.join(src, "tools", "release", "release.json")
    with open(cfg_path, encoding="utf-8") as f:
        cfg = json.load(f)
    cfg.update(channel=CHANNEL, channel_source="static", channel_url=channel_url)
    with open(cfg_path, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)
        f.write("\n")
    git(src, "add", "-A")
    git(src, "commit", "-qm", "it: throwaway release key, loopback static channel")
    return src, secret


def tag_version(src: str, version: str, edit: Callable[[str], None] | None = None) -> str:
    """Set igorlm/VERSION (and apply `edit`), commit and tag v<version>; the tag."""
    with open(os.path.join(src, "igorlm", "VERSION"), "w", encoding="utf-8") as f:
        f.write(version + "\n")
    if edit:
        edit(src)
    git(src, "add", "-A")
    git(src, "commit", "-qm", f"it: {version}")
    git(src, "tag", f"v{version}")
    return f"v{version}"


def daemon_exits_at_start(src: str) -> None:
    """Release C: server.py exits as soon as it is run as the daemon (imports still work)."""
    path = os.path.join(src, SERVER)
    with open(path, encoding="utf-8") as f:
        text = f.read()
    assert text.count(MAIN_GUARD) == 1, f"{SERVER} no longer has one __main__ guard"
    with open(path, "w", encoding="utf-8") as f:
        f.write(text.replace(MAIN_GUARD, MAIN_GUARD + f"    raise SystemExit({C_MARK!r})\n"))


@dataclass(frozen=True)
class Built:
    """A built, signed and verified release."""

    version: str
    zip_path: str
    manifest: str


def build_release(src: str, tag: str, secret: str, out: str) -> Built:
    """release.py build -> sign -> verify, as the maintainer runs them."""
    version = tag[1:]
    release_tool("build", "--repo", src, "--tag", tag, "--out", out)
    manifest = os.path.join(out, "manifest.json")
    release_tool("sign", "--manifest", manifest, "--secret-key", secret, "--passphrase-fd", "0",
                 stdin=PASSPHRASE + "\n")
    zip_path = os.path.join(out, f"igorlm-{version}.zip")
    release_tool("verify", "--repo", src, "--tag", tag, "--manifest", manifest,
                 "--archive", zip_path)
    return Built(version, zip_path, manifest)


def offer(chan: str, rel: Built) -> None:
    """Put `rel` at the head of the static channel: the archive first, then the manifest."""
    shutil.copy2(rel.zip_path, os.path.join(chan, os.path.basename(rel.zip_path)))
    shutil.copy2(rel.manifest + ".minisig",
                 os.path.join(chan, f"manifest.{CHANNEL}.json.minisig"))
    shutil.copy2(rel.manifest, os.path.join(chan, f"manifest.{CHANNEL}.json"))


def wheelhouse(tmp: str, lock: str) -> str:
    """The lock's wheels in a local directory. IGORLM_IT_WHEELHOUSE: a non-empty one is used
    as it is (offline; it must match requirements.lock, or venv.build fails), an empty one is
    filled."""
    given = os.environ.get(WHEELHOUSE_ENV, "")
    if given and os.path.isdir(given) and os.listdir(given):
        return given
    dest = given or os.path.join(tmp, "wheelhouse")
    os.makedirs(dest, exist_ok=True)
    p = subprocess.run([sys.executable, "-m", "pip", "download", "--require-hashes", "--no-deps",
                        "--only-binary=:all:", "--disable-pip-version-check", "--no-input",
                        "--no-cache-dir", "-d", dest, "-r", lock],
                       capture_output=True, text=True, timeout=CMD_TIMEOUT_S,
                       stdin=subprocess.DEVNULL)
    assert p.returncode == 0, f"pip download failed: {p.stdout[-2000:]}{p.stderr[-2000:]}"
    return dest


# ---- the operator: the person who restarts IgorLM ------------------------------------------
class Operator:
    """Runs <app>/current's balancer and daemon in the foreground on the host's test ports, as
    the units' ExecStart lines do, and (re)starts them whenever <app>/current names another
    version (module docstring). `launches` records (version, daemon process) per start."""

    def __init__(self, host: Host, logdir: str) -> None:
        self.host, self.logdir = host, logdir
        self.launches: list[tuple[str, subprocess.Popen[bytes]]] = []
        self.error: BaseException | None = None       # what ended the follow thread, if any
        self._procs: list[subprocess.Popen[bytes]] = []
        self._started_for: str | None = None
        self._lock = threading.Lock()
        self._halt = threading.Event()
        self._thread = threading.Thread(target=self._follow, name="it-operator", daemon=True)
        os.makedirs(logdir, exist_ok=True)

    def begin(self) -> None:
        """Start following <app>/current (the first start is immediate when it exists)."""
        self._thread.start()

    def check(self) -> None:
        """Raise what stopped the follow thread, so a failed start is not a silent timeout."""
        if self.error is not None:
            raise AssertionError(f"the operator stopped: {self.error!r}") from self.error

    def _target(self) -> str | None:
        cur = self.host.current
        return os.path.realpath(cur) if os.path.isdir(cur) else None

    def _follow(self) -> None:
        try:
            while not self._halt.wait(POLL_S):
                target = self._target()
                if target and target != self._started_for:
                    with self._lock:
                        self._stop_procs()
                        self._launch(target)
        except Exception as e:                           # kept for check(); the thread ends
            self.error = e

    def _env(self) -> dict[str, str]:
        h = self.host
        return h.env(IGORLM_BALANCER=f"http://127.0.0.1:{h.balancer_port}/v1",
                     IGORLM_LMSTUDIO=f"http://127.0.0.1:{_port()}/v1",
                     IGORLM_VISION_PORT=str(_port()), IGORLM_AUTORESOLVE="0",
                     IGORLM_HISTORY_SCAN="0")

    def _spawn(self, argv: list[str], log_name: str) -> subprocess.Popen[bytes]:
        """Start `argv` in its own session (killpg reaches its children); tracked at once, so
        close() stops it even when the next start fails."""
        with open(os.path.join(self.logdir, log_name), "ab") as log:
            p = subprocess.Popen(argv, cwd=self.host.home, env=self._env(), stdout=log,
                                 stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                 start_new_session=True)
        self._procs.append(p)
        return p

    def _launch(self, target: str) -> None:
        cur, h = self.host.current, self.host
        version = os.path.basename(target)
        n = len(self.launches)
        self._started_for = target
        self._spawn([SYSTEM_PYTHON, f"{cur}/igorlm/balancer.py", "--port",
                     str(h.balancer_port)], f"balancer-{n}-{version}.log")
        dmn = self._spawn([f"{cur}/.venv/bin/python", f"{cur}/{SERVER}", "--transport", "http",
                           "--host", "127.0.0.1", "--port", str(h.daemon_port)],
                          f"daemon-{n}-{version}.log")
        self.launches.append((version, dmn))

    def _stop_procs(self) -> None:
        for p in self._procs:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(p.pid, signal.SIGTERM)
        for p in self._procs:
            try:
                p.wait(STOP_WAIT_S)
            except subprocess.TimeoutExpired:
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(p.pid, signal.SIGKILL)
                p.wait(STOP_WAIT_S)
        self._procs = []

    def stop_services(self) -> None:
        """Stop IgorLM (before an update or rollback); restarted on the next switch."""
        with self._lock:
            self._stop_procs()

    def close(self) -> None:
        """Stop following and stop what runs."""
        self._halt.set()
        if self._thread.is_alive():
            self._thread.join(STOP_WAIT_S)
        self.stop_services()

    def daemon_log(self, index: int) -> str:
        """The output of the `index`th daemon start."""
        version = self.launches[index][0]
        with open(os.path.join(self.logdir, f"daemon-{index}-{version}.log"),
                  encoding="utf-8", errors="replace") as f:
            return f.read()


def mcp_answers(port: int) -> str | None:
    """The serverInfo name from an MCP initialize on the daemon's port, or None."""
    body = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize",
                       "params": {"protocolVersion": "2025-06-18", "capabilities": {},
                                  "clientInfo": {"name": "it-release", "version": "0"}}})
    req = urllib.request.Request(f"http://127.0.0.1:{port}/mcp", data=body.encode(),
                                 method="POST",
                                 headers={"Content-Type": "application/json",
                                          "Accept": "application/json, text/event-stream"})
    try:
        with urllib.request.urlopen(req, timeout=5) as r:
            text = r.read().decode("utf-8", "replace")
    except (urllib.error.URLError, OSError):
        return None
    start = text.find("{")
    if start < 0:
        return None
    try:
        doc = json.loads(text[start:].splitlines()[0])
    except ValueError:
        return None
    return ((doc.get("result") or {}).get("serverInfo") or {}).get("name")


def wait_answering(port: int, op: Operator, timeout: float = ANSWER_WAIT_S) -> str:
    """The serverInfo name once the daemon on `port` answers; AssertionError after `timeout`
    or as soon as the operator has stopped on an error."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        op.check()
        name = mcp_answers(port)
        if name:
            return name
        time.sleep(0.25)
    raise AssertionError(f"the daemon on :{port} did not answer an MCP initialize in {timeout:g} s")


# ---- the world the ITs share ------------------------------------------------------------------
@dataclass
class World:
    """Everything the ITs share: the scratch dir, the channel, the releases, the IT-2 host."""

    tmp: str
    srv: StaticServer
    chan: str
    src: str
    wheels: str
    built: dict[str, Built]
    host: Host
    op: Operator
    others: list[Operator] = field(default_factory=list)

    def close(self) -> None:
        """Stop every operator and the channel, each even when another one fails."""
        with contextlib.ExitStack() as stack:
            stack.callback(self.srv.stop)
            for op in [self.op, *self.others]:
                stack.callback(op.close)


def setup(tmp: str) -> World:
    """Isolate, serve the channel, build A, B and C with the real release tooling."""
    isolate_this_process(tmp)
    chan = os.path.join(tmp, "chan")
    os.makedirs(chan)
    srv = StaticServer(chan)
    src, secret = scratch_source(tmp, srv.url + "/")
    wheels = wheelhouse(tmp, os.path.join(src, "requirements.lock"))
    built = {}
    for version, edit in ((A, None), (B, None), (C, daemon_exits_at_start)):
        tag = tag_version(src, version, edit)
        built[version] = build_release(src, tag, secret, os.path.join(tmp, "dist", version))
    host = make_host(tmp, "it2")
    return World(tmp=tmp, srv=srv, chan=chan, src=src, wheels=wheels, built=built, host=host,
                 op=Operator(host, os.path.join(tmp, "it2", "logs")))


def run_client(w: World, h: Host, *argv: str,
               wait_s: float = health.WAIT_S) -> tuple[int, str]:
    """`python -m igorlm.release ARGV` in this process, with the host's Context: the manual
    ServiceOps, the real port probe (waiting `wait_s`, production's 60 s by default) on the test
    ports, the installed version's own keyring and the wheelhouse. updater.default_context pairs
    the manual ServiceOps with no health check; the probe here is what lets IT-3 fail."""
    inst = h.env()
    ctx = updater.Context(
        layout=lo.Layout(h.app), config_dir=h.config_dir, state_dir=h.state_dir,
        ops=service_ops.ManualOps(env=inst),
        health=health.port_probe(h.daemon_port, h.balancer_port, wait_s=wait_s,
                                 interval_s=0.25),
        ring=verify.load_keyring(os.path.join(h.current, "igorlm", "release", "keys")),
        env={}, timeout=30, python=sys.version_info[:2], find_links=w.wheels,
        installer_env=inst)
    out = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
        code = cli.main(list(argv), ctx=ctx, stdin=io.StringIO(""))
    print(_indent(out.getvalue()))
    return code, out.getvalue()


def ctl(w: World, h: Host, igorlmctl: str, *args: str) -> tuple[int, str]:
    """The real `igorlmctl ARGS` (stdin closed) in the host's environment; (exit, output)."""
    p = subprocess.run([igorlmctl, *args], cwd=h.home, capture_output=True, text=True,
                       timeout=CMD_TIMEOUT_S, stdin=subprocess.DEVNULL,
                       env=h.env(PIP_NO_INDEX="1", PIP_FIND_LINKS=w.wheels))
    text = p.stdout + p.stderr
    print(_indent(text))
    return p.returncode, text


def _indent(text: str) -> str:
    """`text` indented under the IT's own lines."""
    return "\n".join("    | " + line for line in text.rstrip().splitlines())


def current(h: Host) -> str | None:
    """The version <app>/current names."""
    return lo.current_version(lo.Layout(h.app))


def known(h: Host) -> state.ReleaseState:
    """release-state.json (asserted readable)."""
    got = state.load(lo.Layout(h.app).state_file)
    assert got is not None, "release-state.json is unreadable"
    return got


def _lines(path: str, prefix: str) -> list[str]:
    """The lines of `path` that start with `prefix`."""
    with open(path, encoding="utf-8") as f:
        return [ln.strip() for ln in f if ln.startswith(prefix)]


def assert_registered(h: Host, root: str) -> None:
    """Every registration install.sh --refresh writes names `root` and none goes through
    versions/ (FR-12): the Claude Code hooks, the install pointer, the daemon and balancer units,
    the igorlmctl link and the app-grid launcher."""
    hooks = rif.settings_hooks(h.home)
    assert hooks and all(c.startswith(root + "/") for c in hooks), f"hooks: {hooks}"
    with open(os.path.join(h.state_dir, "install.json"), encoding="utf-8") as f:
        pointer = json.load(f).get("root")
    assert pointer == root, f"install pointer names {pointer}, not {root}"
    units = os.path.join(h.home, ".config", "systemd", "user")
    named = {"daemon unit": _lines(os.path.join(units, "igorlm.service"), "ExecStart="),
             "balancer unit": _lines(os.path.join(units, "igorlm-balancer.service"),
                                     "ExecStart="),
             "launcher": _lines(os.path.join(h.home, ".local", "share", "applications",
                                             "igorlm.desktop"), "Exec="),
             "ctl link": [os.readlink(os.path.join(h.home, ".local", "bin", "igorlmctl"))]}
    for what, lines in named.items():
        assert lines and all(f"{root}/" in ln and "/versions/" not in ln for ln in lines), \
            f"the {what} does not name {root}: {lines}"
    assert f"{root}/igorlm/server.py" in named["daemon unit"][0], named["daemon unit"]
    assert f"{root}/igorlm/balancer.py" in named["balancer unit"][0], named["balancer unit"]


def assert_answers(h: Host, op: Operator, version: str) -> None:
    """The operator's newest start is `version`, and that daemon answers MCP."""
    name = wait_answering(h.daemon_port, op)
    assert op.launches and op.launches[-1][0] == version, [v for v, _ in op.launches]
    print(f"    the daemon of {version} answers on :{h.daemon_port} (serverInfo {name!r})")


# ---- the ITs ---------------------------------------------------------------------------------
def it2_fresh_install_then_update(w: World) -> None:
    """IT-2: adopt A, register, start, check, update to B; health OK."""
    h = w.host
    extracted = os.path.join(w.tmp, "it2", "download")
    stage.safe_extract(w.built[A].zip_path, extracted, prefix=f"igorlm-{A}")
    got = migrate.adopt(extracted, lo.Layout(h.app), find_links=w.wheels, out=print)
    assert got.adopted and got.version == A, got
    service_ops.ManualOps(env=h.env()).refresh(h.current)       # install.sh's registration
    assert_registered(h, h.current)
    w.op.begin()
    assert_answers(h, w.op, A)
    offer(w.chan, w.built[B])
    code, out = run_client(w, h, "check")
    assert code == ur.EXIT_OK and f"available {B}" in out, (code, out)
    w.op.stop_services()
    code, out = run_client(w, h, "update")
    assert code == ur.EXIT_OK and ur.updated(B, A).strip() in out, (code, out)
    assert current(h) == B and known(h).previous == A, (current(h), known(h))
    assert_registered(h, h.current)
    assert_answers(h, w.op, B)


def it3_broken_release_rolls_back(w: World) -> None:
    """IT-3: C's daemon exits at start; the update rolls back to B by itself."""
    h = w.host
    offer(w.chan, w.built[C])
    w.op.stop_services()
    first = len(w.op.launches)
    code, out = run_client(w, h, "update", wait_s=FAILING_HEALTH_WAIT_S)
    assert code == ur.EXIT_FAILED and f"rolled back to {B}: " in out, (code, out)
    assert current(h) == B and known(h).current == B, (current(h), known(h))
    started = [v for v, _ in w.op.launches[first:]]
    assert started[0] == C and started[-1] == B, started
    c_daemon = w.op.launches[first][1]
    assert c_daemon.poll() not in (None, 0), c_daemon.returncode
    assert C_MARK in w.op.daemon_log(first), w.op.daemon_log(first)[-2000:]
    print(f"    C's daemon was started and exited {c_daemon.returncode}; "
          f"the started versions: {started}")
    assert_registered(h, h.current)
    assert_answers(h, w.op, B)


def it4_manual_rollback(w: World) -> None:
    """IT-4: `igorlmctl rollback` after IT-2: current -> A, no request to the channel."""
    h = w.host
    requests = len(w.srv.seen)
    w.op.stop_services()
    code, out = ctl(w, h, os.path.join(h.current, "bin", "igorlmctl"), "rollback")
    assert code == ur.EXIT_OK and ur.rolled_back_by_request(A, B).strip() in out, (code, out)
    assert current(h) == A and known(h).previous == B, (current(h), known(h))
    assert len(w.srv.seen) == requests, f"the rollback reached the channel: {w.srv.seen[requests:]}"
    assert not os.path.exists(os.path.join(h.app, "versions", C)), "C was not pruned"
    assert_registered(h, h.current)
    assert_answers(h, w.op, A)


def it10_migrate_git_checkout_to_release(w: World) -> None:
    """IT-10 (FR-15): `igorlmctl migrate --to-release` on a registered git checkout."""
    h = make_host(w.tmp, "it10")
    offer(w.chan, w.built[B])
    checkout = os.path.join(w.tmp, "it10", "checkout")
    git(w.tmp, "clone", "-q", "--shared", w.src, checkout)
    git(checkout, "checkout", "-q", f"v{A}")
    os.symlink(sys.prefix, os.path.join(checkout, ".venv"))        # the checkout's venv
    reg = rif.run_installer(os.path.join(checkout, "install.sh"), h.home, "--refresh",
                            IGORLM_APP_DIR=h.app)
    assert reg.returncode == 0, reg.stdout + reg.stderr
    assert_registered(h, checkout)
    before = (git(checkout, "status", "--porcelain"), git(checkout, "rev-parse", "HEAD"))
    code, out = ctl(w, h, os.path.join(checkout, "bin", "igorlmctl"), "migrate",
                    "--to-release", "--channel", CHANNEL, "--yes")
    assert code == ur.EXIT_OK and f"migrated to release {B}" in out, (code, out)
    assert current(h) == B, current(h)
    assert_registered(h, h.current)
    after = (git(checkout, "status", "--porcelain"), git(checkout, "rev-parse", "HEAD"))
    assert after == before, f"the checkout changed: {before} -> {after}"
    code, out = ctl(w, h, os.path.join(h.current, "bin", "igorlmctl"), "version")
    assert code == ur.EXIT_OK and "kind=release" in out and f"version={B}" in out, (code, out)
    op = Operator(h, os.path.join(w.tmp, "it10", "logs"))
    w.others.append(op)
    op.begin()
    assert_answers(h, op, B)


# (id, test, the ITs whose state it builds on)
TESTS: list[tuple[str, Callable[[World], None], tuple[str, ...]]] = [
    ("IT-2", it2_fresh_install_then_update, ()),
    ("IT-3", it3_broken_release_rolls_back, ("IT-2",)),
    ("IT-4", it4_manual_rollback, ("IT-2", "IT-3")),
    ("IT-10", it10_migrate_git_checkout_to_release, ()),
]


def _run_all(w: World, timings: dict[str, float]) -> int:
    """Run TESTS in order (a test whose prerequisite failed is a FAIL, not run); the failures."""
    failed: set[str] = set()
    for name, test, needs in TESTS:
        broken = [n for n in needs if n in failed]
        if broken:
            failed.add(name)
            print(f"FAIL {name} {test.__name__}: not run ({', '.join(broken)} failed)")
            continue
        print(f"---- {name} {test.__name__}")
        began = time.monotonic()
        try:
            test(w)
            print(f"PASS {name} {test.__name__}")
        except Exception as e:                           # report and go on
            failed.add(name)
            print(f"FAIL {name} {test.__name__}: {type(e).__name__}: {e}")
            traceback.print_exc(file=sys.stdout)
        timings[name] = time.monotonic() - began
    return len(failed)


def main() -> int:
    """Set up, run TESTS, clean up, print the timings; the exit code."""
    tmp = tempfile.mkdtemp(prefix="igorlm-it-release-")
    timings: dict[str, float] = {}
    world: World | None = None
    failed = len(TESTS)
    began = time.monotonic()
    try:
        world = setup(tmp)
        timings["setup (key, 3 builds, wheelhouse)"] = time.monotonic() - began
        failed = _run_all(world, timings)
    except Exception as e:                               # setup: nothing ran
        print(f"FAIL setup: {type(e).__name__}: {e}")
        traceback.print_exc(file=sys.stdout)
    finally:
        if world is not None:
            world.close()
        if os.environ.get(KEEP_ENV) == "1":
            print(f"kept the scratch directory {tmp}")
        else:
            shutil.rmtree(tmp, ignore_errors=True)
    for name, took in timings.items():
        print(f"  {name}: {took:.1f} s")
    print(f"  total: {time.monotonic() - began:.1f} s")
    print(f"{len(TESTS) - failed}/{len(TESTS)} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    why = _skip_reason()
    if why:
        print(f"SKIP {', '.join(n for n, _, _ in TESTS)}: {why}")
        print(f"0/0 passed ({len(TESTS)} skipped)")
        sys.exit(0)
    sys.exit(main())
