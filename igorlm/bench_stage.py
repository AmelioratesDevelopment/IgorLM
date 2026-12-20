"""The one isolation site of an IgorLM bench run (feature_igorlm_bench Task 2.1, FR-7, NFR-1).

WHY THIS EXISTS. A bench run calls the real tool code, and every tool call writes IgorLM
state: a ledger row, raw outputs, gate journal grants, clew indexes. None of that may reach
the user's ledger, state, clew state or Claude Code. So every bench tool call runs in a child
process whose environment stage() builds, and nothing else in the bench builds one.

stage(target, corpus_root=...) is a context manager. It creates a throwaway directory and an
environment for the child (Stage.env). The directory is under the state directory of the
environment handed over, <HOME>/.local/state/igorlm/bench/stage/ (disk), never /tmp: on a
tmpfs /tmp the stage was host RAM the bench never sized (bug_bench_host_ram_and_dead_session
OD-5). Teardown removes it and the folders made for it when they are empty, and a stage a
killed run left (older than STALE_STAGE_S, no process of it alive) is swept by the next one.
The parent's own os.environ is never changed, so the run file is written to the real state dir
by the parent, which never moved HOME.

  * HOME (and USERPROFILE, which is what `~` reads on Windows, when the user's environment
    has one), XDG_STATE_HOME/CONFIG_HOME/CACHE_HOME/DATA_HOME and CLEW_STATE_HOME point inside;
    IGORLM_BACKENDS, IGORLM_MODELS_FILE and IGORLM_MODE_FILE are files inside;
    IGORLM_DAEMON_PORT is a closed port. Every server.py path is computed from these at
    import time (server.LEDGER_DIR, cost.DEFAULT_*, routing_mode.STATE_FILE) or at call time
    (briefing_log.state_dir(), clew_state.state_home()), and the child imports server only
    after its environment is set, so both kinds land inside.
  * The user's environment is filtered: CLEW_*, XDG_*, CLAUDE*, ANTHROPIC_*, DBUS_* and GIT_*
    never reach the child (without XDG_RUNTIME_DIR and the session bus, `systemctl --user`
    cannot reach the user's units; without GIT_DIR and friends, git acts only on the stage's
    own repos), nor any IGORLM_* knob whose value names a place (an absolute
    or ~ path, or a URL), except READ_ONLY_KNOBS. Plain knobs (a model name, a budget) pass,
    so the in-process server sizes and routes as the daemon does. IGORLM_LMSTUDIO_AUTOSTART
    is 0: a child never launches LM Studio (the worker also turns the server's stack healing
    off, bench_run.ServerPort).
  * The corpus is copied into the stage; the runner resolves task paths under the copy.
  * LM Studio is the system under test, not IgorLM state: its home is linked into the
    staged HOME as ~/.lmstudio (server.py reads ~/.lmstudio/models for the vision weights;
    hostos.links: a symlink, a junction on Windows), and IGORLM_LMS / IGORLM_CLEW_MCP name
    the user's real binaries, resolved before HOME moves. Claude Code's ~/.claude is never
    linked. Teardown removes that link itself before it deletes the stage, so deleting the
    stage can never reach LM Studio's files.
  * The corpus scripts call `python3`. Where the user's PATH has none (Windows names it
    `python`, and its Store alias only offers to install one), <stage>/bin gets a `python3`
    that runs this bench's own interpreter, and leads the child's PATH (script_python()).
  * live: IGORLM_BALANCER is the live balancer, read from the real environment; the real
    backends.toml, models.json and mode file are copied in (read, never written), so budgets
    and routing match the daemon's. Vision reuses the daemon's own engine port; the worker
    never starts an engine there (VISION_MODE_ENV = "reuse").
  * staged: a backends.toml naming only the local LM Studio engine, a real balancer.py on an
    ephemeral port, stopped at teardown; vision gets an ephemeral port of its own, so the
    child starts its own CPU engine there and teardown stops it.
  * staged with `chat_model` (a ChatModel: the bench session's identifier and the entry's
    pinned context and parallel; Phase C3, FR-C18): the ONE site that points a staged run at
    another chat model. The staged [engine.local] gets `model`, `context_budget` and
    `parallel`, and the child gets IGORLM_CHAT_MODEL / _CTX / _PARALLEL set to the same
    values (a context or parallel the ChatModel leaves out is dropped from the child), so the
    user's own plain knobs, which would otherwise pass and win, never reach it. Without
    `chat_model` the stage is exactly as before. Only the staged target takes one.
  * configured_chat_model(): the local engine's `model` that a run without `chat_model`
    measures, read from the same table; the bench probe looks it up in `lms ps`.
  * Children run with their working directory inside the stage (a corpus script that writes
    a relative path writes into the stage, never the checkout); PYTHONPATH names the checkout.
  * Teardown always runs (try/finally, plus atexit for a crash): it stops the staged balancer,
    then every process still carrying this stage's IGORLM_BENCH_STAGE (a vision engine or
    a tool's child started in its own session), except LM Studio's own daemon or app (the
    exact install executables), and removes the directory.

Processes are read and stopped through igorlm.hostos.procs (their environment, program and
command line; terminate, then kill), so the stage finds and ends its own on Linux and on
Windows alike. Windows has no polite stop for a process without a window: there the first
of the two stops is already final.

isolation_problems() is the child's own proof, run by every bench worker right after it
imports the server: each state path the server and its modules resolved must be inside the
stage, or the worker refuses to run a single task.

Stdlib only (NFR-5).
"""
from __future__ import annotations

import atexit
import contextlib
import dataclasses
import json
import os
import shlex
import shutil
import socket
import stat
import subprocess
import sys
import time
import tomllib
import urllib.request
from collections.abc import Iterator, Mapping
from typing import Any

from igorlm import lmstudio_locate
from igorlm import lmstudio_owner
from igorlm.hostos import files as hostfiles
from igorlm.hostos import links as hostlinks
from igorlm.hostos import net as hostnet
from igorlm.hostos import procs as hostprocs
from igorlm.hostos import tools as hosttools

STAGE_ENV = "IGORLM_BENCH_STAGE"            # the stage root, as the child sees it
VISION_MODE_ENV = "IGORLM_BENCH_VISION"     # "reuse" (live) | "own" (staged)
VISION_REUSE, VISION_OWN = "reuse", "own"
TARGETS = ("live", "staged")
LIVE_BALANCER_DEFAULT = "http://127.0.0.1:1235/v1"   # server.BALANCER's default
LIVE_VISION_PORT_DEFAULT = "1237"                    # server.VISION_OWN_PORT's default
CONFIG_REL = os.path.join(".config", "igorlm", "backends.toml")     # backends.DEFAULT_PATH
STATE_REL = os.path.join(".local", "state", "igorlm")               # briefing_log.state_dir()
VISION_PIDFILE = "vision-server.pid"                                # server._OWN_PIDFILE
CLEW_MCP_NAME = "clew-mcp"                                          # server.CLEW_MCP_NAME
READ_ONLY_KNOBS = frozenset({"IGORLM_NVIDIA_SMI", "IGORLM_CATALOG_FILE",
                             "IGORLM_LMSTUDIO_HOME"})
DROP_PREFIXES = ("CLEW_", "XDG_", "CLAUDE", "ANTHROPIC_", "DBUS_", "GIT_")
LOOPBACK_HOSTS = ("127.0.0.1", "localhost", "[::1]")
BALANCER_START_TIMEOUT_S = 30.0
BALANCER_STATUS_MIN_S = 2.0       # the least one /status read of the starting balancer gets
STOP_TIMEOUT_S = 10.0
STAGE_REL = os.path.join(STATE_REL, "bench", "stage")              # OD-5: on disk, not /tmp
STAGE_PREFIX = "igorlm-bench-"
LMSTUDIO_LINK = ".lmstudio"       # in the staged home: a link to LM Studio's real home
PYTHON3 = "python3"               # what the corpus scripts call the interpreter
TOOLS_REL = "bin"                 # in the stage: script_python()'s folder
_STORE_ALIASES = os.sep + "windowsapps" + os.sep     # a Store alias is an offer, not a program
STALE_STAGE_S = 24 * 3600.0       # a stage this old with no process of it alive was abandoned
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


class StageError(Exception):
    """The run cannot be staged; the message says why and what to do."""


@dataclasses.dataclass(frozen=True)
class ChatModel:
    """The chat model a staged run measures (FR-C18): LM Studio's instance identifier, and
    the context and parallel it was loaded at (None: not set for the child)."""
    identifier: str
    context: int | None = None
    parallel: int | None = None

    def engine_fields(self) -> dict[str, Any]:
        """The [engine.local] keys this model sets (backends.toml's names)."""
        fields: dict[str, Any] = {"model": self.identifier}
        if self.context is not None:
            fields["context_budget"] = self.context
        if self.parallel is not None:
            fields["parallel"] = self.parallel
        return fields

    def child_env(self) -> dict[str, str | None]:
        """The chat knobs of the child: a value, or None to drop the user's own."""
        return {"IGORLM_CHAT_MODEL": self.identifier,
                "IGORLM_CHAT_CTX": None if self.context is None else str(self.context),
                "IGORLM_CHAT_PARALLEL": None if self.parallel is None else str(self.parallel)}


@dataclasses.dataclass
class Stage:
    """One staged environment. `env` is the child's whole environment."""
    target: str
    root: str
    home: str
    corpus: str
    work: str
    env: dict[str, str]
    balancer_url: str
    vision_port: int
    vision_reuse: bool
    dropped: list[str]
    protect: tuple[str, ...] = ()            # these exact executables are never swept
    balancer_proc: subprocess.Popen | None = None


def free_port() -> int:
    """An ephemeral 127.0.0.1 port nothing listens on right now."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _names_a_place(value: str) -> bool:
    v = value.strip()
    return v.startswith(("/", "~")) or "://" in v or os.path.isabs(v)


def user_home(real_env: Mapping[str, str]) -> str:
    """The user's home as `real_env` names it: HOME, else USERPROFILE (what Windows sets),
    else this process's own (the order lmstudio_locate and clew_state read it in)."""
    return real_env.get("HOME") or real_env.get("USERPROFILE") or os.path.expanduser("~")


def clean_env(real_env: Mapping[str, str]) -> tuple[dict[str, str], list[str]]:
    """(the variables that may reach the child, the names dropped) (module docstring)."""
    env, dropped = {}, []
    for key, value in real_env.items():
        place = key.startswith("IGORLM_") and key not in READ_ONLY_KNOBS and _names_a_place(
            value)
        if key.startswith(DROP_PREFIXES) or place:
            dropped.append(key)
        else:
            env[key] = value
    return env, sorted(dropped)


def _inside(path: str, root: str) -> bool:
    real = os.path.normcase(os.path.realpath(path))
    base = os.path.normcase(os.path.realpath(root))
    return real == base or real.startswith(base + os.sep)


# ---- the user's real files, read before HOME moves ------------------------------------------
def _real_paths(real_env: Mapping[str, str], real_home: str) -> dict[str, str]:
    state = os.path.join(real_home, STATE_REL)
    return {"backends": real_env.get("IGORLM_BACKENDS") or os.path.join(real_home,
                                                                         CONFIG_REL),
            "models": real_env.get("IGORLM_MODELS_FILE") or os.path.join(state,
                                                                          "models.json"),
            "mode": real_env.get("IGORLM_MODE_FILE") or os.path.join(state, "mode")}


def _lmstudio(real_env: Mapping[str, str], real_home: str) -> dict[str, Any]:
    try:
        return lmstudio_locate.locate_lmstudio(env=real_env, home=real_home)
    except NotImplementedError:                          # lmstudio_locate.UnsupportedOS
        return {"lms": None, "home": None,
                "api": real_env.get("IGORLM_LMSTUDIO") or lmstudio_locate.DEFAULT_API}


def _clew_mcp(real_env: Mapping[str, str], real_home: str) -> str | None:
    """The user's clew-mcp, resolved as server._clew_find() does, against the real HOME."""
    override = real_env.get("IGORLM_CLEW_MCP")
    if override:
        return override
    found = shutil.which(CLEW_MCP_NAME, path=real_env.get("PATH") or "")
    return found or hosttools.program(os.path.join(real_home, ".local", "bin"), CLEW_MCP_NAME)


def _copy_if_present(src: str, dst: str) -> None:
    if os.path.isfile(src):
        shutil.copyfile(src, dst)


# ---- staged target: the local engine's table and our own balancer ---------------------------
def _is_loopback(url: Any) -> bool:
    return isinstance(url, str) and any(f"//{h}" in url for h in LOOPBACK_HOSTS)


def _read_toml(backends_path: str) -> dict:
    """The real config, parsed.

    Raises:
        OSError, tomllib.TOMLDecodeError: the file cannot be read or parsed.
    """
    with open(backends_path, "rb") as f:
        return tomllib.load(f)


def _local_table(backends_path: str, doc: Mapping[str, Any] | None = None) -> dict | None:
    """The real config's `local` engine table, else its first engine on a loopback address,
    else None. `doc`: the config already parsed (else it is read here).

    Raises:
        OSError, tomllib.TOMLDecodeError: the file cannot be read or parsed.
    """
    engines = (_read_toml(backends_path) if doc is None else doc).get("engine") or {}
    if not isinstance(engines, dict):
        return None
    if isinstance(engines.get("local"), dict):
        return engines["local"]
    return next((t for t in engines.values()
                 if isinstance(t, dict) and _is_loopback(t.get("url"))), None)


def configured_chat_model(real_env: Mapping[str, str] | None = None) -> str | None:
    """The `model` of the local engine a run without --profile measures (the table
    local_engine_toml() stages, and the live config's local engine): the identifier the bench
    probe looks for in `lms ps` (bug_bench_profile_probe_identity D4). None when the config
    cannot be read or names no local engine model; never raises."""
    real_env = os.environ if real_env is None else real_env
    real_home = user_home(real_env)
    try:
        table = _local_table(_real_paths(real_env, real_home)["backends"])
    except (OSError, tomllib.TOMLDecodeError):
        return None
    model = (table or {}).get("model")
    return model if isinstance(model, str) and model else None


# The engine keys that load the CONFIGURED model under its identifier (feature_shared_lmstudio_
# keeper FR-K7): a --profile model X is not that model, so a staged X never carries them.
_LOAD_KEYS = ("model_key", "gpu")


def _scalar(value: Any) -> bool:
    return isinstance(value, (str, bool, int, float))


def _staged_lmstudio(table: Mapping[str, Any]) -> dict[str, Any]:
    """The [lmstudio] table a staged child gets: the real one when it is valid (every value is
    then a string or a list of strings), else owner "external", the fail-safe role the daemon
    gives an invalid table (lmstudio_owner.parse)."""
    if lmstudio_owner.parse(table).problems:
        return {"owner": lmstudio_owner.OWNER_EXTERNAL}
    return dict(table)


def _table_lines(name: str, table: Mapping[str, Any]) -> list[str]:
    return [f"[{name}]"] + [f"{key} = {json.dumps(value)}" for key, value in table.items()]


def local_engine_toml(backends_path: str, chat_model: ChatModel | None = None) -> str:
    """The backends.toml of a staged balancer: the [engine.local] table (the real config's
    `local` engine, else its first engine on a loopback address, with its scalar keys
    copied, then `chat_model`'s fields over them, FR-C18, without the configured model's
    model_key and gpu), and the real config's [lmstudio] table when it has one (deferral L7
    of feature_shared_lmstudio_keeper: the staged child then knows who owns LM Studio, as
    the daemon does)."""
    try:
        doc = _read_toml(backends_path)
        table = _local_table(backends_path, doc)
        lmstudio = doc.get("lmstudio")
    except (OSError, tomllib.TOMLDecodeError) as e:
        raise StageError(f"--target staged reads the local engine from {backends_path}: "
                         f"{e}") from e
    if not table:
        raise StageError(f"--target staged needs a local LM Studio engine in {backends_path} "
                         f"(an [engine.local] table, or an engine on 127.0.0.1)")
    fields = {k: v for k, v in table.items() if _scalar(v)}
    if chat_model is not None:
        fields = {k: v for k, v in fields.items() if k not in _LOAD_KEYS}
        fields.update(chat_model.engine_fields())
    lines = _table_lines("engine.local", fields)
    if isinstance(lmstudio, dict):
        lines += ["", *_table_lines("lmstudio", _staged_lmstudio(lmstudio))]
    return "\n".join(lines) + "\n"


def _start_balancer(st: Stage, python: str) -> None:
    port = free_port()
    log = open(os.path.join(st.root, "balancer.log"), "w")       # noqa: SIM115 (closed below)
    with log:
        st.balancer_proc = subprocess.Popen(
            [python, os.path.join(REPO_ROOT, "igorlm", "balancer.py"), "--port", str(port)],
            env=st.env, cwd=st.root, stdout=log, stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL, **hostprocs.group_kwargs())
    st.balancer_url = f"http://127.0.0.1:{port}/v1"
    st.env["IGORLM_BALANCER"] = st.balancer_url
    deadline = time.monotonic() + BALANCER_START_TIMEOUT_S
    while time.monotonic() < deadline:
        if st.balancer_proc.poll() is not None:
            break
        # Its port first (hostnet.port_open: a closed loopback port costs two seconds to
        # refuse on Windows), then its /status with the time that is left: a balancer whose
        # engine is down takes that long to say so there, and is up all the same.
        if hostnet.port_open(port):
            try:
                with _OPENER.open(f"http://127.0.0.1:{port}/status",
                                  timeout=max(BALANCER_STATUS_MIN_S,
                                              deadline - time.monotonic())):
                    return
            except OSError:
                pass
        time.sleep(0.2)
    _stop_proc(st.balancer_proc)
    with open(os.path.join(st.root, "balancer.log")) as f:
        tail = f.read()[-800:]
    raise StageError(f"the staged balancer did not answer on :{port}: {tail}")


# ---- building and tearing down --------------------------------------------------------------
def _lmstudio_programs(lm: Mapping[str, Any]) -> tuple[str, ...]:
    """The exact executables (realpaths) of LM Studio's installs, its daemon and its app: a
    stage process running one of them is LM Studio's, never the stage's to stop (N4). Exact
    files, never directories: the stage's own CPU vision engine runs a llama-server from
    LM Studio's backends folder and must still be swept."""
    if not lm.get("home"):
        return ()
    try:
        installs = lmstudio_locate.lmstudio_installs(lm["home"])
    except (NotImplementedError, OSError):
        return ()
    return tuple(sorted({os.path.realpath(i["path"]) for i in installs if i.get("path")}))


def _base_env(root: str, home: str, real_env: Mapping[str, str], real_home: str,
              python: str = sys.executable) -> tuple[dict[str, str], list[str], tuple[str, ...]]:
    env, dropped = clean_env(real_env)
    lm = _lmstudio(real_env, real_home)
    if "USERPROFILE" in env:                  # Windows: what `~` reads there, not HOME
        env["USERPROFILE"] = home
    env.update({
        "HOME": home, STAGE_ENV: root,
        "XDG_STATE_HOME": os.path.join(home, ".local", "state"),
        "XDG_CONFIG_HOME": os.path.join(home, ".config"),
        "XDG_CACHE_HOME": os.path.join(home, ".cache"),
        "XDG_DATA_HOME": os.path.join(home, ".local", "share"),
        "CLEW_STATE_HOME": os.path.join(root, "clew-state"),
        "IGORLM_BACKENDS": os.path.join(root, "backends.toml"),
        "IGORLM_MODELS_FILE": os.path.join(root, "models.json"),
        "IGORLM_MODE_FILE": os.path.join(root, "mode"),
        "IGORLM_DAEMON_PORT": str(free_port()),
        "IGORLM_LMSTUDIO": real_env.get("IGORLM_LMSTUDIO") or lm["api"],
        "IGORLM_LMS": lm["lms"] or os.path.join(root, "no-lms"),
        "IGORLM_CLEW_MCP": _clew_mcp(real_env, real_home) or os.path.join(root, "no-clew"),
        "IGORLM_LMSTUDIO_AUTOSTART": "0",
        "IGORLM_LMS_WAKE_GATE": "1",          # an lms read never starts LM Studio
        "PYTHONPATH": REPO_ROOT,
        "PYTHONDONTWRITEBYTECODE": "1",
    })
    if lm["home"] and os.path.isdir(lm["home"]):
        hostlinks.directory(lm["home"], os.path.join(home, LMSTUDIO_LINK))
    tools = script_python(os.path.join(root, TOOLS_REL), real_env.get(_path_key(real_env)),
                          python)
    if tools:
        key = _path_key(env)
        env[key] = tools + (os.pathsep + env[key] if env.get(key) else "")
    return env, dropped, _lmstudio_programs(lm)


def _path_key(env: Mapping[str, str]) -> str:
    """The name PATH has in `env` (some Windows environments spell it Path)."""
    return "PATH" if "PATH" in env else next((k for k in env if k.upper() == "PATH"), "PATH")


def script_python(folder: str, path: str | None, python: str = sys.executable) -> str | None:
    """Make sure a bash script finds the `python3` the corpus scripts call. When `path` (a
    PATH value) already leads to one, nothing is made and None is returned. Otherwise
    `folder` is created with a `python3` in it, a two-line sh script that runs `python`
    (default: this interpreter) with the same arguments, and `folder` is returned for the
    front of PATH. A `python3` under Windows' Store aliases counts as none: without a Store
    Python it only prints an offer to install one."""
    found = shutil.which(PYTHON3, path=path or "")
    if found and _STORE_ALIASES not in os.path.normcase(found):
        return None
    os.makedirs(folder, exist_ok=True)
    shim = os.path.join(folder, PYTHON3)
    with open(shim, "w", encoding="utf-8", newline="\n") as f:
        f.write(f"#!/bin/sh\nexec {shlex.quote(hosttools.slashed(python))} \"$@\"\n")
    os.chmod(shim, 0o755)
    return folder


def _stage_chat(env: dict[str, str], chat_model: ChatModel) -> None:
    """Set (or drop) the child's chat knobs to `chat_model`'s: the user's never pass."""
    for key, value in chat_model.child_env().items():
        if value is None:
            env.pop(key, None)
        else:
            env[key] = value


def _build(target: str, root: str, real_env: Mapping[str, str], corpus_root: str,
           python: str, chat_model: ChatModel | None = None) -> Stage:
    real_home = user_home(real_env)
    home = os.path.join(root, "home")
    os.makedirs(home)
    corpus, work = os.path.join(root, "corpus"), os.path.join(root, "work")
    shutil.copytree(corpus_root, corpus)
    os.makedirs(work)
    env, dropped, protect = _base_env(root, home, real_env, real_home, python)
    if chat_model is not None:
        _stage_chat(env, chat_model)
    real = _real_paths(real_env, real_home)
    st = Stage(target=target, root=root, home=home, corpus=corpus, work=work, env=env,
               balancer_url="", vision_port=0, vision_reuse=target == "live", dropped=dropped,
               protect=protect)
    if target == "live":
        st.balancer_url = real_env.get("IGORLM_BALANCER") or LIVE_BALANCER_DEFAULT
        st.env["IGORLM_BALANCER"] = st.balancer_url
        _copy_if_present(real["backends"], env["IGORLM_BACKENDS"])
        _copy_if_present(real["models"], env["IGORLM_MODELS_FILE"])
        _copy_if_present(real["mode"], env["IGORLM_MODE_FILE"])
        st.vision_port = int(real_env.get("IGORLM_VISION_PORT") or LIVE_VISION_PORT_DEFAULT)
    else:
        with open(env["IGORLM_BACKENDS"], "w", encoding="utf-8") as f:
            f.write(local_engine_toml(real["backends"], chat_model))
        st.vision_port = free_port()
        _start_balancer(st, python)
    st.env["IGORLM_VISION_PORT"] = str(st.vision_port)
    st.env[VISION_MODE_ENV] = VISION_REUSE if st.vision_reuse else VISION_OWN
    return st


def _stop_proc(proc: subprocess.Popen | None) -> None:
    if proc is None or proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=STOP_TIMEOUT_S)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=STOP_TIMEOUT_S)


def own_vision_pid(st: Stage) -> int | None:
    """The pid of the CPU vision engine a staged child started, named by the STAGED pidfile and
    only while its command line still names the stage's own port (never a reused pid); None
    when it reuses the daemon's engine, has not started one, or it is gone."""
    if st.vision_reuse:
        return None
    pidfile = os.path.join(st.home, STATE_REL, VISION_PIDFILE)
    try:
        with open(pidfile) as f:
            pid = int(f.read().strip())
    except (OSError, ValueError):
        return None
    return pid if str(st.vision_port) in (hostprocs.cmdline(pid) or ()) else None


def _stop_own_vision(st: Stage) -> None:
    """Ask the stage's own CPU vision engine (own_vision_pid) to stop."""
    pid = own_vision_pid(st)
    if pid is not None:
        with contextlib.suppress(OSError):
            hostprocs.terminate(pid)


def _protected(pid: int, protect: tuple[str, ...]) -> bool:
    """True when the process runs exactly one of the `protect` executables."""
    exe = hostprocs.exe(pid)
    return any(hostprocs.same_exe(exe, program) for program in protect)


def _stage_pids(root: str, protect: tuple[str, ...] = ()) -> list[int]:
    """Every process (but this one) whose environment carries IGORLM_BENCH_STAGE=<root>:
    each child of the stage inherits it. Processes of other users are unreadable, and a
    process running one of the `protect` executables (LM Studio's) is never listed."""
    return [pid for pid in hostprocs.started_with(STAGE_ENV, root)
            if not _protected(pid, protect)]


def _stop_stage_processes(root: str, protect: tuple[str, ...] = ()) -> None:
    """Ask every process left from this stage to stop, then stop at once what is still
    there (hostprocs.terminate, then kill)."""
    for now in (False, True):
        pids = _stage_pids(root, protect)
        for pid in pids:
            with contextlib.suppress(OSError):
                if now:
                    hostprocs.kill(pid)
                else:
                    hostprocs.terminate(pid)
        deadline = time.monotonic() + STOP_TIMEOUT_S / 2
        while pids and _stage_pids(root, protect) and time.monotonic() < deadline:
            time.sleep(0.1)


def stage_parent(real_env: Mapping[str, str]) -> str:
    """Where stages are made (OD-5): <HOME>/.local/state/igorlm/bench/stage/ of `real_env`
    (briefing_log.state_dir()'s layout; the user's own HOME when it names none)."""
    return os.path.join(user_home(real_env), STAGE_REL)


def _made_dirs(path: str) -> list[str]:
    """os.makedirs(path), returning the folders it created, deepest first."""
    made, probe = [], path
    while probe and not os.path.isdir(probe):
        made.append(probe)
        probe = os.path.dirname(probe)
    os.makedirs(path, mode=0o700, exist_ok=True)
    return made


def _sweep_stale(parent: str, now: float) -> None:
    """Remove each stage under `parent` older than STALE_STAGE_S with no process of it alive (a
    killed run's; /tmp was cleared at boot, the state directory is not)."""
    try:
        names = os.listdir(parent)
    except OSError:
        return
    for name in names:
        root = os.path.join(parent, name)
        try:
            old = now - os.stat(root).st_mtime > STALE_STAGE_S
        except OSError:
            continue
        if name.startswith(STAGE_PREFIX) and old and os.path.isdir(root) \
                and not _stage_pids(root):
            _remove_stage(root)


def remove_tree(path: str) -> None:
    """Delete the directory `path` and what is in it. A stage holds git repositories, and git
    marks its object files read-only, which is enough for Windows to refuse deleting them:
    each read-only file is made writable first. Never raises; what cannot be deleted stays.
    A link inside is removed as a link and what it names is never touched (shutil.rmtree
    does not enter one, and no link's target is made writable)."""
    for base, dirs, files in os.walk(path):
        dirs[:] = [d for d in dirs if not hostlinks.is_link(os.path.join(base, d))]
        for name in files:
            file = os.path.join(base, name)
            if not os.path.islink(file) and not os.access(file, os.W_OK):
                with contextlib.suppress(OSError):
                    os.chmod(file, stat.S_IREAD | stat.S_IWRITE)
    shutil.rmtree(path, ignore_errors=True)


def _remove_stage(root: str) -> None:
    """Delete the stage directory `root`: first the link to LM Studio's home itself (so no
    deletion ever walks into it), then the tree (remove_tree)."""
    with contextlib.suppress(OSError):
        hostlinks.remove(os.path.join(root, "home", LMSTUDIO_LINK))
    remove_tree(root)


def _teardown(st: Stage | None, root: str, keep: bool, made: tuple[str, ...] = ()) -> None:
    if st is not None:
        _stop_proc(st.balancer_proc)
        _stop_own_vision(st)
    _stop_stage_processes(root, st.protect if st is not None else ())
    if not keep:
        _remove_stage(root)
        for folder in made:                     # deepest first; one still in use stays
            try:
                os.rmdir(folder)
            except OSError:
                break


@contextlib.contextmanager
def stage(target: str, *, corpus_root: str, real_env: Mapping[str, str] | None = None,
          python: str = sys.executable, keep: bool = False,
          chat_model: ChatModel | None = None) -> Iterator[Stage]:
    """A staged environment for `target` ("live" or "staged") over a copy of `corpus_root`
    (module docstring). `real_env` defaults to os.environ, which is never modified.
    `chat_model` points a staged run at that chat model (FR-C18).

    Raises:
        StageError: an unknown target, a chat model for the live target, or a stage that
            cannot be built (its own message).
    """
    if target not in TARGETS:
        raise StageError(f"unknown target {target!r} (one of {', '.join(TARGETS)})")
    if chat_model is not None and target != "staged":
        raise StageError("a chat model is staged only with --target staged: the live balancer "
                         "serves the user's own configuration")
    real_env = dict(os.environ if real_env is None else real_env)
    parent = stage_parent(real_env)
    made = tuple(_made_dirs(parent))
    _sweep_stale(parent, time.time())
    try:
        root = hostfiles.create_temp_dir(parent, prefix=STAGE_PREFIX)
    except FileNotFoundError:                   # another run's teardown removed the empty parent
        os.makedirs(parent, mode=0o700, exist_ok=True)
        root = hostfiles.create_temp_dir(parent, prefix=STAGE_PREFIX)
    holder: dict[str, Stage | None] = {"st": None}

    def at_exit() -> None:
        _teardown(holder["st"], root, keep, made)
    atexit.register(at_exit)
    try:
        holder["st"] = _build(target, root, real_env, corpus_root, python, chat_model)
        yield holder["st"]
    finally:
        _teardown(holder["st"], root, keep, made)   # interrupted here, atexit finishes it
        atexit.unregister(at_exit)


# ---- the child's own proof ------------------------------------------------------------------
def _state_paths() -> dict[str, str | None]:
    """Every state path the server and its modules resolved in THIS process (imports server)."""
    from igorlm import (backends, briefing_log, clew_state, cost, effectiveness,
                          gate_journal, routing_mode, server)
    return {"server.LEDGER": server.LEDGER, "server._OWN_PIDFILE": server._OWN_PIDFILE,
            "briefing_log.state_dir()": briefing_log.state_dir(),
            "clew_state.state_home()": clew_state.state_home(),
            "gate_journal journal": gate_journal.journal_path(),
            "routing_mode.STATE_FILE": routing_mode.STATE_FILE,
            "backends.models_path()": backends.models_path(),
            "cost.DEFAULT_LEDGER_PATH": cost.DEFAULT_LEDGER_PATH,
            "cost.DEFAULT_INDEX_PATH": cost.DEFAULT_INDEX_PATH,
            "cost.DEFAULT_ROOTS (Claude Code transcripts)": cost.DEFAULT_ROOTS[0],
            "cost.CLAUDE_SETTINGS_PATH": cost.CLAUDE_SETTINGS_PATH,
            "effectiveness.index_path_for()": effectiveness.index_path_for(),
            "HOME": os.path.expanduser("~")}


def isolation_problems(root: str | None = None) -> list[str]:
    """[] when every state path this process resolved is inside the stage `root` (default:
    $IGORLM_BENCH_STAGE); else one line per path that escaped it."""
    root = root or os.environ.get(STAGE_ENV)
    if not root:
        return [f"{STAGE_ENV} is not set: this process is not inside a bench stage"]
    return [f"{name} resolves outside the stage {root}: {path}"
            for name, path in _state_paths().items() if path and not _inside(path, root)]
