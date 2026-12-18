"""The release commands behind `python -m igorlm.release`: check, update, rollback, status and
config (feature_release_updates FR-5..FR-10, FR-16; Tasks 2.7 and 2.9).

    update   = single flight -> repair -> check -> stage -> venv + smoke -> state snapshot
               -> activate (stop, switch, refresh, start, health; rolled back on failure)
    rollback = single flight -> repair -> previous kept and complete -> state_schema rule
               (restore the snapshot when asked) -> activate(previous), no download
    migrate  = (a git checkout, FR-15) single flight -> check with nothing installed -> stage
               -> venv + smoke -> `current` -> stop -> rehome(checkout, current) -> start ->
               health; on failure after the stop: rehome(current, checkout) -> start
    migrate --to-git = stop -> rehome(current, checkout) -> start -> health

Everything up to `activate` leaves the running install untouched; a failure there ends the run
with FAILED or REFUSED. Each command prints igorlm.update_result lines and returns its exit
code (0 done, 1 failed, 2 refused). `Context` carries every dependency (paths, ServiceOps,
health probe, keyring), so the CLI and the tests build the same objects.
"""
from __future__ import annotations

import contextlib
import json
import os
import sys
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, field

from igorlm import update_result as ur
from igorlm.release import activate as act
from igorlm.release import channel as ch
from igorlm.release import check as chk
from igorlm.release import health as hl
from igorlm.release import layout as lo
from igorlm.release import migrate as mg
from igorlm.release import service_ops as so
from igorlm.release import stage, state, state_guard, tree, venv, verify

# The refusals a verified manifest of the configured channel can get; its `published` still
# raises the anti-replay mark. The others (signature, channel, product, tag, manifest, replay)
# do not.
_MARKING = (None, "downgrade", "min-version", "python")


@dataclass
class Context:
    """Everything a release command needs."""

    layout: lo.Layout
    config_dir: str
    state_dir: str
    ops: so.ServiceOps
    health: hl.Probe
    ring: dict[bytes, verify.PublicKey]
    env: Mapping[str, str] = field(default_factory=dict)
    timeout: float = ch.DEFAULT_TIMEOUT_S
    smoke_modules: tuple[str, ...] = venv.DEFAULT_SMOKE
    python: tuple[int, ...] = tuple(sys.version_info[:2])
    find_links: str | None = None
    max_total: int = stage.MAX_TOTAL
    out: Callable[[str], None] = print
    # The environment a migration's installer runs in (its HOME decides whose settings.json and
    # units are edited); None: this process's, without the release token.
    installer_env: Mapping[str, str] | None = None


def user_dirs() -> tuple[str, str]:
    """(config dir, state dir) under the current HOME, as the rest of IgorLM has them
    (backends.DEFAULT_PATH, briefing_log.state_dir). Windows/macOS move with hostos.paths
    (feature_cross_platform; Phase 4)."""
    home = os.path.expanduser("~")
    return (os.path.join(home, ".config", "igorlm"),
            os.path.join(home, ".local", "state", "igorlm"))


def default_context(env: Mapping[str, str] | None = None) -> Context:
    """The Context of this host: the app root, the user's dirs, the host's ServiceOps and the
    port health probe (or none when no service manager is driven), the built-in keyring."""
    env = os.environ if env is None else env
    ops = so.select(env)
    probe = hl.port_probe() if ops.manages_services else hl.not_checked(ops.note)
    config_dir, state_dir = user_dirs()
    return Context(layout=lo.Layout(lo.app_root(env)), config_dir=config_dir,
                   state_dir=state_dir, ops=ops, health=probe, ring=verify.builtin_keyring(),
                   env=env)


@contextlib.contextmanager
def single_flight(lay: lo.Layout) -> Iterator[bool]:
    """Hold the app's update lock while the block runs; yields False when another process (or
    another holder in this one) has it. The OS drops the lock if the holder dies."""
    os.makedirs(lay.root, exist_ok=True)
    with open(lay.lock_file, "a+b") as f:
        try:
            if sys.platform.startswith("win"):
                import msvcrt
                msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            yield False
            return
        yield True


class _Stop(Exception):
    """Ends a command early with an exit code and its outcome line."""

    def __init__(self, code: int, line: str) -> None:
        self.code, self.line = code, line
        super().__init__(line)


def _refuse(why: str) -> _Stop:
    return _Stop(ur.EXIT_REFUSED, ur.refused(why))


def _fail(why: str) -> _Stop:
    return _Stop(ur.EXIT_FAILED, ur.failed(why))


def _run(ctx: Context, body: Callable[[], int]) -> int:
    """Run a command body; an early stop or an unexpected file-system error becomes its
    outcome line and exit code, never a traceback."""
    try:
        return body()
    except _Stop as s:
        ctx.out(s.line)
        return s.code
    except (OSError, lo.LayoutError) as e:
        ctx.out(ur.failed(f"{type(e).__name__}: {e}"))
        return ur.EXIT_FAILED


def _repair(ctx: Context) -> None:
    """layout.repair(), printing what it did. Callers hold the update lock (single_flight), so
    a repair never races a switch in progress."""
    for action in lo.repair(ctx.layout):
        ctx.out(ur.step(f"repair: {action}"))


def _known(ctx: Context) -> state.ReleaseState:
    """release-state.json after repair; FAILED when it still cannot be trusted (NFR-10)."""
    known = state.load(ctx.layout.state_file)
    if known is None:
        raise _fail(f"{ctx.layout.state_file} cannot be read; run `python -m igorlm.release "
                    "repair`")
    return known


def _running(ctx: Context) -> tuple[str, tree.ReleaseInfo]:
    """The running version and its RELEASE.json; refused when this is not a release install."""
    current = lo.current_version(ctx.layout)
    if current is None:
        raise _refuse(f"{ctx.layout.current} does not name an installed version: this is not a "
                      "release install (install or adopt a release first)")
    info = tree.read_info(ctx.layout.version_dir(current))
    if info is None:
        raise _fail(f"{ctx.layout.version_dir(current)} has no readable RELEASE.json")
    return current, info


def _config(ctx: Context, info: tree.ReleaseInfo | None,
            release_root: str | None = None) -> ch.ChannelConfig:
    """The channel; `release_root` (the running versions/<v>) may hold a built-in token."""
    try:
        return ch.resolve(info, ctx.config_dir, ctx.env, release_root=release_root)
    except ch.ChannelError as e:
        raise _fail(str(e)) from e


def _check(ctx: Context) -> tuple[str, tree.ReleaseInfo, ch.ChannelConfig, chk.Answer]:
    """Repair, then check the channel and record the answer. The caller holds the lock."""
    _repair(ctx)
    current, info = _running(ctx)
    cfg = _config(ctx, info, ctx.layout.version_dir(current))
    known = _known(ctx)
    answer = chk.check(cfg, current=current, seen=known.seen.get(cfg.channel), ring=ctx.ring,
                       python=ctx.python, timeout=ctx.timeout)
    published = answer.published if answer.reason in _MARKING else None
    state.save(ctx.layout.state_file, state.record_check(known, cfg.channel, published=published,
                                                         answer=answer.line(),
                                                         when=state.now_utc()))
    return current, info, cfg, answer


def do_check(ctx: Context) -> int:
    """`check`: print current/available/refused/failed; exit 0, 0, 2, 1."""
    def body() -> int:
        with single_flight(ctx.layout) as held:
            if not held:
                raise _refuse(ur.UPDATE_RUNNING)
            _current, _info, _cfg, answer = _check(ctx)
        ctx.out(answer.line())
        if answer.status == chk.REFUSED:
            return ur.EXIT_REFUSED
        return ur.EXIT_FAILED if answer.status == chk.FAILED else ur.EXIT_OK
    return _run(ctx, body)


def _prepare(ctx: Context, base_root: str, cfg: ch.ChannelConfig, answer: chk.Answer) -> str:
    """Steps 3-4: stage the new version and build and smoke-test its venv (from the base
    interpreter of the venv in `base_root`: the running version, or a migrating checkout);
    its directory."""
    m, url = answer.manifest, answer.manifest_url
    if m is None or url is None:
        raise _fail("the check returned no manifest")
    ctx.out(ur.step(f"downloading {m.archive.name} ({m.archive.size} bytes)"))
    try:
        vdir = stage.stage_version(ctx.layout, cfg, m, url, timeout=ctx.timeout,
                                   max_total=ctx.max_total)
        ctx.out(ur.step(f"building the venv of {m.version}"))
        base = venv.base_interpreter(base_root, m.requires_python)
        venv.build(vdir, base, find_links=ctx.find_links)
        venv.smoke(vdir, ctx.smoke_modules)
    except (stage.StageError, venv.VenvError) as e:
        raise _fail(f"{m.version} was not installed: {e}") from e
    return vdir


def _snapshot(ctx: Context, info: tree.ReleaseInfo, vdir: str, version: str) -> None:
    """Step 5: snapshot the user's state before a state_schema rise (FR-16)."""
    new = tree.read_info(vdir)
    if new is None:
        raise _fail(f"{vdir} has no readable RELEASE.json")
    try:
        dest = state_guard.take(ctx.config_dir, ctx.state_dir, version,
                                current_schema=info.state_schema, new_schema=new.state_schema)
    except OSError as e:
        raise _fail(f"saving the state before the update failed: {e}") from e
    if dest:
        ctx.out(ur.step(f"state format {info.state_schema} -> {new.state_schema}: saved the "
                        f"settings to {dest}"))


def do_update(ctx: Context) -> int:
    """`update` (module docstring)."""
    def body() -> int:
        with single_flight(ctx.layout) as held:
            if not held:
                raise _refuse(ur.UPDATE_RUNNING)
            current, info, cfg, answer = _check(ctx)
            if answer.status == chk.CURRENT:
                ctx.out(ur.already_current(current))
                return ur.EXIT_OK
            if answer.status == chk.REFUSED:
                raise _refuse(f"{answer.reason}: {answer.message}")
            if answer.status == chk.FAILED:
                raise _fail(answer.message)
            vdir = _prepare(ctx, ctx.layout.version_dir(current), cfg, answer)
            _snapshot(ctx, info, vdir, str(answer.version))
            result = act.activate(ctx.layout, str(answer.version), ops=ctx.ops,
                                  health=ctx.health, log=ctx.out, how=act.UPDATE)
            return ur.EXIT_OK if result.ok else ur.EXIT_FAILED
    return _run(ctx, body)


def _rollback_target(ctx: Context, current_info: tree.ReleaseInfo,
                     restore: bool) -> tuple[str, str | None]:
    """The previous version, and the snapshot to restore (None: no restore needed)."""
    prev = _known(ctx).previous
    if not prev:
        raise _refuse("no previous version is kept; nothing to roll back to")
    vdir = ctx.layout.version_dir(prev)
    prev_info = tree.read_info(vdir)
    if prev_info is None or not tree.is_complete(vdir):
        raise _refuse(f"the previous version {prev} is not complete ({tree.why_incomplete(vdir)});"
                      " it cannot be rolled back to")
    snap = state_guard.snapshot_dir(ctx.state_dir, current_info.version)
    why = state_guard.rollback_refusal(current_info.state_schema, prev_info.state_schema,
                                       restore=restore, snapshot=snap)
    if why:
        raise _refuse(f"{why.reason}: {why.message}")
    needs = current_info.state_schema > prev_info.state_schema
    return prev, (snap if needs else None)


def _restore_hook(ctx: Context, snap: str, current: str) -> act.Prepare:
    """The rollback's `prepare`: with the services stopped, keep the live settings aside, then
    put the pre-update snapshot back; its undo puts the kept live settings back."""
    def prepare() -> act.Undo:
        kept = state_guard.copy_live(ctx.config_dir, ctx.state_dir,
                                     state_guard.before_restore_dir(ctx.state_dir, current))
        try:
            restored = state_guard.restore(snap, ctx.config_dir, ctx.state_dir)
        except OSError:
            state_guard.restore(kept, ctx.config_dir, ctx.state_dir)   # never half-restored
            raise
        ctx.out(ur.step(f"restored {len(restored)} settings files from {snap} (the current ones "
                        f"are kept in {kept})"))
        return lambda: state_guard.undo_restore(kept, restored, ctx.config_dir, ctx.state_dir)
    return prepare


def do_rollback(ctx: Context, restore: bool = False) -> int:
    """`rollback [--restore-state]` (module docstring)."""
    def body() -> int:
        with single_flight(ctx.layout) as held:
            if not held:
                raise _refuse(ur.UPDATE_RUNNING)
            _repair(ctx)
            _current, info = _running(ctx)
            prev, snap = _rollback_target(ctx, info, restore)
            prepare = _restore_hook(ctx, snap, info.version) if snap else None
            result = act.activate(ctx.layout, prev, ops=ctx.ops, health=ctx.health,
                                  log=ctx.out, how=act.ROLLBACK, prepare=prepare)
            return ur.EXIT_OK if result.ok else ur.EXIT_FAILED
    return _run(ctx, body)


def do_status(ctx: Context) -> int:
    """`status`: the install's version facts, channel and last check (never the token)."""
    def body() -> int:
        with single_flight(ctx.layout) as held:
            if held:
                _repair(ctx)
            else:
                ctx.out(ur.step(f"{ur.UPDATE_RUNNING}: showing the state as it is (no repair)"))
            current, info = _running(ctx)
            known = state.load(ctx.layout.state_file)
        previous = (known.previous or "-") if known else \
            "unknown (release-state.json cannot be read: run `python -m igorlm.release repair`)"
        known = known or state.ReleaseState()
        ctx.out(f"kind: release   app: {ctx.layout.root}")
        ctx.out(f"current: {current}   previous: {previous}   "
                f"state format: {info.state_schema}")
        try:
            cfg = ch.resolve(info, ctx.config_dir, ctx.env,
                             release_root=ctx.layout.version_dir(current))
            ctx.out(f"channel: {cfg.channel} ({cfg.source}) {cfg.url}   token: "
                    f"{cfg.token_state}")
        except ch.ChannelError as e:
            ctx.out(f"channel: not usable: {e}")
        last = known.last_check
        ctx.out(f"last check: {last['at']} {last['answer']}" if last else "last check: never")
        ctx.out(f"services: {ctx.ops.name}")
        return ur.EXIT_OK
    return _run(ctx, body)


def do_config(ctx: Context, *, channel: str | None = None, url: str | None = None,
              source: str | None = None, token: str | None = None,
              clear_token: bool = False) -> int:
    """`config`: change the channel settings or the token, then print them (token as set/not
    set only)."""
    def body() -> int:
        try:
            if channel or url or source:
                ch.write_settings(ctx.config_dir, channel=channel, url=url, source=source)
            if token is not None:
                ch.write_token(ctx.config_dir, token)
            if clear_token:
                ch.clear_token(ctx.config_dir)
        except (ch.ChannelError, OSError) as e:
            raise _fail(str(e)) from e
        current = lo.current_version(ctx.layout)
        root = ctx.layout.version_dir(current) if current else None
        info = tree.read_info(root) if root else None
        try:
            ctx.out(str(ch.resolve(info, ctx.config_dir, ctx.env, release_root=root)))
        except ch.ChannelError as e:
            ctx.out(f"channel: not usable yet: {e}")
        return ur.EXIT_OK
    return _run(ctx, body)


def do_repair(ctx: Context) -> int:
    """`repair`: finish or undo an interrupted switch and correct the state file."""
    def body() -> int:
        with single_flight(ctx.layout) as held:
            if not held:
                raise _refuse(ur.UPDATE_RUNNING)
            actions = lo.repair(ctx.layout)
        for action in actions:
            ctx.out(ur.step(f"repair: {action}"))
        if not actions:
            ctx.out(ur.step("nothing to repair"))
        return ur.EXIT_OK
    return _run(ctx, body)


# ---- migration (FR-15) ----------------------------------------------------------------------------
CHECKOUT_DEFAULTS = os.path.join("tools", "release", "release.json")
GO_BACK = "to go back to the git checkout: igorlmctl migrate --to-git {checkout}"


def checkout_defaults(checkout: str) -> tree.ReleaseInfo | None:
    """A checkout's channel defaults, from the maintainer's tools/release/release.json (what its
    release would carry in RELEASE.json); None when it has none."""
    try:
        with open(os.path.join(checkout, CHECKOUT_DEFAULTS), encoding="utf-8") as f:
            doc = json.load(f)
    except (OSError, ValueError):
        return None
    if not isinstance(doc, dict):
        return None
    text = {k: v if isinstance(v, str) and v else None for k, v in doc.items()}
    schema = doc.get("state_schema")
    return tree.ReleaseInfo(version="0.0.0", commit="", state_schema=schema
                            if type(schema) is int else 0,
                            requires_python=text.get("requires_python") or "3.11",
                            channel=text.get("channel"), channel_source=text.get("channel_source"),
                            channel_url=text.get("channel_url"))


def _git_checkout(path: str) -> str:
    """`path` resolved, refused unless it is a git checkout (layout.install_kind)."""
    try:
        kind = lo.install_kind(path)
    except lo.LayoutError as e:
        raise _refuse(f"not a git checkout: {e}") from e
    if kind != lo.GIT:
        raise _refuse(f"not a git checkout: {path} is a release tree")
    return os.path.realpath(path)


def _rehome(ctx: Context, old: str, new: str) -> None:
    """migrate.rehome with the context's installer environment (and its HOME)."""
    env = ctx.installer_env
    mg.rehome(old, new, home=env.get("HOME") if env else None, out=ctx.out, env=env)


def _rehome_and_start(ctx: Context, old: str, new: str, old_label: str) -> None:
    """Stop, move the registrations from `old` to `new`, start, check health. On a failure after
    the stop, the registrations go back to `old` (`old_label` names it) and the services start
    again; then _Stop. Both installers must know --refresh, checked before anything stops."""
    for root in (new, old):
        if not mg.supports_refresh(root):
            raise _refuse(f"{root}/install.sh has no --refresh (it predates release installs): "
                          "update that tree first; nothing was changed")
    ctx.out(ur.step(f"stopping IgorLM ({ctx.ops.name})"))
    try:
        ctx.ops.stop_all()
    except so.OpsError as e:
        raise _fail(f"could not stop IgorLM: {e}; nothing was changed") from e
    try:
        _rehome(ctx, old, new)
        ctx.out(ur.step("starting IgorLM"))
        ctx.ops.start_all()
        h = ctx.health()
        if not h.ok:
            raise so.OpsError(f"IgorLM is not healthy from {new}: {h.detail}")
    except (mg.MigrateError, so.OpsError) as e:
        raise _fail(_go_back(ctx, new, old, str(e), old_label)) from e
    if not ctx.ops.manages_services:
        ctx.out(ur.step(ctx.ops.note))


def _go_back(ctx: Context, new: str, old: str, why: str, old_label: str) -> str:
    """Undo a failed rehome: registrations back to `old`, services started; the FAILED text."""
    ctx.out(ur.step(f"{why}; going back to {old}"))
    try:
        _rehome(ctx, new, old)
        ctx.ops.start_all()
    except (mg.MigrateError, so.OpsError) as e:
        return (f"{why}; going back to {old} also failed: {e}. Run {old}/install.sh --force, "
                "then igorlmctl restart")
    return f"{why}; went back to {old_label}"


def _forget_current(ctx: Context) -> None:
    """After a host moved (or went back) to git: no `current`, so the app root is not a release
    install and a later `migrate --to-release` starts over (versions/<v> stays until a
    prune)."""
    try:
        lo.remove_link(ctx.layout.current)
        known = state.load(ctx.layout.state_file) or state.ReleaseState()
        state.save(ctx.layout.state_file, state.ReleaseState(seen=known.seen,
                                                             last_check=known.last_check))
    except (OSError, lo.LayoutError) as e:
        ctx.out(ur.step(f"could not remove {ctx.layout.current}: {e}"))


def _migration_answer(ctx: Context, checkout: str) -> tuple[ch.ChannelConfig, chk.Answer]:
    """The channel's head for a first install (no downgrade or min-version rule), recorded."""
    cfg = _config(ctx, checkout_defaults(checkout))
    known = _known(ctx)
    answer = chk.check(cfg, current=None, seen=known.seen.get(cfg.channel), ring=ctx.ring,
                       python=ctx.python, timeout=ctx.timeout)
    published = answer.published if answer.reason in _MARKING else None
    state.save(ctx.layout.state_file, state.record_check(known, cfg.channel, published=published,
                                                         answer=answer.line(),
                                                         when=state.now_utc()))
    if answer.status == chk.REFUSED:
        raise _refuse(f"{answer.reason}: {answer.message}")
    if answer.status != chk.AVAILABLE:
        raise _fail(answer.message)
    return cfg, answer


@dataclass(frozen=True)
class MigrateRequest:
    """`migrate --to-release`'s arguments."""

    checkout: str
    channel: str | None = None
    url: str | None = None
    source: str | None = None
    confirmed: bool = False


def do_migrate(ctx: Context, req: MigrateRequest) -> int:
    """`migrate --to-release` (module docstring): install the channel's head into the app root
    and move this host's registrations from the git checkout to <app>/current. The checkout's
    files are never touched; it stays a way back."""
    def body() -> int:
        checkout = _git_checkout(req.checkout)
        if not mg.supports_refresh(checkout):     # the way back must exist before anything moves
            raise _refuse(f"{checkout}/install.sh has no --refresh (it predates release "
                          "installs): update the checkout first; nothing was changed")
        if not req.confirmed:                     # before anything is created or repaired
            raise _refuse(f"migrating moves this host's IgorLM from {checkout} to "
                          f"{ctx.layout.current}; confirm with --yes")
        with single_flight(ctx.layout) as held:
            if not held:
                raise _refuse(ur.UPDATE_RUNNING)
            _repair(ctx)
            installed = lo.current_version(ctx.layout)
            if installed is not None:
                raise _refuse(f"already a release install: IgorLM {installed} is in "
                              f"{ctx.layout.root} ({GO_BACK.format(checkout=checkout)})")
            if req.channel or req.url or req.source:
                try:
                    ch.write_settings(ctx.config_dir, channel=req.channel, url=req.url,
                                      source=req.source)
                except (ch.ChannelError, OSError) as e:
                    raise _fail(str(e)) from e
            cfg, answer = _migration_answer(ctx, checkout)
            version = str(answer.version)
            ctx.out(ur.step(f"{cfg.channel} offers {version}"))
            _prepare(ctx, checkout, cfg, answer)
            lo.switch(ctx.layout, version)
            known = _known(ctx)
            state.save(ctx.layout.state_file, state.record_activation(
                known, new=version, old=None, when=state.now_utc(), how=mg.MIGRATE))
            try:
                _rehome_and_start(ctx, checkout, ctx.layout.current, f"the checkout {checkout}")
            except _Stop:
                _forget_current(ctx)
                raise
        ctx.out(ur.step(GO_BACK.format(checkout=checkout) + f" (then {checkout}/install.sh "
                        "--force re-registers it fully)"))
        ctx.out(ur.step(f"migrated to release {version} (was the git checkout {checkout})"))
        return ur.EXIT_OK
    return _run(ctx, body)


def do_migrate_to_git(ctx: Context, checkout: str, confirmed: bool = False) -> int:
    """`migrate --to-git <checkout>`: move the registrations from <app>/current back to a git
    checkout. The versions stay in the app root, but `current` goes, so the app root is no
    longer a release install and `migrate --to-release` works again."""
    def body() -> int:
        target = _git_checkout(checkout)
        if not confirmed:                         # before anything is created or repaired
            raise _refuse(f"this moves this host's IgorLM from {ctx.layout.current} to "
                          f"{target}; confirm with --yes")
        with single_flight(ctx.layout) as held:
            if not held:
                raise _refuse(ur.UPDATE_RUNNING)
            _repair(ctx)
            _running(ctx)
            _rehome_and_start(ctx, ctx.layout.current, target,
                              f"the release install {ctx.layout.current}")
            _forget_current(ctx)
        ctx.out(ur.step(f"now running from the git checkout {target} (the downloaded versions "
                        f"stay in {ctx.layout.versions}; igorlmctl migrate --to-release "
                        "moves back)"))
        return ur.EXIT_OK
    return _run(ctx, body)


_SELF_START = ("import sys; sys.path.insert(0, {root!r}); "
               "from igorlm.release.__main__ import main; sys.exit(main(sys.argv[1:]))")


def detached_argv(lay: lo.Layout, command: list[str]) -> list[str]:
    """The argv that runs `python -m igorlm.release <command>` for a detached job (EC-25):
    the RESOLVED versions/<v> tree and its own venv interpreter, never a path through `current`,
    because the job switches `current` under itself. LayoutError when nothing is current."""
    version = lo.current_version(lay)
    if version is None:
        raise lo.LayoutError(f"{lay.current} does not name an installed version")
    root = lay.version_dir(version)
    return [tree.venv_python(root), "-I", "-c", _SELF_START.format(root=root), *command]


def start_detached(ctx: Context, command: list[str], name: str) -> str:
    """Start `command` (update or rollback) as a job outside the services' process tree, through
    the host's ServiceOps.run_detached (cross-platform Tasks 4.1/4.2 own it off Linux; on Linux
    a transient unit); its handle. Phase 3's update_job is the caller."""
    return ctx.ops.run_detached(detached_argv(ctx.layout, command), name)
