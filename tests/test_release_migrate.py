#!/usr/bin/env python3
"""First install and migration (feature_release_updates FR-14, FR-15; Tasks 3.1 and 3.5).

Pinned:

  * T-27  migrate.adopt(extracted_dir) into a scratch app root: versions/<v> holds a copy
          with its own real venv, `current` points at it, release-state.json says current <v>;
          the extracted directory is untouched; a second adopt of the same version is a no-op;
          another version over an installed one is refused (that is `update`'s job); a tree
          with no RELEASE.json is refused;
  * FR-5  adopt copies an extracted release's built-in channel token into versions/<v> mode
          0600, whatever mode the unzip left it with;
  * T-28  migrate.rehome(old, new) over a scratch HOME whose settings.json carries the old
          root's four hooks and a foreign hook: the old root's hook commands are gone, the new
          root's are there (the REAL install.sh --refresh --force of the new tree), the
          igorlmctl link, desktop entry and pointer name the new root, and nothing else in
          settings.json changed;
  * FR-15 `migrate` refuses before anything is created without --yes, and on a tree that is not
          a git checkout;
  * FR-15 a migration from a real checkout installs the channel's head (a first install: no
          downgrade or min-version rule), remembers the channel, and, when that version's REAL
          installer refuses to register it (its venv has no mcp), goes back: the checkout's own
          installer re-registers its hooks and units, `current` is removed, the downloaded
          version stays, and the checkout's files are untouched;
  * FR-15 a registered release install refuses `--to-release` ("already a release install"),
          moves to a real checkout with `--to-git` (hooks and units now name the checkout) and
          then is no release install any more, so `--to-release` proceeds again.

The success path of `--to-release` (the new version's installer registering it and the health
check passing) needs a release whose venv holds the real dependencies from PyPI: that is IT-7 on
the laptop. T-28 covers the rehome onto <app>/current with the real installer.

MOCKING (RULE 5): none. A real loopback channel (StaticServer), real signatures, real venvs
(empty locks, offline), the real install.sh of this work tree in every tree (with a scratch HOME
and IGORLM_SKIP_SERVICES=1 through Context.installer_env), the manual ServiceOps (it stops and
starts nothing) and the real port probe against real loopback listeners (TM-1's health probe).

Run: <venv>/bin/python tests/test_release_migrate.py
"""
import contextlib
import hashlib
import io
import json
import os
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench_fixture as fx  # noqa: E402
import release_install_fixture as rif  # noqa: E402
from release_client_fixture import (HealthyStack, StaticServer, publish,  # noqa: E402
                                    tree_files, write_static)
from release_fixture import ROOT, MinisignKey  # noqa: E402

sys.path.insert(0, ROOT)
from igorlm import ctl_link, integration  # noqa: E402
from igorlm import service_control as sc  # noqa: E402
from igorlm.hostos import files as hostfiles  # noqa: E402
from igorlm.hostos import launchers  # noqa: E402
from igorlm.hostos import links as hostlinks  # noqa: E402
from igorlm.release import __main__ as cli  # noqa: E402
from igorlm.release import (health, layout, migrate, service_ops, state,  # noqa: E402
                              tree, updater, verify)

KEY = MinisignKey()
RING = verify.keyring([KEY.public_text()])
BASE = [os.path.realpath(sys.executable)]
SMOKE = ("igorlm.release",)
# Whether a unit is a file under the home (systemd) that these cases can read back. Where a unit
# is a scheduled task, IGORLM_SKIP_SERVICES=1 registers none: tests/test_hostos_install.py
# registers real throwaway tasks and reads them.
UNIT_FILES = sc.unit_path("igorlm.service") is not None


def hooks_of(root: str) -> list[str]:
    """The hooks an install of `root` registers on this system, each as rif.settings_hooks()
    shows a registered hook (its command and arguments)."""
    return [" ".join(h.argv) for h in integration.hook_table(root)]


def names(root: str, hooks: list[str]) -> list[str]:
    """The registered `hooks` that start something inside the tree `root`."""
    return [h for h in hooks if os.path.join(root, "") in h]


def _write_tree(dest: str, version: str) -> None:
    for rel, tf in tree_files(version).items():
        path = os.path.join(dest, rel)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            f.write(tf.data)
        os.chmod(path, tf.mode)


def _digest(root: str) -> dict[str, str]:
    """sha256 of every file under `root`, but bytecode caches (which git ignores) and the venv."""
    out = {}
    for d, dirs, files in os.walk(root):
        dirs[:] = [n for n in dirs if n not in ("__pycache__", ".venv")]
        for name in files:
            p = os.path.join(d, name)
            with open(p, "rb") as f:
                out[os.path.relpath(p, root)] = hashlib.sha256(f.read()).hexdigest()
    return out


def t27_adopt_installs_a_copy_and_points_current_at_it():
    with tempfile.TemporaryDirectory() as tmp:
        src = os.path.join(tmp, "Downloads", "igorlm-0.9.4")
        _write_tree(src, "0.9.4")
        before = _digest(src)
        lay = layout.Layout(os.path.join(tmp, "app"))
        lines: list[str] = []
        got = migrate.adopt(src, lay, base=BASE, smoke_modules=SMOKE, out=lines.append)
        assert (got.version, got.adopted) == ("0.9.4", True), got
        assert layout.current_version(lay) == "0.9.4"
        vdir = lay.version_dir("0.9.4")
        assert os.path.isfile(tree.venv_python(vdir)), "no venv"
        assert os.path.realpath(lay.current) == os.path.realpath(vdir)
        assert state.load(lay.state_file).current == "0.9.4"
        assert _digest(src) == before, "the extracted directory changed"
        assert any("0.9.4" in ln for ln in lines), lines
        again = migrate.adopt(src, lay, base=BASE, smoke_modules=SMOKE, out=lines.append)
        assert (again.version, again.adopted) == ("0.9.4", False), again
        other = os.path.join(tmp, "igorlm-0.9.5")
        _write_tree(other, "0.9.5")
        try:
            migrate.adopt(other, lay, base=BASE, smoke_modules=SMOKE, out=lines.append)
        except migrate.MigrateError as e:
            assert e.reason == "installed" and "update" in str(e), e
        else:
            raise AssertionError("a second version was adopted over the first")
        assert layout.current_version(lay) == "0.9.4"
        empty = os.path.join(tmp, "empty")
        os.makedirs(empty)
        try:
            migrate.adopt(empty, lay, base=BASE, smoke_modules=SMOKE, out=lines.append)
        except migrate.MigrateError as e:
            assert e.reason == "not-a-release", e
        else:
            raise AssertionError("a tree with no RELEASE.json was adopted")


def fr5_adopt_keeps_the_built_in_token_owner_only():
    """An extracted release's built-in channel token (an unzip tool may leave it 0644) is copied
    into versions/<v> mode 0600; the extracted folder is only read."""
    with tempfile.TemporaryDirectory() as tmp:
        src = os.path.join(tmp, "Downloads", "igorlm-0.9.4")
        _write_tree(src, "0.9.4")
        token = tree.embedded_token_path(src)
        with open(token, "w") as f:
            f.write("throwaway-built-in\n")
        os.chmod(token, 0o644)
        lay = layout.Layout(os.path.join(tmp, "app"))
        migrate.adopt(src, lay, base=BASE, smoke_modules=SMOKE, out=lambda _line: None)
        copied = tree.embedded_token_path(lay.version_dir("0.9.4"))
        with open(copied) as f:
            assert f.read() == "throwaway-built-in\n"
        if hostfiles.MODES_ENFORCED:      # Windows: private by its place in the profile, no mode
            assert os.stat(copied).st_mode & 0o777 == 0o600, oct(os.stat(copied).st_mode)
            assert os.stat(token).st_mode & 0o777 == 0o644, "adopt changed the extracted folder"
        with open(token) as f:
            assert f.read() == "throwaway-built-in\n", "adopt changed the extracted folder"


def t27_the_adopt_cli_runs_without_the_release_client_dependencies():
    """install.sh runs `python3 -m igorlm.release adopt` with the SYSTEM python, which may lack
    cryptography: adopt must not import it."""
    code = ("import sys, builtins\n"
            "real = builtins.__import__\n"
            "def guard(name, *a, **k):\n"
            "    if name.split('.')[0] == 'cryptography':\n"
            "        raise ImportError('no cryptography here')\n"
            "    return real(name, *a, **k)\n"
            "builtins.__import__ = guard\n"
            f"sys.path.insert(0, {ROOT!r})\n"
            "from igorlm.release import __main__ as m\n"
            "sys.exit(m.main(['adopt', sys.argv[1]]))\n")
    with tempfile.TemporaryDirectory() as tmp:
        env = dict(os.environ, IGORLM_APP_DIR=os.path.join(tmp, "app"))
        r = subprocess.run([sys.executable, "-I", "-c", code, tmp], capture_output=True,
                           text=True, timeout=60, env=env)
    assert r.returncode == 2 and "not-a-release" in r.stdout, r.stdout + r.stderr


def t28_rehome_moves_the_hooks_and_registrations_and_nothing_else():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = os.path.realpath(tmp)       # the one spelling an installer registers a tree by
        home, app = os.path.join(tmp, "home"), os.path.join(tmp, "app")
        old = os.path.join(tmp, "IgorLM")
        os.makedirs(old)
        doc = rif.register_hooks(home, old, other={"theme": "dark", "env": {"A": "1"}})
        current = rif.release_app(app, "0.9.9")
        lines: list[str] = []
        migrate.rehome(old, current, home=home, out=lines.append,
                       env=rif.installer_env(home, IGORLM_APP_DIR=app))
        hooks = rif.settings_hooks(home)
        assert names(old, hooks_of(old)), "the precondition: the old root had hooks to retire"
        assert not names(old, hooks), hooks
        for hook in hooks_of(current):
            assert hook in hooks, (hook, hooks)
        assert len(hooks_of(current)) == len(rif.HOOK_GATES)
        assert "/opt/other/hook.sh" in hooks, "a foreign hook was removed"
        with open(os.path.join(home, ".claude", "settings.json"), encoding="utf-8") as f:
            after = json.load(f)
        for key in ("model", "theme", "env"):
            assert after[key] == doc[key], key
        assert launchers.link_text(ctl_link.link_path(home)) == ctl_link.target(current)
        with open(os.path.join(home, ".local", "state", "igorlm", "install.json")) as f:
            assert json.load(f)["root"] == current
        assert any("retired" in ln for ln in lines), lines


def _checkout(path: str) -> str:
    """A git checkout of the real runtime (.git, the real installer, the suite's venv)."""
    rif.copy_runtime(path)
    os.makedirs(os.path.join(path, ".git"))
    hostlinks.directory(sys.prefix, os.path.join(path, ".venv"))
    return path


class Scene:
    """A real checkout (registered in a scratch HOME) beside a scratch app root, config/state
    dirs and a static channel offering a real-runtime release; every installer runs for real
    with that HOME and IGORLM_SKIP_SERVICES=1 (Context.installer_env)."""

    def __init__(self, tmp: str, offered: str = "0.9.4") -> None:
        self.tmp = tmp
        self.home = os.path.join(tmp, "home")
        self.checkout = _checkout(os.path.join(tmp, "IgorLM"))
        rif.register_hooks(self.home, self.checkout)
        self.lay = layout.Layout(os.path.join(tmp, "app"))
        self.config, self.state = os.path.join(tmp, "config"), os.path.join(tmp, "state")
        os.makedirs(self.config)
        os.makedirs(self.state)
        self.chan = os.path.join(tmp, "chan")
        write_static(self.chan, publish(KEY, offered, archive=rif.real_release_zip(offered)))
        self.srv = StaticServer(self.chan)
        self.stack = HealthyStack()

    def ctx(self) -> updater.Context:
        probe = health.port_probe(*self.stack.ports, wait_s=10.0, interval_s=0.1)
        return updater.Context(layout=self.lay, config_dir=self.config, state_dir=self.state,
                               ops=service_ops.ManualOps(), health=probe, ring=RING,
                               env={"IGORLM_RELEASE_URL": self.srv.url + "/"}, timeout=10,
                               smoke_modules=SMOKE, python=sys.version_info[:2],
                               installer_env=rif.installer_env(self.home,
                                                               IGORLM_APP_DIR=self.lay.root))

    def run(self, *argv: str) -> tuple[int, str]:
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            code = cli.main(list(argv), ctx=self.ctx())
        return code, out.getvalue()

    def units_name(self, root: str) -> None:
        """Assert that the daemon's unit file runs the tree `root`, where a unit is a file."""
        if not UNIT_FILES:
            print("  (the units are scheduled tasks here and are not registered under "
                  "IGORLM_SKIP_SERVICES=1: tests/test_hostos_install.py checks them)")
            return
        with open(os.path.join(self.home, ".config", "systemd", "user", "igorlm.service"),
                  encoding="utf-8") as f:
            assert root + "/igorlm/server.py" in f.read(), root

    def stop(self) -> None:
        self.srv.stop()
        self.stack.stop()


@contextlib.contextmanager
def scene(**kw):
    with tempfile.TemporaryDirectory() as tmp:
        s = Scene(os.path.realpath(tmp), **kw)    # the spelling an installer registers by
        try:
            yield s
        finally:
            s.stop()


def fr15_migrate_refuses_before_anything_changes():
    with scene() as s:
        code, out = s.run("migrate", "--to-release", "--from", s.checkout, "--channel", "pilot",
                          "--source", "static")
        assert code == 2 and "--yes" in out, (code, out)
        assert not os.path.exists(s.lay.root), "an unconfirmed migration created the app root"
        code, out = s.run("migrate", "--to-git", s.checkout)
        assert code == 2 and "--yes" in out, (code, out)
        not_git = os.path.join(s.tmp, "nothing")
        os.makedirs(not_git)
        code, out = s.run("migrate", "--to-release", "--from", not_git, "--yes")
        assert code == 2 and "not a git checkout" in out, (code, out)


def fr15_a_failed_migration_goes_back_to_the_checkout():
    """The channel's head installs (a first install: the checkout's VERSION does not matter),
    but its real installer refuses to register it (its venv has no mcp): the migration goes back,
    the checkout's own installer re-registers it, and `current` is removed."""
    with scene() as s:
        before = _digest(s.checkout)
        code, out = s.run("migrate", "--to-release", "--from", s.checkout, "--channel", "pilot",
                          "--source", "static", "--yes")
        assert code == 1, out
        assert "pilot offers 0.9.4" in out and "went back to the checkout" in out, out
        assert "no working venv" in out and out.count("\n") < 60, out   # the ✗ line, not a log
        assert layout.current_version(s.lay) is None, "current kept after going back"
        assert os.path.isdir(s.lay.version_dir("0.9.4")), "the downloaded version was removed"
        hooks = rif.settings_hooks(s.home)
        for hook in hooks_of(s.checkout):
            assert hook in hooks, (hook, hooks)
        assert not names(s.lay.root, hooks), hooks
        s.units_name(s.checkout)
        with open(os.path.join(s.config, "release-channel.json")) as f:
            assert json.load(f)["channel"] == "pilot"
        assert _digest(s.checkout) == before, "the checkout's files changed"


def fr15_to_git_from_a_release_install_and_back_again():
    """A registered release install moves to a checkout with the real installers; `current`
    goes, so `migrate --to-release` is not refused as "already a release install" (H2)."""
    with scene() as s:
        current = rif.release_app(s.lay.root, "0.9.9")
        state.save(s.lay.state_file, state.ReleaseState(current="0.9.9"))
        registered = rif.run_installer(os.path.join(current, "install.sh"), s.home, "--refresh",
                                       "--force", IGORLM_APP_DIR=s.lay.root)
        assert registered.returncode == 0, registered.stdout[-2000:]
        code, out = s.run("migrate", "--to-release", "--from", s.checkout, "--yes")
        assert code == 2 and "already a release install" in out, (code, out)
        code, out = s.run("migrate", "--to-git", s.checkout, "--yes")
        assert code == 0, out
        hooks = rif.settings_hooks(s.home)
        assert not names(current, hooks), hooks
        for hook in hooks_of(s.checkout):
            assert hook in hooks, (hook, hooks)
        s.units_name(s.checkout)
        assert layout.current_version(s.lay) is None and os.path.isdir(s.lay.version_dir("0.9.9"))
        code, out = s.run("migrate", "--to-release", "--from", s.checkout, "--channel", "pilot",
                          "--source", "static", "--yes")
        assert "already a release install" not in out and "pilot offers 0.9.4" in out, out


if __name__ == "__main__":
    fx.run([t27_adopt_installs_a_copy_and_points_current_at_it,
            fr5_adopt_keeps_the_built_in_token_owner_only,
            t27_the_adopt_cli_runs_without_the_release_client_dependencies,
            t28_rehome_moves_the_hooks_and_registrations_and_nothing_else,
            fr15_migrate_refuses_before_anything_changes,
            fr15_a_failed_migration_goes_back_to_the_checkout,
            fr15_to_git_from_a_release_install_and_back_again])
