#!/usr/bin/env python3
"""igorlmctl on a release install, and its migrate command (feature_release_updates FR-11,
FR-12, FR-15; Task 3.2).

Pinned:

  * T-22  `igorlmctl` reached through ~/.local/bin/igorlmctl -> <app>/current/bin/igorlmctl
          works on the stable root: `release status` runs the release client of the current
          version and names the app root; `version` prints the release facts only;
  * T-22  `update` dispatches on the install kind: on a release install `--stash` is refused
          (exit 2, nothing runs) and `update --dry-run` asks the channel (the release client's
          check), never git; a tree with both .git and RELEASE.json is refused, naming both;
  * T-22  `rollback` and `release` are for release installs: on a checkout they are refused
          (exit 2) and point at git;
  * T-28  `migrate --to-release` on a checkout needs a confirmation: with no terminal and no
          --yes it is refused (exit 2) and nothing is installed; on a release install it is
          refused (already a release);
  * RT-1  the git path is the existing suite tests/test_igorlmctl_update.py, unchanged.

MOCKING (RULE 5): none. The real igorlmctl (igorlm/ctl.py behind this system's launcher and
the user's link to it, tests/ctl_fixture.py) and the real release client run in scratch
directories; no service is started or stopped.

Run: <venv>/bin/python tests/test_igorlmctl_release.py
"""
import os
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench_fixture as fx  # noqa: E402
import ctl_fixture  # noqa: E402

ROOT = ctl_fixture.ROOT
from igorlm import ctl_link  # noqa: E402


def ctl(script: str, home: str, *args: str, **env: str) -> tuple[int, str]:
    """`igorlmctl args` of the tree, launcher or link `script`, with the scratch `home`."""
    r = subprocess.run(ctl_fixture.argv(script, *args), capture_output=True, text=True,
                       encoding="utf-8", timeout=120, env=ctl_fixture.env(home, **env),
                       stdin=subprocess.DEVNULL, cwd=home)
    return r.returncode, r.stdout + r.stderr


class Release:
    """<app>/current (a real release tree: the whole package, a RELEASE.json and a venv)
    reached through the user's igorlmctl link, ~/.local/bin/igorlmctl -> <app>/current's."""

    def __init__(self, tmp: str) -> None:
        self.home, self.app = os.path.join(tmp, "home"), os.path.join(tmp, "app")
        self.current = ctl_fixture.release_app(self.app, "0.9.9", "igorlm")
        ctl_fixture.venv_link(os.path.join(self.app, "versions", "0.9.9"))
        self.ctl = ctl_fixture.link(self.home, ctl_link.target(self.current))

    def run(self, *args: str) -> tuple[int, str]:
        return ctl(self.ctl, self.home, *args, IGORLM_APP_DIR=self.app,
                   IGORLM_RELEASE_URL="file://" + os.path.join(self.app, "no-channel"),
                   IGORLM_RELEASE_CHANNEL="pilot")


def t22_a_release_install_runs_from_the_stable_root():
    with tempfile.TemporaryDirectory() as tmp:
        rel = Release(tmp)
        code, out = rel.run("release", "status")
        assert code == 0, out
        assert f"app: {rel.app}" in out and "current: 0.9.9" in out, out
        code, out = rel.run("version")
        assert code == 0 and out.startswith("version=0.9.9 kind=release"), out
        assert "commit=" in out and "branch=" not in out, out


def t22_update_on_a_release_install_is_the_release_client():
    with tempfile.TemporaryDirectory() as tmp:
        rel = Release(tmp)
        code, out = rel.run("update", "--stash")
        assert code == 2 and "--stash" in out, (code, out)
        code, out = rel.run("update", "--dry-run")
        assert code in (1, 2), (code, out)
        assert "fetch FAILED" not in out and "not a git checkout" not in out, out
        assert "failed:" in out.lower() or "refused" in out.lower(), out   # check's answer
        # Ambiguous: a release tree that also has .git is refused, naming both.
        os.makedirs(os.path.join(rel.app, "versions", "0.9.9", ".git"))
        code, out = rel.run("update")
        assert code == 2 and ".git" in out and "RELEASE.json" in out, (code, out)


def t22_rollback_and_release_are_refused_on_a_checkout():
    with tempfile.TemporaryDirectory() as tmp:
        work, home = os.path.join(tmp, "IgorLM"), os.path.join(tmp, "home")
        ctl_fixture.deploy(work)
        os.makedirs(os.path.join(work, ".git"))
        for args in (("rollback",), ("release", "status")):
            code, out = ctl(work, home, *args)
            assert code == 2 and "git" in out, (args, code, out)


def t28_migrate_needs_a_confirmation_and_a_checkout():
    with tempfile.TemporaryDirectory() as tmp:
        work, home = os.path.join(tmp, "IgorLM"), os.path.join(tmp, "home")
        app = os.path.join(tmp, "app")
        ctl_fixture.deploy(work, "igorlm")
        os.makedirs(os.path.join(work, ".git"))
        ctl_fixture.venv_link(work)
        code, out = ctl(work, home, "migrate", "--to-release", "--channel", "pilot",
                        IGORLM_APP_DIR=app)
        assert code == 2 and "--yes" in out, (code, out)
        assert not os.path.lexists(os.path.join(app, "current")), "installed without a confirm"
        rel = Release(tmp)
        code, out = rel.run("migrate", "--to-release", "--yes")
        assert code == 2 and "already a release install" in out, (code, out)


if __name__ == "__main__":
    fx.run([t22_a_release_install_runs_from_the_stable_root,
            t22_update_on_a_release_install_is_the_release_client,
            t22_rollback_and_release_are_refused_on_a_checkout,
            t28_migrate_needs_a_confirmation_and_a_checkout])
