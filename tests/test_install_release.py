#!/usr/bin/env python3
"""The installer on a release install (feature_release_updates FR-12, FR-14, NFR-4; Task 3.1).

The installer is igorlm/installer.py, one program for Linux and Windows; every case starts it
as a user or the updater does, through the tree's install.sh (on Windows the install.cmd
beside it; release_install_fixture.installer_argv).

Pinned:

  * T-24  `install.sh --refresh` run through <app>/current (a scratch HOME) registers everything
          on the stable root: both unit files' ExecStart, the report timer units, the
          igorlmctl link, the desktop entry, the install pointer and the four hook commands
          all name <app>/current/..., none names versions/<v>; the venv is not rebuilt, nothing
          is started (no enable, no restart) and the doctrine is never appended by a refresh;
  * T-24  a refresh beside another root's registrations is a collision (exit 2, nothing
          overwritten) unless --force, which takes them over;
  * T-27  (installer half) `install.sh --check` from an extracted release outside the app root
          says it would adopt it into <app>/versions/<v> and run <app>/current/install.sh; a
          release tree inside versions/ that is not current is refused;
  * RT-2  `install.sh --check` from a checkout prints byte-for-byte what the installer of the
          reference commit prints (BASE_COMMIT: the last commit whose install.sh was the whole
          installer, in bash), run from the same path and HOME on the same host. It skips, with
          a message, in a clone that does not hold that commit, and where that installer never
          ran (Windows).

The plan's T-24 asks `--check` to list the registered paths; --check names actions, not paths,
and RT-2 forbids changing its output for checkouts, so T-24 inspects what a real --refresh writes
into the scratch HOME instead (stronger evidence than text). RT-2 compares every byte: a change
of what --check prints that is made on purpose moves the reference to the commit that makes
it, or names its line in CHANGED_ON_PURPOSE.

bug_release_install_fresh_findings Phase B (D2, D4's installer side, FR-16):

  * RT-12..RT-15  step 3's stale-link rule on a real `<app>/current/install.sh --refresh` (and
          --check): a link into an unclaimed IgorLM tree, or a dangling one, is replaced
          without --force and the link text becomes <app>/current/bin/igorlmctl (FR-9); a
          link to another program, or into a tree a pointer or a unit still claims, is a
          collision as before;
  * RT-22 + T-B16a..c  FR-16: step 1 checks the balancer unit's interpreter (/usr/bin/python3,
          IGORLM_BALANCER_PYTHON in tests) is >= 3.11 and a real run refuses otherwise;
  * T-B5  step 5 calls `python3 -m igorlm.backends first-config` (the B/D contract) and no
          longer has the template fallback or its "not reachable … edit before first use" line;
  * RTM-02  steps 4-5 end to end: a REAL install.sh run (not --check) that ends after step 5
          (IGORLM_INSTALL_STOP_AFTER=5, because steps 6-7 enable and restart the real user
          units whatever HOME says), against a real stdlib http.server, with a fake `lms`.
          These cases call Phase D's first-config, so they PASS only once Phase D
          (fix/backends-first-config) is merged: their names end in `_needs_phase_d`.

Where a unit is a scheduled task and not a file (Windows), the cases about unit FILES check
the rest of what a refresh registers (the link, the app entry, the pointer, the hooks) and
say that the units are not checked here: these runs make no call to the service manager
(IGORLM_SKIP_SERVICES=1), and tests/test_hostos_install.py registers real throwaway tasks.

MOCKING (RULE 5): one double. RTM-02's fake `lms` (APPROVED by the user 2026-11-23 20:10, the
plan's "User decisions"): an executable that replays a recorded-shape `lms ls --json` listing
(one local row and one LM Link row), answers `lms ps --json` with no loaded model and records
every other call; a real lms would touch LM Studio and :1234 (NFR-5). Nothing else is a double:
the real installer runs with IGORLM_SKIP_SERVICES=1 and a scratch HOME; its venv is a link to
this suite's real venv (release_install_fixture).

Run: <venv>/bin/python tests/test_install_release.py
"""
import contextlib
import glob
import http.server
import inspect
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
from collections.abc import Callable

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench_fixture as fx  # noqa: E402
import installer_steps  # noqa: E402
import release_install_fixture as rif  # noqa: E402
import standin  # noqa: E402

ROOT = rif.ROOT
from igorlm import ctl_link, installer  # noqa: E402
from igorlm import service_control as sc  # noqa: E402
from igorlm.hostos import WINDOWS  # noqa: E402
from igorlm.hostos import install as hostinstall  # noqa: E402
from igorlm.hostos import launchers  # noqa: E402
from igorlm.hostos import links as hostlinks  # noqa: E402
from igorlm.release import tree as release_tree  # noqa: E402

# RT-2's reference: the last commit whose install.sh was the whole installer, in bash (the
# installer became igorlm/installer.py, one program for Linux and Windows, in the commit
# after it). The output holds temp paths and host facts, so it is compared with a second run
# on the same host, not with a stored text.
BASE_COMMIT = "9abf4599f888"
UNITS = ("igorlm.service", "igorlm-balancer.service", "igorlm-report.service",
         "igorlm-report.timer")
# Whether a unit is a file under the home, which these cases stage and read (module docstring).
UNIT_FILES = sc.unit_path("igorlm.service") is not None
SEP = os.sep
LINK_NAME = launchers.CTL_NAME               # igorlmctl (igorlmctl.cmd on Windows)
LINK_WORD = hostinstall.LINK_WORD            # symlink (launcher on Windows)


@contextlib.contextmanager
def _sandbox():
    """A temp folder for one case, named by its real path. The installer names the tree it
    runs from by its real path, and a temp folder can be spelled another way (a hosted
    Windows runner's is its short name, RUNNER~1): one spelling, so that the paths a case
    builds are the paths the installer prints."""
    with tempfile.TemporaryDirectory() as tmp:
        yield os.path.realpath(tmp)


def _read(path: str) -> str:
    with open(path, encoding="utf-8") as f:
        return f.read()


def _registered_paths(home: str) -> dict[str, str]:
    """Every registration a refresh writes, as text (the unit files where a unit is one)."""
    units = os.path.join(home, ".config", "systemd", "user")
    found = {name: _read(os.path.join(units, name)) for name in UNITS} if UNIT_FILES else {}
    found["link"] = launchers.link_text(ctl_link.link_path(home)) or ""
    entry = launchers.read_entry(launchers.entry_path(home, rif.home_vars(home)))
    found["desktop"] = " ".join([*entry["exec"], entry.get("cwd", "") + SEP,
                                 entry["icon"]]) if entry else ""
    with open(os.path.join(home, ".local", "state", "igorlm", "install.json"),
              encoding="utf-8") as f:
        found["pointer"] = json.load(f)["root"]
    found["hooks"] = "\n".join(rif.settings_hooks(home))
    return found


def _link_current(app: str, version: str) -> None:
    """<app>/current -> versions/<version>, as igorlm/release/layout.py links it."""
    if WINDOWS:
        hostlinks.directory(os.path.join(app, "versions", version), os.path.join(app, "current"))
    else:
        os.symlink(os.path.join("versions", version), os.path.join(app, "current"))


def t24_refresh_through_current_registers_the_stable_root():
    with _sandbox() as tmp:
        home, app = os.path.join(tmp, "home"), os.path.join(tmp, "app")
        os.makedirs(os.path.join(home, ".claude"))
        with open(os.path.join(home, ".claude", "settings.json"), "w") as f:
            f.write("{}\n")                   # Claude Code is used on this host
        current = rif.release_app(app, "0.9.9")
        r = rif.run_installer(os.path.join(current, "install.sh"), home, "--refresh",
                              IGORLM_APP_DIR=app)
        assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-1500:]
        reg = _registered_paths(home)
        for name, text in reg.items():
            assert current in text, (name, text)
            assert SEP + "versions" + SEP not in text, (name, text)
        assert reg["pointer"] == current, reg["pointer"]
        gates = os.path.join(current, "igorlm", "gates")
        registered = [h.argv[-1] for h in installer.claude_config.hook_table(current)]
        assert len(registered) == len(rif.HOOK_GATES) and all(
            script.startswith(gates + SEP) and script in reg["hooks"] for script in registered), \
            (registered, reg["hooks"])
        if UNIT_FILES:
            assert "ExecStart=%s/.venv/bin/python" % current in reg["igorlm.service"]
        else:
            print("  (the units are scheduled tasks here and are not registered under "
                  "IGORLM_SKIP_SERVICES=1: tests/test_hostos_install.py checks them)")
        out = r.stdout
        for never in (".service, enable --now", "confirmed running", "lms ", "LM Studio API",
                      "doctrine installed", "venv ready",
                      # report_timer_enable's own lines: it is never reached by a refresh, so
                      # nothing is enabled or started even without IGORLM_SKIP_SERVICES
                      "the report timer was not enabled", "report timer enabled"):
            assert never not in out, (never, out[-2000:])
        assert not os.path.exists(os.path.join(home, ".claude", "CLAUDE.md")), \
            "a refresh appended the doctrine"
        # A second refresh changes nothing and still exits 0.
        before = _registered_paths(home)
        again = rif.run_installer(os.path.join(current, "install.sh"), home, "--refresh",
                                  IGORLM_APP_DIR=app)
        assert again.returncode == 0, again.stdout[-2000:]
        assert _registered_paths(home) == before


def t24_refresh_beside_another_root_needs_force():
    if not UNIT_FILES:
        raise fx.Skip("the collision staged here is a unit FILE of another root; where a unit "
                      "is a scheduled task tests/test_hostos_install.py stages a real one")
    with _sandbox() as tmp:
        home, app = os.path.join(tmp, "home"), os.path.join(tmp, "app")
        other = os.path.join(tmp, "IgorLM-checkout")
        units = os.path.join(home, ".config", "systemd", "user")
        os.makedirs(units)
        foreign = f"[Service]\nExecStart={other}/.venv/bin/python {other}/igorlm/server.py\n"
        with open(os.path.join(units, "igorlm.service"), "w") as f:
            f.write(foreign)
        current = rif.release_app(app, "0.9.9")
        script = os.path.join(current, "install.sh")
        r = rif.run_installer(script, home, "--refresh", IGORLM_APP_DIR=app)
        assert r.returncode == 2, (r.returncode, r.stdout[-2000:])
        assert _read(os.path.join(units, "igorlm.service")) == foreign, "overwritten"
        r = rif.run_installer(script, home, "--refresh", "--force", IGORLM_APP_DIR=app)
        assert r.returncode == 0, r.stdout[-2000:]
        assert current + "/igorlm/server.py" in _read(os.path.join(units, "igorlm.service"))


def _task_text(unit: str) -> str:
    """What the scheduled task of `unit` runs, as one text ("" when there is no such task)."""
    from igorlm.hostos import services as hostservices
    text, _error = hostservices.definition(unit)
    if text is None:
        return ""
    task = hostservices.parse_task(text)
    return " ".join((task.command, task.arguments, task.cwd))


def t24w_refresh_registers_real_tasks_on_the_stable_root():
    """T-24 where a unit is a scheduled task (Windows): a real `--refresh` through <app>/current
    registers the daemon's and the balancer's tasks naming <app>\\current (never versions\\<v>),
    starts neither, and says "up to date" the second time; a task of another root under the
    same name is a collision (exit 2, left as it was) unless --force, which takes it over.

    The tasks are REAL ones in this user's Task Scheduler, named IgorLM-test-p<pid>-... (never
    IgorLM's own), registered and never started, and deleted in the `finally`."""
    if UNIT_FILES:
        raise fx.Skip("a unit is a file under the home here: t24 above reads the unit files")
    from igorlm.hostos import install as hostinstall
    from igorlm.hostos import services as hostservices
    tag = f"IgorLM-test-p{os.getpid()}-t24w"
    names = {"IGORLM_DAEMON_UNIT": f"{tag}-daemon.service",
             "IGORLM_BALANCER_UNIT": f"{tag}-balancer.service",
             "IGORLM_REPORT_UNIT": f"{tag}-report.timer"}
    daemon, balancer = names["IGORLM_DAEMON_UNIT"], names["IGORLM_BALANCER_UNIT"]
    saved = {k: os.environ.get(k) for k in (*names, "IGORLM_SERVICE_DIR")}
    try:
        with _sandbox() as tmp:
            tmp = os.path.realpath(tmp)
            home, app = os.path.join(tmp, "home"), os.path.join(tmp, "app")
            os.makedirs(home)
            current = rif.release_app(app, "0.9.9")
            script = os.path.join(current, "install.sh")
            asked = dict(names, IGORLM_APP_DIR=app, IGORLM_SKIP_SERVICES="0",
                         IGORLM_REPORT_TIMER="off",
                         IGORLM_SERVICE_DIR=os.path.join(tmp, "services"))
            os.environ.update({k: asked[k] for k in (*names, "IGORLM_SERVICE_DIR")})
            r = rif.run_installer(script, home, "--refresh", **asked)
            assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-1500:]
            for unit in (daemon, balancer):
                text = _task_text(unit)
                assert current + SEP in text, (unit, text)
                assert SEP + "versions" + SEP not in text, (unit, text)
                assert not sc.unit_facts(unit).active, f"a refresh started {unit}"
            assert release_tree.venv_python(current) in _task_text(daemon)
            assert "unit written" in r.stdout and "confirmed running" not in r.stdout, r.stdout
            before = (_task_text(daemon), _task_text(balancer))
            again = rif.run_installer(script, home, "--refresh", **asked)
            assert again.returncode == 0 and "daemon unit up to date" in again.stdout \
                and "balancer unit up to date" in again.stdout, again.stdout[-2000:]
            assert (_task_text(daemon), _task_text(balancer)) == before
            other = os.path.join(tmp, "IgorLM-checkout")
            shutil.copytree(os.path.join(ROOT, "systemd"), os.path.join(other, "systemd"))
            hostinstall.daemon(other)[0].write()          # another root's task, same name
            foreign = _task_text(daemon)
            assert other + SEP in foreign, foreign
            r = rif.run_installer(script, home, "--refresh", **asked)
            assert r.returncode == 2 and "igorlm.service collision" in r.stdout, \
                (r.returncode, r.stdout[-2000:])
            assert _task_text(daemon) == foreign, "another root's task was overwritten"
            r = rif.run_installer(script, home, "--refresh", "--force", **asked)
            assert r.returncode == 0, r.stdout[-2000:]
            assert current + SEP in _task_text(daemon) and other not in _task_text(daemon)
    finally:
        left = [u for u in names.values() if not hostservices.unregister(u).ok]
        for k, v in saved.items():
            os.environ.pop(k, None)
            if v is not None:
                os.environ[k] = v
        assert not left, f"scheduled tasks could not be deleted: {left}"


def t27_check_from_an_extracted_release_says_it_would_adopt_it():
    with _sandbox() as tmp:
        home, app = os.path.join(tmp, "home"), os.path.join(tmp, "app")
        os.makedirs(home)
        extracted = rif.release_tree(os.path.join(tmp, "Downloads", "igorlm-0.9.9"), "0.9.9")
        r = rif.run_installer(os.path.join(extracted, "install.sh"), home, "--check",
                              IGORLM_APP_DIR=app)
        assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-800:]
        into = os.path.join(app, "versions", "0.9.9")
        assert f"would adopt {extracted} into {into}" in r.stdout, r.stdout[:1500]
        assert launchers.script(os.path.join(app, "current", "install.sh")) in r.stdout, \
            r.stdout[:1500]
        assert not os.path.exists(app), "--check created the app root"
        # A version directory that is not current is never installed from.
        stale = rif.release_tree(os.path.join(app, "versions", "0.9.8"), "0.9.8")
        rif.release_tree(os.path.join(app, "versions", "0.9.9"), "0.9.9")
        _link_current(app, "0.9.9")
        r = rif.run_installer(os.path.join(stale, "install.sh"), home, "--check",
                              IGORLM_APP_DIR=app)
        assert r.returncode == 1 and "not the current version" in r.stdout, r.stdout[-1500:]


def t27_a_real_run_adopts_first_and_registers_nothing_when_that_fails():
    """FR-14, the real path: a run from an extracted release adopts it before anything else
    (copy, venv from requirements.lock, import smoke). Here the extracted tree's lock is
    empty, so the new venv lacks the daemon's packages and the adoption fails at its smoke:
    the installer says the folder was not adopted, exits 1, starts no step and registers
    nothing in the home; `current` is never pointed at the half-made version. (The flag is
    --claude-only, so even an adoption that went through would start no service.)"""
    with _sandbox() as tmp:
        tmp = os.path.realpath(tmp)
        home, app = os.path.join(tmp, "home"), os.path.join(tmp, "app")
        os.makedirs(home)
        extracted = os.path.join(tmp, "Downloads", "igorlm-0.9.9")
        rif.copy_runtime(extracted)
        with open(os.path.join(extracted, "RELEASE.json"), "w", encoding="utf-8") as f:
            f.write(rif.release_json("0.9.9"))
        with open(os.path.join(extracted, "requirements.lock"), "w", encoding="utf-8") as f:
            f.write("# empty: nothing from PyPI\n")
        r = subprocess.run([*rif.installer_argv(os.path.join(extracted, "install.sh")),
                            "--claude-only"], capture_output=True, text=True, encoding="utf-8",
                           timeout=600, env=rif.installer_env(home, IGORLM_APP_DIR=app),
                           stdin=subprocess.DEVNULL)
        out = r.stdout + r.stderr
        assert r.returncode == 1, (r.returncode, out[-2500:])
        assert f"first install: adopting {extracted} into {app}" in out, out[:800]
        assert "was not adopted" in out and "nothing is registered" in out, out[-1500:]
        assert "[1/11]" not in out, "a step ran from a release that was not adopted"
        assert not os.path.lexists(os.path.join(app, "current")), "current names a broken version"
        assert os.listdir(home) == [], f"something was registered: {os.listdir(home)}"
        r = rif.run_installer(os.path.join(extracted, "install.sh"), home, "--refresh",
                              IGORLM_APP_DIR=app)
        assert r.returncode == 1 and "this folder is not installed yet" in r.stdout, r.stdout


def t27_adopting_beside_a_running_git_install_is_refused():
    """A host whose install pointer names an existing checkout moves with `igorlmctl migrate
    --to-release`; adopting a zip beside it would register every gate twice."""
    with _sandbox() as tmp:
        home, app = os.path.join(tmp, "home"), os.path.join(tmp, "app")
        checkout = os.path.join(tmp, "IgorLM")
        os.makedirs(checkout)
        state_dir = os.path.join(home, ".local", "state", "igorlm")
        os.makedirs(state_dir)
        with open(os.path.join(state_dir, "install.json"), "w") as f:
            json.dump({"schema": 1, "root": checkout, "contract": 1}, f)
        extracted = rif.release_tree(os.path.join(tmp, "igorlm-0.9.9"), "0.9.9")
        r = rif.run_installer(os.path.join(extracted, "install.sh"), home, "--check",
                              IGORLM_APP_DIR=app)
        assert r.returncode == 1 and "igorlmctl migrate --to-release" in r.stdout, r.stdout
        assert not os.path.exists(app)


def _git(*args: str, cwd: str = ROOT) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=cwd, capture_output=True, timeout=60)


def _check_output(tree: str, home: str) -> str:
    r = rif.run_installer(os.path.join(tree, "install.sh"), home, "--check")
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-800:]
    return r.stdout + "\n--stderr--\n" + r.stderr


def rt2_check_from_a_checkout_is_unchanged():
    """A checkout's `--check` output has not changed since the reference commit: that commit's
    installer (bash) and today's (Python behind the same install.sh), each staged as a
    checkout at the same path with the same empty HOME, print the same bytes. Skipped where
    the commit is not in this clone's history, and where the bash installer never ran."""
    if WINDOWS:
        raise fx.Skip("the reference is the bash installer, which ran on Linux only")
    if _git("cat-file", "-e", BASE_COMMIT + "^{commit}").returncode != 0:
        raise fx.Skip(f"{BASE_COMMIT} is not in this clone's history (a shallow clone, or a "
                      "repository that starts after it)")
    with _sandbox() as tmp:
        home, tree = os.path.join(tmp, "home"), os.path.join(tmp, "IgorLM")
        os.makedirs(home)
        os.makedirs(tree)
        archive = _git("archive", "--format=tar", BASE_COMMIT)
        assert archive.returncode == 0, archive.stderr
        subprocess.run(["tar", "-x", "-C", tree], input=archive.stdout, check=True)
        os.makedirs(os.path.join(tree, ".git"))           # a checkout, as before
        before = _check_output(tree, home)
        shutil.rmtree(tree)
        rif.copy_runtime(tree)
        os.makedirs(os.path.join(tree, ".git"))
        after = _check_output(tree, home)
        assert _compared(after) == _compared(before), \
            _first_difference(_compared(before), _compared(after))


# The --check lines changed on purpose since BASE_COMMIT, one pattern per line; everything else
# must stay byte-identical. One so far: step 6's port-conflict line, printed only on a host where
# something already answers on :1235 (a running IgorLM, as RT-2's scratch HOME holds no balancer
# unit). Its ending said "every tool except describe_image will fail" and now says which calls
# fail; tests/test_install_check.py pins the new wording against the server's call graph.
# Three more since. With the installer's move to Python: jq is no prerequisite any more
# (Python reads LM Studio's listings itself), and when LM Studio is missing the line that says
# so is followed by where to get it and what to run (catalog.install_guidance(), the text
# `igorlmctl setup` shows; the installer never installs LM Studio, so it has to say this
# exactly).
CHANGED_ON_PURPOSE: tuple[re.Pattern[str], ...] = (
    re.compile(r"port conflict: something already answers on :1235"),
    re.compile(r"✓\x1b\[0m jq$"),
    re.compile(r"^      (Download LM Studio from |  curl -fsSL https://lmstudio\.ai/|Then add "
               r"lms to your PATH with:|  ~/\.lmstudio/bin/lms bootstrap|You need to run LM "
               r"Studio at least once)"),
    # the hook table's fifth row (the shell gate for Claude Code's PowerShell tool), which the
    # reference commit's table did not have: one more line in step 10
    re.compile(r"PowerShell gate hook "),
    # The three layers (2026-12-24). A banner opens each, after an empty line (empty lines are
    # not compared: see _compared). LM Studio is asked for in step 1, before anything is
    # changed, where it was step 4's to report: its ✗ line moved up, and a dry run that lacks
    # a hard prerequisite says it goes on anyway.
    re.compile(r"━━ \d of 3 · "),
    re.compile(r"LM Studio \+ lms CLI \(|LM Studio was not found on this machine"),
    re.compile(r"^      (IgorLM runs its models through LM Studio|  \d\. (Download LM Studio|"
               r"Install it \(skip|Run the same command)|  Or the headless engine instead)"),
    re.compile(r"a real run offers to install LM Studio's headless engine"),
    re.compile(r"check: continuing anyway — later steps may report less"),
)


def _compared(text: str) -> str:
    return "\n".join(ln for ln in text.split("\n")
                     if ln.strip() and not any(p.search(ln) for p in CHANGED_ON_PURPOSE))


def _first_difference(a: str, b: str) -> str:
    for i, (x, y) in enumerate(zip(a.splitlines(), b.splitlines())):
        if x != y:
            return f"line {i + 1}:\n  before: {x!r}\n  after:  {y!r}"
    return f"lengths differ: {len(a.splitlines())} vs {len(b.splitlines())} lines"


# ---- Phase B: the stale igorlmctl link (D2: FR-8, FR-9; RT-12..RT-15) --------------------

def _igorlm_tree(path: str) -> str:
    """An old IgorLM checkout: bin/igorlmctl beside igorlm/launch.py. Returns `path`."""
    for rel in ("bin/igorlmctl", "igorlm/launch.py"):
        os.makedirs(os.path.dirname(os.path.join(path, rel)), exist_ok=True)
        shutil.copy2(os.path.join(ROOT, rel), os.path.join(path, rel))
    return path


def _ctl_link(home: str, target: str) -> str:
    """The user's igorlmctl link, naming `target` (a symlink; a launcher script on Windows)."""
    link = ctl_link.link_path(home)
    launchers.link_write(link, target)
    return link


def _link_text(link: str) -> str:
    return launchers.link_text(link) or ""


def _stale_link_setup(tmp: str) -> tuple[str, str, str, str]:
    """(home, app, current, link): a release at <app>/current, and a HOME whose igorlmctl
    link names an old IgorLM checkout that no pointer and no unit claims."""
    home, app = os.path.join(tmp, "home"), os.path.join(tmp, "app")
    old = _igorlm_tree(os.path.join(tmp, "old-checkout"))
    current = rif.release_app(app, "0.9.9")
    return home, app, current, _ctl_link(home, ctl_link.target(old))


def rt12_refresh_replaces_a_stale_link_with_the_current_one() -> None:
    with _sandbox() as tmp:
        home, app, current, link = _stale_link_setup(os.path.realpath(tmp))
        was = _link_text(link)
        script = os.path.join(current, "install.sh")
        r = rif.run_installer(script, home, "--check", IGORLM_APP_DIR=app)
        assert r.returncode == 0, r.stdout[-2000:]
        assert f"would replace the stale link ~/.local/bin/{LINK_NAME}" in r.stdout, \
            r.stdout[-3000:]
        assert _link_text(link) == was, "--check changed the link"
        r = rif.run_installer(script, home, "--refresh", IGORLM_APP_DIR=app)
        assert r.returncode == 0, (r.returncode, r.stdout[-3000:])
        assert _link_text(link) == ctl_link.target(current), _link_text(link)
        assert f"replaced the stale link ~/.local/bin/{LINK_NAME} (was -> {was})" in r.stdout, \
            r.stdout[-3000:]
        assert "collision" not in r.stdout, r.stdout[-3000:]


def rt13_a_link_to_another_program_is_still_a_collision() -> None:
    with _sandbox() as tmp:
        tmp = os.path.realpath(tmp)
        home, app = os.path.join(tmp, "home"), os.path.join(tmp, "app")
        other = ctl_link.target(os.path.join(tmp, "other"))
        os.makedirs(os.path.dirname(other))
        with open(other, "w") as f:
            f.write("#!/bin/sh\n")
        os.chmod(other, 0o755)
        link = _ctl_link(home, other)
        current = rif.release_app(app, "0.9.9")
        r = rif.run_installer(os.path.join(current, "install.sh"), home, "--refresh",
                              IGORLM_APP_DIR=app)
        assert r.returncode == 2, (r.returncode, r.stdout[-2000:])
        assert f"igorlmctl {LINK_WORD} collision" in r.stdout, r.stdout[-2000:]
        assert _link_text(link) == other, "an unrelated program's link was replaced"


def rt14_a_claimed_tree_is_still_a_collision() -> None:
    """EC-10: the link's tree is claimed by a pointer naming another existing tree, or by an
    igorlm.service naming it."""
    for case in ("pointer", "unit"):
        if case == "unit" and not UNIT_FILES:
            print("  (the unit that claims the tree is staged as a unit FILE: not run where a "
                  "unit is a scheduled task)")
            continue
        with _sandbox() as tmp:
            home, app, current, link = _stale_link_setup(os.path.realpath(tmp))
            old = os.path.dirname(os.path.dirname(_link_text(link)))
            if case == "pointer":
                state = os.path.join(home, ".local", "state", "igorlm")
                os.makedirs(state)
                with open(os.path.join(state, "install.json"), "w") as f:
                    json.dump({"schema": 1, "root": old, "contract": 1}, f)
            else:
                units = os.path.join(home, ".config", "systemd", "user")
                os.makedirs(units)
                with open(os.path.join(units, "igorlm.service"), "w") as f:
                    f.write(f"[Service]\nExecStart={old}/.venv/bin/python {old}/igorlm/server.py\n")
            was = _link_text(link)
            r = rif.run_installer(os.path.join(current, "install.sh"), home, "--refresh",
                                  IGORLM_APP_DIR=app)
            assert r.returncode == 2, (case, r.returncode, r.stdout[-2000:])
            assert f"igorlmctl {LINK_WORD} collision" in r.stdout, \
                (case, r.stdout[-2000:])
            assert _link_text(link) == was, (case, "a claimed link was replaced")


def rt15_a_dangling_link_is_replaced() -> None:
    """EC-9: the old checkout was deleted."""
    with _sandbox() as tmp:
        tmp = os.path.realpath(tmp)
        home, app = os.path.join(tmp, "home"), os.path.join(tmp, "app")
        link = _ctl_link(home, ctl_link.target(os.path.join(tmp, "deleted-checkout")))
        current = rif.release_app(app, "0.9.9")
        r = rif.run_installer(os.path.join(current, "install.sh"), home, "--refresh",
                              IGORLM_APP_DIR=app)
        assert r.returncode == 0, (r.returncode, r.stdout[-2000:])
        assert _link_text(link) == ctl_link.target(current)
        assert "replaced the stale link" in r.stdout, r.stdout[-2000:]


# ---- Phase B: FR-16, the balancer unit's interpreter (RT-22) --------------------------------

BALANCER_LINE = "igorlm-balancer.service's interpreter"


def _check_with_balancer_python(interpreter: str) -> str:
    with _sandbox() as tmp:
        home, app = os.path.join(tmp, "home"), os.path.join(tmp, "app")
        os.makedirs(home)
        current = rif.release_app(app, "0.9.9")
        r = rif.run_installer(os.path.join(current, "install.sh"), home, "--check",
                              IGORLM_APP_DIR=app, IGORLM_BALANCER_PYTHON=interpreter)
        assert r.returncode == 0, r.stdout[-2000:]
        step1 = r.stdout[r.stdout.index("[1/11]"):r.stdout.index("[2/11]")]
        return step1


def tb16a_a_new_enough_balancer_python_is_ok() -> None:
    step1 = _check_with_balancer_python(sys.executable)
    want = "%d.%d.%d" % sys.version_info[:3]
    line = [ln for ln in step1.splitlines() if BALANCER_LINE in ln]
    assert line and "✓" in line[0] and want in line[0] and sys.executable in line[0], step1


def tb16b_a_missing_balancer_python_is_named() -> None:
    missing = os.path.join(os.sep, "nonexistent", "igorlm-test", "python3")
    step1 = _check_with_balancer_python(missing)
    line = [ln for ln in step1.splitlines() if missing in ln]
    assert line and "✗" in line[0] and "3.11" in line[0], step1


def tb16c_a_real_run_refuses_without_it() -> None:
    """OD-2 = yes: a real run (here --refresh, the only real run a test may make) stops at
    step 1 when the balancer's interpreter is unusable."""
    with _sandbox() as tmp:
        home, app = os.path.join(tmp, "home"), os.path.join(tmp, "app")
        os.makedirs(home)
        current = rif.release_app(app, "0.9.9")
        r = rif.run_installer(os.path.join(current, "install.sh"), home, "--refresh",
                              IGORLM_APP_DIR=app,
                              IGORLM_BALANCER_PYTHON=os.path.join(os.sep, "nonexistent",
                                                                  "igorlm-test", "python3"))
        assert r.returncode == 1, (r.returncode, r.stdout[-2000:])
        assert "missing hard prerequisites" in r.stdout and "[2/11]" not in r.stdout, r.stdout


def _older_python() -> str | None:
    """A real interpreter older than 3.11 on this host, if there is one."""
    names = [f"python3.{m}" for m in range(10, 5, -1)]
    found = [shutil.which(n) for n in names]
    found += sorted(glob.glob(os.path.expanduser("~/.local/share/uv/python/cpython-3.[6-9]*/bin/python3")))
    found += sorted(glob.glob(os.path.expanduser("~/.local/share/uv/python/cpython-3.10*/bin/python3")))
    found += sorted(glob.glob(os.path.expanduser("~/.pyenv/versions/3.[6-9]*/bin/python3")))
    found += sorted(glob.glob(os.path.expanduser("~/.pyenv/versions/3.10*/bin/python3")))
    for exe in filter(None, found):
        r = subprocess.run([exe, "-c", "import sys; sys.exit(sys.version_info >= (3, 11))"],
                           capture_output=True, timeout=30)
        if r.returncode == 0:
            return exe
    return None


def rt22_an_older_balancer_python_is_refused() -> None:
    old = _older_python()
    if old is None:
        raise fx.Skip("no Python older than 3.11 on this host (RT-22 needs a real one); "
                      "tb16b/tb16c cover the refusal with a missing interpreter")
    step1 = _check_with_balancer_python(old)
    line = [ln for ln in step1.splitlines() if old in ln]
    assert line and "✗" in line[0] and "3.11" in line[0], step1


# ---- Phase B: step 5 through first-config (D4: FR-12, FR-13; T-B5, RTM-02) -----------------

def tb5_step5_calls_first_config_and_has_no_template_fallback() -> None:
    """Static pins on the installer's step 5 (the B/D contract): the first-config call with
    M, N and step 4's local-copy fact, its codes mapped (0 a ✓, 3 a →, anything else a ✗),
    and no template fallback left."""
    step5 = (inspect.getsource(installer.Installer.step_5)
             + inspect.getsource(installer.Installer.first_config))
    for want in ("backends.first_config(config, self.chat_model, context,",
                 "self.chat_local_copy, url=self.lmstudio)", "igorlm.backends first-config",
                 "if code == 0:", "elif code == 3:", "but no file was written"):
        assert want in step5, (want, step5)
    for gone in ("not reachable", "before first use", "backends.example.toml", "probe_local"):
        assert gone not in step5, (gone, step5)


# RTM-02's double (APPROVED 2026-11-23): replays LISTING for `ls --json`, no loaded model for
# `ps --json`, and records every other call (load, server start, get) without acting on it.
FAKE_LMS = """
# RTM-02's fake lms (bug_release_install_fresh_findings, APPROVED 2026-11-23): never LM Studio.
import sys
said = sys.argv[1:]
if said == ["ls", "--json"]:
    with open(%(listing)r, encoding="utf-8") as f:
        sys.stdout.write(f.read())
elif said == ["ps", "--json"]:
    print("[]")
else:
    with open(%(log)r, "a", encoding="utf-8") as f:
        f.write(" ".join(said) + "\\n")
"""
RTM02_MODEL, RTM02_CTX = "rtm02-chat-model", "65536"
LINK_DEVICE = "a1b2c3d4e5f60718293a4b5c6d7e8f90"   # an LM Link device hash (illustrative)


def _lms_row(key: str, device: str | None) -> dict:
    """One `lms ls --json` row, the recorded shape of tests/fixtures/lms_ls_vision.json."""
    return {"type": "llm", "modelKey": key, "format": "gguf", "displayName": key,
            "publisher": "test", "path": f"test/{key}-GGUF/{key}-Q4_K_M.gguf",
            "sizeBytes": 1024, "indexedModelIdentifier": f"test/{key}-GGUF/{key}-Q4_K_M.gguf",
            "deviceIdentifier": device, "paramsString": "4B", "architecture": "qwen3",
            "quantization": {"name": "Q4_K_M", "bits": 4}, "vision": False,
            "trainedForToolUse": True, "maxContextLength": 262144}


class _ModelsHandler(http.server.BaseHTTPRequestHandler):
    """LM Studio's model listings, for step 4's `up` and first-config's answer check."""
    body = json.dumps({"object": "list", "data": [
        {"id": RTM02_MODEL, "object": "model", "type": "llm", "state": "not-loaded"},
        {"id": LINK_DEVICE[:8] + "/" + RTM02_MODEL, "object": "model", "type": "llm",
         "state": "not-loaded"}]}).encode()

    def do_GET(self) -> None:  # noqa: N802 (http.server's name)
        if self.path.rstrip("/") in ("/v1/models", "/api/v0/models"):
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(self.body)))
            self.end_headers()
            self.wfile.write(self.body)
        else:
            self.send_error(404)

    def log_message(self, *args: object) -> None:
        pass


def _closed_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _steps_1_to_5(tmp: str, rows: list[dict], url: str,
                  prepare: Callable[[str], None] | None = None, **more: str
                  ) -> tuple[subprocess.CompletedProcess, str, str]:
    """A REAL install.sh run of <app>/current (not --check: step 5 writes) that ends after step 5.
    `prepare(home)` runs first. Returns (result, the written backends.toml or "", the fake lms's
    call log)."""
    # Without the stop, a real run goes on to steps 6-7, which enable and restart the REAL user
    # units whatever HOME says: never run it then (the red phase fails here, safely).
    assert 'os.environ.get("IGORLM_INSTALL_STOP_AFTER") == "5"' in inspect.getsource(
        installer.Installer.run), "the installer has no stop after step 5"
    # The release tree's .venv links to THIS interpreter's environment: step 2 of a real run
    # would build into it when mcp/uvicorn are missing there. Never let it.
    probe = subprocess.run([sys.executable, "-c", "import mcp, uvicorn"], capture_output=True,
                           timeout=60)
    if probe.returncode != 0:
        raise fx.Skip(f"{sys.prefix} lacks mcp/uvicorn: a real step 2 would install into it "
                      "(run this suite with the IgorLM venv)")
    home, app = os.path.join(tmp, "home"), os.path.join(tmp, "app")
    os.makedirs(home)
    if prepare is not None:
        prepare(home)
    current = rif.release_app(app, "0.9.9")
    listing, log, folder = (os.path.join(tmp, n) for n in ("ls.json", "lms.log", "lms-bin"))
    with open(listing, "w") as f:
        json.dump(rows, f)
    os.makedirs(folder)
    lms = standin.program(folder, "lms", FAKE_LMS % {"listing": listing, "log": log})
    open(log, "w").close()
    env = rif.installer_env(home, IGORLM_APP_DIR=app, IGORLM_LMS=lms,
                            IGORLM_INSTALL_STOP_AFTER="5", IGORLM_INSTALL_LMSTUDIO=url,
                            IGORLM_CHAT_MODEL=RTM02_MODEL, IGORLM_CHAT_CTX=RTM02_CTX, **more)
    r = subprocess.run([*rif.installer_argv(os.path.join(current, "install.sh")),
                        "--skip-models"], capture_output=True, text=True, encoding="utf-8",
                       timeout=300, env=env, stdin=subprocess.DEVNULL)
    assert "[6/11]" not in r.stdout, "the run went past step 5"
    if "[2/11]" in r.stdout:                    # a run that step 1 ended has no step 2
        assert "venv present with deps" in _step(r.stdout, 2), _step(r.stdout, 2)
    config = os.path.join(home, ".config", "igorlm", "backends.toml")
    written = _read(config) if os.path.exists(config) else ""
    return r, written, _read(log)


def _step(out: str, n: int) -> str:
    start = out.index(f"[{n}/11]")
    end = out.find(f"[{n + 1}/11]", start)
    return out[start:] if end < 0 else out[start:end]


def _serve() -> tuple[http.server.HTTPServer, str]:
    server = http.server.HTTPServer(("127.0.0.1", 0), _ModelsHandler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    port = server.server_address[1]
    assert not 1234 <= port <= 1237, port
    return server, f"http://127.0.0.1:{port}"


def rtm02_local_copy_writes_the_chat_model_needs_phase_d() -> None:
    """LM Studio answers and the chat model has a local row (and an LM Link row): step 5 writes
    M and N, says ok, and never says "not reachable" or "before first use"."""
    server, url = _serve()
    try:
        with _sandbox() as tmp:
            rows = [_lms_row(RTM02_MODEL, None), _lms_row(RTM02_MODEL, LINK_DEVICE)]
            r, written, calls = _steps_1_to_5(os.path.realpath(tmp), rows, url)
    finally:
        server.shutdown()
    out = r.stdout
    assert f"load {RTM02_MODEL} --yes --context-length {RTM02_CTX}" in calls, calls
    step5 = _step(out, 5)
    assert r.returncode == 0, (r.returncode, out[-3000:])
    assert RTM02_MODEL in written and RTM02_CTX in written, written
    assert "qwen3.6-35b-a3b" not in written, written
    # The one → line is the step's own "write …" announcement; the outcome is a ✓ naming M.
    arrows = [ln for ln in step5.splitlines() if "→" in ln]
    assert len(arrows) == 1 and "first-config" in arrows[0], step5
    assert any("✓" in ln and RTM02_MODEL in ln for ln in step5.splitlines()), step5
    for never in ("not reachable", "before first use", "edit [engine.local]"):
        assert never not in out, (never, out[-3000:])


def rtm02_lm_link_only_says_the_model_is_not_here_needs_phase_d() -> None:
    """EC-15: the chat model is only on an LM Link peer: the config is still for this machine's
    LM Studio naming M, and the todo says the model is not on this machine yet."""
    server, url = _serve()
    try:
        with _sandbox() as tmp:
            rows = [_lms_row(RTM02_MODEL, LINK_DEVICE)]
            r, written, calls = _steps_1_to_5(os.path.realpath(tmp), rows, url)
    finally:
        server.shutdown()
    out = r.stdout
    assert "load " not in calls, calls
    step5 = _step(out, 5)
    assert RTM02_MODEL in written and url in written, written
    assert "not on this machine yet" in step5 and "LM Link" in step5, step5
    assert "not reachable" not in out, out[-3000:]


def rtm02_unreachable_still_writes_and_says_start_it_needs_phase_d() -> None:
    """Exit 3: LM Studio does not answer, on a machine that was told its engines are
    elsewhere (IGORLM_SKIP_LMSTUDIO=1; without that the run ends in step 1, the case below):
    the same config is written, as a todo, and `lms` is never asked to start a server."""
    with _sandbox() as tmp:
        url = f"http://127.0.0.1:{_closed_port()}"
        rows = [_lms_row(RTM02_MODEL, None)]
        r, written, calls = _steps_1_to_5(os.path.realpath(tmp), rows, url,
                                          IGORLM_SKIP_LMSTUDIO="1")
    step5 = _step(r.stdout, 5)
    assert "server start" not in calls, calls
    assert "LM Studio not asked for" in _step(r.stdout, 1), _step(r.stdout, 1)
    assert RTM02_MODEL in written and RTM02_CTX in written, written
    lines = step5.splitlines()
    outcome = [ln for ln in lines if "→" in ln and "first-config" not in ln]
    assert outcome and not any("✓" in ln or "✗" in ln for ln in lines), step5
    assert "before first use" not in step5, step5


def rtm02_an_lm_studio_that_does_not_start_ends_the_run_before_anything_is_written() -> None:
    """LM Studio's `lms` is there but its server does not answer and does not start (what
    an uninstalled LM Studio leaves behind: ~/.lmstudio and its lms). That is a missing hard
    prerequisite: the run asks `lms server start` once, says what to do, and ends in step 1
    with exit 1: no step 2, no config, nothing in the home. On 2026-12-24 a real install
    went on from here and registered Claude Code with an engine that was not there."""
    with _sandbox() as tmp:
        url = f"http://127.0.0.1:{_closed_port()}"
        rows = [_lms_row(RTM02_MODEL, None)]
        r, written, calls = _steps_1_to_5(os.path.realpath(tmp), rows, url)
        left = sorted(os.listdir(os.path.join(os.path.realpath(tmp), "home")))
    assert r.returncode == 1, (r.returncode, r.stdout[-2000:])
    assert calls.split() == ["server", "start"], calls
    assert "[2/11]" not in r.stdout and written == "", r.stdout[-2000:]
    step1 = r.stdout[r.stdout.index("[1/11]"):]
    assert "✗\x1b[0m LM Studio was not found on this machine" in step1, step1
    assert "1. Download LM Studio: https://lmstudio.ai/download" in step1, step1
    assert "open it once" in step1 and "3. Run the same command again." in step1, step1
    assert "Only what an earlier install left behind is here" in step1, step1
    assert "1. install LM Studio from https://lmstudio.ai/download and open it once" in step1, \
        "the closing lines say what to do, not what failed"
    assert "missing hard prerequisites" in step1, step1
    assert "nothing was installed or changed" in step1, step1
    assert "IgorLM is NOT ready yet" in step1, step1
    assert left == [], left


# LM Studio's "installer" for the cases below: it copies a staged stand-in `lms` to where the
# installer looks for one, or ends with exit 3 and installs nothing. Never LM Studio's own.
FAKE_VENDOR = """
import shutil, sys
staged, target, mode = sys.argv[1:4]
print("VENDOR-INSTALLER ran: " + mode)
if mode == "fails":
    sys.exit(3)
shutil.copytree(staged, target)
"""


def _headless_step_1(tmp: str, url: str, mode: str, **env: str) -> tuple[str, str]:
    """Step 1 of a real run in a throwaway home with no `lms`, LM Studio's installer replaced
    by FAKE_VENDOR in `mode`, and LM Studio's API at `url`. Returns (output, the lms log)."""
    home, staged, bin_dir = (os.path.join(tmp, n) for n in ("home", "staged", "lms-bin"))
    os.makedirs(home)
    os.makedirs(staged)
    listing, log = os.path.join(tmp, "ls.json"), os.path.join(tmp, "lms.log")
    with open(listing, "w") as f:
        json.dump([], f)
    open(log, "w").close()
    name = os.path.basename(standin.program(staged, "lms", FAKE_LMS % {"listing": listing,
                                                                        "log": log}))
    vendor = os.path.join(tmp, "vendor.py")
    with open(vendor, "w", encoding="utf-8") as f:
        f.write(FAKE_VENDOR)
    words = " ".join(f"'{w}'" for w in (sys.executable, vendor, staged, bin_dir, mode))
    rc, out = installer_steps.run(
        ["step_1"], home, env={"IGORLM_LMS": os.path.join(bin_dir, name),
                               "IGORLM_INSTALL_LMSTUDIO": url,
                               "IGORLM_LMSTUDIO_INSTALLER": ("& " if WINDOWS else "") + words,
                               **env})
    assert rc == 0, out[-2000:]
    return out, _read(log)


def headless_yes_installs_lm_studio_with_its_own_installer_and_the_run_goes_on() -> None:
    """LM Studio is not found and the answer is yes (IGORLM_LMSTUDIO_HEADLESS=yes: the same
    path a y at the prompt takes): LM Studio's installer is run in this system's shell, the
    `lms` it leaves is asked to start the server, the server answers, and step 1 passes:
    ✓, no ✗, not stopped. The one command then needs nothing else from the user."""
    server, url = _serve()
    try:
        with _sandbox() as tmp:
            out, calls = _headless_step_1(os.path.realpath(tmp), url, "works",
                                          IGORLM_LMSTUDIO_HEADLESS="yes")
    finally:
        server.shutdown()
    assert "VENDOR-INSTALLER ran: works" in out, out
    assert "installing LM Studio's headless engine with its own installer" in out, out
    assert "LM Studio's installer finished" in out, out
    assert calls.split() == ["server", "start"], calls
    assert "its server answers on " + url in out, out
    assert "STOPPED" not in out and "MISSING=0" in out and "was not found" not in out, out


def headless_no_and_nobody_to_ask_install_nothing_and_say_what_to_do() -> None:
    """=no never runs the installer; =ask with nobody at a terminal (this suite's stdin is
    nothing) does not either, and says why; an installer that fails leaves the run where it
    was. Each ends in step 1 with the steps to install LM Studio, and nothing was run that
    was not asked for."""
    for choice, said in (("no", None), ("ask", "nobody is at a terminal to ask"),
                         ("yes", "ended with exit code")):
        with _sandbox() as tmp:
            out, calls = _headless_step_1(os.path.realpath(tmp), f"http://127.0.0.1:"
                                          f"{_closed_port()}", "fails",
                                          IGORLM_LMSTUDIO_HEADLESS=choice)
        assert ("VENDOR-INSTALLER ran" in out) == (choice == "yes"), (choice, out)
        assert said is None or said in out, (choice, out)
        assert calls == "", (choice, calls)
        assert "STOPPED=1" in out and "LM Studio was not found on this machine" in out, out
        assert "1. Download LM Studio: https://lmstudio.ai/download" in out, (choice, out)


def rtm02_an_error_is_a_failure_and_writes_nothing() -> None:
    """Exit 1 (or a first-config that writes nothing): ✗, "nothing was written", no file, and
    the run exits 1. ~/.config/igorlm is a regular file here, so no config can be written;
    this passes before and after Phase D (before it, the "no file was written" guard fires)."""
    def block_config_dir(home: str) -> None:
        os.makedirs(os.path.join(home, ".config"))
        with open(os.path.join(home, ".config", "igorlm"), "w") as f:
            f.write("not a directory\n")
    server, url = _serve()
    try:
        with _sandbox() as tmp:
            rows = [_lms_row(RTM02_MODEL, None)]
            r, written, _ = _steps_1_to_5(os.path.realpath(tmp), rows, url, block_config_dir)
    finally:
        server.shutdown()
    step5 = _step(r.stdout, 5)
    assert r.returncode == 1, (r.returncode, r.stdout[-2000:])
    assert written == "", written
    assert "✗" in step5 and "nothing was written" in step5, step5
    assert not any("✓" in ln for ln in step5.splitlines()), step5


if __name__ == "__main__":
    fx.run([t24_refresh_through_current_registers_the_stable_root,
            t24_refresh_beside_another_root_needs_force,
            t24w_refresh_registers_real_tasks_on_the_stable_root,
            t27_check_from_an_extracted_release_says_it_would_adopt_it,
            t27_a_real_run_adopts_first_and_registers_nothing_when_that_fails,
            t27_adopting_beside_a_running_git_install_is_refused,
            rt2_check_from_a_checkout_is_unchanged,
            rt12_refresh_replaces_a_stale_link_with_the_current_one,
            rt13_a_link_to_another_program_is_still_a_collision,
            rt14_a_claimed_tree_is_still_a_collision,
            rt15_a_dangling_link_is_replaced,
            tb16a_a_new_enough_balancer_python_is_ok,
            tb16b_a_missing_balancer_python_is_named,
            tb16c_a_real_run_refuses_without_it,
            rt22_an_older_balancer_python_is_refused,
            tb5_step5_calls_first_config_and_has_no_template_fallback,
            rtm02_local_copy_writes_the_chat_model_needs_phase_d,
            rtm02_lm_link_only_says_the_model_is_not_here_needs_phase_d,
            rtm02_unreachable_still_writes_and_says_start_it_needs_phase_d,
            rtm02_an_lm_studio_that_does_not_start_ends_the_run_before_anything_is_written,
            headless_yes_installs_lm_studio_with_its_own_installer_and_the_run_goes_on,
            headless_no_and_nobody_to_ask_install_nothing_and_say_what_to_do,
            rtm02_an_error_is_a_failure_and_writes_nothing])
