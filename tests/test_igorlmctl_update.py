#!/usr/bin/env python3
"""Tests for igorlmctl's deployment subcommands: version / update / contribute.

A deployment IS a git checkout (see .claude/plans/feature_unified_deployment_and_cost),
so these commands are thin wrappers over git plus the idempotent installer. What must be
pinned is the SAFETY behaviour, because these run unattended on hosts that may be mid
experiment: an update must never silently eat local work, a dry run must never mutate,
and contribute must never push a red tree.

Every case runs against a throwaway checkout with its own bare origin and a throwaway HOME
beside it, so the real ~/.claude/CLAUDE.md is never read or written. IGORLM_SKIP_SERVICES=1
keeps systemctl/installer side effects out of the test (the installer is stubbed so we can
still assert it was invoked).

The doubles here are the checkout fixture's stub install.sh and stub run-tests.sh (see
make_checkout), which predate feature_dashboard and stand in for no removed code. The two
stand-ins that bug_update_tray_doctrine and bug_tray_gtk_wayland had approved (TM-1, a stand-in
process; TM-2, a recording `systemctl`) went with the code they tested (feature_dashboard
FR-17); tests/test_tray_removal.py covers what replaced it, with no double.

T-67 (feature_dashboard FR-25) puts the end-to-end restart coverage back: one update runs
outside skip mode under TM-5 (APPROVED by the user 2026-11-18), a recording `systemctl` first on
PATH, so the restart it runs never reaches a real unit.

feature_subagent_briefing's cases (IT-2, IT-3, EC-7) use no double at all: uninstall runs
under IGORLM_SKIP_SERVICES=1 with a PATH of real tools that holds no systemctl and no
claude, so even a broken skip could not reach the real units or the real registration.

bug_update_fetch_failure (RT-1..RT-6, no double): a fetch that fails stops update, update
--dry-run and version --fetch with exit 1 and git's reason; nothing is pulled or installed from
the refs an earlier fetch left. The unreachable origins are a missing path and ssh to port 1 on
loopback (refused at once, nothing leaves the machine, `ssh -F /dev/null` keeps the user's ssh
config out); the partial fetch is a real stale-ref conflict between two local repositories.

Run: python3 tests/test_igorlmctl_update.py
"""
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CTL = os.path.join(ROOT, "bin", "igorlmctl")
DOCTRINE_LIB = os.path.join(ROOT, "lib", "doctrine.sh")
HOOKS_LIB = os.path.join(ROOT, "lib", "hooks.sh")
DOCTRINE_SRC = os.path.join(ROOT, "docs", "claude-instructions.md")
GIT_ENV = {**os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@e",
           "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@e",
           "IGORLM_SKIP_SERVICES": "1"}
# Hard-coded on purpose (see tests/test_install_check.py): installed hosts carry this text.
BEGIN = "<!-- IGORLM:BEGIN (managed by install.sh — do not hand-edit between these markers) -->"
END = "<!-- IGORLM:END -->"
UNMARKED = "# Mine\n\n## Prefer Igorlm for token-heavy work\n\nA hand-pasted doctrine body.\n"
# What lib/doctrine.sh and lib/hooks.sh run: igorlm/claude_config.py (the one implementation of
# the doctrine's classification and of the settings.json hook edits) and the host layer it
# imports. Every fake checkout that carries the two libs carries these with them.
CLAUDE_CONFIG_MODULES = ("__init__.py", "claude_config.py",
                         os.path.join("hostos", "__init__.py"), os.path.join("hostos", "files.py"),
                         # how a hook is started and registered, and the host layer's part of it
                         os.path.join("gates", "launch.py"), os.path.join("hostos", "shell.py"))
# igorlm/integration.py and what it imports: enough to read the wiring mode in a fake checkout.
INTEGRATION_MODULES = ("__init__.py", "integration.py", "setting.py", "briefing_log.py",
                       "statefile.py", "version.py",
                       # the host layer briefing_log and statefile lock and write through
                       os.path.join("hostos", "__init__.py"), os.path.join("hostos", "files.py"),
                       os.path.join("hostos", "locks.py"),
                       # integration.REPO is release.layout's stable root (feature_release_updates)
                       "release/__init__.py", "release/layout.py", "release/state.py",
                       "release/tree.py", "release/atomic.py")


def git(cwd, *args, check=True):
    return subprocess.run(["git", *args], cwd=cwd, env=GIT_ENV, check=check,
                          capture_output=True, text=True).stdout.strip()


def home_of(work):
    """The throwaway HOME every ctl() run in `work` gets."""
    return os.path.join(os.path.dirname(work), "home")


def ctl_run(work, *args, env=None):
    """Run the deployed copy of igorlmctl inside `work`, with HOME = home_of(work), and
    return the CompletedProcess (stdout and stderr apart).
    `env` overrides the environment; a None value unsets that variable."""
    e = {**GIT_ENV, "HOME": home_of(work)}
    for k, v in (env or {}).items():
        if v is None:
            e.pop(k, None)
        else:
            e[k] = v
    os.makedirs(e["HOME"], exist_ok=True)
    return subprocess.run([os.path.join(work, "bin", "igorlmctl"), *args], cwd=work,
                          env=e, capture_output=True, text=True, timeout=120)


def ctl(work, *args, env=None):
    """ctl_run() as (exit code, stdout + stderr)."""
    r = ctl_run(work, *args, env=env)
    return r.returncode, r.stdout + r.stderr


def make_checkout(tmp, tests_exit=0, name="work", installer_says="", integration=False):
    """A fake deployment: bin/igorlmctl, lib/doctrine.sh + lib/hooks.sh with the module they
    run (CLAUDE_CONFIG_MODULES) + docs/claude-instructions.md (what update's doctrine check
    reads), a stub installer that records its invocation, a stub
    run-tests.sh with a chosen exit code, and a bare origin it tracks. `installer_says` is extra text the stub
    installer prints (what a real one would show). `integration` also deploys the real
    igorlm/integration.py and the modules it imports, so the Claude Code wiring mode
    (feature_claude_code_plugin FR-5) can be read; without them igorlmctl reads `settings`."""
    work, origin = os.path.join(tmp, name), os.path.join(tmp, "origin.git")
    os.makedirs(os.path.join(work, "bin"))
    shutil.copy2(CTL, os.path.join(work, "bin", "igorlmctl"))
    os.makedirs(os.path.join(work, "lib"))
    for lib in (DOCTRINE_LIB, HOOKS_LIB):     # absent before their fix: igorlmctl must cope
        if os.path.exists(lib):
            shutil.copy2(lib, os.path.join(work, "lib", os.path.basename(lib)))
    os.makedirs(os.path.join(work, "docs"))
    shutil.copy2(DOCTRINE_SRC, os.path.join(work, "docs", "claude-instructions.md"))
    os.makedirs(os.path.join(work, "igorlm"))
    modules = CLAUDE_CONFIG_MODULES + (INTEGRATION_MODULES if integration else ())
    for mod in dict.fromkeys(modules):
        os.makedirs(os.path.dirname(os.path.join(work, "igorlm", mod)), exist_ok=True)
        shutil.copy2(os.path.join(ROOT, "igorlm", mod), os.path.join(work, "igorlm", mod))
    with open(os.path.join(work, ".gitignore"), "w") as f:
        f.write("__pycache__/\n")       # as the real checkout's: the libs' module compiles
    with open(os.path.join(work, "install.sh"), "w") as f:
        f.write('#!/usr/bin/env bash\necho "stub-installer ran $*" >> "$(dirname "$0")/installer.log"\n'
                + (f"cat <<'SAYS'\n{installer_says}SAYS\n" if installer_says else ""))
    with open(os.path.join(work, "run-tests.sh"), "w") as f:
        f.write(f'#!/usr/bin/env bash\necho "stub tests"\nexit {tests_exit}\n')
    for n in ("install.sh", "run-tests.sh"):
        os.chmod(os.path.join(work, n), 0o755)
    with open(os.path.join(work, "tracked.txt"), "w") as f:
        f.write("v1\n")
    subprocess.run(["git", "init", "-q", "--bare", "-b", "main", origin], check=True,
                   capture_output=True)
    git(work, "init", "-q", "-b", "main")
    git(work, "add", "-A")
    git(work, "commit", "-qm", "base")
    git(work, "remote", "add", "origin", origin)
    git(work, "push", "-q", "-u", "origin", "main")
    return work, origin


def advance_origin(tmp, origin, subject="upstream change"):
    """Put one new commit on origin/main, from a separate clone."""
    other = os.path.join(tmp, "other")
    subprocess.run(["git", "clone", "-q", "-b", "main", origin, other], check=True,
                   capture_output=True)
    with open(os.path.join(other, "tracked.txt"), "a") as f:
        f.write("upstream\n")
    git(other, "add", "-A")
    git(other, "commit", "-qm", subject)
    git(other, "push", "-q", "origin", "main")


# ---- version ---------------------------------------------------------------------

def version_reports_commit_branch_and_clean_tree():
    with tempfile.TemporaryDirectory() as tmp:
        work, _ = make_checkout(tmp)
        rc, out = ctl(work, "version")
        assert rc == 0, out
        assert f"commit={git(work, 'rev-parse', '--short', 'HEAD')}" in out, out
        assert "branch=main" in out, out
        assert "dirty=no" in out, out


def version_reports_dirty_and_behind():
    with tempfile.TemporaryDirectory() as tmp:
        work, origin = make_checkout(tmp)
        advance_origin(tmp, origin)
        with open(os.path.join(work, "tracked.txt"), "a") as f:
            f.write("local edit\n")
        # Offline: dirty is local knowledge, but "behind" cannot be known without a fetch —
        # status must stay fast and network-free, so staleness here is the design.
        rc, out = ctl(work, "version")
        assert rc == 0, out
        assert "dirty=yes" in out, out
        assert "behind=0" in out, f"offline version must report the LAST-FETCHED state:\n{out}"
        # --fetch asks origin and tells the truth.
        rc, out = ctl(work, "version", "--fetch")
        assert rc == 0, out
        assert "dirty=yes" in out and "behind=1" in out, out


def deploy_version_module(work):
    """Give a fake deployment the real igorlm/version.py (feature_release_updates FR-1)."""
    shutil.copy2(os.path.join(ROOT, "igorlm", "version.py"),
                 os.path.join(work, "igorlm", "version.py"))


def version_prints_the_version_facts_first_then_the_git_line():
    """FR-1 / Task 1.1: `version` leads with version.py's facts, then today's git line."""
    with tempfile.TemporaryDirectory() as tmp:
        work, _ = make_checkout(tmp)
        deploy_version_module(work)
        with open(os.path.join(work, "igorlm", "VERSION"), "w") as f:
            f.write("0.9.3\n")
        git(work, "add", "-A")
        git(work, "commit", "-qm", "version")
        head = git(work, "rev-parse", "HEAD")
        rc, out = ctl(work, "version")
        assert rc == 0, out
        lines = out.splitlines()
        assert lines[0] == f"version=0.9.3+g{head[:7]} kind=git channel=-", out
        assert f"commit={git(work, 'rev-parse', '--short', 'HEAD')}" in lines[1], out


def version_on_a_release_tree_prints_its_facts_and_exits_0():
    """A release tree has no .git: `version` says what it is instead of "not a git checkout"."""
    with tempfile.TemporaryDirectory() as tmp:
        work = os.path.join(tmp, "rel")
        os.makedirs(os.path.join(work, "bin"))
        os.makedirs(os.path.join(work, "igorlm"))
        shutil.copy2(CTL, os.path.join(work, "bin", "igorlmctl"))
        deploy_version_module(work)
        sha = "0123456789abcdef0123456789abcdef01234567"
        with open(os.path.join(work, "RELEASE.json"), "w") as f:
            json.dump({"version": "0.9.4", "commit": sha, "channel": "pilot"}, f)
        rc, out = ctl(work, "version")
        assert rc == 0, out
        assert out.splitlines()[0] == f"version=0.9.4 kind=release commit={sha} channel=pilot", out
        assert "not a git checkout" not in out, out


# ---- update ----------------------------------------------------------------------

def update_refuses_a_dirty_tree_without_stash():
    with tempfile.TemporaryDirectory() as tmp:
        work, origin = make_checkout(tmp)
        advance_origin(tmp, origin)
        head = git(work, "rev-parse", "HEAD")
        with open(os.path.join(work, "tracked.txt"), "a") as f:
            f.write("precious experiment\n")
        rc, out = ctl(work, "update")
        assert rc != 0, f"must refuse, got 0:\n{out}"
        assert "--stash" in out, out
        assert git(work, "rev-parse", "HEAD") == head, "HEAD must not move on refusal"
        assert "precious experiment" in open(os.path.join(work, "tracked.txt")).read()
        assert git(work, "stash", "list") == "", "must not stash behind the operator's back"


def advance_origin_adding(tmp, origin, path, subject="upstream adds a file"):
    """Put one new commit on origin/main that creates `path`, from a separate clone."""
    other = os.path.join(tmp, "other-" + path.replace("/", "_"))
    subprocess.run(["git", "clone", "-q", "-b", "main", origin, other], check=True,
                   capture_output=True)
    os.makedirs(os.path.dirname(os.path.join(other, path)), exist_ok=True)
    with open(os.path.join(other, path), "w") as f:
        f.write("from upstream\n")
    git(other, "add", "-A")
    git(other, "commit", "-qm", subject)
    git(other, "push", "-q", "origin", "main")


def refused_files(out):
    """The changed files the Update route shows for this output (update_job.parse_refusal)."""
    sys.path.insert(0, ROOT)
    from igorlm import update_job
    return update_job.parse_refusal(out)[1]


def update_leaves_an_unrelated_untracked_file_alone():
    # The laptop, 2026-11-19: one untracked log file blocked the update. A pull cannot
    # clobber an untracked file unless an incoming commit creates that same path.
    with tempfile.TemporaryDirectory() as tmp:
        work, origin = make_checkout(tmp)
        advance_origin(tmp, origin)
        with open(os.path.join(work, "testing_log.txt"), "w") as f:
            f.write("my notes\n")
        rc, out = ctl(work, "update")
        assert rc == 0, out
        assert "REFUSING" not in out, out
        assert git(work, "rev-parse", "HEAD") == git(work, "rev-parse", "origin/main"), out
        assert "left alone" in out and "?? testing_log.txt" in out, out
        assert open(os.path.join(work, "testing_log.txt")).read() == "my notes\n"
        assert git(work, "stash", "list") == "", "nothing needed setting aside"
        assert refused_files(out) == [], out


def update_refuses_an_untracked_file_an_incoming_commit_creates():
    with tempfile.TemporaryDirectory() as tmp:
        work, origin = make_checkout(tmp)
        advance_origin_adding(tmp, origin, "newfile.txt")
        advance_origin_adding(tmp, origin, "notes")          # a file where we have a directory
        advance_origin_adding(tmp, origin, "notes2/x.txt")   # a directory where we have a file
        head = git(work, "rev-parse", "HEAD")
        for path in ("newfile.txt", "notes/mine.txt", "notes2", "testing_log.txt"):
            os.makedirs(os.path.dirname(os.path.join(work, path)), exist_ok=True)
            with open(os.path.join(work, path), "w") as f:
                f.write("mine\n")
        rc, out = ctl(work, "update")
        assert rc == 2, f"must refuse:\n{out}"
        assert "REFUSING: you have local changes that a pull could clobber:" in out, out
        assert sorted(refused_files(out)) == ["newfile.txt", "notes/mine.txt", "notes2"], out
        assert "left alone" in out and "?? testing_log.txt" in out, "the unrelated one is named"
        assert git(work, "rev-parse", "HEAD") == head, "HEAD must not move on refusal"
        assert open(os.path.join(work, "newfile.txt")).read() == "mine\n"


def update_caps_a_long_left_alone_list():
    with tempfile.TemporaryDirectory() as tmp:
        work, origin = make_checkout(tmp)
        advance_origin(tmp, origin)
        os.makedirs(os.path.join(work, "out"))
        for i in range(30):
            with open(os.path.join(work, "out", f"f{i:02}.log"), "w") as f:
                f.write("x\n")
        rc, out = ctl(work, "update")
        assert rc == 0, out
        listed = [line for line in out.splitlines() if line.startswith("    ?? out/")]
        assert len(listed) == 20, out
        assert "    ... and 10 more" in out, out


def update_with_stash_says_the_untracked_files_are_set_aside_too():
    with tempfile.TemporaryDirectory() as tmp:
        work, origin = make_checkout(tmp)
        advance_origin_adding(tmp, origin, "unrelated.txt")
        with open(os.path.join(work, "tracked.txt"), "a") as f:
            f.write("local edit\n")
        with open(os.path.join(work, "testing_log.txt"), "w") as f:
            f.write("my notes\n")
        rc, out = ctl(work, "update", "--stash")
        assert rc == 0, out
        assert "left alone" not in out, "they are stashed with the rest, not left alone"
        assert "untracked files included" in out, out
        assert open(os.path.join(work, "testing_log.txt")).read() == "my notes\n"
        assert "local edit" in open(os.path.join(work, "tracked.txt")).read()


def update_dry_run_warns_with_a_long_change_list():
    # The gate's L1: `| grep -q` under pipefail lost the warning once awk had more than a pipe
    # buffer left to write (SIGPIPE). 3000 untracked names is well over 64 KB of lines.
    with tempfile.TemporaryDirectory() as tmp:
        work, origin = make_checkout(tmp)
        advance_origin(tmp, origin)
        with open(os.path.join(work, "tracked.txt"), "a") as f:
            f.write("local edit\n")
        os.makedirs(os.path.join(work, "out"))
        for i in range(3000):
            open(os.path.join(work, "out", f"a-rather-long-generated-output-name-{i:05}.log"),
                 "w").close()
        rc, out = ctl(work, "update", "--dry-run")
        assert rc == 0, out
        assert "the real run would REFUSE without --stash" in out, out


def update_refuses_modified_staged_or_deleted_tracked_files():
    for change in ("modified", "staged", "deleted"):
        with tempfile.TemporaryDirectory() as tmp:
            work, origin = make_checkout(tmp)
            advance_origin_adding(tmp, origin, "unrelated.txt")
            target = os.path.join(work, "tracked.txt")
            if change == "deleted":
                os.remove(target)
            else:
                with open(target, "a") as f:
                    f.write("local edit\n")
                if change == "staged":
                    git(work, "add", "tracked.txt")
            head = git(work, "rev-parse", "HEAD")
            rc, out = ctl(work, "update")
            assert rc == 2, (change, out)
            assert refused_files(out) == ["tracked.txt"], (change, out)
            assert git(work, "rev-parse", "HEAD") == head, (change, out)


def update_dry_run_changes_nothing():
    with tempfile.TemporaryDirectory() as tmp:
        work, origin = make_checkout(tmp)
        advance_origin(tmp, origin, subject="a very distinctive upstream subject")
        head = git(work, "rev-parse", "HEAD")
        rc, out = ctl(work, "update", "--dry-run")
        assert rc == 0, out
        assert "a very distinctive upstream subject" in out, f"must show what is incoming:\n{out}"
        assert git(work, "rev-parse", "HEAD") == head, "dry run must not move HEAD"
        assert not os.path.exists(os.path.join(work, "installer.log")), "dry run must not install"


def update_fast_forwards_and_runs_the_installer():
    with tempfile.TemporaryDirectory() as tmp:
        work, origin = make_checkout(tmp)
        advance_origin(tmp, origin)
        rc, out = ctl(work, "update")
        assert rc == 0, out
        assert git(work, "rev-parse", "HEAD") == git(work, "rev-parse", "origin/main"), out
        log = os.path.join(work, "installer.log")
        assert os.path.exists(log), f"installer must run after a successful pull:\n{out}"
        assert "stub-installer ran" in open(log).read()


def update_already_current_is_a_no_op_that_says_so():
    with tempfile.TemporaryDirectory() as tmp:
        work, _ = make_checkout(tmp)
        rc, out = ctl(work, "update")
        assert rc == 0, out
        assert "already" in out.lower(), out
        assert not os.path.exists(os.path.join(work, "installer.log")), \
            "nothing to pull means nothing to reinstall"


def update_stash_preserves_local_edits():
    with tempfile.TemporaryDirectory() as tmp:
        work, origin = make_checkout(tmp)
        advance_origin(tmp, origin)
        with open(os.path.join(work, "local_only.txt"), "w") as f:
            f.write("experiment\n")
        rc, out = ctl(work, "update", "--stash")
        assert rc == 0, out
        assert git(work, "rev-parse", "HEAD") == git(work, "rev-parse", "origin/main"), out
        assert os.path.exists(os.path.join(work, "local_only.txt")), \
            f"--stash must put the experiment back:\n{out}"


# ---- contribute ------------------------------------------------------------------

def contribute_refuses_to_push_when_tests_fail():
    with tempfile.TemporaryDirectory() as tmp:
        work, origin = make_checkout(tmp, tests_exit=1)
        head = git(work, "rev-parse", "HEAD")
        with open(os.path.join(work, "tracked.txt"), "a") as f:
            f.write("half-finished\n")
        rc, out = ctl(work, "contribute", "-m", "wip", "-b", "exp/one")
        assert rc != 0, f"a red suite must block the push:\n{out}"
        assert git(work, "rev-parse", "HEAD") == head, "nothing may be committed on red"
        branches = subprocess.run(["git", "branch", "-a"], cwd=origin, capture_output=True,
                                  text=True).stdout
        assert "exp/one" not in branches, f"origin must not gain the branch:\n{branches}"


def contribute_commits_and_pushes_when_tests_pass():
    with tempfile.TemporaryDirectory() as tmp:
        work, origin = make_checkout(tmp, tests_exit=0)
        with open(os.path.join(work, "tracked.txt"), "a") as f:
            f.write("a good change\n")
        rc, out = ctl(work, "contribute", "-m", "feat: a good change", "-b", "exp/good")
        assert rc == 0, out
        pushed = subprocess.run(["git", "log", "--oneline", "-1", "exp/good"], cwd=origin,
                                capture_output=True, text=True).stdout
        assert "a good change" in pushed, f"origin/exp/good must carry the commit:\n{pushed}\n{out}"


def contribute_with_nothing_to_send_says_so():
    with tempfile.TemporaryDirectory() as tmp:
        work, _ = make_checkout(tmp)
        rc, out = ctl(work, "contribute", "-m", "nothing")
        assert "nothing" in out.lower() or "clean" in out.lower(), out


# ---- update and the units (the update half of bug_update_tray_doctrine) -----------

def ctl_body(name):
    """bin/igorlmctl's `name() ...` source, closing brace included: its one line when it
    closes there, else up to the first `}` at column 0."""
    with open(CTL) as f:
        text = f.read()
    start = text.index(f"\n{name}()") + 1
    first = text[start:text.index("\n", start)]
    return first if first.rstrip().endswith("}") else text[start:text.index("\n}", start) + 2]


def update_restarts_only_the_units_statically():
    """T-4 (FR-1), static, after feature_dashboard FR-17: do_update's non-skip branch restarts
    the units and nothing else; a legacy tray is the installer's to stop (lib/legacy_tray.sh)."""
    text = open(CTL).read()
    body = text[text.index("do_update() {"):text.index("\ndo_contribute()")]
    branch = body[body.index('IGORLM_SKIP_SERVICES:-0}" = 1'):]
    non_skip = branch[branch.index("\n    else\n"):branch.index("\n    fi\n")]
    assert "systemctl --user restart" in non_skip, non_skip
    calls = re.findall(r"\b(?:tray_\w+|do_tray)\b", body)
    assert not calls, f"do_update still calls the tray code: {calls}"


# TM-5's fake systemctl for T-67 (feature_dashboard FR-25): it records its argv and answers 0,
# and never runs the real systemctl. Approved by the user 2026-11-18 (the plan's Phase 6
# addendum): "a fake `systemctl` executable first on PATH, recording its argv".
FAKE_SYSTEMCTL_SOURCE = r'''#!{python}
import json, os, sys
with open(os.environ["FAKE_SYSTEMCTL_LOG"], "a") as f:
    f.write(json.dumps(sys.argv[1:]) + "\n")
'''


def t67_update_restarts_the_units_outside_skip_mode():
    """T-67 (FR-25), end to end: with IGORLM_SKIP_SERVICES unset, `igorlmctl update` runs
    `systemctl --user restart <balancer unit> <daemon unit>` once, after the installer. It
    replaces the end-to-end coverage FR-17 removed. TM-5, APPROVED 2026-11-18: the
    `systemctl` PATH resolves is a recording fake; the test checks so before update runs. The
    fake checkout has no .venv, so the doctor step after the restart finds no interpreter and
    runs nothing."""
    with tempfile.TemporaryDirectory() as tmp:
        work, origin = make_checkout(tmp)
        advance_origin(tmp, origin)
        fake_bin, log = os.path.join(tmp, "fake-bin"), os.path.join(tmp, "systemctl.log")
        os.makedirs(fake_bin)
        fake = os.path.join(fake_bin, "systemctl")
        with open(fake, "w") as f:
            f.write(FAKE_SYSTEMCTL_SOURCE.format(python=sys.executable))
        os.chmod(fake, 0o755)
        path = fake_bin + os.pathsep + os.environ.get("PATH", "")
        assert shutil.which("systemctl", path=path) == fake, shutil.which("systemctl", path=path)
        assert not os.path.exists(os.path.join(work, ".venv")), "no doctor can run here"
        rc, out = ctl(work, "update", env={"IGORLM_SKIP_SERVICES": None, "PATH": path,
                                           "FAKE_SYSTEMCTL_LOG": log})
        assert rc == 0, out
        assert "restarting units" in out and "not restarting units" not in out, out
        with open(log) as f:
            argvs = [json.loads(line) for line in f if line.strip()]
        assert argvs == [["--user", "restart", "igorlm-balancer.service",
                          "igorlm.service"]], argvs
        with open(os.path.join(work, "installer.log")) as f:
            assert "stub-installer ran" in f.read(), "the restart follows the installer"
        assert git(work, "rev-parse", "HEAD") == git(work, "rev-parse", "origin/main"), out


# ---- doctrine warning (bug_update_tray_doctrine: FR-8) -----------------------------

def write_claude_md(work, text):
    path = os.path.join(home_of(work), ".claude", "CLAUDE.md")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(text)


def current_block():
    with open(DOCTRINE_SRC) as f:
        return BEGIN + "\n" + f.read() + END + "\n"


def doctrine_lines(out):
    """update's doctrine warnings: the lines that point the operator at `igorlmctl install`."""
    return [ln for ln in out.splitlines() if "igorlmctl install" in ln]


def update_warns_once_about_an_unmanaged_doctrine():
    """RT-2 (FR-8): an unmarked doctrine gets exactly one warning on the pulled path, and a
    duplicate (managed block plus an unmarked copy) one on the already-current path."""
    with tempfile.TemporaryDirectory() as tmp:
        work, origin = make_checkout(tmp)
        advance_origin(tmp, origin)
        write_claude_md(work, UNMARKED)
        rc, out = ctl(work, "update")
        assert rc == 0, out
        lines = doctrine_lines(out)
        assert len(lines) == 1 and "unmanaged" in lines[0], f"want one unmanaged line:\n{out}"
        write_claude_md(work, UNMARKED + "\n" + current_block())
        rc, out = ctl(work, "update")
        assert rc == 0 and "already current" in out, out
        lines = doctrine_lines(out)
        assert len(lines) == 1 and "duplicate" in lines[0], f"want one duplicate line:\n{out}"


def update_warns_once_about_a_stale_doctrine_on_both_paths():
    """RT-3 (FR-8): a managed block wrapping older text is stale, on the pulled path and on
    the already-current path."""
    with tempfile.TemporaryDirectory() as tmp:
        work, origin = make_checkout(tmp)
        advance_origin(tmp, origin)
        write_claude_md(work, BEGIN + "\n## Prefer IgorLM for token-heavy work\n\nolder text\n" + END + "\n")
        for path in ("pulled", "already current"):
            rc, out = ctl(work, "update")
            assert rc == 0, out
            lines = doctrine_lines(out)
            assert len(lines) == 1 and "stale" in lines[0], f"{path}: want one stale line:\n{out}"
        assert "already current" in out, out


def update_refreshes_only_a_stale_managed_doctrine():
    """RT-4 (2026-10-15, the user ran update after a doctrine change and still had to run
    `igorlmctl install`): on the pulled path, a stale MANAGED block makes update run the
    installer WITHOUT --no-doctrine, so its step 11 rewrites just that block after a backup.
    Every other state (no CLAUDE.md, a current block, an unmarked copy, a duplicate) keeps
    exactly --no-doctrine: an update never appends a copy (the #13 duplicate)."""
    stale = BEGIN + "\n## Prefer IgorLM for token-heavy work\n\nolder text\n" + END + "\n"
    no_end = ("# Mine\n\n" + BEGIN + "\n## Prefer IgorLM for token-heavy work\n\nolder text\n"
              "\n## After\nuser text\n")         # BEGIN, no END: a refresh would drop "## After"
    cases = [("managed-stale", stale, ""),
             ("absent", None, "--no-doctrine"),
             ("none", "# Mine\n\nnothing here\n", "--no-doctrine"),
             ("managed-current", current_block(), "--no-doctrine"),
             ("unmanaged", UNMARKED, "--no-doctrine"),
             ("duplicate, current block", UNMARKED + "\n" + current_block(), "--no-doctrine"),
             ("duplicate, stale block", UNMARKED + "\n" + stale, "--no-doctrine"),
             ("BEGIN without END", no_end, "--no-doctrine")]
    for name, text, want in cases:
        with tempfile.TemporaryDirectory() as tmp:
            work, origin = make_checkout(tmp)
            advance_origin(tmp, origin)
            if text is not None:
                write_claude_md(work, text)
            rc, out = ctl(work, "update")
            assert rc == 0, out
            with open(os.path.join(work, "installer.log")) as f:
                ran = f.read()
            assert ran == f"stub-installer ran {want}\n", \
                f"{name}: installer got {ran!r}, want {want!r}\n{out}"


def update_is_silent_about_a_current_or_missing_doctrine():
    """T-1 (FR-8 false-positive guard): a current managed block, and no CLAUDE.md at all,
    produce no doctrine line on either path."""
    for text in (current_block(), None):
        with tempfile.TemporaryDirectory() as tmp:
            work, origin = make_checkout(tmp)
            advance_origin(tmp, origin)
            if text is not None:
                write_claude_md(work, text)
            for _ in range(2):                # pulled, then already current
                rc, out = ctl(work, "update")
                assert rc == 0, out
                assert doctrine_lines(out) == [], f"no doctrine line expected:\n{out}"


# ---- subagent briefing hook (feature_subagent_briefing: FR-6, FR-7) ------------------

def update_passes_only_no_doctrine_so_the_briefing_hook_deploys():
    """IT-2 (FR-6): update runs the installer with exactly --no-doctrine. --no-hook is the
    only opt-out of step 10, so the SubagentStart hook deploys with no change to the update
    path; tests/test_install_check.py IT-1 shows `--check --no-doctrine` would register it."""
    with tempfile.TemporaryDirectory() as tmp:
        work, origin = make_checkout(tmp)
        advance_origin(tmp, origin)
        rc, out = ctl(work, "update")
        assert rc == 0, out
        with open(os.path.join(work, "installer.log")) as f:
            assert f.read() == "stub-installer ran --no-doctrine\n"


# Real tools only, by symlink: everything `igorlmctl uninstall` runs under
# IGORLM_SKIP_SERVICES=1, and deliberately no systemctl, no claude and no jq (nothing in
# uninstall needs jq any more).
SAFE_TOOLS = ("dirname", "readlink", "mktemp", "rm", "mkdir", "cp", "mv", "date", "basename",
              "cat")


def safe_path(tmp, python3=True):
    """A PATH directory holding SAFE_TOOLS and nothing else, plus python3 unless told not to:
    the hooks step runs igorlm/claude_config.py on the system Python (lib/hooks.sh), the one
    implementation of the settings.json edits, shared with Windows. Every other step of
    uninstall is plain shell and works without it."""
    d = os.path.join(tmp, "safe-bin-python3" if python3 else "safe-bin")
    if not os.path.isdir(d):
        os.makedirs(d)
        for tool in SAFE_TOOLS + (("python3",) if python3 else ()):
            found = shutil.which(tool)
            assert found, f"{tool} is not installed"
            os.symlink(found, os.path.join(d, tool))
    return d


def briefed_settings(work):
    """A settings.json holding this checkout's four hooks (three gates and the briefing) for
    `work`, plus someone else's PreToolUse and SubagentStart hooks."""
    gates = os.path.join(os.path.realpath(work), "igorlm", "gates")
    def group(cmd, matcher=None, timeout=10):
        g = {"matcher": matcher} if matcher else {}
        g["hooks"] = [{"type": "command", "command": cmd, "timeout": timeout}]
        return g
    return {"model": "opus", "hooks": {
        "PreToolUse": [group("/x/lint.sh", "Edit"),
                       group(os.path.join(gates, "read_gate.sh"), "Read"),
                       group(os.path.join(gates, "bash_gate.py"), "Bash"),
                       group(os.path.join(gates, "clew_gate.py"),
                             "mcp__(plugin_clew_)?clew__dossier")],
        "SubagentStart": [group("/x/other.sh", "Explore"),
                          group(os.path.join(gates, "subagent_brief.py"), timeout=5)]}}


def foreign_only(settings):
    """`settings` with this checkout's hooks taken out: someone else's entries only."""
    out = json.loads(json.dumps(settings))
    out["hooks"]["PreToolUse"] = out["hooks"]["PreToolUse"][:1]
    out["hooks"]["SubagentStart"] = out["hooks"]["SubagentStart"][:1]
    return out


def write_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)
        f.write("\n")


def uninstall_removes_all_four_hooks_and_the_pointer():
    """RT-3 (feature_claude_code_plugin, was IT-3 of feature_subagent_briefing): uninstall
    backs settings.json up once and removes this checkout's four hooks (the Read, Bash and
    clew gates and the SubagentStart briefing) and the install pointer. Someone else's hooks
    are untouched, and with IGORLM_SKIP_SERVICES=1 no systemctl or claude command is even
    attempted (the hooks step runs the system python3: lib/hooks.sh)."""
    with tempfile.TemporaryDirectory() as tmp:
        work, _ = make_checkout(tmp)
        settings = os.path.join(home_of(work), ".claude", "settings.json")
        start = briefed_settings(work)
        write_json(settings, start)
        state = os.path.join(home_of(work), ".local", "state", "igorlm")
        pointer = os.path.join(state, "install.json")
        os.makedirs(state, exist_ok=True)
        with open(pointer, "w") as f:
            f.write('{"schema": 1, "root": "/x", "contract": 1}\n')
        rc, out = ctl(work, "uninstall", env={"PATH": safe_path(tmp)})
        assert rc == 0, out
        assert "command not found" not in out, f"a skipped command still ran:\n{out}"
        with open(settings) as f:
            after = json.load(f)
        assert after == foreign_only(start), f"only our four entries may go:\n{after}"
        backups = os.listdir(os.path.join(state, "backups"))
        assert len(backups) == 1 and backups[0].startswith("settings.json."), backups
        for name in ("Read gate", "Bash gate", "Clew gate", "SubagentStart briefing"):
            assert f"removed the {name} hook" in out, out
        assert not os.path.exists(pointer), "the install pointer survived uninstall"
        assert "removed the install pointer" in out, out


def uninstall_without_the_hook_or_python3_changes_nothing():
    """EC-7 (FR-7): with our hooks absent, without python3 (which lib/hooks.sh runs the edits
    on; no python command is then even attempted), or when the backup cannot be taken (quality
    gate M3), uninstall leaves settings.json byte-identical and says why; the last two name
    the manual removal. None of it needs jq: no PATH here holds it."""
    with tempfile.TemporaryDirectory() as tmp:
        work, _ = make_checkout(tmp)
        settings = os.path.join(home_of(work), ".claude", "settings.json")
        write_json(settings, foreign_only(briefed_settings(work)))
        before = open(settings, "rb").read()
        with_python3 = safe_path(tmp)
        assert not shutil.which("jq", path=with_python3), "the sealed PATH holds jq"
        rc, out = ctl(work, "uninstall", env={"PATH": with_python3})
        assert rc == 0 and "not registered" in out, out
        assert open(settings, "rb").read() == before
        write_json(settings, briefed_settings(work))
        before = open(settings, "rb").read()
        rc, out = ctl(work, "uninstall", env={"PATH": safe_path(tmp, python3=False)})
        assert rc == 0, out
        assert "python3" in out and "by hand" in out and "subagent_brief.py" in out, out
        assert "command not found" not in out, f"a skipped command still ran:\n{out}"
        assert open(settings, "rb").read() == before
        backups = os.path.join(home_of(work), ".local", "state", "igorlm", "backups")
        os.makedirs(os.path.dirname(backups), exist_ok=True)
        with open(backups, "w") as f:                 # M3: the backup cannot be taken
            f.write("not a directory\n")
        rc, out = ctl(work, "uninstall", env={"PATH": with_python3})
        assert rc == 0 and "could not back up" in out and "by hand" in out, out
        assert open(settings, "rb").read() == before, "no backup, no edit"


# ---- Claude Code wiring mode (feature_claude_code_plugin FR-10) ---------------------------
def set_wiring(work, mode):
    """The `claude-integration` state file in the checkout's HOME (FR-5)."""
    path = os.path.join(home_of(work), ".local", "state", "igorlm", "claude-integration")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(mode + "\n")


def t19_update_in_plugin_mode_leaves_the_claude_md_doctrine_alone():
    """T-19 (FR-10): in plugin mode the doctrine comes from the plugin, so update never
    refreshes or warns about the CLAUDE.md block: the dry run says so, the pulled path runs
    the installer with --no-doctrine even for a stale managed block, and neither path prints
    a doctrine warning. Back in settings mode the same checkout warns again (RT)."""
    stale = BEGIN + "\n## Prefer IgorLM for token-heavy work\n\nolder text\n" + END + "\n"
    with tempfile.TemporaryDirectory() as tmp:
        work, origin = make_checkout(tmp, integration=True)
        advance_origin(tmp, origin)
        write_claude_md(work, stale)
        set_wiring(work, "plugin")
        rc, out = ctl(work, "update", "--dry-run")
        assert rc == 0, out
        assert "plugin" in out and "stale and managed" not in out, out
        rc, out = ctl(work, "update")
        assert rc == 0 and doctrine_lines(out) == [], out
        with open(os.path.join(work, "installer.log")) as f:
            assert f.read() == "stub-installer ran --no-doctrine\n"
        rc, out = ctl(work, "update")
        assert rc == 0 and "already current" in out and doctrine_lines(out) == [], out
        set_wiring(work, "settings")
        rc, out = ctl(work, "update")
        lines = doctrine_lines(out)
        assert rc == 0 and len(lines) == 1 and "stale" in lines[0], out


# ---- the report refresh timer (feature_headless_report_refresh: FR-9) -------------------
REPORT_UNITS = ("igorlm-report.service", "igorlm-report.timer")
MAIN_UNITS = ("igorlm.service", "igorlm-balancer.service")


def unit_dir(work):
    return os.path.join(home_of(work), ".config", "systemd", "user")


def write_units(work, names, text="[Unit]\nDescription=x\n"):
    for n in names:
        path = os.path.join(unit_dir(work), n)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            f.write(text)


def uninstall_removes_the_report_timer_units_and_only_those():
    """T-19 (FR-9): `igorlmctl uninstall` (IGORLM_SKIP_SERVICES=1, no systemctl on the
    PATH at all) removes both report units, leaves the main units in place (as the skip mode
    always has), says so, and leaves a timer the user MASKED (a symlink to /dev/null) alone."""
    with tempfile.TemporaryDirectory() as tmp:
        work, _ = make_checkout(tmp)
        write_units(work, REPORT_UNITS + MAIN_UNITS)
        rc, out = ctl(work, "uninstall", env={"PATH": safe_path(tmp)})
        assert rc == 0 and "command not found" not in out, out
        for n in REPORT_UNITS:
            assert not os.path.lexists(os.path.join(unit_dir(work), n)), n
        for n in MAIN_UNITS:
            assert os.path.exists(os.path.join(unit_dir(work), n)), f"{n} must stay"
        assert "igorlm-report" in out, out
        rc, out = ctl(work, "uninstall", env={"PATH": safe_path(tmp, python3=False)})
        assert rc == 0, out                                   # nothing left: still fine
    with tempfile.TemporaryDirectory() as tmp:
        work, _ = make_checkout(tmp)
        write_units(work, ("igorlm-report.service",))
        mask = os.path.join(unit_dir(work), "igorlm-report.timer")
        os.symlink("/dev/null", mask)
        rc, out = ctl(work, "uninstall", env={"PATH": safe_path(tmp)})
        assert rc == 0 and os.readlink(mask) == "/dev/null", out
        assert not os.path.exists(os.path.join(unit_dir(work), "igorlm-report.service"))
        assert "masked" in out, out


def uninstall_removes_the_report_units_in_the_non_skip_branch_too():
    """FR-9 (static): the real branch stops the timer before the files go, the helper runs in
    BOTH branches of do_uninstall, and the skip mode does not call systemctl for it."""
    body = ctl_body("do_uninstall")
    assert body.count("uninstall_report_timer") == 2, body
    helper = ctl_body("uninstall_report_timer")
    assert helper.index("IGORLM_SKIP_SERVICES") < helper.index("systemctl"), helper
    assert "disable --now" in helper and "igorlm-report.timer" in helper, helper


def update_relays_the_installers_report_timer_lines():
    """FR-9: update hides the installer's output unless it fails, so the step 8b lines it
    printed (and only those) are shown, which is how the operator hears the timer landed."""
    says = ("[8/11] app-grid launcher\n  ok launcher thing\n[8b/11] report refresh timer\n"
            "  ok report timer units written\n  -> timer enabled\n[9/11] registration\n"
            "  ok registered\n")
    with tempfile.TemporaryDirectory() as tmp:
        work, origin = make_checkout(tmp, installer_says=says)
        advance_origin(tmp, origin)
        rc, out = ctl(work, "update")
        assert rc == 0, out
        assert "report timer units written" in out and "timer enabled" in out, out
        assert "launcher thing" not in out and "registered" not in out, out
    with tempfile.TemporaryDirectory() as tmp:
        work, origin = make_checkout(tmp)
        advance_origin(tmp, origin)
        rc, out = ctl(work, "update")
        assert rc == 0 and "timer" not in out, out


# ---- bug_update_fetch_failure: a failed fetch stops the update (RT-1..RT-6) ---------------------
# The unreachable origins never leave this machine: a missing path, and ssh to port 1 on
# loopback (refused at once), with -F /dev/null so the user's ssh config is never read.
SSH_UNREACHABLE = "ssh://git@127.0.0.1:1/x.git"
SSH_COMMAND = "ssh -F /dev/null -o BatchMode=yes -o ConnectTimeout=5"
FETCH_FAILED = "  fetch FAILED: "


def unreachable(tmp, work, kind):
    """Point `work`'s origin at an unreachable one: "path" (a missing directory) or "ssh"
    (loopback port 1). Returns the env overrides a ctl() run needs for it."""
    if kind == "ssh":
        assert shutil.which("ssh"), "the ssh case needs an ssh client: install openssh-client"
        git(work, "remote", "set-url", "origin", SSH_UNREACHABLE)
        return {"GIT_SSH_COMMAND": SSH_COMMAND}
    git(work, "remote", "set-url", "origin", os.path.join(tmp, "no-such-origin.git"))
    return {"GIT_SSH_COMMAND": None}


def fetch_failed_line(out):
    """The one `  fetch FAILED: ...` line of `out` (asserted to be exactly one)."""
    lines = [line for line in out.splitlines() if line.startswith(FETCH_FAILED)]
    assert len(lines) == 1, f"one fetch FAILED line expected:\n{out}"
    return lines[0]


def assert_nothing_changed(work, head, out):
    assert git(work, "rev-parse", "HEAD") == head, f"HEAD must not move:\n{out}"
    assert not os.path.exists(os.path.join(work, "installer.log")), f"no install:\n{out}"
    for said in ("already current", "updated (was", "nothing would change", "would pull"):
        assert said not in out, f"{said!r} after a failed fetch:\n{out}"


def rt1_rt2_a_fetch_that_cannot_reach_origin_stops_the_update():
    for kind, reason in (("path", "does not appear to be a git repository"),
                         ("ssh", "ssh: connect to host 127.0.0.1 port 1: Connection refused")):
        with tempfile.TemporaryDirectory() as tmp:
            work, origin = make_checkout(tmp)
            advance_origin(tmp, origin)                  # origin moved, never fetched
            head = git(work, "rev-parse", "HEAD")
            env = unreachable(tmp, work, kind)
            rc, out = ctl(work, "update", env=env)
            assert rc == 1, (kind, rc, out)
            line = fetch_failed_line(out)
            short = git(work, "rev-parse", "--short", "HEAD")
            assert reason in line and line.endswith(f" — nothing changed, still at {short}"), \
                (kind, line)
            assert "and the repository exists." not in line, line
            assert_nothing_changed(work, head, out)


def rt3_stale_refs_fetched_earlier_are_never_deployed():
    with tempfile.TemporaryDirectory() as tmp:
        work, origin = make_checkout(tmp)
        advance_origin(tmp, origin)
        git(work, "fetch", "-q", "origin")               # origin/main is ahead, as of then
        head = git(work, "rev-parse", "HEAD")
        rc, out = ctl(work, "update", env=unreachable(tmp, work, "path"))
        assert rc == 1, out
        assert "does not appear to be a git repository" in fetch_failed_line(out), out
        assert_nothing_changed(work, head, out)


def rt4_a_dry_run_with_a_failed_fetch_fails_too():
    with tempfile.TemporaryDirectory() as tmp:
        work, origin = make_checkout(tmp)
        advance_origin(tmp, origin)
        head = git(work, "rev-parse", "HEAD")
        rc, out = ctl(work, "update", "--dry-run", env=unreachable(tmp, work, "path"))
        assert rc == 1, out
        assert "does not appear to be a git repository" in fetch_failed_line(out), out
        assert_nothing_changed(work, head, out)


def stale_ref_conflict(tmp, work, origin):
    """A partial fetch (EC-4): origin gains a new main commit and a branch a/b, while `work`
    holds a stale refs/remotes/origin/a, so git updates origin/main, cannot create
    origin/a/b, and exits 1."""
    git(work, "update-ref", "refs/remotes/origin/a", "HEAD")
    advance_origin(tmp, origin)
    git(os.path.join(tmp, "other"), "push", "-q", "origin", "HEAD:refs/heads/a/b")


def rt5_a_partial_fetch_is_a_failure_with_gits_first_error():
    with tempfile.TemporaryDirectory() as tmp:
        work, origin = make_checkout(tmp)
        stale_ref_conflict(tmp, work, origin)
        head = git(work, "rev-parse", "HEAD")
        rc, out = ctl(work, "update")
        assert rc == 1, out
        line = fetch_failed_line(out)
        # Older gits name the ref first; git 2.5x prints only its summary (then the hint).
        assert line.startswith((FETCH_FAILED + "error: cannot lock ref",
                                FETCH_FAILED + "error: some local refs could not be updated — ")), line
        assert "try running —" not in line, line        # never cut in mid-sentence
        assert "git remote prune origin" in out, "git's own hint stays among its lines"
        assert git(work, "rev-parse", "origin/main") != head, "the fetch did move origin/main"
        assert_nothing_changed(work, head, out)


def rt6_version_fetch_says_the_fetch_failed_and_exits_1():
    with tempfile.TemporaryDirectory() as tmp:
        work, origin = make_checkout(tmp)
        advance_origin(tmp, origin)
        r = ctl_run(work, "version", "--fetch", env=unreachable(tmp, work, "path"))
        assert r.returncode == 1, (r.returncode, r.stdout, r.stderr)
        assert re.search(r"^commit=\S+ .*behind=0 upstream=origin/main$", r.stdout, re.M), \
            r.stdout
        failed = [line for line in r.stderr.splitlines() if line.startswith("fetch failed: ")]
        assert len(failed) == 1, r.stderr
        assert "does not appear to be a git repository" in failed[0], failed
        assert failed[0].endswith(" — ahead/behind are as of the last successful fetch"), failed


TESTS = [version_reports_commit_branch_and_clean_tree, version_reports_dirty_and_behind,
         version_prints_the_version_facts_first_then_the_git_line,
         version_on_a_release_tree_prints_its_facts_and_exits_0,
         update_refuses_a_dirty_tree_without_stash, update_dry_run_changes_nothing,
         update_fast_forwards_and_runs_the_installer,
         update_already_current_is_a_no_op_that_says_so,
         update_stash_preserves_local_edits,
         update_leaves_an_unrelated_untracked_file_alone,
         update_refuses_an_untracked_file_an_incoming_commit_creates,
         update_refuses_modified_staged_or_deleted_tracked_files,
         update_caps_a_long_left_alone_list,
         update_dry_run_warns_with_a_long_change_list,
         update_with_stash_says_the_untracked_files_are_set_aside_too,
         contribute_refuses_to_push_when_tests_fail,
         contribute_commits_and_pushes_when_tests_pass,
         contribute_with_nothing_to_send_says_so,
         update_restarts_only_the_units_statically,
         t67_update_restarts_the_units_outside_skip_mode,
         update_warns_once_about_an_unmanaged_doctrine,
         update_warns_once_about_a_stale_doctrine_on_both_paths,
         update_refreshes_only_a_stale_managed_doctrine,
         update_is_silent_about_a_current_or_missing_doctrine,
         update_passes_only_no_doctrine_so_the_briefing_hook_deploys,
         uninstall_removes_all_four_hooks_and_the_pointer,
         t19_update_in_plugin_mode_leaves_the_claude_md_doctrine_alone,
         uninstall_without_the_hook_or_python3_changes_nothing,
         uninstall_removes_the_report_timer_units_and_only_those,
         uninstall_removes_the_report_units_in_the_non_skip_branch_too,
         update_relays_the_installers_report_timer_lines,
         rt1_rt2_a_fetch_that_cannot_reach_origin_stops_the_update,
         rt3_stale_refs_fetched_earlier_are_never_deployed,
         rt4_a_dry_run_with_a_failed_fetch_fails_too,
         rt5_a_partial_fetch_is_a_failure_with_gits_first_error,
         rt6_version_fetch_says_the_fetch_failed_and_exits_1]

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
