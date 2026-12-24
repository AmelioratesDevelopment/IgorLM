"""Run chosen steps of the real installer in a process of their own (not a suite).

The installer's steps are methods of igorlm.installer.Installer. A suite that is about ONE
step runs that step alone, over a tree and a home of its choosing, exactly as the installer
runs it: the real code, real files, in a real process whose home directory is the test's.
Nothing is doubled; what a step would learn from step 1 (is Claude Code used here) is given
as a fact, because finding it out is step 1's job and not what the test is about.

    run(steps, home, repo=ROOT, check=False, have_claude=True, wiring=None, env=None, **flags)
        -> (exit code, stdout + stderr)

`steps` are method names, or [name, argument...] lists; `flags` are igorlm.installer.Flags
fields. After the steps the process prints MISSING=0|1 and WARNINGS=0|1: what the installer's
closing summary reads. A step that ends the run (installer.Stop: a refusal, a missing hard
prerequisite) prints STOPPED=<exit code> first, and the steps after it do not run.
"""
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
import release_install_fixture as rif  # noqa: E402

DRIVER = r"""
import json, sys
from igorlm import installer
asked = json.loads(sys.argv[1])
installer.utf8_output()
run = installer.Installer(asked["repo"], installer.Flags(**asked["flags"]))
run.have_claude = asked["have_claude"]
if asked["wiring"]:
    run.wiring = asked["wiring"]
try:
    for step in asked["steps"]:
        name, *args = [step] if isinstance(step, str) else step
        getattr(run, name)(*args)
except installer.Stop as stop:
    print(f"STOPPED={stop.code}")
print(f"MISSING={int(run.missing)}")
print(f"WARNINGS={int(run.warnings)}")
"""


def step_env(home, env=None):
    """The caller's environment with `home` as the home directory and safe_vars(): no product
    variable of the caller, no service change, no real LM Studio."""
    base = {k: v for k, v in os.environ.items() if not k.startswith("IGORLM_")}
    base.update(rif.home_vars(home))
    base.update(rif.safe_vars(home))
    base.update(env or {})
    return base


def run(steps, home, repo=ROOT, check=False, have_claude=True, wiring=None, env=None,
        timeout=120, **flags):
    """Run `steps` of the installer for the tree `repo` in `home`; (exit code, output)."""
    asked = {"repo": repo, "steps": list(steps), "have_claude": have_claude, "wiring": wiring,
             "flags": dict(flags, check=check)}
    r = subprocess.run([sys.executable, "-X", "utf8", "-c", DRIVER, json.dumps(asked)],
                       cwd=ROOT, env=step_env(home, env), capture_output=True, text=True,
                       encoding="utf-8", timeout=timeout, stdin=subprocess.DEVNULL)
    return r.returncode, r.stdout + r.stderr
