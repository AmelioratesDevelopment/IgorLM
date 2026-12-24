"""Run a Python program in a staged environment: the command of a test's scheduled task
(tests/unit_fixture.py env_argv(); not a suite).

    python tests/unit_env.py <environment.json> <program.py> [arguments...]

Task Scheduler starts a task in the user's LOGON environment, not in the environment of the
test that registered it. A daemon started so would read the real home. This program replaces
its whole environment with the one the suite wrote (unit_fixture.write_env), moves to that
environment's home, and then runs the program in this same process, so the unit's main
process IS the program. Without a readable environment file it prints why and exits 2:
nothing is ever run in the environment it was started with.

Stdlib only; it imports nothing of IgorLM's before the environment is in place.
"""
import json
import os
import runpy
import sys

NO_ENVIRONMENT = 2


def main(argv):
    if len(argv) < 3:
        print("usage: unit_env.py <environment.json> <program.py> [arguments...]",
              file=sys.stderr)
        return NO_ENVIRONMENT
    try:
        with open(argv[1], encoding="utf-8") as f:
            env = json.load(f)
        if not isinstance(env, dict) or not env:
            raise ValueError("it holds no environment")
    except (OSError, ValueError) as e:
        print(f"unit_env: no staged environment in {argv[1]} ({e}); nothing was run",
              file=sys.stderr)
        return NO_ENVIRONMENT
    os.environ.clear()
    os.environ.update({str(k): str(v) for k, v in env.items()})
    os.chdir(os.path.expanduser("~"))
    sys.argv = argv[2:]
    sys.path[0] = os.path.dirname(os.path.abspath(argv[2]))
    runpy.run_path(argv[2], run_name="__main__")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
