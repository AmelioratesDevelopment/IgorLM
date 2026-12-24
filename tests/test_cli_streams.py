#!/usr/bin/env python3
"""A module started as `python -m igorlm.<name>` with its output redirected writes UTF-8, on
both systems, whatever the locale or code page (igorlm/hostos/terminal.py utf8_streams).

Without it, a report holding a character outside the system's code page (the box-drawing
line of `cost`, an arrow, a check mark) ends the run with UnicodeEncodeError the moment its
output goes to a file or a pipe: measured on Windows (cp1252) and under an ASCII locale on
Linux. Three modules are started as child processes with stdout a pipe, in a throwaway home,
with NO PYTHONUTF8 and no PYTHONIOENCODING (Linux: LC_ALL=C and PYTHONUTF8=0, no locale
coercion, which is an ASCII locale): each exits 0, its output decodes as UTF-8 and holds
the non-ASCII text it prints, and nothing was written as a backslash escape.

Both systems. No test double: the real modules, real processes. The home is a fresh temp
tree (HOME and USERPROFILE); nothing of the user's is read or written.

Run: python tests/test_cli_streams.py (from the repo root)
"""
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tests"))
import test_setup_cli as sc  # noqa: E402
from igorlm.hostos import WINDOWS  # noqa: E402

# (module, a non-ASCII character its output holds): cost draws a box-drawing line, performance
# prints an approximation sign, capacity some non-ASCII text (any).
MODULES = [("cost", "\u2500"), ("performance", "\u2248"), ("capacity", None)]


def _env(home):
    env = sc._env(home)
    for name in ("PYTHONUTF8", "PYTHONIOENCODING"):
        env.pop(name, None)
    if not WINDOWS:
        env.pop("LANG", None)
        env.update(LC_ALL="C", PYTHONUTF8="0", PYTHONCOERCECLOCALE="0")
    return env


def _run(module, home):
    return subprocess.run([sys.executable, "-m", f"igorlm.{module}"], cwd=ROOT, env=_env(home),
                          stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE, timeout=120)


def _case(module, char):
    with sc.Home() as home:
        r = _run(module, home)
    assert r.returncode == 0, (module, r.returncode, r.stderr[-400:])
    text = r.stdout.decode("utf-8")             # raises when it is not UTF-8
    marks = {c for c in text if ord(c) > 127}
    assert marks, f"{module}: no non-ASCII character in its output: {text[:200]!r}"
    if char:
        assert char in text, (module, sorted(marks))
    assert "\\u" not in text and "\\x" not in text, f"{module}: a character was escaped"
    assert b"Traceback" not in r.stderr, r.stderr[-400:]


def t_cost_writes_utf8_to_a_pipe_without_utf8_mode():
    _case(*MODULES[0])


def t_performance_writes_utf8_to_a_pipe_without_utf8_mode():
    _case(*MODULES[1])


def t_capacity_writes_utf8_to_a_pipe_without_utf8_mode():
    _case(*MODULES[2])


TESTS = [t_cost_writes_utf8_to_a_pipe_without_utf8_mode,
         t_performance_writes_utf8_to_a_pipe_without_utf8_mode,
         t_capacity_writes_utf8_to_a_pipe_without_utf8_mode]

if __name__ == "__main__":
    failed = 0
    for t in TESTS:
        try:
            t()
            print("PASS", t.__name__)
        except Exception as e:   # noqa: BLE001
            failed += 1
            print("FAIL", t.__name__, f"{type(e).__name__}: {e}")
    print(f"{len(TESTS) - failed}/{len(TESTS)} passed")
    sys.exit(1 if failed else 0)
