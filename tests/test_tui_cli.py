#!/usr/bin/env python3
"""feature_settings_tui Phase 3: the TUI's entry points, as child processes without a TTY.

Covers T-20 (`python3 -m igorlm.settings_tui bogus` and `--help`; no TTY gives a message with
the credit and exit 2), T-21 (`igorlmctl tui bogus`, and the hint `igorlmctl settings`
prints on a host with no desktop), T-22 (the TUI modules import on system python3 without
settings_page, server, starlette, mcp or uvicorn; only settings_tui imports curses) and EC-04
(TERM unset or dumb: a clear message, the credit, exit 2, no traceback).

No stand-ins and no daemon: every refusal here happens before the TUI talks to one.
IGORLM_DAEMON_PORT names a closed port and HOME a throwaway directory (NFR-6). Stdlib only.

Run: python3 tests/test_tui_cli.py (from the repo root)
"""
import os
import re
import shutil
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tests"))
import balancer_stage as st  # noqa: E402

FILES = st.stage("igorlm-tui-cli-")
CLOSED_PORT = st.closed_url().rsplit(":", 1)[1]
CREDIT = "IgorLM, created by Blake Azuela"
CTL = os.path.join(ROOT, "bin", "igorlmctl")
TUI_MODULES = ("settings_tui", "tui_model", "tui_view", "settings_client")
SYS_PY = shutil.which("python3", path="/usr/bin:/bin") or sys.executable    # NFR-1
FORBIDDEN = ("igorlm.settings_page", "igorlm.server", "starlette", "mcp", "uvicorn")


def env(**extra):
    out = {k: v for k, v in os.environ.items()
           if k not in ("DISPLAY", "WAYLAND_DISPLAY", "SSH_CONNECTION", "SSH_TTY")}
    out.update(IGORLM_DAEMON_PORT=CLOSED_PORT, TERM="xterm-256color")
    for k, v in extra.items():
        if v is None:
            out.pop(k, None)
        else:
            out[k] = v
    return out


def tui(*args, **extra):
    return subprocess.run([SYS_PY, "-m", "igorlm.settings_tui", *args], cwd=ROOT,
                          env=env(**extra), stdin=subprocess.DEVNULL, capture_output=True,
                          text=True, timeout=60)


def ctl(*args):
    return subprocess.run([CTL, *args], cwd=ROOT, env=env(), stdin=subprocess.DEVNULL,
                          capture_output=True, text=True, timeout=60)


def refused(r, *want):
    out = r.stdout + r.stderr
    assert r.returncode == 2, (r.returncode, out)
    assert CREDIT in out, ("the credit is in every refusal", out)
    assert "Traceback" not in out, out
    for w in want:
        assert w in out, (w, out)


# ---- T-20 ---------------------------------------------------------------------------------
def t20_an_unknown_panel_is_refused_with_settings_urls_message():
    refused(tui("bogus"), "no Settings panel 'bogus': one of models, catalog, lmstudio, about")


def t20_help_carries_the_credit():
    r = tui("--help")
    assert r.returncode == 0 and CREDIT in r.stdout, r
    for panel in ("models", "catalog", "lmstudio", "about"):
        assert panel in r.stdout, (panel, r.stdout)


def t20_no_tty_is_refused():
    refused(tui(), "terminal")
    refused(tui("about"), "terminal")


def t20_usage_errors_carry_the_credit():
    refused(tui("models", "extra"), "unrecognized arguments")
    refused(tui("--bogus"), "unrecognized arguments")


def h2_a_locale_this_host_lacks_is_no_traceback():
    refused(tui("about", LC_ALL="xx_XX.UTF-8", LANG="xx_XX.UTF-8"), "terminal")


def l3_the_browser_alternative_names_the_daemon_port():
    refused(tui("bogus"), f"ssh -L {CLOSED_PORT}:127.0.0.1:{CLOSED_PORT}")
    r = tui("--help", IGORLM_DAEMON_PORT="99999")
    assert r.returncode == 0 and CREDIT in r.stdout, "an out-of-range port is no traceback"


# ---- EC-04 ------------------------------------------------------------------------------------
def ec04_term_unset_or_dumb_is_refused_without_a_traceback():
    refused(tui(TERM=None), "terminal")
    refused(tui(TERM="dumb"), "terminal")


# ---- T-21 ---------------------------------------------------------------------------------
def t21_igorlmctl_tui_passes_through():
    refused(ctl("tui", "bogus"), "no Settings panel 'bogus'")
    r = ctl("tui", "--help")
    assert r.returncode == 0 and CREDIT in r.stdout, r


def t21_igorlmctl_settings_hints_at_the_tui_without_a_desktop():
    r = ctl("settings", "catalog")
    lines = r.stdout.splitlines()
    assert r.returncode == 0, r
    assert lines[0] == f"http://127.0.0.1:{CLOSED_PORT}/settings#catalog", lines
    assert any("igorlmctl tui catalog" in line for line in lines[1:]), lines
    help_text = ctl("--help").stdout
    assert "igorlmctl tui" in help_text, "the usage lists the tui command"


# ---- T-22 ---------------------------------------------------------------------------------
def t22_the_tui_imports_on_system_python3_without_the_venv_stack():
    probe = (f"import sys\nsys.path.insert(0, {ROOT!r})\n"
             + "".join(f"import igorlm.{m}\n" for m in TUI_MODULES)
             + f"bad = [m for m in {FORBIDDEN!r} if m in sys.modules]\n"
             + "print('BAD', bad)\n")
    r = subprocess.run([SYS_PY, "-I", "-c", probe], cwd=ROOT, capture_output=True,
                       text=True, timeout=60)
    assert r.returncode == 0 and "BAD []" in r.stdout, (r.stdout, r.stderr)


def t22_only_the_terminal_module_imports_curses():
    for m in TUI_MODULES:
        with open(os.path.join(ROOT, "igorlm", f"{m}.py"), encoding="utf-8") as f:
            src = f.read()
        uses = re.findall(r"^\s*(?:import|from)\s+(curses|_curses)\b", src, re.M)
        assert bool(uses) == (m == "settings_tui"), (m, uses)
        for bad in ("settings_page", "igorlm import server", "starlette"):
            assert not re.search(rf"^\s*(?:from|import)\s.*{bad}", src, re.M), (m, bad)


TESTS = [t20_an_unknown_panel_is_refused_with_settings_urls_message, t20_help_carries_the_credit,
         t20_no_tty_is_refused, t20_usage_errors_carry_the_credit,
         h2_a_locale_this_host_lacks_is_no_traceback,
         l3_the_browser_alternative_names_the_daemon_port, ec04_term_unset_or_dumb_is_refused_without_a_traceback,
         t21_igorlmctl_tui_passes_through,
         t21_igorlmctl_settings_hints_at_the_tui_without_a_desktop,
         t22_the_tui_imports_on_system_python3_without_the_venv_stack,
         t22_only_the_terminal_module_imports_curses]

if __name__ == "__main__":
    st.run(TESTS)
