#!/usr/bin/env python3
"""Tests for igorlm-describe (igorlm/describe.py behind bin/igorlm-describe and
bin/igorlm-describe.cmd) — capture-and-describe glue for GUI checks.

Why this exists (2026-09-01): Kilo's tests launched the Python GUI "to take a look"
but nothing in that pipeline can see pixels — Kilo's models are text-only and the
35B behind the balancer has no vision projector. This CLI lets any test script (or
agent) screenshot the screen/window and get a text description from IgorLM's
describe_image, so the image never enters an agent's context.

Run: .venv/bin/python tests/test_igorlm_describe.py (from the repo root)
"""
import os
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from igorlm import describe as md  # noqa: E402
from igorlm.hostos import launchers  # noqa: E402


def usage_without_arguments():
    rc = md.main([])
    assert rc == 2, rc


def missing_image_fails_loud_without_touching_the_daemon():
    called = []
    saved = md._describe
    md._describe = lambda path, q: called.append(path) or "never"
    try:
        rc = md.main(["/no/such/dir/shot.png", "how does it look?"])
    finally:
        md._describe = saved
    assert rc != 0 and not called, (rc, called)


def default_question_asks_for_a_description():
    seen = {}
    saved = md._describe
    md._describe = lambda path, q: seen.update(path=path, q=q) or "a window"
    try:
        with tempfile.NamedTemporaryFile(suffix=".png") as f:
            rc = md.main([f.name])
    finally:
        md._describe = saved
    assert rc == 0 and seen["path"] == f.name, seen
    assert "describe" in seen["q"].lower(), seen["q"]


def capture_command_shapes():
    full = md._capture_cmd("/tmp/x.png", window=False)
    win = md._capture_cmd("/tmp/x.png", window=True)
    assert full[0] == "gnome-screenshot" and "-f" in full and "/tmp/x.png" in full, full
    assert "-w" in win and "-w" not in full, (win, full)


def printed_text_drops_the_call_id_footer():
    """Since Phase 5 every IgorLM answer ends with `[ms:<call_id>]`, ledger bookkeeping.
    Text-only agents and scripts read this CLI's stdout, so it prints the description
    without it; a footer-like token elsewhere stays."""
    sys.path.insert(0, ROOT)
    from igorlm import answer_signals as sig
    footer = sig.format_footer("0123456789ab")
    # feature_offset_gaps_phase5: the footer may carry the capacity note; the CLI's own regex
    # must drop that form too, and every note the grammar accepts (pinned to format_footer).
    for note in ("1 of 2 engines idle \u00b7 0 waiting", "1 of 1 engines idle",
                 "n" * sig.FOOTER_NOTE_MAX):
        noted = sig.format_footer("0123456789ab", note)
        assert md._answer_text("A dialog.\n" + noted) == "A dialog.", note
        assert md._answer_text(f"quotes {noted} inline\nlast") == f"quotes {noted} inline\nlast"
    assert md._answer_text("A dialog.\nOK button." + "\n" + footer) == "A dialog.\nOK button."
    assert md._answer_text("IGORLM ERROR: x\n" + footer + "\n") == "IGORLM ERROR: x"
    kept = f"quotes {footer} inline\nlast"
    assert md._answer_text(kept) == kept
    inline = f"the token {footer}"
    assert md._answer_text(inline) == inline, "only a footer on its own last line goes"
    # main prints what _output gives it, and keeps the exit code rule.
    assert md._output("A dialog.\n" + footer) == ("A dialog.", 0)
    assert md._output("IGORLM ERROR: no such file\n" + footer) == (
        "IGORLM ERROR: no such file", 1)


def the_launcher_starts_the_module():
    """bin/igorlm-describe (or its .cmd where no file starts by a `#!` line) starts
    igorlm/describe.py on the system Python: --help prints the module's own text, and a
    missing image is refused before any daemon is asked."""
    argv = launchers.script_argv(os.path.join(ROOT, "bin", "igorlm-describe"))
    assert argv, "this system cannot start bin/igorlm-describe"
    r = subprocess.run([*argv, "--help"], capture_output=True, text=True, encoding="utf-8",
                       timeout=60, stdin=subprocess.DEVNULL)
    assert r.returncode == 0 and r.stdout.strip() == md.__doc__.strip(), (r.stdout, r.stderr)
    r = subprocess.run(argv, capture_output=True, text=True, encoding="utf-8", timeout=60,
                       stdin=subprocess.DEVNULL)
    assert r.returncode == 2 and "igorlm-describe" in r.stderr, (r.returncode, r.stderr)


TESTS = [usage_without_arguments, missing_image_fails_loud_without_touching_the_daemon,
         default_question_asks_for_a_description, capture_command_shapes,
         printed_text_drops_the_call_id_footer, the_launcher_starts_the_module]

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
