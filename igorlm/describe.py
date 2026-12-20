#!/usr/bin/env python3
"""igorlm-describe — screenshot (optionally) and describe an image via IgorLM.

For GUI checks by test scripts and text-only agents (Kilo): the image is read by the
IgorLM daemon's local vision model (describe_image tool); ONLY the text description
is printed, so pixels never enter any agent's context.

Usage:
  igorlm-describe <image.png> [question ...]
  igorlm-describe --capture [-w|--window] [-o OUT.png] [question ...]

--capture uses gnome-screenshot (-w: the focused window; default: full screen); where that
tool does not exist (another desktop, Windows) take the screenshot yourself and pass the file.
Exit: 0 described, 1 failure (loud), 2 usage.
Created: 2026-09-01

bin/igorlm-describe (a `#!` script) and bin/igorlm-describe.cmd are this module's two
launchers and hold no logic: each starts this file, by its path, on the system's Python.
"""
import os
import sys

if __name__ == "__main__" and not __package__:
    # Started by its path (the launchers): this file's own directory is then first on
    # sys.path, where igorlm's modules would shadow the stdlib's. The tree goes after the
    # stdlib instead, never ahead of it (the gates' rule).
    _here = os.path.dirname(os.path.realpath(__file__))
    if sys.path and os.path.realpath(sys.path[0]) == _here:
        del sys.path[0]
    sys.path.append(os.path.dirname(_here))

import re            # noqa: E402
import subprocess    # noqa: E402
import tempfile      # noqa: E402
import time          # noqa: E402

MCP_URL = os.environ.get("IGORLM_URL", "http://127.0.0.1:1236/mcp")
DEFAULT_Q = ("Describe this application window precisely: layout, visible widgets and "
             "their labels, text content, and anything that looks broken, misaligned, "
             "clipped, or overlapping.")


# Every IgorLM answer ends with `[ms:<call_id>]`, or `[ms:<call_id> · <capacity note>]`
# (igorlm/answer_signals.format_footer), ledger bookkeeping. This CLI's readers are scripts
# and text-only agents: print without it. Kept local so the CLI needs nothing from the package;
# tests pin it to format_footer (the note: 1-62 characters, no `]` or newline).
_FOOTER_LINE = re.compile(
    r"(?:\A|\n)[ \t]*\[ms:[0-9a-f]{12}(?: \u00b7 [^\]\n]{1,62})?\][ \t]*\Z")


def _answer_text(text):
    """The answer as printed: its last-line `[ms:<call_id>]` footer removed, if present."""
    return _FOOTER_LINE.sub("", text.rstrip()) if text else text


def _output(text):
    """(what main prints, exit code) for one answer: the text without its footer; 1 when
    it is an IGORLM ERROR."""
    return _answer_text(text), (0 if "IGORLM ERROR" not in text else 1)


def _venv_rerun():
    """The `mcp` client SDK lives in the install's venv; the system Python lacks it. Run
    this file once more on the venv's interpreter (igorlm/release/tree.py knows where it is
    on each system) and end with its exit code, so the CLI works from any shell or test
    harness. Returns when this interpreter already has the package."""
    try:
        import mcp  # noqa: F401
        return
    except ImportError:
        pass
    from igorlm.hostos import tools as hosttools
    from igorlm.release import tree
    venv = tree.venv_python(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    if os.environ.get("IGORLM_DESCRIBE_REEXEC") or not hosttools.is_program(venv):
        sys.exit(f"igorlm-describe: python package 'mcp' unavailable and no venv at {venv}")
    os.environ["IGORLM_DESCRIBE_REEXEC"] = "1"
    sys.exit(subprocess.run([venv, os.path.abspath(__file__)] + sys.argv[1:]).returncode)


def _describe(path, question):
    from datetime import timedelta
    import anyio
    from mcp.client.session import ClientSession
    try:                                        # the symbol was renamed across SDK versions
        from mcp.client.streamable_http import streamable_http_client as _shc
    except ImportError:
        from mcp.client.streamable_http import streamablehttp_client as _shc

    async def go():
        # Generous timeouts: a cold vision model may be JIT-downloaded/loaded first.
        try:
            client = _shc(MCP_URL, timeout=timedelta(seconds=300),
                          sse_read_timeout=timedelta(seconds=900))
        except TypeError:                       # older SDK signature
            client = _shc(MCP_URL)
        async with client as streams:
            read, write = streams[0], streams[1]
            async with ClientSession(read, write) as session:
                await session.initialize()
                res = await session.call_tool(
                    "describe_image", {"path": os.path.abspath(path), "question": question})
                return "\n".join(c.text for c in res.content
                                 if getattr(c, "text", None)) or "IGORLM ERROR: empty reply"
    return anyio.run(go)


def _capture_cmd(out, window):
    return ["gnome-screenshot"] + (["-w"] if window else []) + ["-f", out]


def _capture(out, window):
    """Screenshot to `out`; returns an error string or '' on success."""
    from shutil import which
    if not which("gnome-screenshot"):
        return ("igorlm-describe: gnome-screenshot not installed — "
                "sudo apt install gnome-screenshot (GNOME's own tool; the only "
                "non-interactive capture path the Shell trusts on Wayland). Where there is "
                "no gnome-screenshot (another desktop, Windows), take the screenshot with "
                "the system's own tool and pass the file: igorlm-describe <image.png>")
    r = subprocess.run(_capture_cmd(out, window), capture_output=True, text=True, timeout=30)
    if r.returncode != 0 or not (os.path.isfile(out) and os.path.getsize(out)):
        return (f"igorlm-describe: capture failed (rc={r.returncode}) "
                f"{(r.stderr or r.stdout).strip()[:200]}")
    return ""


def main(argv):
    args = list(argv)
    if not args:
        print(__doc__.strip(), file=sys.stderr)
        return 2
    if args[0] in ("-h", "--help"):
        print(__doc__.strip())
        return 0
    if args[0] == "--capture":
        args.pop(0)
        window, out = False, None
        while args and args[0] in ("-w", "--window", "-o"):
            a = args.pop(0)
            if a in ("-w", "--window"):
                window = True
            elif not args:
                print("igorlm-describe: -o needs a path", file=sys.stderr)
                return 2
            else:
                out = args.pop(0)
        image = out or os.path.join(tempfile.gettempdir(),
                                    f"igorlm-shot-{int(time.time())}.png")
        err = _capture(image, window)
        if err:
            print(err, file=sys.stderr)
            return 1
        print(f"captured: {image}", file=sys.stderr)
    else:
        image = args.pop(0)
    if not os.path.isfile(image):
        print(f"igorlm-describe: image not found: {image}", file=sys.stderr)
        return 1
    question = " ".join(args) or DEFAULT_Q
    try:
        text = _describe(image, question)
    except Exception as e:
        print(f"IGORLM ERROR: describe failed ({type(e).__name__}: {e}) — "
              "is the daemon up? igorlmctl status", file=sys.stderr)
        return 1
    printed, rc = _output(text)
    print(printed)
    return rc


if __name__ == "__main__":
    if sys.argv[1:] and sys.argv[1] not in ("-h", "--help"):
        _venv_rerun()        # only a run that will describe needs the venv's packages
    sys.exit(main(sys.argv[1:]))
