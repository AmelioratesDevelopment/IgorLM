"""The performance report's progress lines: one owner for the format (Task 5.4).

`performance.py --progress` prints one line per event on stdout and the daemon's report job
reads them from the child process. The reader must not import the report modules (cost,
effectiveness), so the format lives here, stdlib only:

    progress <i>/<n> <label>
    done <path>
    error <message>

Anything else (a warning, a blank line) parses as None and is ignored.
"""
import re

_PROGRESS = re.compile(r"progress (\d+)/(\d+) (.+)")


def line(i, n, label):
    """A step: `progress <i>/<n> <label>` (the label on one line)."""
    return f"progress {int(i)}/{int(n)} {' '.join(str(label).split())}"


def done(path):
    """The report is written at `path`."""
    return f"done {path}"


def error(message):
    """The run failed; `message` on one line."""
    return f"error {' '.join(str(message).split())}"


def parse(text):
    """("progress", i, n, label) | ("done", path) | ("error", message) | None."""
    text = text.rstrip("\n")
    m = _PROGRESS.fullmatch(text)
    if m:
        return "progress", int(m.group(1)), int(m.group(2)), m.group(3)
    for kind in ("done", "error"):
        rest = text[len(kind) + 1:] if text.startswith(kind + " ") else ""
        if rest.strip():
            return kind, rest
    return None
