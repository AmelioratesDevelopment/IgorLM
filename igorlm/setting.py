#!/usr/bin/env python3
"""setting — one daemon-wide setting that is a state file, an env var or a default.

WHY (feature_offset_gaps_phase5). Routing mode, the footer mode and the view-gate threshold
all behave the same way: a person (the dashboard, `igorlmctl`) writes a small state file, the
daemon or a hook reads it on every use, so changing it never needs a restart; an environment
variable is the boot default; the code's default is the last word. This module is the ONE
place that precedence is spelled:

    state file  >  environment variable  >  default

A value that is not valid never raises and never wins silently: the reader falls to the next
source and returns a note naming the offender, so doctor/status can show why a setting is
not what someone set. `read()` is `(value, note)`; `note` is "" when nothing was wrong.

A Setting is cheap to build (no I/O until read), so a caller that learns its state directory
late builds one per use. `file` may be a path or a zero-argument callable returning one, read
at call time (routing_mode keeps its path in a module attribute that tests re-point).

Stdlib only: the gates and `igorlmctl` import it on the system python3.
"""
import os


def int_between(low, high):
    """A `parse` for an integer setting: the text as an int in [low, high], else ValueError.
    `1e9`, `3.5`, `0` and `-5` are refused alike: only whole numbers a person would type."""
    def parse(raw):
        try:
            value = int(str(raw).strip())
        except ValueError:
            raise ValueError(f"{raw!r} is not a whole number") from None
        if not low <= value <= high:
            raise ValueError(f"{value} is outside {low}..{high}")
        return value
    return parse


class Setting:
    """One setting: `name` (words in the notes), `default`, `env` (variable name), `file`
    (a path or a callable giving one), and how a value is validated: `values` (the allowed
    strings) or `parse` (text -> value, ValueError when invalid)."""

    def __init__(self, name, default, env, file, values=None, parse=None):
        if (values is None) == (parse is None):
            raise ValueError("a Setting takes exactly one of values= and parse=")
        self.name, self.default, self.env, self._file = name, default, env, file
        self._parse = parse if parse is not None else _member_of(tuple(values))

    @property
    def path(self):
        """The state file's path, as of now."""
        return self._file() if callable(self._file) else self._file

    def parse(self, raw):
        """`raw` as this setting's value; ValueError when it is not valid."""
        return self._parse(raw)

    def read(self, env=None):
        """(value, note). The state file wins, then the environment, then the default.
        An empty file counts as none. Garbage in either falls to the next source with a note;
        when everything fell through to the default after a note, the note ends with
        `using <default>`."""
        return self.resolve(env)[:2]

    def resolve(self, env=None):
        """(value, note, source): read() plus where the value came from, "state file",
        "environment" or "default" (what `igorlmctl gates` shows)."""
        env = os.environ if env is None else env
        notes = []
        raw = self._read_file(notes)
        value = self._valid(raw, f"unknown {self.name} {raw!r} in {self.path}", notes)
        if value is not None:
            return value, "", "state file"
        raw = (env.get(self.env) or "").strip()
        value = self._valid(raw, f"unknown {self.env} {raw!r}", notes)
        if value is not None:
            return value, "; ".join(notes), "environment"
        if notes:
            notes.append(f"using {self.default}")
        return self.default, "; ".join(notes), "default"

    def write(self, value):
        """Write `value` to the state file atomically (the reader never sees a torn write),
        creating the directory. ValueError, with nothing written, for a value `read` would
        refuse."""
        parsed = self._parse(str(value))
        path = self.path
        directory = os.path.dirname(path)
        os.makedirs(directory, exist_ok=True)
        # Imported here, not at the top: the gate hooks only ever read. The host layer's
        # temporary file fails at once in a directory that refuses it (tempfile.mkstemp
        # hangs there on Windows), and its replace outlasts a reader of the file.
        from igorlm.hostos import files as hostfiles
        fd, tmp = hostfiles.create_temp(directory, prefix=f".{os.path.basename(path)}.")
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
                f.write(f"{parsed}\n")
            hostfiles.replace(tmp, path)
        except BaseException:
            _unlink_quiet(tmp)
            raise

    def clear(self):
        """Remove the state file, so the environment and the default speak again."""
        _unlink_quiet(self.path)

    def _read_file(self, notes):
        try:
            with open(self.path, encoding="utf-8") as f:
                return f.read().strip()
        except FileNotFoundError:
            return ""
        except (OSError, UnicodeDecodeError) as e:
            notes.append(_warn(f"{self.name} file {self.path} unreadable ({e})"))
            return ""

    def _valid(self, raw, complaint, notes):
        """The parsed value of a non-empty `raw`, or None (noting `complaint` when invalid)."""
        if not raw:
            return None
        try:
            return self._parse(raw)
        except ValueError:
            notes.append(_warn(complaint))
            return None


def _warn(text):
    """A note as the status views print it. The only place the warning sign is added (T-07
    allows one fully dynamic warning in this module)."""
    return "⚠ " + text


def _member_of(values):
    def parse(raw):
        if raw not in values:
            raise ValueError(f"{raw!r} is not one of: {', '.join(values)}")
        return raw
    return parse


def _unlink_quiet(path):
    try:
        os.unlink(path)
    except FileNotFoundError:
        pass
