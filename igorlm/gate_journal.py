"""gate_journal — the ONE journal between the IgorLM daemon and the gate hooks.

WHY (feature_igorlm_share_boost A.1, 2026-10-19). The view gates redirect a large ranged
Read or a large Bash view of a source file to `locate`, but they must let through exactly
what IgorLM just pointed Claude at, what IgorLM failed on, and a Read Claude insists
on. The gates are stateless hook processes and never see an answer, so the daemon tells
them through this append-only file in the state dir (~/.local/state/igorlm):

  cite   a range an answer cited and the server verified (locate's ranges, the evidence
         pack's ✓ citations): a Read inside it, ±20 lines, passes for 30 minutes,
  grant  an IgorLM call on these paths (or this repo root) ended in IGORLM ERROR: the
         Read the caller falls back to passes for 10 minutes,
  deny   the Read gate denied this exact input: the same input again within 120 s passes
         (the insist escape).

A record is {"t": epoch, "k": kind, "p": realpath, "a": first line, "b": last line,
"s": session, "h": input hash}, the absent ones left out: paths and numbers, never content.
One O_APPEND write per call, mode 0600, rotated at 512 KB to `.1` with briefing_log's flock
pattern. Paths are compared through same_path() and under(), the one place that knows a
Windows path matches whatever its case or its separators (on Linux both are exact, as ever). Readers scan the last 128 KB across the rotation and skip partial or corrupt lines;
no journal means no records, an unreadable one means None (the gates then allow). The
daemon writes before its tool returns, so a record is on disk before Claude's next call.
Stdlib only: the gates import it on the system python3.
"""
import json
import os
import time

from igorlm import briefing_log

JOURNAL_NAME = "gate-journal.jsonl"
ROTATE_BYTES = briefing_log.ROTATE_BYTES
TAIL_BYTES = 128 * 1024
CITE, GRANT, DENY = "cite", "grant", "deny"
CITE_WINDOW_S, CITE_SLACK = 30 * 60, 20
GRANT_WINDOW_S = 10 * 60
INSIST_WINDOW_S = 120
INSIST_MIN_AGE_S = 1.0          # a repeat comes a model turn later; a parallel twin does not
_GLOB_CHARS = "*?["
_SEPARATORS = tuple(c for c in (os.sep, os.altsep) if c)      # "/" | "\\" and "/"


def journal_path(state=None):
    """The journal file in `state` (default: briefing_log.state_dir(), under $HOME)."""
    return os.path.join(state or briefing_log.state_dir(), JOURNAL_NAME)


def _real(path):
    return os.path.realpath(os.path.expanduser(path))


def same_path(a, b):
    """True when `a` and `b` spell one path on this system: exactly equal on Linux; equal
    whatever the case and the separators on Windows (os.path.normcase is the rule)."""
    return isinstance(a, str) and isinstance(b, str) and os.path.normcase(a) == os.path.normcase(b)


def under(path, root):
    """True when `path` is `root` or lies below it, by same_path()'s rule. A root that only
    shares a name prefix (`/src` and `/srcx`) is not above."""
    if not (isinstance(path, str) and isinstance(root, str)):
        return False
    p, r = os.path.normcase(path), os.path.normcase(root)
    return p == r or p.startswith(r.rstrip(os.sep) + os.sep)


def record(kind, path=None, lo=None, hi=None, session=None, key=None, now=None):
    """One record of `kind`; `path` is realpath'd and absent fields are left out."""
    rec = {"t": time.time() if now is None else now, "k": kind}
    fields = (("p", _real(path) if path else None), ("a", lo), ("b", hi), ("s", session),
              ("h", key))
    rec.update((name, value) for name, value in fields if value is not None)
    return rec


def write(records, state=None):
    """Append `records` in ONE O_APPEND write, rotating first at ROTATE_BYTES. Raises OSError
    when the state dir cannot be written (the Read gate then allows, EC-A7)."""
    if not records:
        return
    state = state or briefing_log.state_dir()
    os.makedirs(state, mode=briefing_log.DIR_MODE, exist_ok=True)
    data = "".join(json.dumps(r, separators=(",", ":")) + "\n" for r in records).encode()
    briefing_log.append_bytes(journal_path(state), data)


def write_quietly(records, state=None):
    """write() for the daemon, whose answer must survive its bookkeeping: True when written,
    False (never an exception) when not."""
    try:
        write(records, state)
    except (OSError, TypeError, ValueError):
        return False
    return True


def grant_root(path):
    """What a grant on `path` covers: the path itself, or a glob's static directory."""
    p = os.path.expanduser(path)
    cut = min((p.index(c) for c in _GLOB_CHARS if c in p), default=None)
    if cut is not None:
        p = p[:cut] if p[:cut].endswith(_SEPARATORS) else os.path.dirname(p[:cut])
    return _real(p or "/")


def input_key(*parts):
    """A 16-hex-digit key for one tool input (the insist escape matches it exactly)."""
    import hashlib                 # here, not at the top: most hook runs never need a key
    return hashlib.sha1(json.dumps(parts, default=str).encode()).hexdigest()[:16]


# ---- reader -------------------------------------------------------------------------------
def _tail_bytes(path, n):
    """(the last `n` bytes of `path`, True when that is the whole file); (b"", True) when the
    file does not exist. Any other OSError propagates."""
    try:
        f = open(path, "rb")
    except FileNotFoundError:
        return b"", True
    with f:
        size = os.fstat(f.fileno()).st_size
        f.seek(max(0, size - n))
        return f.read(n), size <= n


def _row(line):
    """One line as a record, or None when it is not one (junk, a torn write)."""
    try:
        rec = json.loads(line)
    except ValueError:
        return None
    if not isinstance(rec, dict) or not isinstance(rec.get("k"), str):
        return None
    return rec if isinstance(rec.get("t"), (int, float)) else None


def _parse(data, whole):
    """The records in a chunk: the text after the last newline is a torn write or nothing,
    and the first line of a chunk that starts mid-file was cut by the seek."""
    lines = data.split(b"\n")
    lines.pop()
    if not whole and lines:
        lines.pop(0)
    return [rec for rec in map(_row, lines) if rec is not None]


def tail_records(state=None, max_bytes=TAIL_BYTES):
    """The records in the journal's last `max_bytes`, oldest first, read on into `.1` when the
    current file is shorter: [] when there is no journal, None when it cannot be read."""
    path = journal_path(state)
    try:
        data, whole = _tail_bytes(path, max_bytes)
        older = []
        if len(data) < max_bytes:
            older = _parse(*_tail_bytes(path + ".1", max_bytes - len(data)))
    except OSError:
        return None
    return older + _parse(data, whole)


# ---- predicates (each takes the records one tail_records() call returned) ------------------
def _fresh(rec, kind, now, window):
    return rec.get("k") == kind and now - rec["t"] <= window


def _covers(rec, lo, hi, slack):
    a, b = rec.get("a"), rec.get("b")
    return isinstance(a, int) and isinstance(b, int) and a - slack <= lo and hi <= b + slack


def cited_covers(records, path, lo, hi, now, window=CITE_WINDOW_S, slack=CITE_SLACK):
    """True when a cite of `path` from the last `window` seconds holds lines lo..hi, give or
    take `slack` lines at either end."""
    p = _real(path)
    return any(_fresh(r, CITE, now, window) and same_path(r.get("p"), p)
               and _covers(r, lo, hi, slack) for r in records)


def has_grant(records, path, now, window=GRANT_WINDOW_S):
    """True when a grant from the last `window` seconds covers `path` (the path itself, or a
    directory or root above it)."""
    p = _real(path)
    return any(_fresh(r, GRANT, now, window) and under(p, r.get("p")) for r in records)


def denied_recently(records, key, now, window=INSIST_WINDOW_S, min_age=INSIST_MIN_AGE_S):
    """True when the input with this key was denied between `min_age` and `window` seconds
    ago: a repeat after Claude read the denial, not an identical call issued alongside it
    (EC-A8: two parallel identical Reads are both denied)."""
    return any(_fresh(r, DENY, now, window) and r.get("h") == key
               and now - r["t"] >= min_age for r in records)
