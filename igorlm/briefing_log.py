"""The subagent-briefing log: the one owner of its paths, its record format and its reader.

WHY THIS EXISTS. The SubagentStart hook (igorlm/gates/subagent_brief.py) briefs every
subagent on IgorLM at launch. Whether that changes behaviour is measured by the
effectiveness report's R4 (IgorLM calls per 100 direct reads), split into briefed and
unbriefed agents, so every firing is recorded here, one JSON line each:

    {"ts", "agent_type", "agent_id", "session_id", "briefed", "why"}

Writer and reader share this module, so the record shape and `agent_key()` (the one
normalizer between the hook's `agent_id` and a transcript's `agent-<id>` stem) cannot drift.

Files, under ~/.local/state/igorlm (resolved at call time, so a temp HOME isolates them):

    subagent-briefing.log     append-only; each line is one O_APPEND write. Past ROTATE_BYTES
                              it is renamed to `.1` under flock (one old generation is kept).
    subagent-briefing.since   the local day of the first BRIEFED firing: the deploy date.
                              Created once, atomically, and never rewritten. It dates the
                              deploy, not the log's first line, because the log rotates.

Every file is mode 0600. Stdlib only: the hook runs on the system python3, and this is the
only package module it imports.
"""
import collections
import datetime
import json
import os
import time

from igorlm.hostos import files as hostfiles
from igorlm.hostos import locks

LOG_NAME = "subagent-briefing.log"
SINCE_NAME = "subagent-briefing.since"
ROTATE_BYTES = 512 * 1024
MODE = 0o600
DIR_MODE = 0o700
FIELD_CAP = 200                 # a hostile or odd input cannot grow one line without bound
_PREFIX = "agent-"
SUBAGENT_KINDS = ("subagent", "workflow")
BRIEFED_STATES = ("yes", "no", "pre", "unknown", "n/a")
# Firings that were not briefed because IgorLM was not there for the agent: the daemon was
# down (its tools fail), or the agent type has no MCP tools. Such an agent is not a briefing
# candidate, so it reads "n/a", never "no": otherwise "unbriefed" would mostly mean "had no
# IgorLM" and briefed > unbriefed would hold whatever the briefing did.
UNAVAILABLE = frozenset({"daemon-down", "no-mcp-tools"})

# keys: agent keys (agent_key) of every BRIEFED firing still in the log; covered: the first
# local day the log is complete for (None when it holds no line); since: the deploy day;
# unavailable: agent keys of firings in UNAVAILABLE.
Briefing = collections.namedtuple("Briefing", "keys covered since unavailable",
                                  defaults=(frozenset(),))
EMPTY = Briefing(frozenset(), None, None)


# ---- paths ------------------------------------------------------------------------------
def state_dir():
    """~/.local/state/igorlm under the CURRENT $HOME."""
    return os.path.join(os.path.expanduser("~"), ".local", "state", "igorlm")


def log_path(state=None):
    """The log file in `state` (default: state_dir())."""
    return os.path.join(state or state_dir(), LOG_NAME)


def since_path(state=None):
    """The deploy-date file in `state` (default: state_dir())."""
    return os.path.join(state or state_dir(), SINCE_NAME)


def agent_key(raw):
    """The agent's identity as both sides spell it: the hook's agent_id and the transcript
    stem `agent-<id>` reduce to the same key. The ONLY normalizer; a second one drifts."""
    text = raw if isinstance(raw, str) else ""
    return text[len(_PREFIX):] if text.startswith(_PREFIX) else text


# ---- writer -------------------------------------------------------------------------------
def _text(value):
    """A string field, capped at FIELD_CAP; anything else is ""."""
    return value[:FIELD_CAP] if isinstance(value, str) else ""


def record(inp, briefed, why, now=None):
    """One log record for a hook firing. `inp` is the hook's stdin object (anything else
    reads as empty); the raw agent_id is kept, so it can be checked against the stems."""
    inp = inp if isinstance(inp, dict) else {}
    ts = time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime(time.time() if now is None
                                                             else now))
    return {"ts": ts, "agent_type": _text(inp.get("agent_type")),
            "agent_id": _text(inp.get("agent_id")), "session_id": _text(inp.get("session_id")),
            "briefed": bool(briefed), "why": str(why)}


def _open_log(path):
    """A private append-only descriptor on the log, created when absent."""
    return hostfiles.open_append(path, MODE)


def _same_file(path, fd):
    """True while `path` still names the file open on `fd` (nobody rotated it meanwhile)."""
    try:
        st = os.stat(path)
    except OSError:
        return False
    fst = os.fstat(fd)
    return (st.st_dev, st.st_ino) == (fst.st_dev, fst.st_ino)


def _rotate(path, fd):
    """Rename the full log to `.1` under an exclusive flock on it, then return a descriptor
    on a fresh log. A writer that cannot take the lock (someone else is rotating), or finds
    the file already renamed, rotates nothing; a line written to the old file survives in
    `.1`, so no line is ever lost."""
    try:
        locks.acquire(fd)
    except OSError:
        return fd
    try:
        if _same_file(path, fd) and os.fstat(fd).st_size >= ROTATE_BYTES:
            hostfiles.replace(path, path + ".1")
    finally:
        locks.release(fd)
    fresh = _open_log(path)          # opened first: if this raises, the caller still owns fd
    os.close(fd)
    return fresh


def _mark_since(state, day):
    """Create the since file holding `day`, exactly once: written to a private temp name,
    then hard-linked into place, which fails if it already exists. Never rewritten."""
    path = since_path(state)
    if os.path.exists(path):
        return
    tmp = f"{path}.{os.getpid()}.tmp"
    try:
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | hostfiles.O_BINARY, MODE)
        try:
            os.write(fd, (day + "\n").encode())
        finally:
            os.close(fd)
        os.link(tmp, path)
    except FileExistsError:
        pass
    finally:
        _unlink_quietly(tmp)


def _unlink_quietly(path):
    try:
        os.unlink(path)
    except FileNotFoundError:
        pass


def append_bytes(path, data):
    """`data` appended to the 0600 file at `path` as ONE O_APPEND write, after rotating the
    file to `.1` when it has reached ROTATE_BYTES (_rotate's flock pattern). Shared with the
    gate journal (igorlm/gate_journal.py). Raises OSError."""
    fd = _open_log(path)
    try:
        if os.fstat(fd).st_size >= ROTATE_BYTES:
            fd = _rotate(path, fd)
        os.write(fd, data)
    finally:
        os.close(fd)


def append(rec, state=None):
    """Append one record as a single O_APPEND write, rotating first when the log has
    reached ROTATE_BYTES; a briefed record dates the deploy. Raises OSError when the state
    dir is not writable (the hook catches it and briefs anyway)."""
    state = state or state_dir()
    os.makedirs(state, mode=DIR_MODE, exist_ok=True)
    append_bytes(log_path(state), (json.dumps(rec, separators=(",", ":")) + "\n").encode())
    if rec.get("briefed"):
        _mark_since(state, rec["ts"][:10])


# ---- reader -------------------------------------------------------------------------------
def _records(path):
    """Every well-formed record in one log generation ([] when it cannot be read)."""
    try:
        with open(path, errors="replace") as f:
            rows = [_row(line) for line in f]
    except OSError:
        return []
    return [r for r in rows if r is not None]


def _row(line):
    """One log line as a dict, or None when it is not a JSON object."""
    try:
        row = json.loads(line)
    except ValueError:
        return None
    return row if isinstance(row, dict) else None


def _day(ts):
    """The local day ("YYYY-MM-DD") a record's ts starts with, or None when that is not a
    real date. Parsed, not pattern-matched: one impossible date in a state file must never
    raise in the report."""
    if not isinstance(ts, str):
        return None
    try:
        day = datetime.date.fromisoformat(ts[:10]).isoformat()
    except ValueError:
        return None
    return day if day == ts[:10] else None


def _next_day(day):
    return (datetime.date.fromisoformat(day) + datetime.timedelta(days=1)).isoformat()


def _read_since(state):
    """The deploy day from the since file, or None (absent, unreadable or not a date)."""
    try:
        with open(since_path(state)) as f:
            return _day(f.read().strip())
    except OSError:
        return None


def _keys(rows, wanted):
    """The non-empty agent keys of the rows `wanted(row)` accepts."""
    keys = (agent_key(r.get("agent_id")) for r in rows if wanted(r))
    return frozenset(k for k in keys if k)


def _covered(rows, rotated):
    """The first day the rows fully cover: their oldest day, or the day after it once a
    rotation has dropped the lines before them (that day is then only partly covered)."""
    days = [d for d in (_day(r.get("ts")) for r in rows) if d]
    if not days:
        return None
    return _next_day(min(days)) if rotated else min(days)


def load(state=None):
    """The log as the effectiveness scan needs it, read once per scan (see Briefing)."""
    state = state or state_dir()
    old = log_path(state) + ".1"
    rows = _records(old) + _records(log_path(state))
    return Briefing(keys=_keys(rows, lambda r: r.get("briefed") is True),
                    covered=_covered(rows, os.path.exists(old)), since=_read_since(state),
                    unavailable=_keys(rows, lambda r: r.get("why") in UNAVAILABLE))


def _is_day(day):
    return _day(day) == day


def _before(day, since):
    """True for a record before the deploy day, or when there is no deploy yet."""
    return since is None or (_is_day(day) and day < since)


def _after_deploy(key, day, briefing):
    """yes / n/a (IgorLM unavailable at spawn) / unknown / no, for a post-deploy record."""
    if key and key in briefing.keys:
        return "yes"
    if key and key in briefing.unavailable:
        return "n/a"
    if not _is_day(day) or briefing.covered is None or day < briefing.covered:
        return "unknown"
    return "no"


def briefed_state(kind, agent, day, briefing):
    """Was this transcript's agent briefed, for a record on local `day`? One of:
    "n/a" (not a subagent, or IgorLM was unavailable to it at spawn), "pre" (before the
    deploy day, or no deploy yet), "yes" (its key is in the log as briefed), "unknown" (the
    log does not reach back to that day), "no" otherwise (IgorLM was there, the agent was
    not briefed)."""
    if kind not in SUBAGENT_KINDS:
        return "n/a"
    if _before(day, briefing.since):
        return "pre"
    return _after_deploy(agent_key(agent), day, briefing)
