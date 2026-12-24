"""One walker over Claude Code's transcripts, for every consumer that reads them.

WHY THIS EXISTS. The cost report's own glob (`<root>/*/*.jsonl`) reached only main session
files. Subagent and workflow transcripts sit deeper, and on the author's workstation they
held $1,526 of October 2026's $2,200 of Claude usage. A recursive `**/*.jsonl` is not the
fix either: workflow `journal.jsonl` files and stray `.jsonl` in project dirs are not
transcripts. So discovery here is by explicit path SHAPE, and anything under a session dir
that matches no shape is counted (`unrecognized`), so a future layout change shows up as a
number in the report instead of as silently missing money.

The layout under each root (default ~/.claude/projects):

    <project>/<session>.jsonl                                         main
    <project>/<session>/subagents/<agent>.jsonl                       subagent
    <project>/<session>/subagents/workflows/<wf>/<agent>.jsonl        workflow
    <project>/<session>/subagents/workflows/<wf>/journal.jsonl        workflow_journal

Transcripts are append-only, so `scan` reads each file's new tail only, and only up to its
last newline: a line the writer has not finished is left for a later scan rather than
parsed, failed and skipped forever. The walker is consumer-agnostic. Each consumer passes
its own cursor dict (and persists it), its own byte needles, and a row callback; a second
consumer (the planned effectiveness analyzer) runs over the same tree without a second walk.
igorlm/statefile.py (`state_lock`, `save_state`, `open_state`) is the safe way for a
consumer to persist its cursor dict when the daemon and the CLI may scan at once.

Stdlib only, like cost.py: `igorlmctl` runs it on the system python3.
"""
import collections
import glob
import json
import os

TranscriptFile = collections.namedtuple(
    "TranscriptFile", "path root kind project session workflow agent")

JOURNAL = "journal.jsonl"
# (kind, path pattern under a root). "workflow" also matches the journal; discover() drops
# it there, because a journal records workflow steps and carries no usage.
SHAPES = (
    ("main", ("*", "*.jsonl")),
    ("subagent", ("*", "*", "subagents", "*.jsonl")),
    ("workflow", ("*", "*", "subagents", "workflows", "*", "*.jsonl")),
    ("workflow_journal", ("*", "*", "subagents", "workflows", "*", JOURNAL)),
)
TRANSCRIPT_KINDS = ("main", "subagent", "workflow")
ALL_KINDS = tuple(k for k, _ in SHAPES)
# The cursor keys the walker owns; every other key in an entry belongs to the consumer.
# "agent" is the transcript stem ("" for a main session); "agent_type" comes from the
# `<stem>.meta.json` Claude Code writes beside a subagent's transcript at spawn.
WALKER_KEYS = ("size", "mtime", "offset", "kind", "project", "session", "workflow", "agent",
               "agent_type")
MAIN_AGENT, UNKNOWN_AGENT = "main", "unknown"
_BLOCK = 1 << 16


def _classify(root, kind, path):
    parts = os.path.relpath(path, root).split(os.sep)
    stem = parts[-1][:-len(".jsonl")]
    if kind == "main":
        return TranscriptFile(path, root, kind, parts[0], stem, "", "")
    workflow = parts[4] if kind in ("workflow", "workflow_journal") else ""
    return TranscriptFile(path, root, kind, parts[0], parts[1], workflow, stem)


def _shape_paths(root, kind, pattern):
    paths = glob.glob(os.path.join(root, *pattern))
    if kind == "workflow":
        paths = [p for p in paths if os.path.basename(p) != JOURNAL]
    return paths


def discover(roots, kinds=TRANSCRIPT_KINDS):
    """Every transcript of the given kinds under each root, classified, in a deterministic
    order (roots in the order given, paths sorted within each root)."""
    out = []
    for root in roots:
        found = []
        for kind, pattern in SHAPES:
            if kind in kinds:
                found += [_classify(root, kind, p) for p in _shape_paths(root, kind, pattern)]
        out += sorted(found, key=lambda tf: tf.path)
    return out


def _session_dirs(root):
    """Directories that belong to a session: a sibling `<name>.jsonl` exists, or the
    directory has a `subagents/` child. A project's other subdirectories are not ours."""
    for d in glob.glob(os.path.join(root, "*", "*", "")):
        d = d.rstrip(os.sep)
        if os.path.isfile(d + ".jsonl") or os.path.isdir(os.path.join(d, "subagents")):
            yield d


def unrecognized(roots, known=None):
    """How many `.jsonl` files under session directories match no known shape. Non-zero
    means Claude Code grew a new layout, and whatever it holds is not being counted.
    `known` is the set of paths discover(roots, ALL_KINDS) returns, when already at hand."""
    if known is None:
        known = {tf.path for tf in discover(roots, kinds=ALL_KINDS)}
    return sum(_odd_jsonl(d, known) for root in roots for d in _session_dirs(root))


def _odd_jsonl(session_dir, known):
    """`.jsonl` files anywhere under one session dir that are not known transcripts."""
    return sum(1 for base, _, names in os.walk(session_dir) for n in names
               if n.endswith(".jsonl") and os.path.join(base, n) not in known)


def _complete_end(f, offset, size):
    """Byte position just past the last newline at or after `offset` (== offset if the tail
    holds no complete line). Scans backwards so a large tail is not read twice."""
    pos = size
    while pos > offset:
        step = min(_BLOCK, pos - offset)
        f.seek(pos - step)
        i = f.read(step).rfind(b"\n")
        if i >= 0:
            return pos - step + i + 1
        pos -= step
    return offset


def _parse(line, stats):
    """A line as a JSON object, or None (counted in stats["parse_errors"])."""
    try:
        row = json.loads(line.decode("utf-8", errors="replace"))
    except ValueError:
        row = None
    if not isinstance(row, dict):
        if stats is not None:
            stats["parse_errors"] = stats.get("parse_errors", 0) + 1
        return None
    return row


def _rows(path, start, end, needles, stats):
    with open(path, "rb") as f:
        f.seek(start)
        pos = start
        for line in f:
            if pos >= end:
                break
            begin, pos = pos, pos + len(line)
            if needles and not any(n in line for n in needles):
                continue
            row = _parse(line, stats)
            if row is not None:
                yield begin, pos, row


def read_complete_lines(path, offset=0, needles=None, stats=None):
    """(iterator of (start, end, row), new_offset) for the complete lines after `offset`.

    Binary, so offsets are byte positions. Only lines ending in a newline are read; a
    trailing partial line is left for the next call. `needles` is an optional tuple of
    bytes: a line containing none of them is skipped without being parsed. Lines that are
    not a JSON object are skipped and counted in `stats["parse_errors"]`. Raises OSError
    if the file cannot be opened."""
    with open(path, "rb") as f:
        end = _complete_end(f, offset, os.fstat(f.fileno()).st_size)
    return _rows(path, offset, end, needles, stats), end


def _new_stats(kinds):
    return {"files": {k: 0 for k in kinds}, "files_read": 0, "bytes_read": 0, "rows": 0,
            "parse_errors": 0, "gone": 0, "resets": 0, "unrecognized": 0}


def agent_type_of(tf):
    """A transcript's agent type: "main" for a main session, else the `agentType` of its
    `<stem>.meta.json`; "unknown" when that file is missing, unreadable or odd."""
    if tf.kind == "main":
        return MAIN_AGENT
    try:
        with open(os.path.join(os.path.dirname(tf.path), tf.agent + ".meta.json"),
                  encoding="utf-8") as f:
            meta = json.load(f)
    except (OSError, ValueError):
        return UNKNOWN_AGENT
    kind = meta.get("agentType") if isinstance(meta, dict) else None
    return kind if isinstance(kind, str) and kind else UNKNOWN_AGENT


def _prepare(files_state, tf, st, on_reset, stats):
    """The cursor entry to read from, or None when the file is untouched since last time.
    The agent type is looked up while the entry has none, or only "unknown" (the meta file
    is written at spawn, so a known type never changes)."""
    entry = files_state.get(tf.path)
    if entry is None:
        entry = files_state[tf.path] = {"offset": 0}
    elif entry.get("size") == st.st_size and entry.get("mtime") == st.st_mtime:
        return None
    elif st.st_size < entry.get("offset", 0):              # truncated or rotated
        stats["resets"] += 1
        if on_reset:
            on_reset(tf, entry)
        entry["offset"] = 0
    entry.update(kind=tf.kind, project=tf.project, session=tf.session, workflow=tf.workflow,
                 agent=tf.agent)
    if entry.get("agent_type", UNKNOWN_AGENT) == UNKNOWN_AGENT:
        entry["agent_type"] = agent_type_of(tf)
    return entry


def _read_into(tf, entry, needles, on_row, stats):
    """Feed the entry's new complete lines to on_row and advance its cursor. On a read
    error the cursor stops after the last row delivered, so nothing is delivered twice."""
    start = done = entry["offset"]
    try:
        rows, end = read_complete_lines(tf.path, start, needles, stats)
        for _, done, row in rows:
            stats["rows"] += 1
            if on_row:
                on_row(tf, entry, row)
    except OSError:
        entry["offset"] = done
        return False
    entry["offset"] = end
    stats["bytes_read"] += end - start
    return True


def _scan_one(files_state, tf, needles, on_row, on_reset, stats):
    try:
        st = os.stat(tf.path)
    except OSError:
        return
    entry = _prepare(files_state, tf, st, on_reset, stats)
    if entry is not None and _read_into(tf, entry, needles, on_row, stats):
        entry["size"], entry["mtime"] = st.st_size, st.st_mtime
        stats["files_read"] += 1


def _drop_gone(files_state, live, on_gone, stats):
    """Cursor entries whose file no longer exists: hand each to on_gone, then drop it."""
    for path in sorted(p for p in files_state if p not in live):
        entry = files_state.pop(path)
        stats["gone"] += 1
        if on_gone:
            on_gone(path, entry)


def scan(files_state, roots, kinds=TRANSCRIPT_KINDS, needles=None, on_row=None,
         on_gone=None, on_reset=None):
    """Incrementally walk every transcript under `roots`, feeding new rows to a consumer.

    `files_state` is the CALLER's cursor dict, {path: entry}; the consumer persists it. Per
    file: an entry whose size and mtime are unchanged is skipped without opening the file;
    a file smaller than its offset was truncated, so `on_reset(tf, entry)` is called and it
    is re-read from 0; otherwise `on_row(tf, entry, row)` is called for each new complete
    row (only rows containing one of `needles`, when given). A path with an entry but no
    file any more gets `on_gone(path, entry)`, and its entry is dropped. The walker owns
    only WALKER_KEYS in each entry; any other key is the consumer's and is left alone.

    Returns stats: files found per kind, files_read, bytes_read, rows, parse_errors, gone,
    resets, and `unrecognized` (see unrecognized())."""
    stats = _new_stats(kinds)
    found = discover(roots, ALL_KINDS)
    live = set()
    for tf in (f for f in found if f.kind in kinds):
        live.add(tf.path)
        stats["files"][tf.kind] += 1
        _scan_one(files_state, tf, needles, on_row, on_reset, stats)
    _drop_gone(files_state, live, on_gone, stats)
    stats["unrecognized"] = unrecognized(roots, known={f.path for f in found})
    return stats


# ---- consumer state files ------------------------------------------------------------
# Each consumer persists its own cursor dict. The lock, atomic save and recovery that make
# that safe across processes (daemon, CLI) live in igorlm/statefile.py.
