"""What Claude did after each IgorLM call: one transcript segment in, records and buckets out.

WHY THIS EXISTS. The 2026-10-09 investigation found that Claude reads the cited file anyway
after about a third of IgorLM answers, and routes around the gates at scale. Its numbers
came from one 350-line scratch function over transcripts that Claude Code deletes after 30
days. This module is that classification as small, pure functions, so it can run on every
settled transcript segment and feed additive day buckets that outlive the transcripts. The
definitions are the plan's Metric Specification (feature_igorlm_effectiveness, D1–D14,
M1–M15); the oracle it must match within NFR-5 is
`.claude/plans/assets/feature_igorlm_effectiveness/oracle/ms_effect.py` + `analyze.py`.

Three steps, all pure:
  classify_segment(log)       -> {"calls", "gate", "bash", "ctrl", "intake", "dreason",
                                 "band"} record lists.
                                 `log` is a list of eff_events.use_summary dicts in position
                                 order; a use's eff_events.result_summary, if any, is under
                                 "res". Every record carries its tool_use `id` (for global
                                 dedupe), its local `day`, its dimensions and counters `m`.
  join_ledger(calls, rows, used) annotates call records with their ledger row (D13) and
                                 returns {row identity: row day} for the rows it used.
  bucket_increments(records, dims) -> {day: {family: {json key: {counter: n}}}}: additive,
                                 sparse, JSON-native. merge_buckets adds them; rollup sums them.

Every rate is a ratio of counters, computed at report time, so any window and any
combination of FAMILY_DIMS can be recomputed from the buckets alone (FR-3). A definition
change bumps METRIC_VERSION so the store starts a new, labelled series (FR-14).

PATHS. Every path in a summary is eff_events' one text for it (igorlm/hostos/spelling.py,
`recorded`: POSIX-shaped on both systems, one text per file), so the rules here are text
rules: equality, `startswith(dir + "/")`, a basename found in an answer. Whatever is compared
with those texts is brought to the same form first: an answer's text when a basename is
looked for in it (`folded`), a path an answer or a ledger row names (`recorded`).

Stdlib only (`igorlmctl` runs it on the system python3); no I/O.
"""
import bisect
import collections
import difflib
import fnmatch
import hashlib
import json
import os
import re

from igorlm import answer_signals as sig
from igorlm import eff_events as ev
from igorlm import gate_kinds
from igorlm.hostos import paths as hostpaths
from igorlm.hostos import spelling

METRIC_VERSION = 1
K = 10                        # D6: the follow-up window, in tool calls
# D8 / premise challenge 1 (open user decision): None = an edit anywhere later in the
# segment makes a read "read for edit" (plan default, matches the baseline). An int bounds
# that lookahead to the next N positions instead. It decides E(f, j) everywhere: M1 vs M1b,
# the M3 cost categories, the M10 controls and grep follow-ups, and M12's *_rr counters.
# Bias: None moves reads toward read-for-edit, which lowers RR and favours IgorLM.
# Read at call time; a bounded value is its own bucket series (series_version).
EDIT_HORIZON = None
FORCED_WINDOW = 3             # a call this close after a gate denial is "forced"
DIRECT_AFTER_WINDOW = 3       # M9a: a `# direct` this close after a denial is after-redirect
GATE_RESPONSE_WINDOW = 5      # M8: positions searched for the response to a denial
M2_SLACK = 5                  # M2: a cited line within 5 lines of the read range is a hit
RERUN_RATIO = 0.6             # M5d / M6: difflib ratio for "the same script"
RERUN_CHARS = 200
REQUERY_SIM = 0.5             # M6: question difflib ratio for a strict re-ask
REQUERY_JACCARD = 0.3         # M6: question word-Jaccard for a strict re-ask
QUESTION_CHARS = 600
LONG_QUESTION, SHORT_QUESTION, MANY_PARTS = 600, 300, 4
JOIN_BEFORE_S, JOIN_AFTER_S = 2.0, 3.0
NOTE_PREFIX = 50
SEARCH_CAP = RUN_CAP = 30_000          # M4: the harness keeps ~30,000 chars of output
DIGEST_CAP_PER_FILE = 100_000          # M4: a whole-file Read is refused above ~100 KB
SMALL_SOURCE, MEDIUM_SOURCE = 8_192, 32_768
READ_OVERHEAD_TOKENS = 100
ERRSIG_PER_TOOL_DAY = 20
REASONS_PER_CATEGORY_DAY = 20          # C.6: distinct `# direct` reason texts kept per day

# feature_igorlm_share_boost A.8: locate is judged by its own L1/L2, a locate after a
# call is the doctrine's next step rather than a re-ask, and a Read inside a located range
# (±LOCATE_SLACK lines, within K) is the outcome locate asked for, never a re-read.
LOCATE_TOOL = "locate"
LOCATE_SLACK = 20
NO_REQUERY_TARGETS = ev.NON_CALL_TOOLS | {"draft", "commit_message", LOCATE_TOOL}
CLEW_SOURCES = frozenset({"clew_digest", "clew_explore"})
# feature_evidence_pack's A/B arm of a call, beyond the ledger's "on" / "holdout" / "off":
# its row predates the field, or the call joined no row.
ARM_PRE, ARM_UNJOINED = "pre", "unjoined"
# feature_offset_gaps_phase5. The capacity footer's arm of a call is its joined row's
# footer_arm ("on", "holdout", "off"); a row without the field, a garbage one, or no row at all
# is FARM_OFF (NFR-4), so a ledger from before the footer reads as no experiment.
_NO_MID = object()            # stands for a call-bearing message that has no id: it ends at once
FARM_OFF = "off"
FARMS = ("on", "holdout", FARM_OFF)
# A Read's line span band (FR-3): ranged Reads by the lines they ask for, a Read with no range
# apart. The view gate's threshold is tuned against these.
BANDS = ("le60", "61-120", "gt120", "whole")
BAND_EDGES = (60, 120)
# M15 intake categories the R4 ratio (IgorLM calls per 100 direct reads) counts, here for the
# footer's exposure windows too: effectiveness.R4_DIRECT / R4_CALLS are these.
R4_DIRECT = ("Read", "Bash", "Bash_direct", "Grep", "Glob")
R4_CALLS = "IgorLM"
# M7 exclusive outcome, in precedence order: the first counter set names the class.
_OUTCOME_RULES = (("rr_full_k", "reread_full"), ("rr_k", "reread_ranged"), ("fbs_k", "fbs"),
                  ("rqs_k", "rqs"), ("rfe_k", "rfe"))
OUTCOME_CLASSES = tuple(cls for _, cls in _OUTCOME_RULES) + ("direct",)
_DEFAULT_HORIZON = object()     # "use EDIT_HORIZON as it is when the call is made"
FAMILY_DIMS = {
    # "arm" (feature_evidence_pack's A/B) was added last, after buckets were first written:
    # rollup reads an older key without it as "pre" (joined) or "unjoined".
    "calls": ("tool", "kind", "project", "model", "ms_model", "origin", "gate", "join", "arm"),
    "gate": ("gate", "kind", "project", "model"),
    "bash": ("kind", "project", "model"),
    "ctrl": ("kind", "project", "model"),
    # "agent" (the agent TYPE: Explore, workflow-subagent, main...; never the per-instance
    # stem, which would add a key per subagent) and "briefed" (briefing_log.BRIEFED_STATES)
    # were appended by feature_subagent_briefing: an older key reads them from DIM_DEFAULTS.
    "intake": ("cat", "kind", "project", "model", "agent", "briefed"),
    "errsig": ("tool", "sig"),
    "ledger": ("tool",),
    # feature_igorlm_share_boost C.6 (D-10): the `# direct` reason texts, by category, for
    # the report's examples. The text is eff_events.reason_text: paths redacted, capped.
    "dreason": ("rc", "rt"),
}
FAMILY_DIMS["locate"] = FAMILY_DIMS["calls"]     # locate calls bucket apart from A1/A2/rr@10
# feature_offset_gaps_round2 Phase 4: a call a joined ledger row puts in a SUB-ROW of the
# per-tool table is bucketed ALSO under ("variant", [tool, variant]), with the counters it
# already adds to its own row, so a sub-row is a subset view and nothing double-counts in
# the rollups that sum `calls` or `locate`. Membership comes from the ledger row alone, so an
# unjoined call, and a row written before the feature, are only in the plain row.
EXCERPT, PASSTHROUGH = "excerpt", "passthrough"
RUN_TOOL = "run_and_digest"
SUB_ROWS = ((LOCATE_TOOL, EXCERPT, "locate (excerpt)"),
            (RUN_TOOL, PASSTHROUGH, "run_and_digest (passthrough)"))
# A pass-through's tool-result text is the command's own output, not an IgorLM answer, so
# once its joined row says so (_attach) the answer-quality signals read from that text are
# cleared: the flags, the error signature, the IGORLM ERROR outcome, the no-flag lift and
# these code-fence counters. The follow-up scans that read the text before the join (a re-read
# of a file the output names, the raw-file fallback, the cited-line hit) stay as they were.
PASSTHROUGH_TEXT_COUNTERS = ("a_code", "a_code_rr")
FAMILY_DIMS["variant"] = ("tool", "variant")
# feature_offset_gaps_phase5: a call is bucketed ALSO under ("footer", [its footer arm]) with the
# counters it adds to its own row, like a sub-row, so the footer A/B reads A1 and the exposure
# counters (fx_*) per arm without touching the "calls" keys. "band" holds the Read span bands.
FAMILY_DIMS["footer"] = ("farm",)
FAMILY_DIMS["band"] = ("band", "kind", "project", "model")
EXCERPT_SPANS = 3                      # the ledger keeps at most this many `excerpted` ranges
# The value of a trailing dimension appended after keys were first written: what the reader
# gives an older key that lacks it, and what the writer stores when it is not supplied. ONE
# table for both sides, so an absent value means the same thing in a key and in a record.
DIM_DEFAULTS = {"agent": "unknown", "briefed": "pre"}
_RECORD_FAMILIES = ("gate", "bash", "ctrl", "intake", "dreason", "band")
# Families whose second dimension is free text: at most `cap` distinct values per value of the
# first dimension and day; the rest pool under `pool` (M14's signature cap, and C.6's reasons).
_CAPPED = {"errsig": (ERRSIG_PER_TOOL_DAY, "other"), "dreason": (REASONS_PER_CATEGORY_DAY, "")}
_REREAD_ATTR = ("rd_full", "rd_ranged", "bs_full", "bs_ranged")
_IDENT_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]{3,}")
_CAMEL_RE = re.compile(r"[a-z][A-Z]")
_DIGIT_RE = re.compile(r"\d")
_WORD_RE = re.compile(r"[\w.+\-]+")         # a basename-shaped run of characters
STOP = set("what where which when that this with from into does have their there about each "
           "every file files line lines function code return returns value values should "
           "would could exact show list find given only also other more than then they them "
           "these those used using uses call calls called answer question please include "
           "including how why whether".split())


# --- coverage and similarity (ported from the oracle) ---------------------------------------
def covers(pattern, path):
    """True when `path` equals, lies under, or matches the glob `pattern` (D5)."""
    if not pattern or not path:
        return False
    if pattern == path:
        return True
    if ev.is_globlike(pattern):
        return fnmatch.fnmatch(path, pattern) or fnmatch.fnmatch(path, pattern.rstrip("/") + "/*")
    return path.startswith(pattern.rstrip("/") + "/")


def overlap(a, b):
    """True when any path of `a` covers any of `b`, or the reverse."""
    return any(covers(x, y) or covers(y, x) for x in a for y in b)


def qsim(a, b):
    """difflib ratio of two texts' first 600 chars, lowercased; 0.0 if either is empty."""
    a, b = (a or "").lower()[:QUESTION_CHARS], (b or "").lower()[:QUESTION_CHARS]
    return difflib.SequenceMatcher(None, a, b).ratio() if a and b else 0.0


def toks(text):
    """Lowercased words of 4+ chars, stop-words removed (M6 Jaccard)."""
    return {w.lower() for w in _IDENT_RE.findall(text or "")} - STOP


def ident_toks(text):
    """Identifier-like tokens: with `_`, a digit, camelCase, or 9+ chars (M5c)."""
    return {w for w in _IDENT_RE.findall(text or "")
            if "_" in w or _CAMEL_RE.search(w) or _DIGIT_RE.search(w) or len(w) >= 9}


def jacc(a, b):
    """Jaccard similarity of two sets; 0.0 if either is empty."""
    return len(a & b) / len(a | b) if (a and b) else 0.0


def _add(counters, key, n=1):
    if n:
        counters[key] = counters.get(key, 0) + int(n)


def _merge_into(dst, src):
    for key, n in src.items():
        _add(dst, key, n)
    return dst


# --- the segment and its calls --------------------------------------------------------------
def _mid(u):
    """A use's message id; None when it has none or a malformed one (D6)."""
    mid = u.get("mid")
    return mid if isinstance(mid, str) and mid else None


def _first_occurrences(log):
    """The log without repeated tool_use ids (D1); a non-string id is never deduplicated."""
    seen, out = set(), []
    for u in log:
        uid = u.get("id")
        if isinstance(uid, str):
            if uid in seen:
                continue
            seen.add(uid)
        out.append(u)
    return out


def _positions(uses, keys):
    """{key: sorted positions, each once} for the keys(u) of every use."""
    index = collections.defaultdict(list)
    for j, u in enumerate(uses):
        for key in keys(u):
            if not index[key] or index[key][-1] != j:
                index[key].append(j)
    return dict(index)


def _holds(positions, q):
    k = bisect.bisect_left(positions, q)
    return k < len(positions) and positions[k] == q


def _fresh_events(reads):
    """(position, path) of every ok read whose file is not edited later, in order."""
    return sorted((j, p) for p, cats in reads.items() for cat, pos in cats.items()
                  if cat != "stale" for j in pos)


class _Basenames:
    """The segment's basenames of 4+ chars (D5 "cited"), so an answer's citations are found
    in one pass over its word runs instead of one substring search per covered path. A
    basename made only of word characters, '.', '+' and '-' can occur only inside one run,
    so the result is exact; any other basename is searched for directly."""

    def __init__(self, paths):
        self.paths_of = collections.defaultdict(list)
        for p in paths:
            base = os.path.basename(p)
            if len(base) >= ev.MIN_CITED_BASENAME:
                self.paths_of[base].append(p)
        self.regular = {b for b in self.paths_of if _WORD_RE.fullmatch(b)}
        self.odd = [b for b in self.paths_of if b not in self.regular]
        self.lengths = sorted({len(b) for b in self.regular})

    def _inside(self, word):
        return {word[k:k + n] for n in self.lengths if n <= len(word)
                for k in range(len(word) - n + 1) if word[k:k + n] in self.regular}

    def cited(self, answer):
        """The basenames among these that occur anywhere in the answer."""
        found = {b for b in self.odd if b in answer}
        for word in set(_WORD_RE.findall(answer)):
            found |= self._inside(word)
        return found


class _Segment:
    """One segment's uses (first occurrence of each id, D1) and the indexes every per-call
    scan shares: edit positions per path (D8), ok-read positions per path and category, the
    fresh reads in order, positions per message (D6), the sorted paths read or edited (for
    prefix lookups) and their basenames."""

    def __init__(self, log, edit_horizon):
        self.uses = _first_occurrences(log)
        self.horizon = edit_horizon
        self.edits = _positions(self.uses, lambda u: u.get("ed", ()))
        self.by_mid = _positions(self.uses, lambda u: [_mid(u)] if _mid(u) else ())
        self.reads = self._read_index()
        self.fresh = _fresh_events(self.reads)
        self.fresh_pos = [j for j, _ in self.fresh]
        self.paths = sorted(set(self.edits) | set(self.reads))
        self.path_set = set(self.paths)
        self.names = _Basenames(self.paths)
        self.strict_calls = collections.defaultdict(list)    # path -> [(position, call idx)]
        self.located = set()          # positions of Reads inside a locate call's ranges
        self.last_call_in = {}        # message id -> position of its last IgorLM call
        for i, u in enumerate(self.uses):
            if _is_call(u) and _mid(u):
                self.last_call_in[_mid(u)] = i

    def res(self, j):
        """The result summary of use j ({} when it has none)."""
        return self.uses[j].get("res") or {}

    def failed(self, j):
        """True when use j's result is an error."""
        return bool(self.res(j).get("err"))

    def denial(self, j):
        """The gate kind when use j was REDIRECTED by an IgorLM gate (D10), else None. The
        bare-direct fix-it is not a redirect (FR-27): R1, compliance, R2's after-a-redirect
        window and the "forced" origin all read this."""
        kind = self.res(j).get("gk")
        return kind if gate_kinds.is_redirect_kind(kind) else None

    def fixit(self, j):
        """True when use j got the Bash gate's bare-`# direct` fix-it (C.5)."""
        return self.res(j).get("gk") == gate_kinds.BASH_BARE_DIRECT

    def edited_after(self, path, j):
        """E(path, j): an edit of path after position j (within the horizon, if bounded)."""
        lst = self.edits.get(path)
        if not lst:
            return False
        k = bisect.bisect_right(lst, j)
        return k < len(lst) and (self.horizon is None or lst[k] <= j + self.horizon)

    def _read_index(self):
        """{path: {category: positions}} of ok reads; category "stale" when the file is
        edited later (E), else "<rd|bs>_<full|ranged>"."""
        index = collections.defaultdict(dict)
        for j, u in enumerate(self.uses):
            if self.failed(j):
                continue
            for p, ranged, via in _reads_at(u):
                fresh = f"{via}_{'ranged' if ranged else 'full'}"
                lst = index[p].setdefault("stale" if self.edited_after(p, j) else fresh, [])
                if not lst or lst[-1] != j:
                    lst.append(j)
        return dict(index)

    def later(self, positions, i, mid):
        """How many of the sorted positions lie after i outside message mid (D6)."""
        n = len(positions) - bisect.bisect_right(positions, i)
        if n and mid is not None:
            own = self.by_mid.get(mid, ())
            n -= sum(1 for q in own[bisect.bisect_right(own, i):] if _holds(positions, q))
        return n

    def window(self, i, end):
        """Positions i+1 .. end-1 not in use i's own assistant message (D6)."""
        mid = _mid(self.uses[i])
        for j in range(i + 1, min(end, len(self.uses))):
            if mid is None or _mid(self.uses[j]) != mid:
                yield j

    def fresh_count_after(self, i):
        """How many fresh-read events lie after position i."""
        return len(self.fresh_pos) - bisect.bisect_right(self.fresh_pos, i)

    def fresh_after(self, i, mid):
        """(position, path) of fresh reads after i outside message mid, in order."""
        for k in range(bisect.bisect_right(self.fresh_pos, i), len(self.fresh)):
            j, path = self.fresh[k]
            if mid is None or _mid(self.uses[j]) != mid:
                yield j, path

    def _prefix_range(self, scope_path):
        """Index range of the paths under scope_path ('0' sorts right after '/')."""
        prefix = scope_path.rstrip("/") + "/"
        return (bisect.bisect_left(self.paths, prefix),
                bisect.bisect_left(self.paths, prefix[:-1] + "0"))

    def under(self, scope_path):
        """The segment's paths one scope entry covers (D5 loose cover; "" covers nothing)."""
        if not scope_path:
            return []
        if ev.is_globlike(scope_path):
            return [p for p in self.paths if covers(scope_path, p)]
        lo, hi = self._prefix_range(scope_path)
        return ([scope_path] if scope_path in self.path_set else []) + self.paths[lo:hi]

    def under_count(self, scope_path):
        """len(under(scope_path)) without building it (an upper bound for a glob)."""
        if not scope_path:
            return 0
        if ev.is_globlike(scope_path):
            return len(self.paths)
        lo, hi = self._prefix_range(scope_path)
        return hi - lo + (scope_path in self.path_set)


class _Call:
    """One IgorLM call (D2) with its scope (D4) and its strict/loose cover tests (D5)."""

    def __init__(self, seg, i):
        self.i, self.u, self.r = i, seg.uses[i], seg.res(i)
        self.mid = _mid(self.u)
        self.tool = self.u.get("ms", "")
        self.scope = self.u.get("sc", [])
        self.explicit = set(self.u.get("ex", ()))
        self.answer = self.r.get("ans", "")
        self.cite_text = spelling.folded(self.answer)     # where a recorded basename is found
        self.raw_texts = list(self.r.get("raw", ()))      # the raw-output paths as printed
        self.raw = set(self.raw_texts) | {spelling.recorded(p) for p in self.raw_texts}
        self.pattern, self.question = self.u.get("pat", ""), self.u.get("q", "")
        self.script = self.u.get("scr", "")
        self.topic = ident_toks(self.pattern + " " + self.question)
        self.seg = seg
        self._names = self._strict_set = None
        self._strict = {}

    def loose(self, path):
        """D5 loose cover: path equals, lies under, or matches the scope."""
        return any(covers(s, path) for s in self.scope)

    def cited_names(self):
        """The segment basenames the answer cites (computed once per call)."""
        if self._names is None:
            self._names = self.seg.names.cited(self.cite_text)
        return self._names

    def cited(self, path):
        """The answer cites path's basename (4+ chars) anywhere (D5)."""
        base = os.path.basename(path)
        if len(base) < ev.MIN_CITED_BASENAME:
            return False
        if base in self.seg.names.paths_of:
            return base in self.cited_names()
        return base in self.cite_text

    def strict(self, path):
        """D5 strict cover: explicitly named, or loosely covered and cited by basename."""
        if path not in self._strict:
            self._strict[path] = path in self.explicit or (
                self.loose(path) and self.cited(path))
        return self._strict[path]

    def strict_paths(self):
        """Every segment path the strict cover holds: its explicit files, and the covered
        paths whose basename the answer cites. Small even for a whole-tree scope."""
        if self._strict_set is None:
            named = (p for b in self.cited_names() for p in self.seg.names.paths_of[b])
            self._strict_set = {p for p in self.explicit if p in self.seg.path_set} | \
                {p for p in named if self.loose(p)}
        return self._strict_set

    def covered_count(self):
        return sum(self.seg.under_count(s) for s in self.scope)

    def covered_paths(self):
        for s in self.scope:
            yield from self.seg.under(s)


def _calls(seg):
    """The segment's IgorLM calls (D2), indexing seg.strict_calls for M3 attribution."""
    calls = [_Call(seg, i) for i, u in enumerate(seg.uses) if _is_call(u)]
    for idx, c in enumerate(calls):
        if c.tool == LOCATE_TOOL:
            continue                      # its follow-up Reads are its outcome, not M3 cost
        for p in c.strict_paths():
            seg.strict_calls[p].append((c.i, idx))
    return calls


def _is_call(u):
    return bool(u.get("ms")) and u["ms"] not in ev.NON_CALL_TOOLS


def _reads_at(u):
    for p, ranged in u.get("rd", ()):
        yield p, ranged, "rd"
    for p, ranged in u.get("br", ()):
        yield p, ranged, "bs"


# --- M1, M1b, M12 edits: reads in a window --------------------------------------------------
def _count_strict(m, w, fresh, ranged, via):
    """Count a strictly covered ok read; True when it is a re-read (not read-for-edit)."""
    if not fresh:
        m["rfe_" + w] = 1
        return False
    m["rr_" + w] = 1
    m[f"rr_{via}_{w}"] = 1
    if not ranged:
        m["rr_full_" + w] = 1
    return True


def _ok_reads(seg, c, j):
    """(path, ranged, channel, fresh) for each ok read at j that is not one of c's raw-output
    files; fresh means the file is not edited later (no E(path, j))."""
    if seg.failed(j) or j in seg.located:
        return []
    return [(p, ranged, via, not seg.edited_after(p, j))
            for p, ranged, via in _reads_at(seg.uses[j]) if p not in c.raw]


def _covered_edit(c, u):
    return any(c.strict(p) for p in u.get("ed", ()))


def _scan_reads(seg, c, end, w):
    """Re-read counters for window w (positions up to `end`) and the first strict re-read
    per channel ("rd" Read tool, "bs" Bash) for M2. Raw-output files are not re-reads."""
    m, first = {}, {}
    for j in seg.window(c.i, end):
        for p, ranged, via, fresh in _ok_reads(seg, c, j):
            if fresh and c.loose(p):
                m["lrr_" + w] = 1
            if c.strict(p) and _count_strict(m, w, fresh, ranged, via):
                first.setdefault(via, (j, p))
        if _covered_edit(c, seg.uses[j]):
            m["ed_" + w] = 1
    return m, first


def _later_reads(seg, c, path):
    """The read categories of path that occur after c, outside its message."""
    return {cat for cat, pos in seg.reads.get(path, {}).items() if seg.later(pos, c.i, c.mid)}


def _count_categories(m, categories):
    """Window-"any" re-read counters from the read categories of one strict path."""
    if "stale" in categories:
        m["rfe_any"] = 1
    for cat in categories - {"stale"}:
        via, kind = cat.split("_")
        m["rr_any"] = m[f"rr_{via}_any"] = 1
        if kind == "full":
            m["rr_full_any"] = 1


def _loose_reread_after(seg, c):
    """lrr_any: a fresh ok read after c, outside its message, of a non-raw covered path.
    Walks whichever is shorter: the covered paths, or the fresh reads after c."""
    if c.covered_count() <= seg.fresh_count_after(c.i):
        return any(p not in c.raw and _later_reads(seg, c, p) - {"stale"}
                   for p in c.covered_paths())
    return any(p not in c.raw and c.loose(p) for _, p in seg.fresh_after(c.i, c.mid))


def _scan_reads_any(seg, c):
    """_scan_reads over the rest of the segment, from the indexes: per strictly covered path,
    which read categories and edits occur later; then one loose re-read lookup. Its cost
    follows the call's citations, not the size of its scope. A strict re-read implies a
    loose one because ingest derives the explicit files from the scope (eff_events.ms_scope),
    so X(c) lies inside P(c)."""
    m = {}
    for p in c.strict_paths():
        _count_categories(m, set() if p in c.raw else _later_reads(seg, c, p))
        if seg.later(seg.edits.get(p, ()), c.i, c.mid):
            m["ed_any"] = 1
    if m.get("rr_any") or _loose_reread_after(seg, c):
        m["lrr_any"] = 1
    return m


# --- M5: fallback ---------------------------------------------------------------------------
def _fb_rawfile(c, v):
    if not c.raw:
        return False
    cmd = spelling.folded(v.get("cmd", ""))
    return any(spelling.folded(r) in cmd for r in c.raw_texts) or \
        any(p in c.raw for p, _ in v.get("rd", ()))


def _fb_named(c, v):
    return any(c.strict(t) for g in v.get("gr", ()) for t in g[0])


def _fb_topic(c, v):
    for g in v.get("gr", ()):
        targets, pat = g[0], g[1]
        if c.scope and pat and overlap(targets, c.scope) and (
                pat == c.pattern or ident_toks(pat) & c.topic):
            return True
    return False


def _fb_rerun(c, v):
    if c.tool != RUN_TOOL or v.get("nm") not in ev.SHELL_TOOLS or not c.script:
        return False
    head = v.get("cmd", "").strip()[:RERUN_CHARS]
    return qsim(c.script.strip()[:RERUN_CHARS], head) >= RERUN_RATIO


def _fb_clew(c, v):
    return c.tool in CLEW_SOURCES and v.get("nm", "").startswith(ev.CLEW_PREFIXES)


def _fb_gitdiff(c, v):
    return c.tool == "commit_message" and v.get("nm") in ev.SHELL_TOOLS and bool(v.get("gd"))


# M5 strict categories, (a)..(f): an event counts once, under its first matching category.
_FALLBACKS = (("rawfile", _fb_rawfile), ("grep_in_named_file", _fb_named),
              ("grep_same_topic", _fb_topic), ("rerun", _fb_rerun),
              ("clew_direct", _fb_clew), ("gitdiff", _fb_gitdiff))


def _loose_grep(c, v):
    return any((c.scope and overlap(g[0], c.scope)) or (c.pattern and g[1] == c.pattern)
               for g in v.get("gr", ()))


def _loose_fallback(c, v):
    """Any grep, glob or Bash read over the loose cover, or a grep for the same pattern."""
    if _loose_grep(c, v):
        return True
    if not c.scope:
        return False
    if any(overlap([p], c.scope) for p, _ in v.get("br", ())):
        return True
    return bool(v.get("gl")) and overlap(v["gl"], c.scope)


def _scan_fallback(seg, c, end):
    """M5 strict fallback categories, their result chars, and loose fallback, in W_K."""
    m = {}
    for j in seg.window(c.i, end):
        v = seg.uses[j]
        cat = next((name for name, test in _FALLBACKS if test(c, v)), None)
        if cat:
            m["fbs_k"] = m["fb_" + cat] = 1
            _add(m, "fb_ch", seg.res(j).get("ch", 0))
        if cat or _loose_fallback(c, v):
            m["lfb_k"] = 1
    return m


# --- M6: re-asks ----------------------------------------------------------------------------
def _same_pattern(c, v):
    return bool(c.pattern) and v.get("pat", "") == c.pattern


def _same_target(c, v):
    """M6 loose: overlapping scope, the same pattern, or (run_and_digest) the same script."""
    if _same_pattern(c, v) or (c.scope and v.get("sc") and overlap(c.scope, v["sc"])):
        return True
    return c.tool == v["ms"] == RUN_TOOL and \
        qsim(c.script, v.get("scr", "")) >= RERUN_RATIO


def _requery(c, v):
    """(loose, strict) re-ask of call c by the later IgorLM use v."""
    if not _same_target(c, v):
        return False, False
    q2 = v.get("q", "")
    strict = (_same_pattern(c, v) or qsim(c.question, q2) >= REQUERY_SIM
              or jacc(toks(c.question), toks(q2)) >= REQUERY_JACCARD)
    return True, strict


def _scan_requery(seg, c, end):
    m = {}
    for j in seg.window(c.i, end):
        v = seg.uses[j]
        if not v.get("ms") or v["ms"] in NO_REQUERY_TARGETS:
            continue
        loose, strict = _requery(c, v)
        if loose:
            m["rql_k"] = 1
        if strict:
            m["rqs_k"] = 1
    return m


# --- M2, M7, M11, M12 -----------------------------------------------------------------------
def _cited_line_hit(seg, c, first):
    """M2 on the first strict re-read in W_K (a Read-tool one if any, else Bash)."""
    pick = first.get("rd") or first.get("bs")
    if not pick:
        return {}
    j, path = pick
    ranges = seg.uses[j].get("lr")
    nums = sig.cited_lines(c.answer, path, spelling.NAME_FLAGS)
    if not ranges or not nums:
        return {}
    hit = any(a - M2_SLACK <= n <= b + M2_SLACK for a, b in ranges for n in nums)
    return {"m2_cmp": 1, "m2_hit": int(hit)}


def _outcome_class(m):
    """M7 exclusive outcome: full re-read > ranged re-read > fallback > re-ask > for-edit."""
    return next((cls for key, cls in _OUTCOME_RULES if m.get(key)), "direct")


def _no_flag_lift(m, flagged):
    if flagged:
        return {}
    out = {"nf": 1}
    for src, dst in (("rr_k", "nf_rr_k"), ("fbs_k", "nf_fbs_k"), ("rqs_k", "nf_rqs_k"),
                     ("x_direct", "nf_direct")):
        _add(out, dst, m.get(src, 0))
    return out


def _question_style(c, reread):
    qn = c.u.get("qn", 0)
    traits = {"q_long": qn >= LONG_QUESTION, "q_short": qn < SHORT_QUESTION,
              "q_parts4": c.u.get("qp", 0) >= MANY_PARTS, "q_cite": c.u.get("qc"),
              "q_exact": c.u.get("qx"), "a_code": c.r.get("code")}
    out = {}
    for name, on in traits.items():
        if on:
            out[name] = 1
            _add(out, name + "_rr", reread)
    return out


def _bare_refs(c):
    """Diagnostic (feature_evidence_pack, deferred): a single-file digest whose answer names
    lines without the file, which therefore get no evidence."""
    one_file = c.tool == "digest" and len(c.scope) == 1 and len(c.explicit) == 1
    return {"blr": 1} if one_file and c.r.get("blr") else {}


def _located_ranges(c):
    """The (path, first, last) ranges a locate answer names."""
    spans, _ = sig.cited_spans(c.answer)
    return [(spelling.recorded(s.path), s.start, s.end) for s in spans if s.valid]


def _read_span(u):
    """(path, first, last) of a Read tool use, else None."""
    rd, lr = u.get("rd"), u.get("lr")
    if u.get("nm") != "Read" or not rd or not lr:
        return None
    return rd[0][0], lr[0][0], lr[0][1]


def _located_read(seg, j, files):
    """(path, first, last) of the ok Read at j when it reads one of `files`, else None."""
    read = _read_span(seg.uses[j])
    return read if read and read[0] in files and not seg.failed(j) else None


def _in_ranges(read, ranges):
    """True when the Read lies inside one located range, give or take LOCATE_SLACK lines."""
    path, a, b = read
    return any(p == path and lo - LOCATE_SLACK <= a and b <= hi + LOCATE_SLACK
               for p, lo, hi in ranges)


def _locate_follow_ups(seg, c):
    """(inside, outside): positions within K after locate call c of ok Reads of a located
    file inside one of its ranges (±LOCATE_SLACK), and of Reads of one outside them all."""
    ranges = _located_ranges(c)
    files, inside, outside = {p for p, _, _ in ranges}, [], []
    for j in seg.window(c.i, c.i + 1 + K):
        read = _located_read(seg, j, files)
        if read:
            (inside if _in_ranges(read, ranges) else outside).append(j)
    return inside, outside


def _mark_located(seg, ctxs):
    """seg.located: every Read a locate call led to, before any call is scored."""
    for c in ctxs:
        if c.tool == LOCATE_TOOL:
            seg.located.update(_locate_follow_ups(seg, c)[0])


def _locate_metrics(seg, c):
    """L1 (a located Read followed) and L2 (a Read of a located file outside every range)."""
    inside, outside = _locate_follow_ups(seg, c)
    return {"l1": int(bool(inside)), "l2": int(bool(outside))}


def _call_metrics(seg, c):
    """Every per-call counter (summed for ok calls only, at bucket time). locate gets the
    standard counters too (feature_offset_gaps_round2 FR-4.2), beside its own L1 and L2: a
    Read inside a located range is not a re-read (seg.located), so what counts as locate's
    re-read is a Read outside every range."""
    m = _standard_metrics(seg, c)
    m.update(_exposure_counters(seg, c))
    if c.tool == LOCATE_TOOL:
        m.update(_locate_metrics(seg, c))
    return m


def _exposure_uses(seg, c):
    """The uses in the exposure of the footer on c's result, in order (feature_offset_gaps_phase5
    FR-7): everything after c's own message (it saw no footer yet) through the next message
    that holds an IgorLM call, whose reads and calls are still ahead of its own result. A
    call-bearing message with no id ends at that one use."""
    closing = None
    for k in range(c.i + 1, len(seg.uses)):
        u, mid = seg.uses[k], _mid(seg.uses[k])
        if closing is None:
            if c.mid is not None and mid == c.mid:
                continue
            if _is_call(u):
                closing = mid if mid is not None else _NO_MID
        elif mid is None or mid != closing:
            break
        yield u


def _exposure_counters(seg, c):
    """The exposure of the footer on c's result, as counters: fx_n 1; fx_reads, the direct
    reads (R4's categories, with a result) and fx_calls, the IgorLM calls, between that
    result and the next IgorLM result; fx_msg 1 and fx_msg2 1 when the next call-bearing
    message carried two or more calls (parallel calls, PAR).

    Each event is counted against the footer Claude had seen last (_exposure_uses). A parallel
    pair is ONE exposure: only the last call of a message opens it. Which arm it counts under
    is the call's farm, known after the ledger join."""
    if c.mid is not None and seg.last_call_in.get(c.mid) != c.i:
        return {}
    m, in_msg = {"fx_n": 1}, 0
    for u in _exposure_uses(seg, c):
        if _is_call(u):
            in_msg += 1
        elif "res" in u and u.get("cat", "other") in R4_DIRECT:
            m["fx_reads"] = m.get("fx_reads", 0) + 1
    if in_msg:
        m.update(fx_calls=in_msg, fx_msg=1, fx_msg2=int(in_msg >= 2))
    return m


def _standard_metrics(seg, c):
    """The counters every call shares: re-reads, fallback, re-ask, outcome, flag lift."""
    end_k = c.i + 1 + K
    m, first = _scan_reads(seg, c, end_k, "k")
    m.update(_scan_reads_any(seg, c))
    m.update(_scan_fallback(seg, c, end_k))
    m.update(_scan_requery(seg, c, end_k))
    m.update(_cited_line_hit(seg, c, first))
    m["x_" + _outcome_class(m)] = 1
    _add(m, "miss_ans_ch", c.r.get("ch", 0) if m.get("rr_k") else 0)
    m.update(_no_flag_lift(m, sig.is_flagged(c.r.get("fl", ()))))
    m.update(_question_style(c, m.get("rr_k", 0)))
    m.update(_bare_refs(c))
    return m


def _origin(seg, i):
    for j in range(i - 1, max(-1, i - 1 - FORCED_WINDOW), -1):
        if seg.denial(j):
            return "forced", seg.denial(j)
    return "chosen", ""


def _outcome(c):
    if "res" not in c.u:
        return "no_result"
    return "err" if c.r.get("err") or c.r.get("mse") else "ok"


def _reads_in_window(seg, c):
    """[path, first, last] of each ok Read within K positions after call c, outside its own
    message. Transient evidence for the excerpt re-read counter, which can only be judged
    once the ledger row (the excerpted ranges) is joined; never bucketed, never persisted."""
    spans = []
    for j in seg.window(c.i, c.i + 1 + K):
        read = _read_span(seg.uses[j])
        if read and not seg.failed(j):
            spans.append(list(read))
    return spans


def _call_record(seg, c):
    rec = _base_record(seg, c)
    if c.tool == LOCATE_TOOL:
        rec["reads_k"] = _reads_in_window(seg, c)
    if c.tool == RUN_TOOL and c.r.get("err"):
        rec["tx_err"] = True      # transient: the harness's is_error, which a pass-through keeps
    return rec


def _base_record(seg, c):
    """A call's record before the transient evidence: identity, outcome, sizes, counters."""
    origin, gate = _origin(seg, c.i)
    return {"id": c.u.get("id"), "day": c.u.get("day", "unknown"), "ts": c.u.get("ts"),
            "res_ts": c.r.get("ts"), "tool": c.tool, "model": c.u.get("mdl", "unknown"),
            "ms_model": c.u.get("msm", "fast"), "origin": origin, "gate": gate,
            "outcome": _outcome(c), "flags": list(c.r.get("fl", ())), "esig": c.r.get("esig"),
            "n_explicit": len(c.explicit), "q_chars": c.u.get("qn", 0),
            "ans_chars": c.r.get("ch", 0), "note_key": c.u.get("nk", ""),
            "footer": c.r.get("ft"), "m": _call_metrics(seg, c), "attr": {}}


# --- M3: re-read cost, charged once ---------------------------------------------------------
def _charged_reads(u):
    """Read-tool reads, plus a Bash command's FIRST read path (its output is charged once)."""
    out = [(p, ranged, "rd") for p, ranged in u.get("rd", ())]
    br = u.get("br")
    if br:
        out.append((br[0][0], br[0][1], "bs"))
    return out


def _nearest_cover(seg, calls, j, path):
    """Index into `calls` of the nearest call before j, in an earlier message, whose strict
    cover holds path; None if there is none. O(log) through seg.strict_calls."""
    covering = seg.strict_calls.get(path, ())
    mid = _mid(seg.uses[j])
    for t in range(bisect.bisect_left(covering, (j,)) - 1, -1, -1):
        idx = covering[t][1]
        if mid is None or calls[idx].mid != mid:
            return idx
    return None


def _charge(seg, calls, records, j, read):
    """Charge the read at j to its nearest strictly covering call, if any (M3)."""
    path, ranged, via = read
    idx = _nearest_cover(seg, calls, j, path)
    if idx is None:
        return
    if seg.edited_after(path, j):
        cat = "rfe"
    else:
        cat = f"{via}_{'ranged' if ranged else 'full'}"
    attr = records[idx]["attr"]
    for w in ("k", "any") if j - calls[idx].i <= K else ("any",):
        _add(attr, f"a_{w}_{cat}_ch", seg.res(j).get("ch", 0))
        _add(attr, f"a_{w}_{cat}_n")


def _attribute(seg, calls, records):
    """M3: each ok read is charged once to its nearest strictly covering call, in the "any"
    view, and in the K view too when that call is within K positions."""
    for j, u in enumerate(seg.uses):
        if not seg.failed(j) and j not in seg.located:
            for read in _charged_reads(u):
                _charge(seg, calls, records, j, read)


# --- M8, M9a, M10, M15: non-call records ----------------------------------------------------
def _family_record(u, m, **extra):
    rec = {"id": u.get("id"), "day": u.get("day", "unknown"), "model": u.get("mdl", "unknown"),
           "m": {k: int(v) for k, v in m.items() if v}}
    rec.update(extra)
    return rec


def _response_read(denied, v, target):
    reads = v.get("rd") or []
    if target and reads and reads[0][0] == target:
        return "ranged_read" if reads[0][1] else "full_read_retry"
    return "read_other_file" if denied.get("nm") == "Read" else "other:Read"


def _response_bash(denied, v):
    """The response class of a shell command (either shell tool; the class names say Bash,
    the channel: eff_events' module docstring) after a denial."""
    if v.get("dr"):
        return "direct"
    if denied.get("nm") in ev.SHELL_TOOLS:
        return "bash_rewritten:" + v.get("bw", "other")
    return "other:Bash"


def _insist(denied, v, kind):
    """The identical Read again after a ranged-read denial: the gate's insist escape."""
    same = v.get("rd") == denied.get("rd") and v.get("lr") == denied.get("lr")
    return kind == gate_kinds.READ_RANGE and v.get("nm") == denied.get("nm") == "Read" and same


def _response_class(denied, v, target, kind=None):
    if _insist(denied, v, kind):
        return "insist"
    name = v.get("nm", "")
    if name.startswith(ev.MS_PREFIX):
        return "complied:" + name[len(ev.MS_PREFIX):]
    if name.startswith(ev.CLEW_PREFIXES):
        return "clew_direct"
    if name == "Read":
        return _response_read(denied, v, target)
    if name in ev.SHELL_TOOLS:
        return _response_bash(denied, v)
    return "other:" + name[:20]


def _response(seg, i):
    """M8: the class of the first tool call after denial i (not ToolSearch, not its message,
    and not a bare-`# direct` call the fix-it refused: it ran nothing, FR-27)."""
    denied, target = seg.uses[i], seg.res(i).get("gt")
    mid = _mid(denied)
    for j in range(i + 1, min(i + 1 + GATE_RESPONSE_WINDOW, len(seg.uses))):
        v = seg.uses[j]
        if (mid is not None and _mid(v) == mid) or v.get("nm") == "ToolSearch" or seg.fixit(j):
            continue
        return _response_class(denied, v, target, seg.denial(i))
    return "none"


def _gate_records(seg):
    """M8: one record per redirect (its response class); a bare-direct fix-it is counted as
    `fixits` only, never as a denial (FR-27)."""
    out = []
    for i, u in enumerate(seg.uses):
        if seg.denial(i):
            resp = _response(seg, i)
            out.append(_family_record(u, {"denials": 1, "resp:" + resp: 1}, gate=seg.denial(i),
                                      tool=u.get("nm", ""), resp=resp))
        elif seg.fixit(i):
            out.append(_family_record(u, {"fixits": 1}, gate=gate_kinds.BASH_BARE_DIRECT,
                                      tool=u.get("nm", "")))
    return out


def _counted_direct(seg, j, u):
    """True when shell use j (Bash or PowerShell) counts as a `# direct` use: marked, and
    not the bare call the fix-it refused (its reasoned retry is the one that counts, FR-27)."""
    return u.get("nm") in ev.SHELL_TOOLS and bool(u.get("dr")) and not seg.fixit(j)


def _direct_counters(seg, j, u):
    """M9a for one counted `# direct` use: pre-emptive or after a redirect, its reason flag
    (`direct_bare` is its complement, `dr and not rs`, for the by-day view), and its category
    as rc:<category> (rca:<category> when after a redirect; C.6)."""
    after = any(seg.denial(p) for p in range(max(0, j - DIRECT_AFTER_WINDOW), j))
    category = u.get("rc") or gate_kinds.BARE
    return {"direct": 1, "direct_after" if after else "direct_pre": 1,
            "direct_reason": u.get("rs"), "direct_bare": int(not u.get("rs")),
            "rc:" + category: 1, "rca:" + category: int(after)}


def _bash_records(seg):
    out = []
    for j, u in enumerate(seg.uses):
        if u.get("nm") not in ev.SHELL_TOOLS:        # the shell channel: both shell tools
            continue
        m = {"bash": 1}
        if _counted_direct(seg, j, u):
            m.update(_direct_counters(seg, j, u))
        out.append(_family_record(u, m))
    return out


def _reason_records(seg):
    """C.6: one dreason record [category, text] per counted `# direct` use with a reason."""
    return [_family_record(u, {"n": 1}, rc=u.get("rc") or gate_kinds.OTHER, rt=u["rt"])
            for j, u in enumerate(seg.uses) if _counted_direct(seg, j, u) and u.get("rt")]


def _read_again(seg, i, path):
    for j in range(i + 1, min(i + 1 + K, len(seg.uses))):
        if not seg.failed(j) and any(q == path for q, _ in seg.uses[j].get("rd", ())):
            return True
    return False


def _read_controls(seg, i):
    """M10 controls: after an ok Read of a file not edited later, is it Read again in K?"""
    m = {}
    if seg.failed(i):
        return m
    for path, ranged in seg.uses[i].get("rd", ()):
        key = "read_ranged" if ranged else "read_full"
        _add(m, key)
        if not seg.edited_after(path, i):
            _add(m, key + "_noedit")
            _add(m, key + "_rr", _read_again(seg, i, path))
    return m


def _grep_followup(seg, i, targets, tokens):
    """(loose, cited): an ok read in W_K of a not-later-edited file under a grep target;
    cited when its basename is in the grep output's token set."""
    loose = cited = 0
    for j in seg.window(i, i + 1 + K):
        if seg.failed(j):
            continue
        for path, _, _ in _reads_at(seg.uses[j]):
            if seg.edited_after(path, j) or not any(covers(g, path) for g in targets):
                continue
            loose = 1
            cited = cited or int(os.path.basename(path) in tokens)
    return loose, cited


def _grep_controls(seg, i):
    """M9b / M10: grep and directory-sweep counters for an ok Bash/Grep grep at i."""
    u = seg.uses[i]
    if u.get("nm") not in ev.SHELL_TOOLS | {"Grep"} or not u.get("gr") or seg.failed(i):
        return {}
    targets = [t for g in u["gr"] for t in g[0]]
    loose, cited = _grep_followup(seg, i, targets, set(seg.res(i).get("tok", ())))
    m = {"grep_calls": 1, "grep_loose": loose, "grep_cited": cited}
    if _has_dir_target(u):
        m.update(dgrep_calls=1, dgrep_loose=loose, dgrep_cited=cited,
                 dgrep_direct=int(bool(u.get("dr"))))
    return m


def _has_dir_target(u):
    """D9 directory sweep (with the ok result _grep_controls requires)."""
    return any(len(g) > 2 and g[2] for g in u.get("gr", ()))


def _ctrl_records(seg):
    out = []
    for i, u in enumerate(seg.uses):
        m = _merge_into(_read_controls(seg, i), _grep_controls(seg, i))
        if m:
            out.append(_family_record(u, m))
    return out


def _band_of(first, last, ranged):
    """The span band of a Read of lines [first, last] (last is first + the limit)."""
    if not ranged:
        return "whole"
    lines = last - first
    return "le60" if lines <= BAND_EDGES[0] else "61-120" if lines <= BAND_EDGES[1] else "gt120"


def _band_records(seg):
    """feature_offset_gaps_phase5 FR-3: one record per ok Read-tool read, by its span band, with
    `edited` when the file is edited later (the same E(path, j) as every re-read counter). A
    Read is the Read tool only: the gate's Bash views are measured by the gate response
    census, and a failed or unanswered Read read nothing."""
    out = []
    for j, u in enumerate(seg.uses):
        span = _read_span(u)
        if span is None or "res" not in u or seg.failed(j):
            continue
        path, first, last = span
        band = _band_of(first, last, bool(u["rd"][0][1]))
        out.append(_family_record(u, {"reads": 1, "edited": seg.edited_after(path, j)},
                                  band=band))
    return out


def _intake_records(seg):
    return [_family_record(u, {"n": 1, "chars": seg.res(j).get("ch", 0)},
                           cat=u.get("cat", "other"))
            for j, u in enumerate(seg.uses) if "res" in u]


def _horizon(edit_horizon):
    """The edit lookahead in force: the argument, or EDIT_HORIZON at call time; None or a
    non-negative int, anything else is a ValueError."""
    horizon = EDIT_HORIZON if edit_horizon is _DEFAULT_HORIZON else edit_horizon
    if horizon is not None and (isinstance(horizon, bool) or not isinstance(horizon, int)
                                or horizon < 0):
        raise ValueError(f"edit horizon must be None or an int >= 0, not {horizon!r}")
    return horizon


def series_version(edit_horizon=_DEFAULT_HORIZON):
    """The bucket series a classification belongs to: METRIC_VERSION, suffixed "-h<N>" when
    the edit lookahead is bounded, so buckets under different horizons never merge (FR-14)."""
    horizon = _horizon(edit_horizon)
    return str(METRIC_VERSION) if horizon is None else f"{METRIC_VERSION}-h{horizon}"


def classify_segment(log, edit_horizon=_DEFAULT_HORIZON):
    """Records for one settled segment (see module docstring). Pure. edit_horizon defaults
    to EDIT_HORIZON as it is at call time; store the result under series_version()."""
    seg = _Segment(log, _horizon(edit_horizon))
    ctxs = _calls(seg)
    _mark_located(seg, ctxs)
    calls = [_call_record(seg, c) for c in ctxs]
    _attribute(seg, ctxs, calls)
    return {"calls": calls, "gate": _gate_records(seg), "bash": _bash_records(seg),
            "ctrl": _ctrl_records(seg), "intake": _intake_records(seg),
            "dreason": _reason_records(seg), "band": _band_records(seg)}


# --- D13: the ledger join -------------------------------------------------------------------
def row_identity(row):
    """A ledger row's identity: its call_id, else a hash of its whole content (ts, tool and
    every other field), so two rows that share (ts, tool) stay distinct."""
    if row.get("call_id"):
        return str(row["call_id"])
    key = json.dumps(row, sort_keys=True, default=str).encode()
    return hashlib.blake2b(key, digest_size=8).hexdigest()


def _as_int(value):
    try:
        return int(value or 0)
    except (TypeError, ValueError):
        return 0


def _capped(rec, source, returned):
    """M4 capped claim of one row: min(source, cap) // 4 - returned // 4."""
    caps = {"search": SEARCH_CAP, RUN_TOOL: RUN_CAP,
            "digest": DIGEST_CAP_PER_FILE * max(1, rec.get("n_explicit", 0))}
    cap = caps.get(rec["tool"])
    return (source if cap is None else min(source, cap)) // 4 - returned // 4


def _variant(rec, row):
    """The sub-row a joined ledger row puts its call in (SUB_ROWS), else None: a locate that
    asked for an excerpt (`excerpt` true), a run_and_digest that returned its small output
    verbatim (`kind` "passthrough" on an ok row; a failed row's `kind` is its failure)."""
    if rec["tool"] == LOCATE_TOOL and row.get("excerpt") is True:
        return EXCERPT
    if rec["tool"] == RUN_TOOL and row.get("kind") == PASSTHROUGH \
            and row.get("ok", True) is not False:
        return PASSTHROUGH
    return None


def _clear_answer_signals(rec):
    """A pass-through record without the answer-quality signals its output text raised (flags,
    error signature, the IGORLM ERROR outcome, PASSTHROUGH_TEXT_COUNTERS): the text is a
    command's output, not an answer. It counts as a no-flag call, and the per-tool flag
    incidence, the no-flag lift, A5 and the error signatures ignore what the command printed.
    What stays is the harness's own is_error (`tx_err`, a failed call), which keeps the error
    outcome and the ERROR flag, and the follow-up scans noted at PASSTHROUGH_TEXT_COUNTERS.
    Called once per record, from _attach (it consumes `tx_err`)."""
    hard = rec.pop("tx_err", False)
    rec["flags"] = ["ERROR"] if hard else []
    for key in PASSTHROUGH_TEXT_COUNTERS:
        rec["m"].pop(key, None)
    if hard:
        return
    rec["esig"] = None
    if rec["outcome"] == "err":
        rec["outcome"] = "ok"
    rec["m"].update(_no_flag_lift(rec["m"], False))


def _excerpted(row):
    """The row's `excerpted` ranges as [normalized path, first, last], at most EXCERPT_SPANS;
    a malformed entry is dropped, never fatal."""
    raw = row.get("excerpted")
    out = []
    for item in raw[:EXCERPT_SPANS] if isinstance(raw, list) else ():
        if isinstance(item, (list, tuple)) and len(item) == 3:
            try:
                out.append([spelling.recorded(str(item[0])), int(item[1]), int(item[2])])
            except (TypeError, ValueError, OverflowError):    # OverflowError: int(float("inf"))
                continue
    return out


def _farm_of(row):
    """A ledger row's capacity-footer arm: its footer_arm when that is "on" or "holdout", else
    FARM_OFF (no field, a garbage value, or an arm that was not an experiment)."""
    arm = row.get("footer_arm")
    return arm if arm in ("on", "holdout") else FARM_OFF


def _attach(rec, rid, row, method, new):
    source, returned = _as_int(row.get("source_bytes")), _as_int(row.get("returned_chars"))
    variant = _variant(rec, row)
    # A pass-through returned the output itself: it saved nothing and claimed nothing, so its
    # capped claim is 0 as its ledger claim is (not the few tokens of header the bytes give).
    capped = 0 if variant == PASSTHROUGH else _capped(rec, source, returned)
    rec.update(join=method, lid=rid, ledger_day=ev.local_day(row.get("ts")),
               arm=str(row.get("evidence_arm") or ARM_PRE), farm=_farm_of(row),
               ledger_ok=row.get("ok", True) is not False, source_bytes=source,
               returned_chars=returned, claim=_as_int(row.get("est_claude_tokens_avoided")),
               capped=capped)
    if variant:
        rec["variant"] = variant
    if variant == PASSTHROUGH:
        _clear_answer_signals(rec)
    if variant == EXCERPT:
        rec["excerpted"] = _excerpted(row)
    new[rid] = rec["ledger_day"]


def _row_time(row):
    """A ledger row's ts when the row is usable (a dict with a str tool and a numeric ts)."""
    if not isinstance(row, dict) or not isinstance(row.get("tool"), str):
        return None
    ts = row.get("ts")
    return ts if isinstance(ts, (int, float)) and not isinstance(ts, bool) else None


def _batch_window(calls):
    """[earliest call ts - 2 s, latest result ts + 3 s]: the only rows this batch can join."""
    times = [t for rec in calls for t in (rec.get("ts"), rec.get("res_ts")) if t is not None]
    return (min(times) - JOIN_BEFORE_S, max(times) + JOIN_AFTER_S) if times else None


def _usable_rows(rows, used, window):
    """{identity: row} for well-formed rows inside the window and not joined before; a
    malformed ledger line is skipped, never fatal."""
    lo, hi = window
    out = {}
    for row in rows:
        ts = _row_time(row)
        if ts is not None and lo <= ts <= hi:
            rid = row_identity(row)
            if rid not in used:
                out.setdefault(rid, row)
    return out


def _join_exact(calls, rows, new):
    by_id = {str(r["call_id"]): rid for rid, r in rows.items() if r.get("call_id")}
    for rec in calls:
        rid = by_id.get(rec.get("footer") or "")
        if rid and rid not in new:
            _attach(rec, rid, rows[rid], "exact", new)


def _compatible(rec, row):
    note, key = str(row.get("note") or ""), rec.get("note_key") or ""
    if note and key and note[:NOTE_PREFIX] != key[:NOTE_PREFIX]:
        return False
    cid, footer = row.get("call_id"), rec.get("footer")
    return not (cid and footer and str(cid) != footer)


def _time_candidates(pending, rows):
    """(|ts(result) - ts(row)|, call index, row id) for every timestamp-window match."""
    by_tool = collections.defaultdict(list)
    for rid, row in rows.items():
        by_tool[row["tool"]].append((row["ts"], rid))
    for lst in by_tool.values():
        lst.sort()
    for ci, rec in enumerate(pending):
        lst = by_tool.get(rec["tool"], [])
        k = bisect.bisect_left(lst, (rec["ts"] - JOIN_BEFORE_S, ""))
        while k < len(lst) and lst[k][0] <= rec["res_ts"] + JOIN_AFTER_S:
            ts, rid = lst[k]
            k += 1
            if _compatible(rec, rows[rid]):
                yield abs(rec["res_ts"] - ts), ci, rid


def _unjoined_with_times(calls):
    return [r for r in calls if "join" not in r and r.get("ts") is not None
            and r.get("res_ts") is not None]


def _join_by_time(calls, rows, new):
    pending = _unjoined_with_times(calls)
    free = {rid: row for rid, row in rows.items() if rid not in new}
    for _, ci, rid in sorted(_time_candidates(pending, free)):
        if "join" not in pending[ci] and rid not in new:
            _attach(pending[ci], rid, free[rid], "ts", new)


def join_ledger(calls, rows, used=frozenset()):
    """Join call records to ledger rows (D13), annotating each record in place with `join`
    ("exact", "ts" or "none"), `arm` (the row's evidence_arm; ARM_PRE for a row without it,
    ARM_UNJOINED with no row) and, when joined, the row's claim, capped claim, sizes, ok and
    day. Exact `call_id` matches go first; then greedy nearest-first timestamp/note matching.
    Rows whose identity is in `used` (joined in an earlier batch) are never reused.
    Only rows inside [earliest call ts - 2 s, latest result ts + 3 s] are considered.
    Returns {row identity: row day} for the rows joined now."""
    window, new = _batch_window(calls), {}
    if window is not None:
        avail = _usable_rows(rows, used, window)
        _join_exact(calls, avail, new)
        _join_by_time(calls, avail, new)
    for rec in calls:
        rec.setdefault("join", "none")
        rec.setdefault("arm", ARM_UNJOINED)
    return new


# --- buckets --------------------------------------------------------------------------------
def _net_counters(rec):
    """M4: claim, capped claim and the follow-up deductions (chars) of a joined ok row."""
    attr = rec["attr"]
    reread = sum(attr.get(f"a_any_{c}_ch", 0) for c in _REREAD_ATTR)
    return {"net_n": 1, "claim": rec["claim"], "capped": rec["capped"],
            "ded_rr_any_ch": reread, "ded_fbs_k_ch": rec["m"].get("fb_ch", 0),
            "ded_rfe_any_ch": attr.get("a_any_rfe_ch", 0)}


def _doctrine_counters(rec):
    """M12: source size against question + answer, for joined ok calls."""
    source, spent = rec["source_bytes"], rec["q_chars"] + rec["ans_chars"]
    return {"j_ok": 1, "j_src_le8k": source <= SMALL_SOURCE,
            "j_src_le32k": source <= MEDIUM_SOURCE,
            "j_read_cheaper": source / 4 <= spent / 4 + READ_OVERHEAD_TOKENS,
            "j_grep_cheaper": source <= spent}


def _health_counters(rec):
    """Outcome (D3), flag incidence (M11) and join health (M13) of any call."""
    out = {"calls": 1, rec["outcome"]: 1}
    if rec["outcome"] != "no_result":
        out.update({"f_" + f: 1 for f in rec.get("flags", ())})
    if rec.get("join", "none") != "none":
        out["joined"] = 1
    elif rec["outcome"] == "err":
        out["err_unlogged"] = 1
    return out


def _same_file(read_path, ledger_path):
    """The Read's absolute path is the ledger's path, or ends with it when the ledger kept the
    path as the caller gave it (relative)."""
    return read_path == ledger_path or (
        not hostpaths.absolute(ledger_path) and read_path.endswith("/" + ledger_path))


def _excerpt_counters(rec):
    """FR-4.2: `ex_n` for an ok call that returned excerpted ranges, `ex_rr` when a Read
    within K overlapped one of them (a whole-file Read overlaps every range): the excerpt
    did not replace the follow-up Read. Judged from the ledger's ranges, so joined calls only."""
    ranges = rec.get("excerpted")
    if not ranges:
        return {}
    hit = any(_same_file(path, ep) and first <= last_e and first_e <= last
              for path, first, last in rec.get("reads_k", ())
              for ep, first_e, last_e in ranges)
    return {"ex_n": 1, "ex_rr": int(hit)}


def _call_counters(rec):
    """A call record's bucket counters: outcome, flags and join health always; the metric
    counters only for ok calls (D3); NET only for rows the ledger marks ok (M4)."""
    out = _health_counters(rec)
    joined = bool(out.get("joined"))
    if rec["outcome"] == "ok":
        _merge_into(_merge_into(out, rec["m"]), rec["attr"])
        _merge_into(out, _excerpt_counters(rec))
        if joined:
            _merge_into(out, _doctrine_counters(rec))
    if joined and rec.get("ledger_ok"):
        _merge_into(out, _net_counters(rec))
    return out


def _key(family, values):
    return json.dumps([str(values.get(d, DIM_DEFAULTS.get(d, "unknown")))
                       for d in FAMILY_DIMS[family]], separators=(",", ":"))


def _capped_slot(family, keys, key):
    """The key to count a capped family's value under: itself, or [first, pool] once that
    first dimension (an errsig's tool, a dreason's category) already has `cap` distinct
    values that day (M14; C.6)."""
    cap, pool = _CAPPED[family]
    first = json.loads(key)[0]
    other = _key(family, dict(zip(FAMILY_DIMS[family], (first, pool))))
    distinct = sum(1 for k in keys if k != other and json.loads(k)[0] == first)
    return other if distinct >= cap else key


def _add_counters(buckets, day, family, key, counters):
    counters = {k: v for k, v in counters.items() if v}
    if not counters:
        return
    keys = buckets.setdefault(day, {}).setdefault(family, {})
    if family in _CAPPED and key not in keys:
        key = _capped_slot(family, keys, key)
    _merge_into(keys.setdefault(key, {}), counters)


def _call_increments(out, rec, dims):
    values = dict(dims, **rec)
    values["join"] = rec.get("join", "none")
    family = "locate" if rec["tool"] == LOCATE_TOOL else "calls"
    counters = _call_counters(rec)
    _add_counters(out, rec["day"], family, _key(family, values), counters)
    if rec.get("variant"):
        key = _key("variant", {"tool": rec["tool"], "variant": rec["variant"]})
        _add_counters(out, rec["day"], "variant", key, counters)
    _add_counters(out, rec["day"], "footer", _key("footer", {"farm": rec.get("farm", FARM_OFF)}),
                  counters)
    if rec["outcome"] == "err" and rec.get("esig"):
        key = _key("errsig", {"tool": rec["tool"], "sig": rec["esig"]})
        _add_counters(out, rec["day"], "errsig", key, {"n": 1})
    if values["join"] != "none":
        _add_counters(out, rec["ledger_day"], "ledger", _key("ledger", rec), {"matched": 1})


def bucket_increments(records, dims=None):
    """Additive day buckets for a segment's records (after join_ledger, if it ran).

    dims supplies the file-level dimensions ({"kind": ..., "project": ...}). Returns
    {day: {family: {json key over FAMILY_DIMS[family]: {counter: n}}}}; zeros are omitted."""
    dims, out = dims or {}, {}
    for rec in records.get("calls", ()):
        _call_increments(out, rec, dims)
    for family in _RECORD_FAMILIES:
        for rec in records.get(family, ()):
            _add_counters(out, rec["day"], family, _key(family, dict(dims, **rec)), rec["m"])
    return out


def merge_buckets(dst, inc):
    """Add the buckets `inc` into `dst` in place (the M14 signature cap applies); returns dst."""
    for day, families in inc.items():
        for family, keys in families.items():
            for key, counters in keys.items():
                _add_counters(dst, day, family, key, counters)
    return dst


def _matches(values, where):
    for dim, want in (where or {}).items():
        got = values.get(dim)
        if (got not in want) if isinstance(want, (set, frozenset, list, tuple)) else got != want:
            return False
    return True


def _group(values, by):
    if by is None:
        return None
    return values[by] if isinstance(by, str) else tuple(values[d] for d in by)


def _key_values(dims, key):
    """{dimension: value} of a bucket key. A key written before a trailing dimension existed
    reads it from DIM_DEFAULTS; a calls key written before "arm" existed reads as ARM_PRE
    when its call joined a ledger row, else ARM_UNJOINED."""
    values = dict(zip(dims, json.loads(key)))
    for dim in dims[len(values):]:
        if dim in DIM_DEFAULTS:
            values[dim] = DIM_DEFAULTS[dim]
    if "arm" in dims and "arm" not in values:
        values["arm"] = ARM_PRE if values.get("join", "none") != "none" else ARM_UNJOINED
    return values


def rollup(buckets, family, by=None, where=None, days=None):
    """Sum a family's counters over `days` (all if None) and keys matching `where`
    ({dim: value or set}). Returns one Counter, or {group: Counter} when `by` names a
    dimension or "day" (group = its value), or a tuple of them (group = a value tuple)."""
    dims = FAMILY_DIMS[family]
    groups = collections.defaultdict(collections.Counter)
    for day, families in buckets.items():
        if days is not None and day not in days:
            continue
        for key, counters in families.get(family, {}).items():
            values = dict(_key_values(dims, key), day=day)
            if _matches(values, where):
                groups[_group(values, by)].update(counters)
    return dict(groups) if by else groups.get(None, collections.Counter())
