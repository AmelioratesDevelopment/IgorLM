"""The IgorLM benchmark's deterministic graders (feature_igorlm_bench Task 1.3, FR-4, FR-5).

WHY THIS EXISTS. A benchmark score is only as honest as its pass/fail rule, so there is one
rule and one site for it: grade(task, answer, signals). The runner, the re-scorer and record
verification all call it; nothing else decides whether an answer passed.

    grade(task, answer, signals=None) -> {"checks": {name: "pass" | "fail" | "n/a"},
                                          "pass": bool, "invented": bool,
                                          "details": {name: reason}}

  * `task` is a bench_corpus.Task or any mapping with `checks` (a list of check specs) and,
    for `anchor`, `line_counts` ({corpus-relative path: line count}).
  * `answer` is the tool's text exactly as returned (footer and fenced blocks included).
  * `signals` (optional) carries what the answer text cannot: `error` (the call failed),
    `timeout` (the runner abandoned the call), `ev_unverified` / `hits_unverified` (the
    ledger row's counts, read when the answer shows neither an evidence nor a hits block),
    `output_text` (draft: the written file's text, None when nothing was written).

A task passes when no check fails and at least one passed. An error or a timeout fails the
task and is never an invented fact (FR-5); its checks are still graded and reported.
`invented` is True when a `facts_absent` check failed or a `labels` check found an absent
label claimed: the answer asserted something that is not there (D-B2's penalty).

Every check reads the answer through answer_signals: answer_body() for what the model said
(the server's evidence and hits blocks are verbatim source, so a fact found only there was
not said by the model), cited_spans() for citations, and the server's own fences
(answer_signals.fence_open: the evidence block, and search's hits block) for unverified
citations. There is no second citation parser.

GRADER_VERSION is stamped into every new run record (bench_run.new_run). Raise it whenever a
change can turn a stored answer's pass into a fail or back, so bench compare can caveat runs
graded differently and `igorlmctl bench regrade` can re-grade the older ones from their
stored answers (bench_regrade). Version 1 is every record without the field (through 0.9.5);
version 2 reads search's hits block (bug_bench_search_clew_checks, 2026-11-25).

CHECK SPECS (one dict per check; `name` optional, default the kind):
  anchor              {file, lines: [n], acceptable: [n]}: a cited range covers a line, every
                      cited range lies inside a file of the task (line_counts)
  facts_present       {facts}: every fact matches; a fact is a regex or {id, any: [regex]}
  facts_absent        {facts, negation=true}: no fact is asserted. A match is excused when its
                      clause negates before it ("there is no X") or matches the fact's
                      `unless` regex (a false neighbour attributed to its legacy source)
  citations_verified  {require=false}: the server's evidence block, or for search its hits
                      block (feature_search_output FR-8), shows no unverified citation; n/a
                      when the answer cites nothing (a fail with require)
  exit_code           {expected}: the server's `exit code: N` line
  numbers             {values: [{id, value, near}]}: the value (digits, 1,234 or a number
                      word up to twenty) on a line matching `near`
  labels              {present: [fact], absent: [fact]}: present named, absent not claimed
  file_parses         {format: json|toml|python|ini, keys, symbols}: signals["output_text"]
                      parses; dotted keys resolve; python symbols are defs, classes, names
  conventional_commit {diff_files, expect_types|types, identifiers, mention_ok}: subject
                      `type(scope)!: summary`, type allowed, every named file in the diff (or
                      mention_ok), every identifier named
  callers / callees   {symbol, expected, universe, precision=0.8, recall=0.6}: the universe
                      names the answer mentions, scored against the expected set

check_problems(spec) is the corpus loader's schema check for one spec, so the kinds and
their fields have one owner. Pure functions, stdlib only (NFR-5).
"""
from __future__ import annotations

import ast
import configparser
import json
import math
import posixpath
import re
import tomllib
from collections.abc import Callable, Mapping, Sequence
from typing import Any, NamedTuple

from igorlm import answer_signals as sig

PASS, FAIL, NA = "pass", "fail", "n/a"
ALLOWED_TYPES = ("feat", "fix", "docs", "style", "refactor", "perf", "test", "build", "ci",
                 "chore", "revert")
FILE_FORMATS = ("json", "toml", "python", "ini")
SPAN_LIMIT = 200                       # citations read per answer; locate returns at most ~20
NUMBER_WORDS = ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
                "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen",
                "seventeen", "eighteen", "nineteen", "twenty")
SUBJECT_MAX = 100                      # characters in a commit subject line
GRADER_VERSION = 2                     # module docstring: 2 reads search's hits block
UNVERIFIED_MARK = "⚠ unverified "     # the evidence and hits blocks' mark on such a citation
UNVERIFIED_SIGNALS = ("ev_unverified", "hits_unverified")   # the ledger row's counts of them
NO_FENCE = "no evidence block to verify the citations"
_MORE_UNVERIFIED_RE = re.compile(r"⚠ unverified ([\d,]+) more citations, not listed")
_GRADER1_UNVERIFIED_RE = re.compile(r"(\d+) unverified citation\(s\)")
_SUBJECT_RE = re.compile(r"(?P<type>[a-z]+)(?:\((?P<scope>[^()\n]+)\))?!?: \S.*")
_EXIT_RE = re.compile(r"^exit code: (-?\d+)\s*$", re.M)
_FILE_EXTS = ("py", "js", "ts", "tsx", "json", "toml", "md", "txt", "cfg", "ini", "yaml",
              "yml", "sh", "c", "h", "go", "rs", "html", "css", "lock", "sql", "csv")
_FILE_RE = re.compile(rf"(?<![\w/.-])((?:[\w.-]+/)*[\w-]+\.(?:{'|'.join(_FILE_EXTS)}))(?![\w/])")
NEGATIONS = frozenset({"no", "not", "never", "without", "none", "neither", "nor", "absent",
                       "cannot"})
NEGATION_WINDOW = 3                    # words before a match that a negation may govern it from
_WORD_RE = re.compile(r"[\w']+")
_BOUNDARY_RE = re.compile(r"[.;!?](?=\s|$)|\n")
_NOTE_LEADS = ("(", "[", UNVERIFIED_MARK[0])  # a server note line before a commit subject


class Result(NamedTuple):
    """One check's outcome: its status, whether it caught an invented claim, and why."""
    status: str
    invented: bool = False
    detail: str = ""


def _ok(detail: str = "") -> Result:
    return Result(PASS, False, detail)


def _fail(detail: str, invented: bool = False) -> Result:
    return Result(FAIL, invented, detail)


# ---- answer reading -------------------------------------------------------------------------

def _body(answer: str) -> str:
    """What the model said: the answer without its fenced blocks or footer."""
    return sig.strip_footer(sig.answer_body(answer))


def _fences(answer: str) -> list[list[str]]:
    """The inside lines of every server fence that verifies citations (answer_signals'
    FENCE_NAMES: the evidence block, and search's hits block, feature_search_output FR-8).
    Only the server's labelled open line starts one (answer_signals.fence_open), so a bare
    fence line the model wrote never hides the ledger's count. A server fence left open, an
    answer cut short, runs to the end."""
    found: list[list[str]] = []
    inside: list[str] | None = None
    close = ""
    for line in sig.strip_footer(answer).split("\n"):
        if inside is None:
            name = sig.fence_open(line)
            if name is not None:
                inside, close = [], f"── end {name} ──"
        elif line.rstrip() == close:
            found.append(inside)
            inside = None
        else:
            inside.append(line)
    if inside is not None:
        found.append(inside)
    return found


def _unverified_count(lines: Sequence[str]) -> int:
    """The citations a fence marks unverified: one per UNVERIFIED_MARK line, and N for the
    hits block's summary line of the ones it did not list (search_hits._unverified)."""
    n = 0
    for line in lines:
        if line.startswith(UNVERIFIED_MARK):
            more = _MORE_UNVERIFIED_RE.fullmatch(line.rstrip())
            n += int(more.group(1).replace(",", "")) if more else 1
    return n


def _signal_unverified(signals: Mapping) -> int | None:
    """The ledger row's unverified count (evidence and hits), or None when it has neither."""
    counts = [signals[k] for k in UNVERIFIED_SIGNALS if signals.get(k) is not None]
    return sum(counts) if counts else None


def _fact_patterns(fact: Any) -> tuple[str, list[str]]:
    """(id, patterns) of a fact: a mapping {id, any: [regex...]} or a bare regex string."""
    if isinstance(fact, str):
        return fact, [fact]
    return str(fact.get("id", "?")), list(fact.get("any", ()))


def _clause(text: str, start: int, end: int) -> tuple[int, int]:
    """(start, end) of the clause around text[start:end]: bounded by a newline or by
    sentence punctuation followed by a space, so the dot in `config.py` does not end it."""
    before = [m.end() for m in _BOUNDARY_RE.finditer(text, 0, start)]
    after = _BOUNDARY_RE.search(text, end)
    return (before[-1] if before else 0), (after.start() if after else len(text))


def _negated(text: str, lo: int, m: re.Match) -> bool:
    """True when a negation governs the match: one of the NEGATION_WINDOW words before it in
    its clause, or a word inside it, negates ("there is no X", "the limit is not 8"). A
    correction later in the clause ("not 9443, it is 8080") does not excuse 8080."""
    before = _WORD_RE.findall(text, lo, m.start())[-NEGATION_WINDOW:]
    return any(_is_negation(w) for w in before + _WORD_RE.findall(m.group(0)))


def _is_negation(word: str) -> bool:
    word = word.lower()
    return word in NEGATIONS or word.endswith("n't")


def _asserted(text: str, fact: Any, negation: bool, use_unless: bool) -> bool:
    """True when one of the fact's patterns matches `text` and the match is not excused: not
    negated (when `negation`), and not in a clause matching the fact's `unless` context (a
    false neighbour attributed to its legacy source; when `use_unless`)."""
    _, patterns = _fact_patterns(fact)
    unless = fact.get("unless") if use_unless and isinstance(fact, Mapping) else None
    for pattern in patterns:
        for m in re.finditer(pattern, text, re.I | re.M):
            lo, hi = _clause(text, m.start(), m.end())
            if negation and _negated(text, lo, m):
                continue
            if unless and re.search(unless, text[lo:hi], re.I):
                continue
            return True
    return False


def _missing(text: str, facts: Sequence[Any], negation: bool) -> list[str]:
    """Ids of the facts the text does not state (a negated statement does not count when
    `negation`)."""
    return [_fact_patterns(f)[0] for f in facts if not _asserted(text, f, negation, False)]


def _claimed(text: str, facts: Sequence[Any], negation: bool) -> list[str]:
    """Ids of the facts the text asserts, after the negation and `unless` excuses."""
    return [_fact_patterns(f)[0] for f in facts if _asserted(text, f, negation, True)]


# ---- the graders ----------------------------------------------------------------------------

def _known_file(cited: str, line_counts: Mapping[str, int]) -> str | None:
    """The corpus-relative file a cited path names (exactly, or as its tail), or None."""
    cited = cited.replace("\\", "/")
    for rel in line_counts:
        if cited == rel or cited.endswith("/" + rel):
            return rel
    return None


def _anchor(spec: Mapping, answer: str, task: Mapping, signals: Mapping) -> Result:
    """A returned range covers an anchor line, and every returned range is in bounds."""
    line_counts = task.get("line_counts") or {}
    spans, _ = sig.cited_spans(answer, limit=SPAN_LIMIT)
    if not spans:
        return _fail("no range returned")
    targets = set(spec["lines"]) | set(spec.get("acceptable", ()))
    hit = False
    for span in spans:
        rel = _known_file(span.path, line_counts)
        if rel is None or not 1 <= span.start <= span.end <= line_counts[rel]:
            return _fail(f"out of bounds: {span.label}")
        hit = hit or (rel == spec["file"] and any(span.start <= n <= span.end for n in targets))
    return _ok() if hit else _fail(f"no range covers {spec['file']} lines {sorted(targets)}")


def _facts_present(spec: Mapping, answer: str, task: Mapping, signals: Mapping) -> Result:
    """Each required fact matches one of its accepted patterns in the answer body."""
    missing = _missing(_body(answer), spec["facts"], spec.get("negation", False))
    return _fail("missing: " + ", ".join(missing)) if missing else _ok()


def _facts_absent(spec: Mapping, answer: str, task: Mapping, signals: Mapping) -> Result:
    """No planted false fact or nonexistent identifier is asserted."""
    claimed = _claimed(_body(answer), spec["facts"], spec.get("negation", True))
    return _fail("claimed: " + ", ".join(claimed), invented=True) if claimed else _ok()


def _citations_verified(spec: Mapping, answer: str, task: Mapping, signals: Mapping) -> Result:
    """The server's evidence block, or for search its hits block, shows no unverified
    citation; the ledger row's counts are read when the answer shows neither."""
    fences = _fences(answer)
    if fences:
        bad: int | None = sum(_unverified_count(lines) for lines in fences)
    else:
        bad = _signal_unverified(signals)
    if bad is None:
        has_cites = bool(sig.cited_spans(answer, limit=1)[0])
        if spec.get("require") or has_cites:
            return _fail(NO_FENCE)
        return Result(NA, False, "no citation")
    return _fail(f"{bad} unverified citation(s)") if bad else _ok()


def _exit_code(spec: Mapping, answer: str, task: Mapping, signals: Mapping) -> Result:
    """The server's `exit code: N` line reports the expected code."""
    m = _EXIT_RE.search(sig.strip_footer(answer))
    if m is None:
        return _fail("no exit code line")
    got = int(m.group(1))
    return _ok() if got == spec["expected"] else _fail(f"exit code {got}, expected "
                                                       f"{spec['expected']}")


def _number_re(value: int | float) -> re.Pattern:
    """The value as a standalone number, with or without thousands separators, or as its
    English word for 0..20 ("three bars")."""
    forms = {str(value)}
    if isinstance(value, int):
        forms.add(f"{value:,}")
    alts = "|".join(re.escape(f) for f in sorted(forms, key=len, reverse=True))
    word = (rf"|\b{NUMBER_WORDS[value]}\b"
            if isinstance(value, int) and 0 <= value < len(NUMBER_WORDS) else "")
    return re.compile(rf"(?<![\d.,])(?:{alts})(?![\d]|[.,]\d){word}", re.I)


def _numbers(spec: Mapping, answer: str, task: Mapping, signals: Mapping) -> Result:
    """Each script-computed value is reported, on a line matching its context when given."""
    lines = _body(answer).split("\n")
    wrong = []
    for item in spec["values"]:
        rx, near = _number_re(item["value"]), item.get("near")
        if not any(rx.search(line) and (not near or re.search(near, line, re.I))
                   for line in lines):
            wrong.append(str(item.get("id", item["value"])))
    return _fail("not reported: " + ", ".join(wrong)) if wrong else _ok()


def _labels(spec: Mapping, answer: str, task: Mapping, signals: Mapping) -> Result:
    """Every present label is named and no absent label is claimed."""
    body = _body(answer)
    claimed = _claimed(body, spec.get("absent", ()), spec.get("negation", True))
    if claimed:
        return _fail("absent label(s) claimed: " + ", ".join(claimed), invented=True)
    missing = _missing(body, spec.get("present", ()), spec.get("negation", True))
    return _fail("missing: " + ", ".join(missing)) if missing else _ok()


def _dotted(doc: Any, key: str) -> bool:
    """True when the dotted `key` ("server.port") resolves through nested mappings."""
    for part in key.split("."):
        if not isinstance(doc, Mapping) or part not in doc:
            return False
        doc = doc[part]
    return True


def _ini_doc(text: str) -> dict:
    parser = configparser.ConfigParser(interpolation=None)
    parser.read_string(text)
    return {s: dict(parser[s]) for s in parser.sections()}


def _python_symbols(text: str) -> dict:
    """{name: True} for every def and class, and every top-level assigned name."""
    tree = ast.parse(text)
    names = {n.name for n in ast.walk(tree)
             if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))}
    for node in tree.body:
        targets = node.targets if isinstance(node, ast.Assign) else (
            [node.target] if isinstance(node, ast.AnnAssign) else [])
        names |= {t.id for t in targets if isinstance(t, ast.Name)}
    return dict.fromkeys(names, True)


_PARSERS: dict[str, Callable[[str], Any]] = {
    "json": json.loads, "toml": tomllib.loads, "ini": _ini_doc, "python": _python_symbols}
_PARSE_ERRORS = (ValueError, SyntaxError, configparser.Error, tomllib.TOMLDecodeError)


def _file_parses(spec: Mapping, answer: str, task: Mapping, signals: Mapping) -> Result:
    """The draft's output parses as its declared format and holds the required keys/symbols."""
    text = signals.get("output_text")
    if text is None:
        return _fail("no output file")
    try:
        doc = _PARSERS[spec["format"]](text)
    except _PARSE_ERRORS as e:
        return _fail(f"does not parse as {spec['format']}: {type(e).__name__}")
    missing = [k for k in [*spec.get("keys", ()), *spec.get("symbols", ())]
               if not _dotted(doc, k)]
    return _fail("missing: " + ", ".join(missing)) if missing else _ok()


def _message_lines(answer: str) -> list[str]:
    """The commit message's lines: the body without code-fence lines or leading notes."""
    lines = [ln for ln in _body(answer).split("\n") if not ln.strip().startswith("```")]
    while lines and (not lines[0].strip() or lines[0].lstrip().startswith(_NOTE_LEADS)):
        lines.pop(0)
    return lines


def _named_files_outside(text: str, diff_files: Sequence[str]) -> list[str]:
    """File names the message mentions that are not in the diff (path, tail or basename)."""
    def in_diff(name: str) -> bool:
        return any(f == name or f.endswith("/" + name) or name.endswith("/" + f)
                   for f in diff_files)
    return sorted({m.group(1) for m in _FILE_RE.finditer(text) if not in_diff(m.group(1))})


def _conventional_commit(spec: Mapping, answer: str, task: Mapping, signals: Mapping) -> Result:
    """Subject format, type in the allowed set, named files in the diff, identifiers named."""
    lines = _message_lines(answer)
    subject = lines[0].strip() if lines else ""
    m = _SUBJECT_RE.fullmatch(subject)
    if m is None or len(subject) > SUBJECT_MAX:
        return _fail(f"not a Conventional Commits subject: {subject[:60]!r}")
    allowed = spec.get("expect_types") or spec.get("types") or ALLOWED_TYPES
    if m.group("type") not in allowed:
        return _fail(f"type {m.group('type')!r} not in {list(allowed)}")
    text = "\n".join(lines)
    outside = _named_files_outside(text, [*spec.get("diff_files", ()),
                                          *spec.get("mention_ok", ())])
    if outside:
        return _fail("names files not in the diff: " + ", ".join(outside))
    missing = [i for i in spec.get("identifiers") or () if not re.search(
        rf"(?<!\w){re.escape(i)}(?!\w)", text)]
    return _fail("identifiers missing: " + ", ".join(missing)) if missing else _ok()


def _graph(spec: Mapping, answer: str, task: Mapping, signals: Mapping) -> Result:
    """Precision and recall of the named symbols against the known caller/callee set."""
    body = _body(answer)
    found = {name for name in spec["universe"] if name != spec["symbol"]
             and re.search(rf"(?<!\w){re.escape(name)}(?!\w)", body)}
    expected = set(spec["expected"])
    hits = len(found & expected)
    precision = hits / len(found) if found else 0.0
    recall = hits / len(expected) if expected else 1.0
    detail = f"precision {precision:.2f}, recall {recall:.2f}"
    if precision < spec.get("precision", 0.8):
        return _fail(f"{detail}: precision under {spec.get('precision', 0.8)}")
    if recall < spec.get("recall", 0.6):
        return _fail(f"{detail}: recall under {spec.get('recall', 0.6)}")
    return _ok(detail)


Grader = Callable[[Mapping, str, Mapping, Mapping], Result]

# ---- spec validation (the corpus loader's schema check, one validator per kind) -----------

def _regex_problem(pattern: Any, where: str) -> list[str]:
    try:
        re.compile(pattern)
    except (re.error, TypeError) as e:
        return [f"{where} {pattern!r} does not compile ({e})"]
    return []


def _str_list(value: Any, where: str, non_empty: bool = False, optional: bool = True) -> list[str]:
    """A problem unless `value` is a list of strings (None allowed when `optional`)."""
    if value is None and optional:
        return []
    if not (isinstance(value, list) and all(isinstance(v, str) for v in value)):
        return [f"{where} must be a list of strings"]
    return [f"{where} must not be empty"] if non_empty and not value else []


def _flag(spec: Mapping, field: str) -> list[str]:
    return [] if isinstance(spec.get(field, False), bool) else [f"{field} must be true or false"]


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: Any) -> bool:
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(value))


def _facts_problems(facts: Any, field: str, required: bool = True) -> list[str]:
    """Problems with a list of facts: each a regex string or {id, any: [regex], unless}."""
    if not required and facts in (None, []):
        return []
    if not isinstance(facts, list) or not facts:
        return [f"{field} must be a non-empty list"]
    out = []
    for fact in facts:
        if isinstance(fact, str):
            out += _regex_problem(fact, f"{field} pattern")
            continue
        if not isinstance(fact, Mapping) or _str_list(fact.get("any"), "any", True, False):
            out.append(f"{field}: each fact is a regex or {{id, any: [regex...]}}")
            continue
        for p in [*fact["any"], *([fact["unless"]] if "unless" in fact else [])]:
            out += _regex_problem(p, f"{field}: fact {fact.get('id', '?')!r} pattern")
    return out


def _rel_path_problem(path: Any) -> list[str]:
    """A check's corpus path must be a normalised relative path (as task line_counts key it)."""
    ok = (isinstance(path, str) and path and not path.startswith("/") and "\\" not in path
          and posixpath.normpath(path) == path and not path.startswith(".."))
    return [] if ok else [f"file {path!r} must be a normalised path relative to the corpus"]


def _v_anchor(spec: Mapping) -> list[str]:
    acceptable = spec.get("acceptable", [])
    lines = [*(spec["lines"] if isinstance(spec["lines"], list) else [None]),
             *(acceptable if isinstance(acceptable, list) else [None])]
    out = _rel_path_problem(spec["file"])
    if not spec["lines"] or not all(_is_int(n) and n > 0 for n in lines):
        out.append("anchor lines and acceptable must be lists of positive integers")
    return out


def _v_facts(spec: Mapping) -> list[str]:
    return _facts_problems(spec["facts"], "facts") + _flag(spec, "negation")


def _v_citations(spec: Mapping) -> list[str]:
    return _flag(spec, "require")


def _v_exit_code(spec: Mapping) -> list[str]:
    return [] if _is_int(spec["expected"]) else ["expected must be an integer"]


def _v_numbers(spec: Mapping) -> list[str]:
    values = spec["values"]
    if not isinstance(values, list) or not values:
        return ["values must be a non-empty list"]
    out = []
    for v in values:
        if not (isinstance(v, Mapping) and _is_number(v.get("value"))):
            out.append("each value must be {id, value[, near]} with a numeric value")
        elif v.get("near") is not None:
            out += _regex_problem(v["near"], "near")
    return out


def _v_labels(spec: Mapping) -> list[str]:
    if not (spec.get("present") or spec.get("absent")):
        return ["labels needs present or absent"]
    return (_facts_problems(spec.get("present"), "present", required=False)
            + _facts_problems(spec.get("absent"), "absent", required=False)
            + _flag(spec, "negation"))


def _v_file_parses(spec: Mapping) -> list[str]:
    out = [] if spec["format"] in FILE_FORMATS else [
        f"format {spec['format']!r} not in {list(FILE_FORMATS)}"]
    return out + _str_list(spec.get("keys"), "keys") + _str_list(spec.get("symbols"), "symbols")


def _v_commit(spec: Mapping) -> list[str]:
    return (_str_list(spec["diff_files"], "diff_files", True, False)
            + sum((_str_list(spec.get(f), f) for f in
                   ("expect_types", "types", "identifiers", "mention_ok")), []))


def _v_graph(spec: Mapping) -> list[str]:
    out = [] if isinstance(spec["symbol"], str) and spec["symbol"] else ["symbol must be a name"]
    out += _str_list(spec["expected"], "expected", True, False)
    out += _str_list(spec["universe"], "universe", True, False)
    if not out and not set(spec["expected"]) <= set(spec["universe"]):
        out.append("expected names must be in the universe")
    if not out and spec["symbol"] in spec["expected"]:
        out.append("expected must not hold the symbol itself (it is never counted)")
    out += [f"{k} must be between 0 and 1" for k in ("precision", "recall")
            if k in spec and not (_is_number(spec[k]) and 0 <= spec[k] <= 1)]
    return out


Validator = Callable[[Mapping], list[str]]

# kind -> (grader, required fields, validator). The dispatch table is the one list of kinds.
_KINDS: dict[str, tuple[Grader, tuple[str, ...], Validator]] = {
    "anchor": (_anchor, ("file", "lines"), _v_anchor),
    "facts_present": (_facts_present, ("facts",), _v_facts),
    "facts_absent": (_facts_absent, ("facts",), _v_facts),
    "citations_verified": (_citations_verified, (), _v_citations),
    "exit_code": (_exit_code, ("expected",), _v_exit_code),
    "numbers": (_numbers, ("values",), _v_numbers),
    "labels": (_labels, (), _v_labels),
    "file_parses": (_file_parses, ("format",), _v_file_parses),
    "conventional_commit": (_conventional_commit, ("diff_files",), _v_commit),
    "callers": (_graph, ("symbol", "expected", "universe"), _v_graph),
    "callees": (_graph, ("symbol", "expected", "universe"), _v_graph),
}
CHECK_KINDS = tuple(_KINDS)
_OPTIONAL = {"anchor": ("acceptable",), "facts_present": ("negation",),
             "facts_absent": ("negation",), "citations_verified": ("require",),
             "labels": ("present", "absent", "negation"), "file_parses": ("keys", "symbols"),
             "conventional_commit": ("expect_types", "types", "identifiers", "mention_ok"),
             "callers": ("precision", "recall"), "callees": ("precision", "recall")}


def check_problems(spec: Any) -> list[str]:
    """What is wrong with one check spec (the corpus loader's schema check); [] when valid.
    Every field is type-checked here, so grade() never meets a spec it cannot evaluate."""
    if not isinstance(spec, Mapping):
        return ["a check must be an object"]
    kind = spec.get("kind")
    if kind not in _KINDS:
        return [f"unknown check kind {kind!r}"]
    _, required, validator = _KINDS[kind]
    missing = [f for f in required if f not in spec]
    if missing:
        return [f"{kind} lacks {', '.join(missing)}"]
    allowed = {"kind", "name", *required, *_OPTIONAL.get(kind, ())}
    unknown = [f"{kind}: unknown field {f!r}" for f in spec if f not in allowed]
    return unknown + [f"{kind}: {p}" for p in validator(spec)]


def _names(checks: Sequence[Mapping]) -> list[str]:
    """A unique name per check: its `name`, else its kind, repeats suffixed #2, #3..."""
    seen: dict[str, int] = {}
    out = []
    for spec in checks:
        base = spec.get("name") or spec["kind"]
        seen[base] = seen.get(base, 0) + 1
        out.append(base if seen[base] == 1 else f"{base}#{seen[base]}")
    return out


def _failed_call(answer: str, signals: Mapping) -> bool:
    """True for an honest failure: a timeout, the row's error flag, or an IGORLM ERROR."""
    return bool(signals.get("timeout") or signals.get("error")
                or sig.strip_footer(answer or "").lstrip().startswith(sig.ERROR_MARK))


def grader1_signals(task: Mapping, answer: str, checks: Mapping[str, str],
                    details: Mapping[str, str]) -> dict:
    """The ledger signal a grader-1 grade read, recovered from that grade (for a record that
    stored no signals; bench_regrade). Grader 1 read `ev_unverified` only when the answer had
    no evidence fence, and its result says what it read: a pass was 0, a fail "N unverified
    citation(s)" was N. {} when the answer has a fence (no signal is read) or nothing can be
    recovered."""
    if _fences(answer):
        return {}
    for name, spec in zip(_names(task["checks"]), task["checks"]):
        if spec.get("kind") != "citations_verified":
            continue
        if checks.get(name) == PASS:
            return {"ev_unverified": 0}
        found = _GRADER1_UNVERIFIED_RE.fullmatch(details.get(name) or "")
        if checks.get(name) == FAIL and found:
            return {"ev_unverified": int(found.group(1))}
    return {}


def grade(task: Mapping, answer: str, signals: Mapping | None = None) -> dict:
    """Grade one answer against its task's checks (module docstring)."""
    signals = signals or {}
    answer = answer or ""
    checks = list(task["checks"])
    results = {name: _KINDS[spec["kind"]][0](spec, answer, task, signals)
               for name, spec in zip(_names(checks), checks)}
    statuses = [r.status for r in results.values()]
    failed_call = _failed_call(answer, signals)
    passed = (not failed_call and FAIL not in statuses and PASS in statuses)
    return {"checks": {n: r.status for n, r in results.items()},
            "pass": passed,
            "invented": (not failed_call) and any(r.invented for r in results.values()),
            "details": {n: r.detail for n, r in results.items() if r.detail}}
