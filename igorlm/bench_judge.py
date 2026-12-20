"""The IgorLM benchmark's opt-in frontier judge (feature_igorlm_bench Phase 3).

WHAT IT DOES. Deterministic graders (bench_grade) decide most of a benchmark answer. Four
tools also produce open-ended prose (the corpus marks those tasks with a `rubric`), and for
them a frontier model judges the answer against a frozen rubric. The judge is opt-in
(`igorlmctl bench judge RUN_ID`, or `bench --judge`), runs only after it prints a cost
estimate and gets consent, and never rescues a task that failed its deterministic checks.

REPRODUCIBILITY COMES FROM THE STORE, NOT FROM RE-ASKING (Task 3.1, register row 3.1).
Thinking cannot be disabled on the pinned judge, so its verdicts are not deterministic.
Every verdict is therefore stored twice: in the run file and in a verdict cache keyed by
sha256(judge version, task id, task version, normalised answer). A cached verdict is reused
with no API call, so re-scoring a judged run costs $0 and needs neither the SDK nor a key.
The judge version is "<calibration id>-<model without claude->-<rubric version>", for
example "c1a2b3c4d-opus-5-5-r1": changing the model, the rubric or the calibration labels
makes a new judge version, and verdicts are compared only within one version.

THE JUDGE (D-B4). `claude-opus-5-5`, pinned by id, with `claude-sonnet-5-5` as the only
fallback. Either is accepted for official records only after calibration against maintainer
labels reaches 90% agreement and Cohen's kappa 0.7 pooled, and 80% agreement on every judged
tool on its own (Task 3.4); the accepted judge versions
are listed in bench_judges/accepted.json, which maintainers commit. The request is one
structured-output call per item at effort `low`, with the rubric as a cached system block.
Server-side refusal fallbacks are deliberately NOT enabled: a fallback would silently swap
the judge model mid-run and break the one-version rule. A refusal is stored as
`judge_refused` instead, excluded from the judged pass and counted (EC-14).

THE SDK IS OPTIONAL (D-B5, NFR-5). `anthropic` is listed in requirements-bench.txt for
maintainers and imported only inside SdkTransport. Credentials are the SDK's own resolution
(ANTHROPIC_API_KEY first); IgorLM only checks that some source is present, never reads a
key into its own variables, never logs it and never writes it.

PRICES HAVE ONE HOME. Estimates and actual spend are priced through cost.py's pricing table
(cost.load_pricing, the operator's pricing.toml merged over the defaults).

Stdlib only at import time (the SDK is a lazy import).
"""
from __future__ import annotations

import argparse
import dataclasses
import datetime as _dt
import glob
import hashlib
import json
import os
import re
import sys
import time
from typing import Any, Callable, Iterable, Mapping, Protocol, Sequence, TextIO

# Run as a script, sys.path[0] is igorlm/; the package import needs the repo root (the
# same shim as cost.py and balancer.py).
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from igorlm import briefing_log  # noqa: E402
from igorlm import cost  # noqa: E402
from igorlm import statefile  # noqa: E402
from igorlm.hostos import files as hostfiles  # noqa: E402

# ---- the judge's identity (D-B4) -------------------------------------------------------
DEFAULT_MODEL = "claude-opus-5-5"
FALLBACK_MODEL = "claude-sonnet-5-5"
JUDGE_MODELS = (DEFAULT_MODEL, FALLBACK_MODEL)
RUBRIC_VERSION = "r1"
# The rubric is frozen: an edit under the same version is refused, so a changed rubric
# always becomes a new rubric version (and so a new judge version).
# 2026-12-17: re-pinned in place once, for the product rename (feature_rename_project D-9). The
# rubric names the product on two lines; nothing else in it changed. Before: 66022414...1269.
RUBRIC_SHA256 = "3db57c782002d09342a07c62811d1981deac85d7dcecc39138ce176150535502"
JUDGE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "bench_judges")
REGISTRY_ENV = "IGORLM_BENCH_JUDGES"          # tests point the accepted list elsewhere
UNCALIBRATED = "uncal"
EFFORT = "low"
# Thinking counts toward max_tokens; the verdict JSON itself is small.
MAX_TOKENS = 8000

# ---- rubric v1 -------------------------------------------------------------------------
CRITERIA = ("answers_question", "faithful", "complete", "concise")
GATING = CRITERIA[:3]                            # concise is reported, not gating
PASS, FAIL, REFUSED = "pass", "fail", "judge_refused"
# Written into a judged run's task that should have a verdict and has none yet (a stop
# part-way, --limit, an unusable reply): combine() excludes it instead of passing it.
UNJUDGED = "unjudged"
CAL_PREFIX = "cal:"                              # calibration cache keys never serve a run
VERDICT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {c: {"type": "object",
                       "properties": {"pass": {"type": "boolean"},
                                      "reason": {"type": "string"}},
                       "required": ["pass", "reason"],
                       "additionalProperties": False} for c in CRITERIA},
    "required": list(CRITERIA),
    "additionalProperties": False,
}

# ---- prompt bounds and the estimate ----------------------------------------------------
CHARS_PER_TOKEN = 4                              # the ledger's own approximation
EXCERPT_MAX_CHARS = 12_000                       # the plan's 3K-token source excerpt
ANSWER_MAX_CHARS = 24_000
REASON_MAX_CHARS = 300
OUTPUT_TOKENS_EST = 800                          # thinking at effort low + the JSON
# The Message Batches API bills every token class at half price. This is a billing rule
# of the API, not a rate; it belongs beside cost.py's speed multiplier when that table
# grows a batch entry.
BATCH_PRICE_FACTOR = 0.5
_TAGS = ("question", "reference", "source_excerpt", "file", "candidate_answer")
_CLOSING_TAG = re.compile(r"</(" + "|".join(_TAGS) + r")", re.IGNORECASE)
_GLOB_CHARS = re.compile(r"[*?\[]")
DEFAULT_QUESTIONS = {
    "commit_message": "Write a Conventional Commits message for the staged diff.",
    "draft": "Draft the requested file.",
}
GENERIC_QUESTION = "Complete the task."
USAGE_KEYS = cost._TOKENS                        # the billed token classes, one home

# ---- pacing ----------------------------------------------------------------------------
MAX_PAUSES = 6                                   # rate-limit pauses per item, after the SDK's
MAX_PAUSE_S = 120.0                              # own retries
DEFAULT_PAUSE_S = 30.0
BATCH_POLL_S = 30.0

# ---- calibration (Task 3.4) ------------------------------------------------------------
ACCEPT_AGREEMENT = 0.90
ACCEPT_KAPPA = 0.70
# Besides the pooled bar, every judged tool must agree this well on its own, so one tool
# near chance cannot hide inside a good pool (coordinator decision on gate L10).
ACCEPT_TOOL_AGREEMENT = 0.80
LABELS_PER_TOOL = 40
# The judged tools a calibration must cover; equal to bench_corpus.JUDGED_TOOLS (the test
# suite checks it once both are on one branch).
CALIBRATION_TOOLS = ("digest", "draft", "commit_message", "clew_explore")

# ---- credentials (presence only; the SDK resolves and reads them) ----------------------
CREDENTIAL_ENV = ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_PROFILE",
                  "ANTHROPIC_FEDERATION_RULE_ID")
INSTALL_HINT = ("the judge needs the anthropic SDK, which IgorLM does not install for "
                "users; maintainers: <repo>/.venv/bin/pip install -r requirements-bench.txt")
NO_CREDENTIALS = ("no Anthropic credentials found: set ANTHROPIC_API_KEY (or run `ant auth "
                  "login`); IgorLM never stores a key")
_RUN_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


class JudgeError(Exception):
    """The judge cannot proceed; the message says why."""


class JudgeUnavailable(JudgeError):
    """No SDK, no credentials, a refused request, or no connection for an uncached item."""


class ReplyError(JudgeError):
    """A reply that is not a usable verdict. It was billed, so it carries its usage."""

    def __init__(self, message: str, usage: Mapping[str, int] | None = None):
        super().__init__(message)
        self.usage = dict(usage or {})


class RateLimited(JudgeError):
    """HTTP 429 after the SDK's own retries; `retry_after` is in seconds."""

    def __init__(self, retry_after: float = DEFAULT_PAUSE_S):
        super().__init__(f"rate limited (retry after {retry_after:.0f} s)")
        self.retry_after = retry_after


# ---- value types -----------------------------------------------------------------------

@dataclasses.dataclass(frozen=True)
class JudgeConfig:
    """Which judge asks: the model, the rubric version and the calibration behind it."""
    model: str
    rubric_version: str
    calibration_id: str
    effort: str = EFFORT
    max_tokens: int = MAX_TOKENS

    @property
    def version(self) -> str:
        """The judge version every verdict and record carries."""
        return f"{self.calibration_id}-{self.model.removeprefix('claude-')}-{self.rubric_version}"


@dataclasses.dataclass(frozen=True)
class JudgeTask:
    """What the judge needs from one corpus task: the question, the maintainer's reference
    and a bounded excerpt of the sources, as ((label, text), ...)."""
    id: str
    version: Any
    tool: str
    question: str
    reference: str
    excerpt: tuple[tuple[str, str], ...] = ()


@dataclasses.dataclass(frozen=True)
class Reply:
    """One judge response, reduced to what a verdict needs."""
    stop_reason: str | None
    model: str
    text: str
    usage: Mapping[str, int]
    refusal_category: str | None = None


@dataclasses.dataclass(frozen=True)
class Estimate:
    """The priced estimate shown before any spend."""
    items: int
    input_tokens: int
    output_tokens: int
    usd: float
    usd_batch: float


@dataclasses.dataclass(frozen=True)
class PlanItem:
    """One item to judge: where it goes (`index` into the run's tasks or the labels), the
    task, the answer, its cache key and its prompt block."""
    index: int
    task: JudgeTask
    answer: str
    key: str
    block: str


@dataclasses.dataclass
class JudgePlan:
    """The selected items, the verdicts already cached for them, and how many judged tasks
    were skipped because they failed their deterministic checks."""
    items: list[PlanItem]
    cached: dict[str, dict]
    skipped: int = 0
    judgeable: dict[int, str] = dataclasses.field(default_factory=dict)  # run index -> key

    @property
    def pending(self) -> list[PlanItem]:
        """Items with no cached verdict, one per cache key: the only ones that cost money."""
        seen: set[str] = set()
        out = []
        for i in self.items:
            if i.key not in self.cached and i.key not in seen:
                seen.add(i.key)
                out.append(i)
        return out


@dataclasses.dataclass
class Outcome:
    """What one judging session asked and spent."""
    verdicts: dict[str, dict] = dataclasses.field(default_factory=dict)
    usage: dict[str, int] = dataclasses.field(default_factory=lambda: dict.fromkeys(USAGE_KEYS, 0))
    errors: int = 0
    drift: int = 0
    batch: bool = False
    stopped: str | None = None
    older: int = 0                    # paid batch verdicts for an older judge: cached only
    older_judge: str | None = None
    usd: float = 0.0                  # priced where each part ran (model, batch or not)

    @property
    def fresh(self) -> int:
        """Verdicts asked (not cached) in this session."""
        return len(self.verdicts)

    @property
    def refused(self) -> int:
        """Fresh verdicts that are judge refusals."""
        return sum(1 for v in self.verdicts.values() if is_refused(v))

    def add_usage(self, usage: Mapping[str, int]) -> None:
        """Count a billed reply's tokens."""
        for k in USAGE_KEYS:
            self.usage[k] += int(usage.get(k, 0) or 0)

    def add(self, verdict_doc: dict, cfg: JudgeConfig) -> None:
        """Record a fresh verdict, its usage, and a response model that drifted from the pin."""
        self.verdicts[verdict_doc["key"]] = verdict_doc
        self.add_usage(verdict_doc.get("usage") or {})
        if verdict_doc.get("model") != cfg.model:
            self.drift += 1


class Transport(Protocol):
    """The judge's connection port. SdkTransport is the real one; the test suite's TM-2
    stand-in is the only other."""

    def ask(self, params: dict[str, Any]) -> Reply:
        """One Messages API request with `params`; raises RateLimited / JudgeError."""

    def submit(self, requests: list[dict[str, Any]]) -> str:
        """Create a Message Batch of {custom_id, params}; returns the batch id."""

    def collect(self, batch_id: str) -> dict[str, Reply | None]:
        """Wait for the batch to end; custom_id -> Reply, or None when that item failed."""


def _stdin() -> TextIO:
    return sys.stdin


def _stdout() -> TextIO:
    return sys.stdout


@dataclasses.dataclass
class JudgeSession:
    """Everything one judging pass uses. `connect` builds the transport and is called only
    when an uncached item exists (so a fully cached re-score needs no SDK); None means
    "offline": an uncached item is then refused."""
    cfg: JudgeConfig
    connect: Callable[[], Transport] | None
    cache: VerdictCache
    pricing: Mapping[str, Any]
    yes: bool = False
    batch: bool = False
    pending_path: str | None = None
    inp: TextIO = dataclasses.field(default_factory=_stdin)
    out: TextIO = dataclasses.field(default_factory=_stdout)
    rubric: str = dataclasses.field(default_factory=lambda: load_rubric())

    def say(self, text: str) -> None:
        """One line of progress or summary on the session's output."""
        self.out.write(text + "\n")


# ---- small helpers ---------------------------------------------------------------------

def _now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def bench_state_dir() -> str:
    """<state>/bench under the current HOME (briefing_log.state_dir(), FR-11)."""
    return os.path.join(briefing_log.state_dir(), "bench")


def _registry_path(path: str | None = None) -> str:
    return path or os.environ.get(REGISTRY_ENV) or os.path.join(JUDGE_DIR, "accepted.json")


def load_rubric(path: str | None = None) -> str:
    """The frozen rubric text for RUBRIC_VERSION. Refuses a file whose sha256 differs."""
    path = path or os.path.join(JUDGE_DIR, f"rubric-{RUBRIC_VERSION}.md")
    with open(path, "rb") as f:
        raw = f.read()
    if hashlib.sha256(raw).hexdigest() != RUBRIC_SHA256:
        raise JudgeError(f"{path} does not match rubric {RUBRIC_VERSION}'s sha256: a changed "
                         "rubric is a new rubric version (add rubric-r<N+1>.md and bump "
                         "RUBRIC_VERSION and RUBRIC_SHA256)")
    return raw.decode("utf-8")


def normalise(answer: str) -> str:
    """An answer with every whitespace run collapsed, so whitespace never misses the cache."""
    return " ".join(str(answer).split())


def cache_key(judge_version: str, task_id: str, task_version: Any, answer: str) -> str:
    """sha256(judge version, task id, task version, normalised answer) (FR-13)."""
    blob = json.dumps([judge_version, task_id, task_version, normalise(answer)],
                      ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def is_refused(verdict_doc: Mapping[str, Any] | None) -> bool:
    """True when the verdict is a judge refusal (EC-14)."""
    return bool(verdict_doc) and verdict_doc.get("status") == REFUSED


def combine(deterministic_pass: bool, verdict_doc: Mapping[str, Any] | None) -> bool | None:
    """A task's final pass, for bench_score: the deterministic pass AND the judge's pass.

    The judge never rescues a failed deterministic check (False stays False). No verdict
    (an unjudged run, or a tool with no rubric) leaves the deterministic pass. A refusal,
    or the UNJUDGED marker a judged run leaves on a task still waiting for its verdict,
    returns None: the task is excluded from the judged pass and counted separately.
    """
    if not deterministic_pass:
        return False
    if verdict_doc is None:
        return True
    if verdict_doc.get("status") not in (PASS, FAIL):
        return None
    return verdict_doc.get("pass") is True


# ---- from a corpus task to a prompt ----------------------------------------------------

def _inside(root: str, rel: str) -> str:
    """The real path of `rel` under `root`; refuses anything that leaves the root."""
    real_root = os.path.realpath(root)
    full = os.path.realpath(os.path.join(real_root, rel))
    if os.path.isabs(rel) or os.path.commonpath([full, real_root]) != real_root:
        raise JudgeError(f"excerpt path {rel!r} leaves the corpus root")
    return full


def _excerpt_paths(rubric: Mapping, args: Mapping, setup: Mapping) -> list[str]:
    """The files the judge sees, first match wins: the rubric's own excerpt list, the
    task's input paths (digest), its context paths (draft), a single path, the repo it
    explores (clew_explore's target directory), else the commit patch."""
    for candidate in (rubric.get("excerpt"), args.get("paths"), args.get("context_paths"),
                      args.get("path"), args.get("target"), setup.get("patch")):
        if candidate:
            return [candidate] if isinstance(candidate, str) else [str(c) for c in candidate]
    return []


def _files_under(root: str, rel: str) -> list[str]:
    """A directory's files, recursively and sorted, relative to `root`."""
    found = []
    for base, dirs, files in os.walk(os.path.join(root, rel)):
        dirs.sort()
        found += [_corpus_rel(os.path.join(base, f), root) for f in sorted(files)]
    return found


def _corpus_rel(path: str, root: str) -> str:
    """`path` relative to the corpus root, as the corpus names its files: with forward
    slashes on every system (the judge reads the same prompt wherever it was built)."""
    return os.path.relpath(path, root).replace(os.sep, "/")


def _expand(root: str, paths: Sequence[str]) -> list[str]:
    """`paths` with globs (the digest tool takes them) and directories expanded under
    `root`, in a stable order."""
    out: list[str] = []
    for rel in paths:
        if _GLOB_CHARS.search(rel):
            _inside(root, rel.split("*")[0].split("?")[0].split("[")[0] or ".")
            matches = glob.glob(os.path.join(root, rel), recursive=True)
            out += sorted(_corpus_rel(m, root) for m in matches)
        elif os.path.isdir(_inside(root, rel)):
            out += _files_under(root, rel)
        else:
            out.append(rel)
    return out


def _read_excerpt(root: str, paths: Sequence[str]) -> tuple[tuple[str, str], ...]:
    """At most EXCERPT_MAX_CHARS of the files' text, in order, each shortening marked."""
    budget, parts = EXCERPT_MAX_CHARS, []
    for rel in _expand(root, paths):
        full = _inside(root, rel)
        if not os.path.isfile(full):
            continue
        if budget <= 0:
            parts.append((rel, "[excerpt shortened: no room left for this file]"))
            continue
        with open(full, encoding="utf-8", errors="replace") as f:
            text = f.read(budget + 1)
        if len(text) > budget:
            text = text[:budget] + f"\n[excerpt shortened at {budget} characters]"
        budget -= len(text)
        parts.append((rel, text))
    return tuple(parts)


def _task_version(task: Mapping[str, Any]) -> Any:
    """A corpus task's version (1 when the record has none)."""
    version = task.get("version")
    return 1 if version is None else version


def task_from_corpus(task: Mapping[str, Any], root: str) -> JudgeTask:
    """A JudgeTask from a corpus task record (bench_corpus's records and plain dicts both
    answer `task.get(...)`). Paths are relative to the corpus `root`."""
    rubric = task.get("rubric") or {}
    args = task.get("args") or {}
    tool = str(task.get("tool"))
    question = (rubric.get("question") or args.get("question") or args.get("instruction")
                or DEFAULT_QUESTIONS.get(tool, GENERIC_QUESTION))
    paths = _excerpt_paths(rubric, args, task.get("setup") or {})
    return JudgeTask(id=str(task.get("id")), version=_task_version(task),
                     tool=tool, question=str(question),
                     reference=str(rubric.get("reference") or ""),
                     excerpt=_read_excerpt(root, paths))


def _escape(text: str) -> str:
    """Neutralise our own closing tags inside data (any case), so data cannot end its block
    early."""
    return _CLOSING_TAG.sub(lambda m: "<\\/" + m.group(1), text)


def _attr(text: str) -> str:
    """A value safe inside a double-quoted tag attribute."""
    return _escape(text).replace('"', "&quot;")


def _bounded_answer(answer: str) -> str:
    if len(answer) <= ANSWER_MAX_CHARS:
        return answer
    marker = f"\n[answer shortened for judging at {ANSWER_MAX_CHARS} characters]"
    return answer[:ANSWER_MAX_CHARS] + marker


def task_block(task: JudgeTask, answer: str) -> str:
    """The user turn for one item: question, reference, bounded excerpt, candidate answer."""
    files = "\n".join(f'<file path="{_attr(label)}">\n{_escape(text)}\n</file>'
                      for label, text in task.excerpt) or "(none provided)"
    return (f"<question>\n{_escape(task.question)}\n</question>\n"
            f"<reference>\n{_escape(task.reference) or '(none provided)'}\n</reference>\n"
            f"<source_excerpt>\n{files}\n</source_excerpt>\n"
            f"<candidate_answer>\n{_escape(_bounded_answer(str(answer)))}\n</candidate_answer>")


def request_params(cfg: JudgeConfig, rubric: str, block: str) -> dict[str, Any]:
    """The Messages API parameters for one item: the pinned model, the rubric as a cached
    system block, the verdict as structured output, effort low. No sampling parameters and
    no thinking setting (the pinned model rejects both), no prefill, no fallbacks."""
    return {
        "model": cfg.model,
        "max_tokens": cfg.max_tokens,
        "system": [{"type": "text", "text": rubric, "cache_control": {"type": "ephemeral"}}],
        "messages": [{"role": "user", "content": block}],
        "output_config": {"effort": cfg.effort,
                          "format": {"type": "json_schema", "schema": VERDICT_SCHEMA}},
    }


# ---- from a reply to a verdict ---------------------------------------------------------

def reply_from_message(msg: Any) -> Reply:
    """A Reply from an SDK Message: the first text block, stop_reason, model and usage."""
    text = next((b.text for b in msg.content if getattr(b, "type", None) == "text"), "")
    u = msg.usage
    usage = {"input": getattr(u, "input_tokens", 0) or 0,
             "output": getattr(u, "output_tokens", 0) or 0,
             "cache_read": getattr(u, "cache_read_input_tokens", 0) or 0,
             "cache_5m": getattr(u, "cache_creation_input_tokens", 0) or 0,
             "cache_1h": 0}
    details = getattr(msg, "stop_details", None)
    category = getattr(details, "category", None) if details is not None else None
    return Reply(stop_reason=msg.stop_reason, model=str(msg.model), text=text, usage=usage,
                 refusal_category=category)


def _criterion(doc: Any, name: str, usage: Mapping[str, int]) -> dict[str, Any]:
    item = doc.get(name) if isinstance(doc, dict) else None
    if not isinstance(item, dict) or not isinstance(item.get("pass"), bool):
        raise ReplyError(f"criterion {name!r} is missing or not pass/fail", usage)
    return {"pass": item["pass"], "reason": str(item.get("reason", ""))[:REASON_MAX_CHARS]}


def parse_reply(reply: Reply) -> tuple[str, dict[str, dict] | None]:
    """(status, criteria) from a reply; a refusal is (REFUSED, None). Raises ReplyError
    for a truncated or malformed reply."""
    if reply.stop_reason == "refusal":
        return REFUSED, None
    if reply.stop_reason not in ("end_turn", "stop_sequence"):
        raise ReplyError(f"stop_reason {reply.stop_reason!r}", reply.usage)
    try:
        doc = json.loads(reply.text)
    except ValueError:
        raise ReplyError("the reply is not JSON", reply.usage) from None
    criteria = {c: _criterion(doc, c, reply.usage) for c in CRITERIA}
    status = PASS if all(criteria[c]["pass"] for c in GATING) else FAIL
    return status, criteria


def make_verdict(key: str, cfg: JudgeConfig, task: JudgeTask, reply: Reply) -> dict[str, Any]:
    """The stored verdict: what was judged, by which judge and model, and the result."""
    status, criteria = parse_reply(reply)
    return {"key": key, "judge": cfg.version, "model": reply.model, "task": task.id,
            "task_version": task.version, "status": status,
            "pass": None if status == REFUSED else status == PASS,
            "criteria": criteria, "usage": dict(reply.usage),
            "refusal_category": reply.refusal_category if status == REFUSED else None,
            "at": _now()}


# ---- the verdict cache -----------------------------------------------------------------

class VerdictCache:
    """<state>/bench/verdicts.jsonl: one verdict per line, keyed by its `key`. Lines are
    only ever appended, so a verdict from an older judge version is kept (EC-16). Each
    line is written with a single O_APPEND write; a torn or corrupt line is skipped."""

    def __init__(self, path: str | None = None):
        self.path = path or os.path.join(bench_state_dir(), "verdicts.jsonl")
        self._rows = self._load()

    def _load(self) -> dict[str, dict]:
        rows: dict[str, dict] = {}
        if not os.path.exists(self.path):
            return rows
        with open(self.path, encoding="utf-8", errors="replace") as f:
            for line in f:
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                if isinstance(row, dict) and isinstance(row.get("key"), str):
                    rows[row["key"]] = row
        return rows

    def __len__(self) -> int:
        return len(self._rows)

    def get(self, key: str) -> dict | None:
        """The cached verdict for `key`, or None."""
        return self._rows.get(key)

    def put(self, verdict_doc: dict) -> None:
        """Append a verdict durably and remember it."""
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        line = (json.dumps(verdict_doc, ensure_ascii=False, separators=(",", ":")) + "\n")
        fd = hostfiles.open_append(self.path, 0o644)      # every write lands whole at the end
        try:
            data = line.encode("utf-8")
            if self._last_byte() not in (b"", b"\n"):
                data = b"\n" + data          # end a torn line so it cannot swallow this one
            os.write(fd, data)
            os.fsync(fd)
        finally:
            os.close(fd)
        self._rows[verdict_doc["key"]] = verdict_doc

    def _last_byte(self) -> bytes:
        """The file's last byte, b"" when it is empty."""
        with open(self.path, "rb") as f:
            if not f.seek(0, os.SEEK_END):
                return b""
            f.seek(-1, os.SEEK_END)
            return f.read(1)


def verdict(task: JudgeTask, answer: str, judge_cfg: JudgeConfig, transport: Transport | None,
            *, cache: VerdictCache | None = None, rubric: str | None = None) -> dict:
    """The verdict for (task, answer) under `judge_cfg`: the cached one when present, else
    asked through `transport` and stored. With no transport an uncached item is refused."""
    cache = cache if cache is not None else VerdictCache()
    key = cache_key(judge_cfg.version, task.id, task.version, answer)
    hit = cache.get(key)
    if hit is not None:
        return hit
    if transport is None:
        raise JudgeUnavailable(f"no cached verdict for {task.id} and no judge connection")
    params = request_params(judge_cfg, rubric or load_rubric(), task_block(task, answer))
    found = make_verdict(key, judge_cfg, task, transport.ask(params))
    cache.put(found)
    return found


# ---- cost (prices only from cost.py) ---------------------------------------------------

def _rate(cfg: JudgeConfig, pricing: Mapping[str, Any]) -> Mapping[str, float]:
    rate, _ = cost._rate(cfg.model, pricing)
    if rate is None:
        raise JudgeError(f"no price for {cfg.model} in the pricing table (cost.py defaults "
                         "or pricing.toml); refusing to treat it as free")
    return rate


def estimate(blocks: Sequence[str], cfg: JudgeConfig, rubric: str,
             pricing: Mapping[str, Any]) -> Estimate:
    """The priced estimate for judging `blocks`: one cache write of the rubric, a cache
    read of it for every later item, each block as uncached input and OUTPUT_TOKENS_EST
    out per item, at cost.py's rates."""
    n, r = len(blocks), len(rubric) // CHARS_PER_TOKEN
    counters = dict.fromkeys(USAGE_KEYS, 0)
    counters.update(input=sum(len(b) // CHARS_PER_TOKEN for b in blocks),
                    output=n * OUTPUT_TOKENS_EST, cache_read=r * max(n - 1, 0),
                    cache_5m=r if n else 0)
    usd = cost._usd_of(counters, _rate(cfg, pricing), pricing)
    return Estimate(n, counters["input"], counters["output"], usd, usd * BATCH_PRICE_FACTOR)


def spend_usd(usage: Mapping[str, int], cfg: JudgeConfig, pricing: Mapping[str, Any],
              batch: bool) -> float:
    """What `usage` cost at cost.py's rates (half price through the Batch API)."""
    usd = cost._usd_of({k: usage.get(k, 0) for k in USAGE_KEYS}, _rate(cfg, pricing), pricing)
    return usd * (BATCH_PRICE_FACTOR if batch else 1.0)


def confirm(est: Estimate, yes: bool, inp: TextIO, out: TextIO) -> bool:
    """Print the estimate; with `yes` go ahead, else ask. Anything but y/yes (EOF too) is no."""
    out.write(f"Judge: {est.items} items, about ${est.usd:.2f} "
              f"(about ${est.usd_batch:.2f} with --batch).")
    if yes:
        out.write("\n")
        return True
    out.write(" Continue? [y/N] ")
    out.flush()
    return inp.readline().strip().lower() in ("y", "yes")


# ---- running a plan --------------------------------------------------------------------

def _judge_one(item: PlanItem, session: JudgeSession, transport: Transport) -> dict:
    """verdict() with the rate-limit pause: after the SDK's own retries a 429 pauses and
    re-asks the same item; finished items are cached, so nothing is asked twice."""
    for attempt in range(MAX_PAUSES + 1):
        try:
            return verdict(item.task, item.answer, session.cfg, transport,
                           cache=session.cache, rubric=session.rubric)
        except RateLimited as e:
            if attempt == MAX_PAUSES:
                raise
            pause = max(0.0, min(e.retry_after, MAX_PAUSE_S))
            session.say(f"  rate limited; pausing {pause:.0f} s, then resuming "
                        "(finished items are cached)")
            time.sleep(pause)
    raise AssertionError("unreachable")


def _execute_sync(items: Sequence[PlanItem], session: JudgeSession,
                  transport: Transport) -> Outcome:
    out = Outcome()
    for item in items:
        try:
            out.add(_judge_one(item, session, transport), session.cfg)
        except ReplyError as e:
            out.errors += 1
            out.add_usage(e.usage)
            session.say(f"  {item.task.id}: unusable reply ({e}); not cached")
        except JudgeError as e:
            out.stopped = str(e)
            break
    out.usd = spend_usd(out.usage, session.cfg, session.pricing, batch=False)
    return out


def submit_batch(items: Sequence[PlanItem], cfg: JudgeConfig, rubric: str,
                 transport: Transport, pending_path: str) -> str:
    """Submit `items` as one Message Batch (custom_id = cache key) and save the batch id,
    the judge that asked and what each verdict needs, before any polling: an interrupted,
    narrowed or re-calibrated re-run collects every paid result instead of paying twice."""
    requests = [{"custom_id": i.key, "params": request_params(cfg, rubric, i.block)}
                for i in items]
    batch_id = transport.submit(requests)
    meta = {i.key: {"task": i.task.id, "version": i.task.version, "tool": i.task.tool}
            for i in items}
    statefile.save_state(pending_path, {
        "batch_id": batch_id, "judge": cfg.version, "model": cfg.model,
        "rubric": cfg.rubric_version, "calibration": cfg.calibration_id,
        "items": meta, "submitted_at": _now()})
    return batch_id


def _batch_verdict(key: str, meta: Mapping[str, Any] | None, reply: Reply | None,
                   cfg: JudgeConfig, out: Outcome) -> dict | None:
    """The verdict for one batch result, or None (a failed, unknown or unusable result is
    counted, never cached)."""
    if reply is None or not isinstance(meta, Mapping):
        out.errors += 1
        return None
    task = JudgeTask(id=str(meta.get("task")), version=meta.get("version"),
                     tool=str(meta.get("tool")), question="", reference="")
    try:
        return make_verdict(key, cfg, task, reply)
    except ReplyError as e:
        out.errors += 1
        out.add_usage(e.usage)
        return None


def _batch_config(pending: Mapping[str, Any], session: JudgeSession) -> JudgeConfig:
    """The judge that submitted the pending batch (its verdicts keep that version)."""
    if pending.get("judge") == session.cfg.version:
        return session.cfg
    try:
        cfg = JudgeConfig(model=pending["model"], rubric_version=pending["rubric"],
                          calibration_id=pending["calibration"])
    except KeyError:
        raise JudgeError(f"the pending batch {session.pending_path} names judge "
                         f"{pending.get('judge')} without its model; collect it with that "
                         "judge") from None
    if cfg.version != pending.get("judge"):
        raise JudgeError(f"the pending batch {session.pending_path} is inconsistent")
    return cfg


def _collect_batch(session: JudgeSession, transport: Transport) -> Outcome:
    """Collect the pending batch named in session.pending_path, cache EVERY succeeded
    result (also those outside the current --tools / --limit selection: they are paid),
    then remove the pending file. Results for an older judge version are cached under
    that version and kept out of this run, so one run never mixes judge versions."""
    with open(session.pending_path, encoding="utf-8") as f:
        pending = json.load(f)
    cfg = _batch_config(pending, session)
    session.say(f"Waiting for batch {pending['batch_id']} (most finish within an hour) ...")
    meta, out = pending.get("items") or {}, Outcome(batch=True)
    for key, reply in transport.collect(pending["batch_id"]).items():
        found = _batch_verdict(key, meta.get(key), reply, cfg, out)
        if found is None:
            continue
        session.cache.put(found)
        if cfg is session.cfg:
            out.add(found, cfg)
        else:
            out.add_usage(found["usage"])
            out.older += 1
    out.usd = spend_usd(out.usage, cfg, session.pricing, batch=True)
    if out.older:
        out.older_judge = cfg.version
        session.say(f"  collected {out.older} verdicts for the older judge {cfg.version}: "
                    "cached under that version, not applied to this run.")
    os.remove(session.pending_path)
    return out


def _merge(a: Outcome, b: Outcome) -> Outcome:
    a.verdicts.update(b.verdicts)
    a.add_usage(b.usage)
    a.errors, a.drift, a.older = a.errors + b.errors, a.drift + b.drift, a.older + b.older
    a.usd += b.usd
    a.older_judge = a.older_judge or b.older_judge
    a.batch = a.batch or b.batch
    a.stopped = a.stopped or b.stopped
    return a


def _has_pending_batch(session: JudgeSession) -> bool:
    """A batch was submitted and not collected: collect it whatever --batch says now."""
    return bool(session.pending_path and os.path.exists(session.pending_path))


def _connect(session: JudgeSession) -> Transport:
    if session.connect is None:
        raise JudgeUnavailable("uncached items need the judge, and this pass is offline")
    return session.connect()


def _run_plan(plan: JudgePlan, session: JudgeSession) -> Outcome | None:
    """Collect a pending batch, then estimate, ask consent and judge what is left.
    None when the user declined (nothing was spent)."""
    done, transport = Outcome(), None
    if _has_pending_batch(session) and session.connect is None:
        session.say("note: a batch is pending for this run; run `igorlmctl bench judge "
                    "RUN_ID` online to collect it (this pass serves the cache only).")
    elif _has_pending_batch(session):
        transport = _connect(session)
        done = _merge(done, _collect_batch(session, transport))
    pending = [i for i in plan.pending if i.key not in done.verdicts]
    if not pending:
        if not (done.fresh or done.older or done.errors):
            session.say(f"Judge: all {len(plan.items)} verdicts are cached; $0.00, no API call.")
        return done
    est = estimate([i.block for i in pending], session.cfg, session.rubric, session.pricing)
    transport = transport or _connect(session)
    if not confirm(est, session.yes, session.inp, session.out):
        session.say("Not judged; nothing was spent.")
        return None
    if session.batch and session.pending_path:
        submit_batch(pending, session.cfg, session.rubric, transport, session.pending_path)
        return _merge(done, _collect_batch(session, transport))
    return _merge(done, _execute_sync(pending, session, transport))


# ---- judging a run ---------------------------------------------------------------------

def _judgeable(run_task: Mapping, corpus_task: Mapping | None, tools: set[str] | None) -> str:
    """'judge', 'skip' (a judged task that failed its deterministic checks) or 'no'."""
    if corpus_task is None or not corpus_task.get("rubric"):
        return "no"
    if tools and run_task.get("tool") not in tools:
        return "no"
    return "judge" if run_task.get("pass") is True else "skip"


def plan_judging(run_doc: Mapping, tasks: Iterable[Mapping], root: str, session: JudgeSession,
                 *, tools: set[str] | None = None, limit: int | None = None) -> JudgePlan:
    """The run's judged tasks that passed their deterministic checks (the judge never
    rescues a failure), limited to `tools` and the first `limit`, with cached verdicts."""
    by_id = {t.get("id"): t for t in tasks}
    items, skipped, judgeable = [], 0, {}
    for index, rt in enumerate(run_doc.get("tasks") or []):
        ct = by_id.get(rt.get("id"))
        answer = str(rt.get("answer") or "")
        if _judgeable(rt, ct, None) == "judge":
            judgeable[index] = cache_key(session.cfg.version, str(ct.get("id")),
                                         _task_version(ct), answer)
        kind = _judgeable(rt, ct, tools)
        skipped += kind == "skip"
        if kind != "judge" or (limit is not None and len(items) >= limit):
            continue
        jt = task_from_corpus(ct, root)
        items.append(PlanItem(index, jt, answer, judgeable[index], task_block(jt, answer)))
    cached = {k: session.cache.get(k) for k in judgeable.values() if session.cache.get(k)}
    return JudgePlan(items, cached, skipped, judgeable)


def _selected(plan: JudgePlan, outcome: Outcome) -> tuple[dict[str, dict], int]:
    """The verdicts of the selected items only (one per key), and how many of them were
    already cached before this session."""
    known = dict(plan.cached)
    known.update(outcome.verdicts)
    keys = {i.key for i in plan.items}
    return {k: known[k] for k in keys if k in known}, len(keys & set(plan.cached))


def _session_record(plan: JudgePlan, outcome: Outcome, session: JudgeSession) -> dict:
    return {"at": _now(), "judge": session.cfg.version, "batch": outcome.batch,
            "fresh": outcome.fresh, "cached": _selected(plan, outcome)[1],
            "older": outcome.older, "older_judge": outcome.older_judge,
            "refused": outcome.refused, "errors": outcome.errors, "drift": outcome.drift,
            "usage": dict(outcome.usage), "usd": outcome.usd, "stopped": outcome.stopped}


def _mark_unjudged(doc: dict, judgeable: Sequence[int], version: str) -> None:
    """In a judged run, every judged task that passed its deterministic checks and has no
    verdict yet gets the UNJUDGED marker, so scoring excludes it instead of passing it."""
    for index in judgeable:
        if doc["tasks"][index].get("verdict") is None:
            doc["tasks"][index]["verdict"] = {"status": UNJUDGED, "pass": None, "judge": version}


def apply_verdicts(run_doc: Mapping, plan: JudgePlan, outcome: Outcome,
                   session: JudgeSession) -> dict:
    """A copy of the run with every known verdict written into its task, `judge` set, and
    a `judge_sessions` entry (actual usage and USD) when this session spent anything. A
    change of judge version clears the old version's verdicts first, so one run never
    mixes judge versions."""
    doc = json.loads(json.dumps(run_doc))
    changed = (doc.get("judge") or {}).get("version") not in (None, session.cfg.version)
    if changed:
        for t in doc.get("tasks") or []:
            t["verdict"] = None
    known = dict(plan.cached)
    known.update(outcome.verdicts)
    for index, key in plan.judgeable.items():
        if key in known:
            doc["tasks"][index]["verdict"] = known[key]
    if known or changed:
        doc["judge"] = {"version": session.cfg.version, "model": session.cfg.model}
    if doc.get("judge"):
        _mark_unjudged(doc, plan.judgeable, session.cfg.version)
    if outcome.fresh or outcome.errors or outcome.older:
        doc.setdefault("judge_sessions", []).append(_session_record(plan, outcome, session))
    return doc


def _summary(plan: JudgePlan, outcome: Outcome, session: JudgeSession) -> list[str]:
    selected, cached = _selected(plan, outcome)
    statuses = [v.get("status") for v in selected.values()]
    usd = outcome.usd
    lines = [f"Judged {len(selected)} with {session.cfg.version}: {statuses.count(PASS)} pass, "
             f"{statuses.count(FAIL)} fail, {statuses.count(REFUSED)} refused, "
             f"{outcome.errors} errors; {outcome.fresh} asked, "
             f"{cached} cached; spent about ${usd:.2f}."]
    if plan.skipped:
        lines.append(f"  skipped {plan.skipped}: they failed their deterministic checks, "
                     "and the judge never rescues a failure.")
    if outcome.drift:
        lines.append(f"  WARNING: model drift on {outcome.drift} verdicts: the response model "
                     f"was not {session.cfg.model} (recorded with each verdict).")
    if outcome.stopped or outcome.errors:
        lines.append(f"  Stopped early or incomplete ({outcome.stopped or 'unusable replies'}); "
                     "re-run the same command to resume: finished verdicts are cached.")
    return lines


def judge_run(run_doc: Mapping, tasks: Iterable[Mapping], root: str, session: JudgeSession,
              *, tools: set[str] | None = None, limit: int | None = None) -> Mapping:
    """Judge a run's judged tasks: plan, estimate, consent, judge, then return the run with
    verdicts and spend recorded. Returns `run_doc` itself when the user declines."""
    plan = plan_judging(run_doc, tasks, root, session, tools=tools, limit=limit)
    outcome = _run_plan(plan, session)
    if outcome is None:
        return run_doc
    doc = apply_verdicts(run_doc, plan, outcome, session)
    for line in _summary(plan, outcome, session):
        session.say(line)
    return doc


# ---- preflight and the SDK transport ---------------------------------------------------

def credentials_present(environ: Mapping[str, str], home: str) -> bool:
    """Whether any credential source the SDK resolves is present (env names, or an
    `ant auth login` profile directory). Presence only: no value is kept."""
    if any(environ.get(name) for name in CREDENTIAL_ENV):
        return True
    return os.path.isdir(os.path.join(home, ".config", "anthropic"))


def _import_sdk() -> Any:
    try:
        import anthropic  # noqa: PLC0415 - the optional SDK, imported only when judging
    except ImportError:
        raise JudgeUnavailable(INSTALL_HINT) from None
    return anthropic


def preflight(cfg: JudgeConfig, environ: Mapping[str, str] | None = None,
              home: str | None = None) -> None:
    """Refuse before any spend (or any benchmark task, for `bench --judge`) when the SDK
    or credentials are missing, naming every reason (EC-13)."""
    reasons = []
    try:
        _import_sdk()
    except JudgeUnavailable as e:
        reasons.append(str(e))
    env = os.environ if environ is None else environ
    if not credentials_present(env, os.path.expanduser("~") if home is None else home):
        reasons.append(NO_CREDENTIALS)
    if reasons:
        raise JudgeUnavailable(f"judge {cfg.version} cannot run: " + "; ".join(reasons))


def _retry_after(err: Any) -> float:
    try:
        return float(err.response.headers.get("retry-after", DEFAULT_PAUSE_S))
    except (AttributeError, TypeError, ValueError):
        return DEFAULT_PAUSE_S


class SdkTransport:
    """The real judge connection, through the official `anthropic` SDK. The client is built
    with the SDK's own credential resolution; retries (429, 5xx, connection) are the SDK's
    own, and what survives them is mapped to RateLimited / JudgeUnavailable / JudgeError."""

    def __init__(self, cfg: JudgeConfig):
        self.cfg = cfg
        self._sdk = _import_sdk()
        self._client = self._call(self._sdk.Anthropic)

    def _call(self, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        sdk = self._sdk
        try:
            return fn(*args, **kwargs)
        except sdk.RateLimitError as e:
            raise RateLimited(_retry_after(e)) from None
        except (sdk.AuthenticationError, sdk.PermissionDeniedError, sdk.NotFoundError,
                sdk.BadRequestError) as e:
            raise JudgeUnavailable(f"the Anthropic API refused the request "
                                   f"({type(e).__name__}: {e.message})") from None
        except (sdk.APIStatusError, sdk.APIConnectionError) as e:
            raise JudgeError(f"the Anthropic API failed after the SDK's retries "
                             f"({type(e).__name__})") from None
        except sdk.AnthropicError as e:    # e.g. no credentials resolved by the client
            raise JudgeUnavailable(f"the Anthropic SDK refused ({type(e).__name__})") from None

    def ask(self, params: dict[str, Any]) -> Reply:
        """One Messages request."""
        return reply_from_message(self._call(self._client.messages.create, **params))

    def submit(self, requests: list[dict[str, Any]]) -> str:
        """One Message Batch."""
        return self._call(self._client.messages.batches.create, requests=requests).id

    def collect(self, batch_id: str) -> dict[str, Reply | None]:
        """Poll until the batch ends, then read every result (they arrive in any order)."""
        batches = self._client.messages.batches
        while self._call(batches.retrieve, batch_id).processing_status != "ended":
            time.sleep(BATCH_POLL_S)
        results = self._call(lambda: list(batches.results(batch_id)))
        return {r.custom_id: (reply_from_message(r.result.message)
                              if r.result.type == "succeeded" else None)
                for r in results}


def sdk_connect(cfg: JudgeConfig) -> Callable[[], Transport]:
    """The production `connect`: preflight, then the SDK transport."""
    def connect() -> Transport:
        preflight(cfg)
        return SdkTransport(cfg)
    return connect


# ---- the accepted-judge registry -------------------------------------------------------

def _read_registry(path: str | None = None) -> dict[str, Any]:
    path = _registry_path(path)
    if not os.path.exists(path):
        return {"schema": 1, "judges": []}
    try:
        with open(path, encoding="utf-8") as f:
            doc = json.load(f)
    except (OSError, ValueError) as e:
        raise JudgeError(f"{path} is not a readable judge registry: {e}") from None
    if not isinstance(doc, dict) or not isinstance(doc.get("judges"), list):
        raise JudgeError(f"{path} is not a judge registry (no judges list)")
    return doc


def accepted_versions(registry_path: str | None = None) -> set[str]:
    """Every judge version calibration accepted (the versions a bench record may name)."""
    return {j["version"] for j in _read_registry(registry_path)["judges"] if "version" in j}


def judge_config(model: str = DEFAULT_MODEL, registry_path: str | None = None) -> JudgeConfig:
    """The judge for `model` (only the pinned judge or its fallback), with the calibration
    id of its newest accepted calibration under the current rubric, else UNCALIBRATED."""
    if model not in JUDGE_MODELS:
        raise JudgeError(f"judge model {model} is not allowed: use {DEFAULT_MODEL} (pinned) or "
                         f"{FALLBACK_MODEL} (the fallback, D-B4)")
    matches = [j for j in _read_registry(registry_path)["judges"]
               if j.get("model") == model and j.get("rubric") == RUBRIC_VERSION]
    cal = matches[-1]["calibration"] if matches else UNCALIBRATED
    return JudgeConfig(model=model, rubric_version=RUBRIC_VERSION, calibration_id=cal)


def register_accepted(report: Mapping[str, Any], registry_path: str | None = None) -> None:
    """Add an accepted calibration to the registry (maintainers commit the file)."""
    path = _registry_path(registry_path)
    reg = _read_registry(path)
    reg["judges"] = [j for j in reg["judges"] if j.get("version") != report["judge"]]
    reg["judges"].append({k: report[k] for k in ("judge", "model", "rubric", "calibration",
                                                  "labels_sha256", "n", "agreement", "kappa",
                                                  "date")})
    reg["judges"][-1]["version"] = reg["judges"][-1].pop("judge")
    statefile.save_text(path, json.dumps(reg, indent=2) + "\n")


# ---- calibration (Task 3.4) ------------------------------------------------------------

def _check_label(row: Any, where: str) -> dict:
    if not isinstance(row, dict) or not isinstance(row.get("id"), str):
        raise JudgeError(f"{where}: a label row needs a string id")
    labels = row.get("labels")
    if not isinstance(labels, dict) or not all(isinstance(labels.get(c), bool) for c in CRITERIA):
        raise JudgeError(f"{where}: {row['id']} needs a pass/fail label for each of {CRITERIA}")
    if not isinstance(row.get("tool"), str) or not isinstance(row.get("answer"), str):
        raise JudgeError(f"{where}: {row['id']} needs a tool and an answer")
    return row


def _label_json(line: str, where: str) -> Any:
    try:
        return json.loads(line)
    except ValueError as e:
        raise JudgeError(f"{where}: not a JSON label row ({e})") from None


def load_labels(labels_dir: str) -> tuple[list[dict], str]:
    """The maintainer labels in `labels_dir`/*.jsonl, sorted by (tool, id), and a sha256
    over the files' names and bytes (part of the calibration id)."""
    if not os.path.isdir(labels_dir):
        raise JudgeError(f"no calibration labels directory at {labels_dir}")
    names = sorted(n for n in os.listdir(labels_dir) if n.endswith(".jsonl"))
    digest, rows = hashlib.sha256(), []
    for name in names:
        with open(os.path.join(labels_dir, name), "rb") as f:
            raw = f.read()
        digest.update(name.encode() + b"\0" + raw + b"\0")
        for n, line in enumerate(raw.decode("utf-8").splitlines(), 1):
            if line.strip():
                rows.append(_check_label(_label_json(line, f"{name}:{n}"), f"{name}:{n}"))
    if not rows:
        raise JudgeError(f"no labelled answers in {labels_dir}/*.jsonl")
    ids = [r["id"] for r in rows]
    if len(ids) != len(set(ids)):
        raise JudgeError(f"duplicate label ids in {labels_dir}")
    return sorted(rows, key=lambda r: (r["tool"], r["id"])), digest.hexdigest()


def calibration_id(model: str, rubric_version: str, labels_sha256: str) -> str:
    """A deterministic id for (model, rubric, label set): re-running the same calibration
    reuses its cached verdicts and reaches the same id."""
    blob = f"{model}\n{rubric_version}\n{labels_sha256}".encode()
    return "c" + hashlib.sha256(blob).hexdigest()[:8]


def agreement_stats(pairs: Sequence[tuple[bool, bool]]) -> dict[str, Any]:
    """Raw agreement and Cohen's kappa over (judge, maintainer) pass pairs. Kappa is None
    when chance agreement is 1 (both raters used one class only)."""
    n = len(pairs)
    if n == 0:
        return {"n": 0, "agreement": None, "kappa": None}
    p_o = sum(1 for j, m in pairs if j == m) / n
    pj = sum(1 for j, _ in pairs if j) / n
    pm = sum(1 for _, m in pairs if m) / n
    p_e = pj * pm + (1 - pj) * (1 - pm)
    kappa = None if p_e >= 1 else (p_o - p_e) / (1 - p_e)
    return {"n": n, "agreement": p_o, "kappa": kappa}


def _label_task(row: Mapping[str, Any]) -> JudgeTask:
    excerpt = str(row.get("excerpt") or "")[:EXCERPT_MAX_CHARS]
    return JudgeTask(id=CAL_PREFIX + row["id"], version=row.get("version", 1), tool=row["tool"],
                     question=str(row.get("question") or DEFAULT_QUESTIONS.get(
                         row["tool"], GENERIC_QUESTION)),
                     reference=str(row.get("reference") or ""),
                     excerpt=(("calibration excerpt", excerpt),) if excerpt else ())


def _calibration_plan(rows: Sequence[dict], session: JudgeSession) -> JudgePlan:
    items = []
    for index, row in enumerate(rows):
        jt = _label_task(row)
        key = cache_key(session.cfg.version, jt.id, jt.version, row["answer"])
        items.append(PlanItem(index, jt, row["answer"], key, task_block(jt, row["answer"])))
    return JudgePlan(items, {i.key: session.cache.get(i.key) for i in items
                             if session.cache.get(i.key)})


def _pairs(rows: Sequence[dict], plan: JudgePlan,
           known: Mapping[str, dict]) -> tuple[list, dict, dict, int]:
    """(judge, maintainer) pairs on the gating pass, per tool, per-criterion agreement
    counts, and how many refusals (each counted as a disagreement)."""
    pairs, per_tool, per_crit, refused = [], {}, {c: [0, 0] for c in CRITERIA}, 0
    for item in plan.items:
        found, labels = known.get(item.key), rows[item.index]["labels"]
        if found is None:
            continue
        human = all(labels[c] for c in GATING)
        if is_refused(found):
            refused += 1
            judged = not human
        else:
            judged = found["pass"]
            for c in CRITERIA:
                per_crit[c][0] += found["criteria"][c]["pass"] == labels[c]
                per_crit[c][1] += 1
        pairs.append((judged, human))
        per_tool.setdefault(item.task.tool, []).append((judged, human))
    return pairs, per_tool, per_crit, refused


def _acceptance_reasons(stats: Mapping, per_tool: Mapping[str, Mapping], rows: Sequence[dict],
                        missing: int) -> list[str]:
    reasons = [f"{t} agreement {s['agreement']:.1%} is below the per-tool "
               f"{ACCEPT_TOOL_AGREEMENT:.0%}"
               for t, s in per_tool.items()
               if s["agreement"] is not None and s["agreement"] < ACCEPT_TOOL_AGREEMENT]
    counts = {t: sum(1 for r in rows if r["tool"] == t) for t in CALIBRATION_TOOLS}
    reasons += [f"{t} has {n} labels; {LABELS_PER_TOOL} are needed"
                for t, n in counts.items() if n < LABELS_PER_TOOL]
    if missing:
        reasons.append(f"{missing} labelled answers were not judged; re-run to finish")
    if stats["agreement"] is None or stats["agreement"] < ACCEPT_AGREEMENT:
        reasons.append(f"agreement {stats['agreement'] or 0:.1%} is below "
                       f"{ACCEPT_AGREEMENT:.0%}")
    if stats["kappa"] is None:
        reasons.append("Cohen's kappa is undefined (the labels or verdicts hold one class only)")
    elif stats["kappa"] < ACCEPT_KAPPA:
        reasons.append(f"Cohen's kappa {stats['kappa']:.2f} is below {ACCEPT_KAPPA}")
    return reasons


def calibration_report(rows: Sequence[dict], plan: JudgePlan, outcome: Outcome,
                       session: JudgeSession, labels_sha256: str) -> dict[str, Any]:
    """Agreement and kappa of the judge against the maintainer labels, per tool and per
    criterion, and whether the judge version is accepted (>= 90% and kappa >= 0.7)."""
    known = dict(plan.cached)
    known.update(outcome.verdicts)
    pairs, per_tool, per_crit, refused = _pairs(rows, plan, known)
    stats = agreement_stats(pairs)
    tool_stats = {t: agreement_stats(p) for t, p in sorted(per_tool.items())}
    reasons = _acceptance_reasons(stats, tool_stats, rows, len(plan.items) - len(pairs))
    cfg = session.cfg
    return {"judge": cfg.version, "model": cfg.model, "rubric": cfg.rubric_version,
            "calibration": cfg.calibration_id, "labels_sha256": labels_sha256,
            "n": stats["n"], "agreement": stats["agreement"], "kappa": stats["kappa"],
            "per_tool": tool_stats,
            "per_criterion": {c: (a / n if n else None) for c, (a, n) in per_crit.items()},
            "refused": refused, "fresh": outcome.fresh, "errors": outcome.errors,
            "accepted": not reasons, "reasons": reasons, "date": _now()[:10]}


def calibrate(labels_dir: str, session: JudgeSession, *, registry_path: str | None = None,
              reports_dir: str | None = None) -> dict[str, Any]:
    """`bench judge calibrate`: judge every labelled answer under the calibration's own
    judge version, write the report, and register the version only when accepted.
    session.cfg names the model; its calibration id is replaced by this label set's."""
    rows, sha = load_labels(labels_dir)
    cfg = dataclasses.replace(session.cfg, calibration_id=calibration_id(
        session.cfg.model, session.cfg.rubric_version, sha))
    pending = session.pending_path and os.path.join(
        os.path.dirname(session.pending_path), f"calibration-{cfg.calibration_id}.json")
    session = dataclasses.replace(session, cfg=cfg, pending_path=pending or None)
    plan = _calibration_plan(rows, session)
    outcome = _run_plan(plan, session)
    report = calibration_report(rows, plan, outcome or Outcome(), session, sha)
    reports_dir = reports_dir or os.path.join(bench_state_dir(), "calibrations")
    statefile.save_text(os.path.join(reports_dir, f"{cfg.calibration_id}.json"),
                        json.dumps(report, indent=2) + "\n")
    if report["accepted"]:
        register_accepted(report, registry_path)
    verdict_word = "accepted" if report["accepted"] else "NOT accepted"
    session.say(f"Calibration {cfg.calibration_id}: {report['n']} labels, agreement "
                f"{report['agreement'] or 0:.1%}, kappa "
                f"{'n/a' if report['kappa'] is None else format(report['kappa'], '.2f')}: "
                f"judge {cfg.version} {verdict_word}.")
    for reason in report["reasons"]:
        session.say(f"  {reason}")
    return report


# ---- command line (bench_cli dispatches `bench judge ...` here) ------------------------

def run_path(run_id: str) -> str:
    """<state>/bench/runs/<run_id>.json (FR-11); refuses an id that is not a plain name."""
    if not _RUN_ID.match(run_id):
        raise JudgeError(f"{run_id!r} is not a run id")
    return os.path.join(bench_state_dir(), "runs", f"{run_id}.json")


def _load_run(path: str) -> dict:
    if not os.path.exists(path):
        raise JudgeError(f"no run file at {path}")
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _load_corpus(run_doc: Mapping) -> Any:
    from igorlm import bench_corpus  # noqa: PLC0415 - Phase 1's loader, needed only here
    corpus = run_doc.get("corpus") or {}
    return bench_corpus.load(corpus.get("version"), corpus.get("split") or "public")


def cli_session(cfg: JudgeConfig, *, yes: bool, batch: bool, run_id: str | None) -> JudgeSession:
    """The session `igorlmctl bench judge` and `bench --judge` use: the SDK transport,
    the real verdict cache and pricing, and a pending-batch file per run."""
    pending = (os.path.join(bench_state_dir(), "batches", f"{run_id}.json")
               if run_id else None)
    return JudgeSession(cfg=cfg, connect=sdk_connect(cfg), cache=VerdictCache(),
                        pricing=cost.load_pricing(), yes=yes, batch=batch, pending_path=pending)


def _warn_uncalibrated(cfg: JudgeConfig, out: TextIO) -> None:
    if cfg.calibration_id == UNCALIBRATED:
        out.write(f"note: judge {cfg.version} has no accepted calibration; its verdicts "
                  "cannot back an official record (run `igorlmctl bench judge calibrate`).\n")


def _judge_args(argv: Sequence[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="igorlmctl bench judge",
                                description="Judge a run's open-ended answers (opt-in, paid).")
    p.add_argument("run_id")
    p.add_argument("--yes", action="store_true", help="skip the cost confirmation")
    p.add_argument("--batch", action="store_true", help="use the Batch API (half price, slower)")
    p.add_argument("--model", choices=JUDGE_MODELS, default=DEFAULT_MODEL)
    p.add_argument("--tools", help="comma-separated judged tools to include")
    p.add_argument("--limit", type=int, help="judge at most N tasks")
    return p.parse_args(argv)


def _calibrate_args(argv: Sequence[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="igorlmctl bench judge calibrate",
                                description="Measure the judge against maintainer labels.")
    p.add_argument("--labels", required=True, help="directory of <tool>.jsonl label files")
    p.add_argument("--model", choices=JUDGE_MODELS, default=DEFAULT_MODEL)
    p.add_argument("--yes", action="store_true")
    p.add_argument("--batch", action="store_true")
    p.add_argument("--registry", help="accepted-judge registry (default: the repo's)")
    return p.parse_args(argv)


def _calibration_session(a: argparse.Namespace, cfg: JudgeConfig) -> JudgeSession:
    """The CLI calibration session. The pending-batch base path is set even without
    --batch, so an interrupted batch calibration is always collected, never paid twice;
    calibrate() renames it per calibration id, so label sets never block each other."""
    session = cli_session(cfg, yes=a.yes, batch=a.batch, run_id=None)
    session.pending_path = os.path.join(bench_state_dir(), "batches", "calibration.json")
    return session


def calibrate_main(argv: Sequence[str]) -> int:
    """`igorlmctl bench judge calibrate`: exit 0 when accepted, 1 when not."""
    a = _calibrate_args(argv)
    try:
        session = _calibration_session(a, judge_config(a.model, a.registry))
        report = calibrate(a.labels, session, registry_path=a.registry)
    except (JudgeError, cost.PricingError, OSError, ValueError) as e:
        print(f"bench judge calibrate: {e}", file=sys.stderr)
        return 1
    return 0 if report["accepted"] else 1


def judge_main(argv: Sequence[str]) -> int:
    """`igorlmctl bench judge RUN_ID [...]` and `bench judge calibrate [...]`."""
    argv = list(argv)
    if argv[:1] == ["calibrate"]:
        return calibrate_main(argv[1:])
    a = _judge_args(argv)
    try:
        cfg = judge_config(a.model)
        path = run_path(a.run_id)
        doc = _load_run(path)
        corpus = _load_corpus(doc)
        session = cli_session(cfg, yes=a.yes, batch=a.batch, run_id=a.run_id)
        _warn_uncalibrated(cfg, session.out)
        tools = {t.strip() for t in a.tools.split(",") if t.strip()} if a.tools else None
        new = judge_run(doc, list(corpus), corpus.root, session, tools=tools, limit=a.limit)
        if new is not doc:
            statefile.save_state(path, new)
    except (JudgeError, cost.PricingError, OSError, ValueError) as e:
        print(f"bench judge: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(judge_main(sys.argv[1:]))
