"""The IgorLM benchmark corpus: format, loader, splits and the privacy/licence lint
(feature_igorlm_bench Tasks 1.1, 1.4, 1.5; FR-1, FR-2, FR-3, NFR-6, NFR-7).

WHY THIS EXISTS. A benchmark score means something only while its tasks are exactly the ones
reviewed. This module is the one owner of "what a valid corpus is": load() refuses a corpus
whose files do not match its manifest, and lint() refuses one that carries private data or an
unlicensed vendored file. The runner, the scorer and record verification read tasks only
through load().

LAYOUT. igorlm/bench_corpus/<major>.<minor>/ holds:
  * manifest.json: schema, version, split ("public" here; "heldout" only in the maintainer-only
    copy), rubric_version, seed, tasks ({tool: "tasks/<tool>.jsonl"}), quick (the seeded
    stratified quick subset, quick_pick()), weights and reference_mix (null placeholders until
    corpus 1.0 freezes them, Task 2.7), licences ({vendored path or dir/: {spdx, source,
    copyright, licence_file}}), files ({path: sha256} of every other file);
  * one JSONL task file per tool. A task is {id, tool, size_class, args, checks} plus `rubric`
    (judged tools), optional `setup` ({base, patch} for commit_message) and `version`
    (default 1). `args` are the tool's own arguments; path arguments (PATH_ARGS) are relative
    to the corpus root; a run_and_digest script names corpus files as `{corpus}/<path>`,
    which the runner replaces with the staged corpus root; a draft's `out_path` is relative
    to the runner's staged directory. Check specs belong to bench_grade (check_problems).

The held-out split (D-B3) lives outside the repo, at $IGORLM_BENCH_HELDOUT/<version>/ with
the same layout and split "heldout"; load(split="heldout") refuses without it.
IGORLM_BENCH_CORPUS points load() and lint() at another base directory (tests only), like
catalog.CATALOG_ENV.

CONTENT IDENTITY (Phase C1, FR-C8). content_sha256() hashes the canonical manifest without
`weights`, `reference_mix` and `version`: "the same tasks, checks and files". Freezing a
release candidate's weights and mix and renaming it (Task C4.4) keeps it, so bench compare can
re-weigh a run made before the freeze; a changed file hash, task file or quick list changes it.
Runs record it as corpus.content_sha256; installed_identities() lists the installed versions'.

A manifest pins every file by sha256 and the repo is PR-reviewed, so no signature is needed
(the catalog's reasoning, D-C8). Stdlib only (NFR-5).

  python3 -m igorlm.bench_corpus check [VERSION] [--split public|heldout]
      exit 0 with zero problems and zero lint findings, 1 otherwise, 2 on a usage error.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import posixpath
import random
import re
import struct
import sys
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, fields
from types import MappingProxyType
from typing import Any, NamedTuple

from igorlm import bench_grade

SCHEMA = 1
TOOLS = ("locate", "digest", "search", "run_and_digest", "describe_image", "draft",
         "commit_message", "clew_digest", "clew_explore")
JUDGED_TOOLS = frozenset({"digest", "draft", "commit_message", "clew_explore"})
SIZE_CLASSES = ("S", "M", "L")
_KB = 1024
SIZE_BOUNDS = {"S": (0, 20 * _KB), "M": (20 * _KB, 120 * _KB), "L": (120 * _KB, 400 * _KB)}
SPLITS = ("public", "heldout")
QUICK_PER_TOOL = MappingProxyType({**dict.fromkeys(TOOLS, 5), "clew_explore": 2})
PATH_ARGS = ("paths", "path", "context_paths", "target")     # corpus-relative tool arguments
OUT_ARGS = ("out_path",)                                     # relative to the staged dir
SCRIPT_TOKEN = "{corpus}"
SETUP_PATHS = ("base", "patch")

BASE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "bench_corpus")
CORPUS_ENV = "IGORLM_BENCH_CORPUS"           # tests only: another base directory
HELDOUT_ENV = "IGORLM_BENCH_HELDOUT"         # the maintainer-only held-out base directory
MANIFEST = "manifest.json"
CONTENT_IGNORED = ("weights", "reference_mix", "version")   # not part of the content identity
MAX_FILE_BYTES = 400 * _KB                   # the IgorLM input cap
MAX_CORPUS_BYTES = 25 * _KB * _KB            # NFR-6
ALLOWED_SPDX = frozenset({"MIT", "BSD-2-Clause", "BSD-3-Clause", "Apache-2.0", "ISC", "0BSD",
                          "CC0-1.0", "Unlicense", "PSF-2.0"})
VENDORED = "vendored/"
SCRIPT_DIRS = ("scripts/", "generators/")    # corpus files that are executed
ANSWER_DIRS = ("tasks/", "generators/")      # ground truth: never a task's input
_VERSION_RE = re.compile(r"\d+\.\d+")
_SCRIPT_REF_RE = re.compile(re.escape(SCRIPT_TOKEN) + r"(/[^\s'\"|;&)<>]*)?")
_TASK_FIELDS = ("id", "tool", "size_class", "args", "checks", "rubric", "setup", "version")


class CorpusError(ValueError):
    """The corpus cannot be used; `problems` names every reason."""

    def __init__(self, problems: Sequence[str]):
        self.problems = list(problems)
        super().__init__("; ".join(self.problems))


def _freeze(value: Any) -> Any:
    """A read-only deep copy: dicts become mapping proxies, lists tuples."""
    if isinstance(value, Mapping):
        return MappingProxyType({k: _freeze(v) for k, v in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(_freeze(v) for v in value)
    return value


def _thaw(value: Any) -> Any:
    """A plain, JSON-serialisable deep copy of a frozen value."""
    if isinstance(value, Mapping):
        return {k: _thaw(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_thaw(v) for v in value]
    return value


@dataclass(frozen=True)
class Task:
    """One immutable corpus task (FR-1). Attribute and item access both work (task.id,
    task["id"], task.get("rubric")), so bench_grade.grade() takes it like a mapping.
    `line_counts` maps each corpus file the task reads to its line count (anchor bounds)."""
    id: str
    tool: str
    size_class: str
    args: Mapping[str, Any]
    checks: tuple[Mapping[str, Any], ...]
    rubric: Mapping[str, Any] | None = None
    setup: Mapping[str, Any] | None = None
    version: int = 1
    split: str = "public"
    quick: bool = False
    weight: float | None = None
    line_counts: Mapping[str, int] = field(default_factory=lambda: MappingProxyType({}))

    def __hash__(self) -> int:
        return hash((self.id, self.version, self.split))

    def __getitem__(self, key: str) -> Any:
        if key not in self.__dataclass_fields__:
            raise KeyError(key)
        return getattr(self, key)

    def __contains__(self, key: object) -> bool:
        return key in self.__dataclass_fields__

    def get(self, key: str, default: Any = None) -> Any:
        """The field's value, or `default` for a name that is not a field."""
        return getattr(self, key) if key in self.__dataclass_fields__ else default

    def to_dict(self) -> dict:
        """A plain dict of every field (lists and dicts), safe for json.dumps."""
        return {f.name: _thaw(getattr(self, f.name)) for f in fields(self)}


@dataclass(frozen=True)
class Corpus:
    """A loaded, verified corpus: its version, split, root directory, the manifest's sha256
    (which pins every file), the manifest, and its tasks in file order."""
    version: str
    split: str
    root: str
    sha256: str
    manifest: Mapping[str, Any]
    tasks: tuple[Task, ...]

    def __iter__(self) -> Iterator[Task]:
        return iter(self.tasks)

    def __len__(self) -> int:
        return len(self.tasks)

    @property
    def content_sha256(self) -> str:
        """The content identity of this corpus (content_sha256(), FR-C8)."""
        return content_sha256(self.manifest)

    @property
    def weights(self) -> Mapping[str, float]:
        """Per-task weights w_t; empty until corpus 1.0 freezes them (Task 2.7)."""
        return self.manifest.get("weights") or MappingProxyType({})

    @property
    def reference_mix(self) -> Mapping[str, Any] | None:
        """The frozen reference tool mix; None until corpus 1.0 (Task 2.7)."""
        return self.manifest.get("reference_mix")

    def task(self, task_id: str) -> Task:
        """The task with this id (KeyError when absent)."""
        for t in self.tasks:
            if t.id == task_id:
                return t
        raise KeyError(task_id)

    def quick_tasks(self) -> tuple[Task, ...]:
        """The quick subset, in the manifest's order."""
        by_id = {t.id: t for t in self.tasks}
        return tuple(by_id[i] for i in self.manifest.get("quick", ()))


# ---- locations ------------------------------------------------------------------------------

def corpus_base(split: str = "public") -> str:
    """The base directory holding <version>/ dirs for `split` (CorpusError when unknown or,
    for the held-out split, when its maintainer-only location is not set)."""
    if split not in SPLITS:
        raise CorpusError([f"unknown split {split!r} (one of {', '.join(SPLITS)})"])
    if split == "public":
        return os.environ.get(CORPUS_ENV) or BASE_DIR
    base = os.environ.get(HELDOUT_ENV)
    if not base:
        raise CorpusError([f"the held-out split is maintainer-only: set {HELDOUT_ENV} to its "
                           "directory (it is never in the public repo)"])
    return base


def versions(split: str = "public") -> list[str]:
    """The corpus versions present for `split`, oldest first."""
    base = corpus_base(split)
    names = os.listdir(base) if os.path.isdir(base) else []
    found = [n for n in names if _VERSION_RE.fullmatch(n) and os.path.isdir(os.path.join(base, n))]
    return sorted(found, key=lambda v: tuple(map(int, v.split("."))))


def corpus_dir(version: str | None = None, split: str = "public") -> str:
    """The directory of `version` (the newest when None) for `split`."""
    if version is None:
        present = versions(split)
        if not present:
            raise CorpusError([f"no corpus version under {corpus_base(split)}"])
        version = present[-1]
    if not isinstance(version, str) or not _VERSION_RE.fullmatch(version):
        raise CorpusError([f"corpus version {version!r} is not of the form N.N"])
    root = os.path.join(corpus_base(split), version)
    if not os.path.isdir(root):
        raise CorpusError([f"corpus {version} not found under {corpus_base(split)}"])
    return root


# ---- hashing and the manifest ---------------------------------------------------------------

def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def _walk(root: str) -> Iterator[tuple[str, str]]:
    """(relative path, absolute path) of every entry below `root` that is a file or a
    symlink, sorted; directories that are symlinks are yielded, not entered."""
    for base, dirs, files in os.walk(root):
        dirs.sort()
        links = [d for d in dirs if os.path.islink(os.path.join(base, d))]
        dirs[:] = [d for d in dirs if d not in links]
        for name in sorted(files + links):
            path = os.path.join(base, name)
            yield os.path.relpath(path, root).replace(os.sep, "/"), path


def file_hashes(root: str) -> dict[str, str]:
    """{relative path: sha256} of every regular file below `root` but the manifest."""
    return {rel: _sha256(path) for rel, path in _walk(root)
            if rel != MANIFEST and not os.path.islink(path)}


def _read_manifest(root: str) -> dict:
    """The manifest document; CorpusError when it is missing or not a JSON object."""
    try:
        with open(os.path.join(root, MANIFEST), encoding="utf-8") as f:
            doc = json.load(f)
    except (OSError, ValueError) as e:
        raise CorpusError([f"{MANIFEST}: cannot be read as JSON ({e})"]) from e
    if not isinstance(doc, dict):
        raise CorpusError([f"{MANIFEST}: not a JSON object"])
    return doc


def content_sha256(manifest: Mapping[str, Any]) -> str:
    """sha256 of the canonical `manifest` without CONTENT_IGNORED (FR-C8): the one definition
    of "the same tasks, checks and files"."""
    doc = {k: _thaw(v) for k, v in manifest.items() if k not in CONTENT_IGNORED}
    blob = json.dumps(doc, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def write_manifest(root: str, **updates: Any) -> dict:
    """Rehash every file into `root`'s manifest (keeping its other fields), apply `updates`,
    and write it in the canonical form (sorted keys, one-space indent). Maintainer tool; the
    corpus generator and the tests use it."""
    path = os.path.join(root, MANIFEST)
    doc = _read_manifest(root) if os.path.exists(path) else {}
    doc.update(updates)
    doc["files"] = file_hashes(root)
    with open(path, "w", encoding="utf-8") as f:
        f.write(json.dumps(doc, indent=1, sort_keys=True, ensure_ascii=False) + "\n")
    return doc


def _manifest_problems(doc: Mapping, version: str, split: str) -> list[str]:
    """Schema problems of the manifest's top-level fields."""
    out = []
    expect = {"schema": SCHEMA, "version": version, "split": split}
    out += [f"{MANIFEST}: {k} is {doc.get(k)!r}, expected {v!r}" for k, v in expect.items()
            if doc.get(k) != v]
    kinds = {"rubric_version": str, "seed": int, "tasks": dict, "quick": list, "files": dict,
             "licences": dict}
    out += [f"{MANIFEST}: {k} must be a {t.__name__}" for k, t in kinds.items()
            if not isinstance(doc.get(k), t)]
    for k in ("weights", "reference_mix"):
        if doc.get(k) is not None and not isinstance(doc.get(k), dict):
            out.append(f"{MANIFEST}: {k} must be an object or null")
    for tool, rel in (doc.get("tasks") or {}).items():
        if tool not in TOOLS:
            out.append(f"{MANIFEST}: unknown tool {tool!r} in tasks")
        if not isinstance(rel, str):
            out.append(f"{MANIFEST}: tasks.{tool} must be a corpus path")
    return out


def _integrity_problems(root: str, pinned: Mapping[str, str]) -> list[str]:
    """Files that are symlinks, unlisted, missing, or whose sha256 differs (EC-11)."""
    out, seen = [], set()
    for rel, path in _walk(root):
        if rel == MANIFEST:
            continue
        seen.add(rel)
        if os.path.islink(path):
            out.append(f"{rel}: a symlink (corpus files must be regular files)")
        elif rel not in pinned:
            out.append(f"{rel}: not listed in {MANIFEST}")
        elif _sha256(path) != pinned[rel]:
            out.append(f"{rel}: sha256 does not match {MANIFEST} (file changed)")
    out += [f"{rel}: listed in {MANIFEST} but missing" for rel in sorted(set(pinned) - seen)]
    return out


# ---- tasks ----------------------------------------------------------------------------------

class _Files:
    """Read-once facts about corpus files: containment, sizes, line counts."""

    def __init__(self, root: str):
        self.root = os.path.realpath(root)
        self._lines: dict[str, int | None] = {}

    def resolve(self, rel: Any) -> str | None:
        """The absolute path of a corpus-relative `rel` that exists inside the root, or None."""
        if not isinstance(rel, str) or not rel or os.path.isabs(rel) or "\\" in rel:
            return None
        path = os.path.realpath(os.path.join(self.root, rel))
        inside = path == self.root or path.startswith(self.root + os.sep)
        return path if inside and os.path.exists(path) else None

    def files_under(self, rel: str) -> list[str]:
        """The corpus-relative files `rel` names: itself, or every file below a directory.
        Corpus-relative paths are written with `/` on every system (the manifest's and the
        tasks' spelling), so they are normalised as such, never as this system's paths."""
        path = os.path.join(self.root, rel)
        if os.path.isfile(path):
            return [posixpath.normpath(rel)]
        prefix = posixpath.normpath(rel)
        return [sub if prefix == "." else f"{prefix}/{sub}" for sub, _ in _walk(path)]

    def line_count(self, rel: str) -> int | None:
        """The file's line count, None for a binary file."""
        if rel not in self._lines:
            with open(os.path.join(self.root, rel), "rb") as f:
                data = f.read()
            if b"\0" in data[:8192]:
                self._lines[rel] = None
            else:
                self._lines[rel] = data.count(b"\n") + (0 if data.endswith(b"\n") or not data
                                                        else 1)
        return self._lines[rel]

    def size(self, rel: str) -> int:
        """The file's size in bytes."""
        return os.path.getsize(os.path.join(self.root, rel))


def _path_values(raw: Mapping) -> Iterator[tuple[str, Any]]:
    """(where, value) of every corpus-relative path a task names: PATH_ARGS and setup."""
    args = raw.get("args") if isinstance(raw.get("args"), Mapping) else {}
    for key in PATH_ARGS:
        value = args.get(key)
        for v in (value if isinstance(value, list) else [value] if key in args else []):
            yield f"args.{key}", v
    setup = raw.get("setup") if isinstance(raw.get("setup"), Mapping) else {}
    for key in SETUP_PATHS:
        if key in setup:
            yield f"setup.{key}", setup[key]


def _script_refs(raw: Mapping) -> list[str]:
    """The corpus paths a run_and_digest script names as {corpus}/<path>."""
    script = (raw.get("args") or {}).get("script")
    if not isinstance(script, str):
        return []
    return [(m.group(1) or "").lstrip("/") or "." for m in _SCRIPT_REF_RE.finditer(script)]


def _field_problems(raw: Mapping, tool: str) -> list[str]:
    """Required fields, their types, and the tool's file."""
    out = []
    if raw.get("tool") != tool:
        out.append(f"tool {raw.get('tool')!r} in the {tool} task file")
    if raw.get("size_class") not in SIZE_CLASSES:
        out.append(f"size_class {raw.get('size_class')!r} not in {list(SIZE_CLASSES)}")
    if not isinstance(raw.get("args"), Mapping):
        out.append("args must be an object")
    if not isinstance(raw.get("checks"), list) or not raw.get("checks"):
        out.append("checks must be a non-empty list")
    if (tool in JUDGED_TOOLS) != isinstance(raw.get("rubric"), Mapping):
        out.append("a judged tool needs a rubric" if tool in JUDGED_TOOLS
                   else "rubric on a tool that is not judged")
    if not isinstance(raw.get("version", 1), int):
        out.append("version must be an integer")
    out += [f"unknown field {k!r}" for k in raw if k not in _TASK_FIELDS]
    return out


def _path_problems(raw: Mapping, files: _Files) -> list[str]:
    """Paths that escape the root or do not exist; out_path that is not a plain relative."""
    out = [f"{where} {value!r} is outside the corpus root or missing"
           for where, value in _path_values(raw) if files.resolve(value) is None]
    out += [f"args.script names {SCRIPT_TOKEN}/{ref} outside the corpus root or missing"
            for ref in _script_refs(raw) if files.resolve(ref) is None]
    for key in OUT_ARGS:
        value = (raw.get("args") or {}).get(key)
        if value is not None and (not isinstance(value, str) or os.path.isabs(value)
                                  or ".." in value.split("/")):
            out.append(f"args.{key} {value!r} must be relative to the staged directory")
    return out


def _inputs(raw: Mapping, files: _Files) -> list[str]:
    """Every corpus file the task's tool reads (path args, the setup patch and the files a
    run_and_digest script names, expanded)."""
    out: list[str] = []
    for where, value in _path_values(raw):
        if where != "setup.base":
            out += files.files_under(value)
    for ref in _script_refs(raw):
        out += files.files_under(ref)
    return list(dict.fromkeys(out))


def _size_problem(raw: Mapping, inputs: list[str], files: _Files) -> list[str]:
    """The size class must match the input bytes (tools whose input is files)."""
    if raw.get("tool") == "run_and_digest" or raw.get("size_class") not in SIZE_BOUNDS:
        return []
    total = sum(files.size(rel) for rel in inputs)
    low, high = SIZE_BOUNDS[raw["size_class"]]
    if low <= total < high:
        return []
    return [f"size_class {raw['size_class']} but the inputs are {total:,} bytes"]


def _check_problems(raw: Mapping, line_counts: Mapping[str, int | None]) -> list[str]:
    """Each check's schema (bench_grade owns it), and anchors inside the task's own files."""
    out = []
    for n, spec in enumerate(raw.get("checks") or [], 1):
        problems = bench_grade.check_problems(spec)
        out += [f"check {n}: {p}" for p in problems]
        if problems or spec.get("kind") != "anchor":
            continue
        count = line_counts.get(posixpath.normpath(spec["file"]))
        if count is None:
            out.append(f"check {n}: anchor file {spec['file']!r} is not among the task's "
                       "input files")
        elif any(not 1 <= line <= count for line in [*spec["lines"], *spec.get("acceptable", ())]):
            out.append(f"check {n}: anchor lines {spec['lines']} beyond {count} lines")
    return out


def _task_problems(raw: Any, tool: str, files: _Files) -> tuple[list[str], dict]:
    """(problems, line counts) of one raw task."""
    if not isinstance(raw, Mapping):
        return ["not a JSON object"], {}
    problems = _field_problems(raw, tool) + _path_problems(raw, files)
    if problems:
        return problems, {}
    inputs = _inputs(raw, files)
    answers = [rel for rel in inputs if rel == MANIFEST or rel.startswith(ANSWER_DIRS)]
    if answers:
        return [f"its inputs include the answers ({', '.join(answers[:3])})"], {}
    line_counts = {rel: files.line_count(rel) for rel in inputs}
    problems = _size_problem(raw, inputs, files) + _check_problems(raw, line_counts)
    return problems, {k: v for k, v in line_counts.items() if v is not None}


def _read_jsonl(root: str, rel: str) -> tuple[list[tuple[int, Any]], list[str]]:
    """([(line number, parsed object)], problems) of one task file."""
    try:
        with open(os.path.join(root, rel), encoding="utf-8") as f:
            lines = f.read().split("\n")
    except OSError as e:
        return [], [f"{rel}: cannot be read ({e})"]
    rows, problems = [], []
    for n, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            rows.append((n, json.loads(line)))
        except ValueError as e:
            problems.append(f"{rel}:{n}: not JSON ({e})")
    return rows, problems


def _build(raw: Mapping, split: str, quick: set[str], weights: Mapping,
           line_counts: Mapping[str, int]) -> Task:
    return Task(id=raw["id"], tool=raw["tool"], size_class=raw["size_class"],
                args=_freeze(raw["args"]), checks=_freeze(raw["checks"]),
                rubric=_freeze(raw.get("rubric")), setup=_freeze(raw.get("setup")),
                version=raw.get("version", 1), split=split, quick=raw["id"] in quick,
                weight=weights.get(raw["id"]), line_counts=MappingProxyType(line_counts))


class _TaskLoad:
    """One load's shared state: the files, the ids seen, the tasks and the problems."""

    def __init__(self, root: str, doc: Mapping, split: str):
        self.root, self.split, self.files = root, split, _Files(root)
        self.quick, self.weights = set(doc.get("quick") or ()), doc.get("weights") or {}
        self.pinned = doc.get("files") or {}
        self.seen: set[str] = set()
        self.tasks: list[Task] = []
        self.problems: list[str] = []

    def task_file(self, tool: str, rel: Any) -> None:
        """Read and verify every task of one tool's task file."""
        if rel not in self.pinned:
            self.problems.append(f"{MANIFEST}: task file {rel!r} is not a pinned corpus file")
            return
        rows, read_problems = _read_jsonl(self.root, rel)
        self.problems += read_problems
        for n, raw in rows:
            self.row(tool, f"{rel}:{n}", raw)

    def row(self, tool: str, where: str, raw: Any) -> None:
        """Verify one task row; keep it when it has no problem."""
        tid = raw.get("id") if isinstance(raw, Mapping) else None
        label = f"{where} {tid}"
        if not isinstance(tid, str) or not tid:
            self.problems.append(f"{label}: id must be a non-empty string")
            return
        if tid in self.seen:
            self.problems.append(f"{label}: duplicate id {tid}")
        self.seen.add(tid)
        task_problems, line_counts = _task_problems(raw, tool, self.files)
        self.problems += [f"{label}: {p}" for p in task_problems]
        if not task_problems:
            self.tasks.append(_build(raw, self.split, self.quick, self.weights, line_counts))


def _load_tasks(root: str, doc: Mapping, split: str) -> tuple[list[Task], list[str]]:
    """Every task of the manifest's task files, verified (FR-1, FR-2)."""
    state = _TaskLoad(root, doc, split)
    for tool in TOOLS:
        if tool in (doc.get("tasks") or {}):
            state.task_file(tool, doc["tasks"][tool])
    state.problems += [f"{MANIFEST}: quick id {q} is not a task" for q in doc.get("quick") or ()
                       if q not in state.seen]
    return state.tasks, state.problems


def _heldout_overlap(version: str, tasks: Iterable[Task]) -> list[str]:
    """Held-out ids that are also public: a leak of the held-out split (Task 1.4)."""
    try:
        public = {t.id for t in load(version, "public")}
    except CorpusError as e:
        return [f"cannot check held-out ids against the public split: {e}"]
    return [f"{t.id}: also in the public split" for t in tasks if t.id in public]


def load(version: str | None = None, split: str = "public") -> Corpus:
    """The verified corpus `version` (the newest when None) for `split` (FR-2).

    Raises CorpusError naming every problem: a file whose sha256 differs from the manifest,
    an unlisted file or a symlink, a duplicate task id, a path outside the corpus root, a
    check spec bench_grade refuses, an anchor outside its file, a size class that does not
    match the input bytes, a quick id that is not a task, or the held-out split requested
    without its maintainer-only location (EC-25).
    """
    root = corpus_dir(version, split)
    version = os.path.basename(root)
    doc = _read_manifest(root)
    problems = _manifest_problems(doc, version, split)
    if problems:
        raise CorpusError(problems)
    problems = _integrity_problems(root, doc["files"])
    tasks, task_problems = _load_tasks(root, doc, split)
    problems += task_problems
    if split == "heldout" and not problems:
        problems += _heldout_overlap(version, tasks)
    if problems:
        raise CorpusError(problems)
    return Corpus(version=version, split=split, root=root,
                  sha256=_sha256(os.path.join(root, MANIFEST)), manifest=_freeze(doc),
                  tasks=tuple(tasks))


def installed_identities() -> list[dict]:
    """{version, split, sha256, content_sha256, weights, reference_mix} of every installed
    corpus version that loads (the public split, and the held-out one when its location is
    set), oldest first. A version that does not load is left out: its weights are not to be
    trusted. bench compare picks its scoring basis from these (FR-C4)."""
    out = []
    for split in SPLITS:
        try:
            found = versions(split)
        except CorpusError:                        # the held-out location is not set
            continue
        for version in found:
            try:
                corpus = load(version, split)
            except CorpusError:
                continue
            out.append({"version": corpus.version, "split": corpus.split,
                        "sha256": corpus.sha256, "content_sha256": corpus.content_sha256,
                        "weights": _thaw(corpus.manifest.get("weights")),
                        "reference_mix": _thaw(corpus.reference_mix)})
    return out


def quick_pick(tasks: Sequence[Mapping], seed: int,
               per_tool: Mapping[str, int] = QUICK_PER_TOOL) -> list[str]:
    """The quick subset: per tool, a seeded pick that cycles through S, M, L so each size
    class is represented when it can be (Task 1.4). Deterministic for one task set."""
    rng = random.Random(seed)
    out: list[str] = []
    for tool in TOOLS:
        pools = {c: sorted(t["id"] for t in tasks if t["tool"] == tool and t["size_class"] == c)
                 for c in SIZE_CLASSES}
        for pool in pools.values():
            rng.shuffle(pool)
        want, picked = per_tool.get(tool, 0), []
        while len(picked) < want and any(pools.values()):
            for c in SIZE_CLASSES:
                if pools[c] and len(picked) < want:
                    picked.append(pools[c].pop())
        out += picked
    return out


# ---- the privacy and licence lint (FR-3, Task 1.5) ------------------------------------------

class Finding(NamedTuple):
    """One lint finding: the corpus-relative path, the line (0: the whole file), the rule and
    a detail that never repeats a secret (NFR-7)."""
    path: str
    line: int
    rule: str
    detail: str

    def __str__(self) -> str:
        where = f"{self.path}:{self.line}" if self.line else self.path
        return f"{where}: {self.rule}: {self.detail}"


_RESERVED_DOMAIN = re.compile(r"(?:^|\.)(?:example\.(?:com|org|net)|example|test|invalid|"
                              r"localhost)$", re.I)
_TEXT_RULES: tuple[tuple[str, re.Pattern], ...] = (
    ("home_path", re.compile(r"(?<![\w.-])(?:/home/|/Users/|/root/)[\w.-]+|[A-Za-z]:\\Users\\")),
    ("email", re.compile(r"(?<![\w.+-])[\w.+-]+@((?:[\w-]+\.)+[A-Za-z]{2,})(?![\w-])")),
    ("secret", re.compile(
        r"sk-(?:ant-)?[A-Za-z0-9_-]{20,}|AKIA[0-9A-Z]{16}|gh[pousr]_[A-Za-z0-9]{30,}"
        r"|xox[abprs]-[A-Za-z0-9-]{10,}|AIza[0-9A-Za-z_-]{35}"
        r"|-----BEGIN (?:[A-Z]+ )*PRIVATE KEY-----"
        r"|eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}"
        r"|(?i:api[_-]?key|secret|token|passw(?:or)?d)[\"']?\s*[:=]\s*[\"']"
        r"[A-Za-z0-9_/+=.-]{16,}[\"']")),
    ("private_host", re.compile(
        r"(?<![\d.])(?:10\.\d{1,3}|192\.168|172\.(?:1[6-9]|2\d|3[01]))\.\d{1,3}\.\d{1,3}(?![\d.])"
        r"|(?<![\w.-])[a-z0-9][\w-]*(?:\.[\w-]+)*\.(?:lan|internal|intranet|corp|localdomain"
        r"|home\.arpa)(?![\w.-])|(?<![\w.-])[\w-]+\.local(?=[:/])", re.I)),
)
_NETWORK_MODULES = frozenset({"socket", "ssl", "urllib", "urllib2", "urllib3", "http", "httplib",
                              "requests", "httpx", "aiohttp", "ftplib", "smtplib", "poplib",
                              "imaplib", "telnetlib", "xmlrpc", "asyncore", "websocket",
                              "websockets", "paramiko"})
_NETWORK_COMMAND = re.compile(r"(?<![\w.-])(?:curl|wget|nc|ncat|netcat|ssh|scp|sftp|rsync|telnet"
                              r"|ftp|socat)(?![\w.-])|/dev/(?:tcp|udp)/|\bhttps?://")
_SHELL_IMPORT = re.compile(rf"\b(?:import|from)\s+(?:{'|'.join(sorted(_NETWORK_MODULES))})\b")
DYNAMIC_IMPORT = "<dynamic>"
_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
_PNG_METADATA = frozenset({b"tEXt", b"zTXt", b"iTXt", b"eXIf"})


def _mask(text: str) -> str:
    """A secret shown by its first four characters only."""
    return text[:4] + "…"


def _line_findings(rel: str, n: int, line: str) -> Iterator[Finding]:
    for rule, rx in _TEXT_RULES:
        for m in rx.finditer(line):
            if rule == "email" and _RESERVED_DOMAIN.search(m.group(1)):
                continue
            shown = _mask(m.group(0)) if rule == "secret" else m.group(0)[:60]
            yield Finding(rel, n, rule, shown)
            break


def _text_findings(rel: str, text: str) -> list[Finding]:
    """The home-path, e-mail, key-shape and private-host rules, line by line."""
    return [f for n, line in enumerate(text.split("\n"), 1) for f in _line_findings(rel, n, line)]


def _imported(node: ast.AST) -> list[str]:
    """Top-level module names an import (or __import__ / import_module call) brings in;
    "<dynamic>" for an import call whose module name is computed."""
    if isinstance(node, ast.Import):
        return [a.name.split(".")[0] for a in node.names]
    if isinstance(node, ast.ImportFrom):
        return [(node.module or "").split(".")[0]]
    name = getattr(getattr(node, "func", None), "id", None) or getattr(
        getattr(node, "func", None), "attr", "")
    if not (isinstance(node, ast.Call) and node.args and name in ("__import__", "import_module")):
        return []
    arg = node.args[0]
    if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
        return [arg.value.split(".")[0]]
    return [DYNAMIC_IMPORT]


def _python_findings(rel: str, text: str) -> list[Finding]:
    """A Python corpus script: no network import, no computed import, and no network command
    in a string (a subprocess call)."""
    try:
        tree = ast.parse(text)
    except SyntaxError as e:
        return [Finding(rel, e.lineno or 0, "script", "does not parse as Python")]
    out = [Finding(rel, getattr(node, "lineno", 0), "network_import", mod)
           for node in ast.walk(tree) for mod in _imported(node)
           if mod in _NETWORK_MODULES or mod == DYNAMIC_IMPORT]
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            m = _NETWORK_COMMAND.search(node.value)
            if m:
                out.append(Finding(rel, node.lineno, "network_command", m.group(0)))
    return out


def _network_in_shell(text: str) -> re.Match | None:
    """The first network command, or inline network import (`python3 -c 'import socket'`),
    in shell text."""
    return _NETWORK_COMMAND.search(text) or _SHELL_IMPORT.search(text)


def _script_findings(rel: str, text: str) -> list[Finding]:
    """A corpus script may not reach the network (EC-22)."""
    if rel.endswith(".py"):
        return _python_findings(rel, text)
    m = _network_in_shell(text)
    if m is None:
        return []
    return [Finding(rel, text.count("\n", 0, m.start()) + 1, "network_command", m.group(0))]


def _png_findings(rel: str, data: bytes) -> list[Finding]:
    """Metadata chunks a PNG should not carry (an author, a path, a camera)."""
    pos, out = len(_PNG_SIGNATURE), []
    while pos + 8 <= len(data):
        length, kind = struct.unpack(">I4s", data[pos:pos + 8])
        if kind in _PNG_METADATA:
            out.append(Finding(rel, 0, "image_metadata", f"{kind.decode()} chunk"))
        pos += 12 + length
    return out


def _file_findings(rel: str, path: str) -> list[Finding]:
    """Every rule that reads one file's bytes."""
    with open(path, "rb") as f:
        data = f.read()
    out = []
    if len(data) > MAX_FILE_BYTES:
        out.append(Finding(rel, 0, "size", f"{len(data):,} bytes, over {MAX_FILE_BYTES:,}"))
    if data.startswith(_PNG_SIGNATURE):
        return out + _png_findings(rel, data)
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        text = "\0"
    if "\0" in text[:8192]:
        return out + [Finding(rel, 0, "binary", "a binary file that is not a PNG image")]
    out += _text_findings(rel, text)
    if rel.startswith(SCRIPT_DIRS):
        out += _script_findings(rel, text)
    return out


def _is_cache(rel: str) -> bool:
    """True for Python bytecode (a generator run without -B leaves it)."""
    return rel.endswith((".pyc", ".pyo")) or "__pycache__/" in f"{rel}/"


def licence_for(rel: str, licences: Mapping[str, Any]) -> Mapping[str, Any] | None:
    """The manifest licence entry covering `rel`: its own key, else the longest dir/ key."""
    if rel in licences:
        return licences[rel]
    dirs = [k for k in licences if k.endswith("/") and rel.startswith(k)]
    return licences[max(dirs, key=len)] if dirs else None


def _licence_findings(doc: Mapping, rels: Sequence[str]) -> list[Finding]:
    """Every vendored file covered by an entry naming an allowed SPDX id, its source and a
    shipped licence file (FR-3, D-B8)."""
    licences = doc.get("licences") if isinstance(doc.get("licences"), Mapping) else {}
    out = [Finding(rel, 0, "licence", "vendored file without a recorded SPDX licence")
           for rel in rels if rel.startswith(VENDORED) and licence_for(rel, licences) is None]
    for key, entry in sorted(licences.items()):
        entry = entry if isinstance(entry, Mapping) else {}
        if entry.get("spdx") not in ALLOWED_SPDX:
            out.append(Finding(key, 0, "licence", f"SPDX {entry.get('spdx')!r} is not one the "
                               f"repo can carry ({', '.join(sorted(ALLOWED_SPDX))})"))
        if not entry.get("source"):
            out.append(Finding(key, 0, "licence", "no source recorded"))
        if entry.get("licence_file") not in rels:
            out.append(Finding(key, 0, "licence", "its licence_file is not in the corpus"))
    return out


def _task_script_findings(root: str, doc: Mapping) -> list[Finding]:
    """A run_and_digest task's script may not run a network command (EC-22)."""
    rel = (doc.get("tasks") or {}).get("run_and_digest")
    if not isinstance(rel, str) or not os.path.isfile(os.path.join(root, rel)):
        return []
    rows, _ = _read_jsonl(root, rel)
    out = []
    for n, raw in rows:
        script = (raw.get("args") or {}).get("script") if isinstance(raw, Mapping) else None
        m = _network_in_shell(script) if isinstance(script, str) else None
        if m:
            out.append(Finding(rel, n, "network_command", m.group(0)))
    return out


def lint(version: str | None = None, split: str = "public") -> list[Finding]:
    """Privacy and licence findings for corpus `version` (FR-3, Task 1.5): absolute home
    paths, e-mail addresses (reserved example domains excepted), key-shaped strings, private
    hosts and addresses, network imports or commands in corpus scripts and task scripts, a
    vendored file without an allowed SPDX licence, a file over the 400 KB input cap, PNG
    metadata chunks, a binary that is not a PNG, bytecode, and a corpus over 25 MB. Zero
    findings is the shipping bar (NFR-7)."""
    root = corpus_dir(version, split)
    try:
        doc = _read_manifest(root)
    except CorpusError as e:
        doc = {}
        out = [Finding(MANIFEST, 0, "manifest", str(e))]
    else:
        out = []
    entries = [(rel, path) for rel, path in _walk(root) if not os.path.islink(path)]
    for rel, path in entries:
        if _is_cache(rel):
            out.append(Finding(rel, 0, "cache", "bytecode never ships in a corpus"))
        else:
            out += _file_findings(rel, path)
    out += _licence_findings(doc, [rel for rel, _ in entries])
    out += _task_script_findings(root, doc)
    total = sum(os.path.getsize(path) for _, path in entries)
    if total > MAX_CORPUS_BYTES:
        out.append(Finding(".", 0, "size", f"corpus is {total:,} bytes, over {MAX_CORPUS_BYTES:,}"))
    return out


def _checked(version: str | None, split: str) -> tuple[list[str], int]:
    """(every load() problem plus every lint finding, the number of tasks loaded)."""
    try:
        problems, n_tasks = [], len(load(version, split))
    except CorpusError as e:
        problems, n_tasks = list(e.problems), 0
    try:
        return problems + [str(f) for f in lint(version, split)], n_tasks
    except CorpusError as e:
        return problems + [p for p in e.problems if p not in problems], n_tasks


def check(version: str | None = None, split: str = "public") -> list[str]:
    """Every problem load() raises plus every lint finding, as lines; [] means shippable."""
    return _checked(version, split)[0]


def cli(argv: Sequence[str]) -> int:
    """`bench corpus check [VERSION] [--split public|heldout]`: 0 clean, 1 problems, 2 usage."""
    parser = argparse.ArgumentParser(prog="igorlmctl bench corpus",
                                     description="Verify an IgorLM benchmark corpus.")
    sub = parser.add_subparsers(dest="verb", required=True)
    chk = sub.add_parser("check", help="hashes, task schema, privacy and licence lint")
    chk.add_argument("version", nargs="?", default=None)
    chk.add_argument("--split", choices=SPLITS, default="public")
    try:
        args = parser.parse_args(list(argv))
    except SystemExit as e:
        return 0 if e.code == 0 else 2
    try:
        root = corpus_dir(args.version, args.split)
    except CorpusError as e:
        print(f"bench corpus: {e}")
        return 1
    label = f"corpus {os.path.basename(root)} ({args.split})"
    problems, n_tasks = _checked(os.path.basename(root), args.split)
    for line in problems:
        print(line)
    if problems:
        print(f"{label}: {len(problems)} problem(s)")
        return 1
    print(f"{label}: {n_tasks} tasks, 0 problems")
    return 0


if __name__ == "__main__":
    sys.exit(cli(sys.argv[1:]))
