#!/usr/bin/env python3
"""Tests for igorlm/bench_corpus.py and the shipped corpus igorlm/bench_corpus/0.1/
(feature_igorlm_bench Tasks 1.1, 1.2, 1.4, 1.5; FR-1, FR-2, FR-3, NFR-6, NFR-7;
T-1, T-2, T-6, EC-11, EC-22, EC-25).

  * T-1: the shipped 0.1 manifest and task files load; every task has the required fields;
    every tool has 8-10 tasks and every check kind is exercised; the quick subset ids exist
    and equal the seeded stratified pick; the corpus generator reproduces 0.1 byte for byte;
    every patch applies to its base repo; records are immutable;
  * T-2: a copy of the fixture corpus with one byte changed, a duplicate id, a `../` path, a
    check naming a file outside the corpus, an unlisted file or a symlink each fails load()
    with a named problem; the shipped corpus is under 25 MB;
  * Task 1.4: the held-out split loads only from IGORLM_BENCH_HELDOUT, refuses without it
    in plain words, and refuses ids that are also public;
  * T-6: each planted leak (home path, e-mail, key-shaped string, private host, a network
    import in a corpus script, a network command in a task script, a vendored file without
    an SPDX licence, an oversized file, PNG metadata) is exactly one finding; the shipped 0.1
    and the fixture give zero; no finding repeats a secret;
  * T-C6 (Phase C1, FR-C8): the content identity ignores weights, the reference mix and the
    version, and changes with a task file's hash or the quick list; installed_identities()
    lists every loadable installed version; a new run copies the identity;
  * the `bench corpus check` verb exits 0 on a clean corpus and 1 on the planted secret,
    through `python3 -m igorlm.bench_corpus` and through bin/igorlmctl.

The planted secrets are assembled at run time, so no secret-shaped literal ships in the repo.
Real files in temporary directories; nothing is mocked.

Run: python3 tests/test_bench_corpus.py
"""
import contextlib
import dataclasses
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import zlib

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from igorlm import bench_corpus as bc  # noqa: E402
from igorlm import bench_grade as bg  # noqa: E402
from igorlm import bench_stage  # noqa: E402
from igorlm.hostos import tools as hosttools  # noqa: E402
sys.path.insert(0, os.path.join(ROOT, "tests"))
import ctl_fixture  # noqa: E402

FIXTURE = os.path.join(ROOT, "tests", "fixtures", "bench", "mini")
SHIPPED = os.path.join(ROOT, "igorlm", "bench_corpus")
REQUIRED = ("id", "tool", "size_class", "args", "checks")


@contextlib.contextmanager
def env(**values):
    """Set (or, with None, unset) environment variables for the block."""
    saved = {k: os.environ.get(k) for k in values}
    try:
        for k, v in values.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        yield
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


@contextlib.contextmanager
def fixture_copy():
    """A writable copy of the fixture corpus base; yields (base, version dir)."""
    with tempfile.TemporaryDirectory() as tmp:
        base = os.path.join(tmp, "corpus")
        shutil.copytree(FIXTURE, base)
        with env(**{bc.CORPUS_ENV: base, bc.HELDOUT_ENV: None}):
            yield base, os.path.join(base, "0.1")


def problems_of(version="0.1", split="public"):
    """load()'s problems, or [] when it loads."""
    try:
        bc.load(version, split)
    except bc.CorpusError as e:
        assert e.problems, "a CorpusError always names its problems"
        return e.problems
    return []


def rewrite(path, fn):
    with open(path, encoding="utf-8") as f:
        text = f.read()
    with open(path, "w", encoding="utf-8") as f:
        f.write(fn(text))


# ---- T-1 ------------------------------------------------------------------------------------

def t1_the_shipped_corpus_loads_with_every_field():
    with env(**{bc.CORPUS_ENV: None}):
        corpus = bc.load("0.1", "public")
    assert corpus.version == "0.1" and corpus.split == "public", corpus.version
    assert len(corpus.sha256) == 64 and os.path.isdir(corpus.root)
    by_tool = {}
    for t in corpus:
        for field in REQUIRED:
            assert t[field] is not None, (t.id, field)
        assert t.size_class in bc.SIZE_CLASSES and t.split == "public"
        assert t.checks, f"{t.id} has no check (every tool has a deterministic floor)"
        assert (t.rubric is not None) == (t.tool in bc.JUDGED_TOOLS), t.id
        by_tool.setdefault(t.tool, []).append(t)
    assert set(by_tool) == set(bc.TOOLS), set(bc.TOOLS) ^ set(by_tool)
    for tool, tasks in by_tool.items():
        assert 8 <= len(tasks) <= 10, (tool, len(tasks))
    for tool in ("locate", "digest", "search"):
        assert {t.size_class for t in by_tool[tool]} == set(bc.SIZE_CLASSES), tool
    kinds = {c["kind"] for t in corpus for c in t.checks}
    assert kinds == set(bg.CHECK_KINDS), set(bg.CHECK_KINDS) - kinds


def t1_the_quick_subset_is_the_seeded_stratified_pick():
    with env(**{bc.CORPUS_ENV: None}):
        corpus = bc.load("0.1", "public")
    quick = corpus.manifest["quick"]
    ids = {t.id for t in corpus}
    assert set(quick) <= ids and len(quick) == len(set(quick))
    assert list(quick) == bc.quick_pick(list(corpus), corpus.manifest["seed"])
    assert len(quick) == sum(bc.QUICK_PER_TOOL.values()) == 42, len(quick)
    picked = corpus.quick_tasks()
    assert [t.id for t in picked] == list(quick) and all(t.quick for t in picked)
    assert bc.quick_pick(list(corpus), 7) != list(quick), "the seed matters"


# The 0.1 generator opens its text files without naming a line ending, so on a system whose
# own line ending is not "\n" (Windows) it writes "\r\n", and its file is pinned by the
# manifest: it cannot be corrected without changing the corpus. There the generator is run
# with open() writing "\n" for text, which is the corpus's line ending; everything else it
# does is its own. (Regenerating the corpus for real is a Linux job until a new version.)
LF_OPEN = """
import builtins, os, runpy, sys
_open = builtins.open


def lf_open(file, mode="r", *args, **kwargs):
    if "w" in mode and "b" not in mode and len(args) < 4:
        kwargs.setdefault("newline", "\\n")
    return _open(file, mode, *args, **kwargs)


builtins.open = lf_open
sys.argv = sys.argv[1:]
sys.path[0] = os.path.dirname(os.path.abspath(sys.argv[0]))     # as running the file does
runpy.run_path(sys.argv[0], run_name="__main__")
"""


def _generator_argv(gen, out):
    """The command that runs the corpus generator `gen` into `out` (see LF_OPEN)."""
    if os.linesep == "\n":
        return [sys.executable, "-B", gen, "--out", out]
    return [sys.executable, "-B", "-c", LF_OPEN, gen, "--out", out]


def t1_the_generator_reproduces_the_corpus_byte_for_byte():
    version_dir = os.path.join(SHIPPED, "0.1")
    gen = os.path.join(version_dir, "generators", "make_corpus.py")
    with tempfile.TemporaryDirectory() as tmp:
        out = os.path.join(tmp, "0.1")
        p = subprocess.run(_generator_argv(gen, out), capture_output=True,
                           text=True, timeout=120)
        assert p.returncode == 0, p.stderr[-2000:]
        made, shipped = bc.file_hashes(out), bc.file_hashes(version_dir)
        assert sorted(made) == sorted(shipped), set(made) ^ set(shipped)
        for rel in shipped:
            if made[rel] != shipped[rel]:      # deflate output may differ between zlib builds
                assert rel.endswith(".png"), f"{rel} differs"
                made_px = _pixels(os.path.join(out, rel))
                assert made_px == _pixels(os.path.join(version_dir, rel)), rel
        with open(os.path.join(out, "manifest.json")) as a, \
                open(os.path.join(version_dir, "manifest.json")) as b:
            made_doc, shipped_doc = json.load(a), json.load(b)
        for doc in (made_doc, shipped_doc):
            doc["files"] = {k: v for k, v in doc["files"].items() if not k.endswith(".png")}
        assert made_doc == shipped_doc, "the manifest differs beyond the PNG pins"


def _pixels(path):
    """A PNG's decompressed image data (IDAT), independent of the zlib build that wrote it."""
    with open(path, "rb") as f:
        data = f.read()
    pos, idat = 8, b""
    while pos + 8 <= len(data):
        length, kind = struct.unpack(">I4s", data[pos:pos + 8])
        if kind == b"IDAT":
            idat += data[pos + 8:pos + 8 + length]
        pos += 12 + length
    return zlib.decompress(idat)


def t1_every_patch_applies_to_its_base():
    if shutil.which("git") is None:
        print("  (git absent: patch check skipped)")
        return
    with env(**{bc.CORPUS_ENV: None}):
        corpus = bc.load("0.1", "public")
    commits = [t for t in corpus if t.tool == "commit_message"]
    assert commits
    for t in commits:
        with tempfile.TemporaryDirectory() as tmp:
            repo = os.path.join(tmp, "repo")
            shutil.copytree(os.path.join(corpus.root, t.setup["base"]), repo)
            p = subprocess.run(["git", "apply", "--check", os.path.join(corpus.root,
                                                                         t.setup["patch"])],
                               cwd=repo, capture_output=True, text=True, timeout=30)
            assert p.returncode == 0, (t.id, p.stderr)


def t1_run_and_digest_ground_truth_matches_what_the_scripts_print():
    """The planted numbers are what the corpus scripts really print: each task's checks pass
    on the raw output (with the server's `exit code:` line), except where the model itself
    must count (a bare `cat`), where only the exit code is checked."""
    import shlex
    with env(**{bc.CORPUS_ENV: None}):
        corpus = bc.load("0.1", "public")
    tasks = [t for t in corpus if t.tool == "run_and_digest"]
    assert tasks
    # As a bench run gives a script to bash: the host layer's bash, the corpus root as a
    # Unix tool takes a path, and the stage's `python3` where PATH has none (bench_stage).
    with tempfile.TemporaryDirectory() as tmp:
        child = hosttools.unix_env()
        tools = bench_stage.script_python(os.path.join(tmp, "bin"), child.get("PATH"))
        if tools:
            child["PATH"] = tools + os.pathsep + child["PATH"]
        for t in tasks:
            script = t.args["script"].replace(
                bc.SCRIPT_TOKEN, shlex.quote(hosttools.slashed(corpus.root)))
            p = subprocess.run([hosttools.bash(), "-c", script], capture_output=True,
                               text=True, timeout=60, env=child)
            raw = f"exit code: {p.returncode}\n{p.stdout}{p.stderr}"
            result = bg.grade(t, raw)
            if t.args["script"].startswith("cat "):
                assert result["checks"]["exit_code"] == "pass", (t.id, result)
            else:
                assert result["pass"], (t.id, result, raw[-600:])


def t1_task_records_are_immutable_and_serialisable():
    with fixture_copy():
        corpus = bc.load("0.1", "public")
    t = corpus.task("mini-loc-1")
    assert t["id"] == t.id == "mini-loc-1" and t.get("nope", 5) == 5
    for attempt in (lambda: setattr(t, "id", "x"),
                    lambda: t.args.__setitem__("question", "x"),
                    lambda: t.checks[0].__setitem__("kind", "x")):
        try:
            attempt()
        except (dataclasses.FrozenInstanceError, TypeError, AttributeError):
            continue
        raise AssertionError("a task record was mutable")
    plain = t.to_dict()
    json.dumps(plain)
    assert plain["args"]["paths"] == ["sources/notes.py"] and plain["line_counts"] == {
        "sources/notes.py": 8}
    assert t.line_counts["sources/notes.py"] == 8 and t.version == 1 and t.weight is None
    assert corpus.weights == {} and corpus.reference_mix is None, "placeholders until 1.0"
    assert len(corpus) == 4 and corpus.manifest["rubric_version"] == "r1"


# ---- T-2 ------------------------------------------------------------------------------------

def t2_a_changed_byte_is_refused_naming_the_file():
    with fixture_copy() as (_, root):
        assert problems_of() == []
        rewrite(os.path.join(root, "sources", "notes.py"), lambda s: s.replace("7", "8"))
        probs = problems_of()
        assert len(probs) == 1 and "sources/notes.py" in probs[0] and "sha256" in probs[0], probs


def t2_a_duplicate_id_is_refused():
    with fixture_copy() as (_, root):
        rewrite(os.path.join(root, "tasks", "locate.jsonl"),
                lambda s: s.replace("mini-loc-2", "mini-loc-1"))
        bc.write_manifest(root)
        probs = problems_of()
        assert any("duplicate" in p and "mini-loc-1" in p for p in probs), probs


def t2_a_path_outside_the_root_is_refused():
    with fixture_copy() as (_, root):
        rewrite(os.path.join(root, "tasks", "locate.jsonl"),
                lambda s: s.replace('["sources/notes.py"]', '["../../etc/passwd"]', 1))
        bc.write_manifest(root)
        probs = problems_of()
        assert any("mini-loc-1" in p and "../../etc/passwd" in p for p in probs), probs
    with fixture_copy() as (_, root):
        rewrite(os.path.join(root, "tasks", "locate.jsonl"),
                lambda s: s.replace('"file": "sources/notes.py", "lines": [3]',
                                    '"file": "/etc/hosts", "lines": [3]'))
        bc.write_manifest(root)
        probs = problems_of()
        assert any("mini-loc-2" in p and "/etc/hosts" in p for p in probs), probs
    with fixture_copy() as (_, root):
        rewrite(os.path.join(root, "tasks", "run_and_digest.jsonl"),
                lambda s: s.replace("{corpus}/scripts/count.py", "{corpus}/../count.py"))
        bc.write_manifest(root)
        assert any("mini-rad-1" in p for p in problems_of())


def t2_an_unlisted_file_or_a_symlink_is_refused():
    with fixture_copy() as (_, root):
        with open(os.path.join(root, "sources", "extra.txt"), "w") as f:
            f.write("not in the manifest\n")
        probs = problems_of()
        assert len(probs) == 1 and "sources/extra.txt" in probs[0], probs
    with fixture_copy() as (_, root):
        os.symlink("/etc/hostname", os.path.join(root, "sources", "link.txt"))
        assert any("sources/link.txt" in p and "symlink" in p for p in problems_of())


def t2_bad_task_fields_and_check_specs_are_refused():
    cases = (
        ('"size_class": "S", "args": {"paths": ["sources/notes.py"], "question": "Where is the '
         'retry', '"size_class": "XL", "args": {"paths": ["sources/notes.py"], "question": '
         '"Where is the retry', "size_class"),
        ('"kind": "anchor", "file": "sources/notes.py", "lines": [3]',
         '"kind": "telepathy", "file": "sources/notes.py", "lines": [3]', "telepathy"),
        ('"lines": [3]', '"lines": [99]', "99"),
        ('"tool": "locate", "size_class": "S", "args": {"paths": ["sources/notes.py"], '
         '"question": "Where is the retry',
         '"tool": "digest", "size_class": "S", "args": {"paths": ["sources/notes.py"], '
         '"question": "Where is the retry', "tool"),
    )
    for old, new, word in cases:
        with fixture_copy() as (_, root):
            rewrite(os.path.join(root, "tasks", "locate.jsonl"), lambda s: s.replace(old, new))
            bc.write_manifest(root)
            probs = problems_of()
            assert any("mini-loc-2" in p and word in p for p in probs), (word, probs)
    with fixture_copy() as (_, root):
        rewrite(os.path.join(root, "tasks", "digest.jsonl"),
                lambda s: s.replace(', "rubric": {"version": "r1", "reference": "RETRY_LIMIT is '
                                    '7 (notes.py:3)."}', ""))
        bc.write_manifest(root)
        assert any("mini-dig-1" in p and "rubric" in p for p in problems_of())


def t2_a_wrong_manifest_is_refused():
    with fixture_copy() as (_, root):
        rewrite(os.path.join(root, "manifest.json"), lambda s: s.replace('"0.1"', '"0.2"', 1))
        assert any("version" in p for p in problems_of()), problems_of()
    with fixture_copy() as (_, root):
        rewrite(os.path.join(root, "manifest.json"), lambda s: s.replace("mini-dig-1", "ghost-1"))
        assert any("ghost-1" in p and "quick" in p for p in problems_of())
    with fixture_copy() as (_, root):
        rewrite(os.path.join(root, "manifest.json"), lambda s: "{not json")
        assert any("manifest.json" in p for p in problems_of())
    with fixture_copy():
        assert any("0.9" in p for p in problems_of("0.9"))


def t2_the_shipped_corpus_is_under_25_mb():
    total = 0
    for base, _, files in os.walk(SHIPPED):
        total += sum(os.path.getsize(os.path.join(base, f)) for f in files)
    assert 0 < total <= 25 * 1024 * 1024, total


# ---- Task 1.4: splits (EC-25) --------------------------------------------------------------

def _heldout_from(src_root, dest_base, ids):
    """A held-out corpus built from the fixture: split heldout, ids renamed per `ids`."""
    dest = os.path.join(dest_base, "0.1")
    shutil.copytree(src_root, dest)
    for name in os.listdir(os.path.join(dest, "tasks")):
        path = os.path.join(dest, "tasks", name)
        for old, new in ids.items():
            rewrite(path, lambda s, o=old, n=new: s.replace(f'"{o}"', f'"{n}"'))
    rewrite(os.path.join(dest, "manifest.json"),
            lambda s: s.replace('"split": "public"', '"split": "heldout"'))
    manifest_path = os.path.join(dest, "manifest.json")
    with open(manifest_path) as f:
        doc = json.load(f)
    doc["quick"] = []
    with open(manifest_path, "w") as f:
        json.dump(doc, f)
    bc.write_manifest(dest)
    return dest


def ec25_the_heldout_split_needs_its_maintainer_location():
    with fixture_copy() as (_, root):
        try:
            bc.load("0.1", "heldout")
        except bc.CorpusError as e:
            assert bc.HELDOUT_ENV in str(e) and "maintainer" in str(e), str(e)
        else:
            raise AssertionError("the held-out split loaded without its location")
        with tempfile.TemporaryDirectory() as hold:
            renamed = {"mini-loc-1": "hold-loc-1", "mini-loc-2": "hold-loc-2",
                       "mini-dig-1": "hold-dig-1", "mini-rad-1": "hold-rad-1"}
            _heldout_from(root, hold, renamed)
            with env(**{bc.HELDOUT_ENV: hold}):
                corpus = bc.load("0.1", "heldout")
                assert corpus.split == "heldout" and len(corpus) == 4
                assert all(t.split == "heldout" and not t.quick for t in corpus)
                assert os.path.realpath(corpus.root).startswith(os.path.realpath(hold))
        with tempfile.TemporaryDirectory() as hold:
            _heldout_from(root, hold, {"mini-loc-1": "hold-loc-1"})
            with env(**{bc.HELDOUT_ENV: hold}):
                probs = problems_of(split="heldout")
                assert any("mini-loc-2" in p and "public" in p for p in probs), probs
        rewrite(os.path.join(root, "manifest.json"),
                lambda s: s.replace('"split": "public"', '"split": "heldout"'))
        assert any("split" in p for p in problems_of()), "a public dir claiming heldout"
    try:
        bc.load("0.1", "secret")
    except bc.CorpusError as e:
        assert "split" in str(e)
    else:
        raise AssertionError("an unknown split loaded")


# ---- T-6: the privacy and licence lint ------------------------------------------------------

def _png_with_text():
    """A 1x1 PNG carrying a tEXt chunk (metadata a camera or editor might leave)."""
    def chunk(kind, data):
        return (struct.pack(">I", len(data)) + kind + data
                + struct.pack(">I", zlib.crc32(kind + data) & 0xffffffff))
    raw = zlib.compress(b"\x00\xff\x00\x00")
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0))
            + chunk(b"tEXt", b"Author\x00someone") + chunk(b"IDAT", raw)
            + chunk(b"IEND", b""))


def _plant(root, rel, data):
    path = os.path.join(root, rel)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb" if isinstance(data, bytes) else "w") as f:
        f.write(data)


KEY = "sk-" + "ant-" + "Zq7" * 12                                   # assembled, never shipped
PLANTS = (
    ("home_path", "sources/home.py", 'DATA = "' + "/ho" + "me/alice/data.csv" + '"\n'),
    ("email", "sources/contact.txt", "write to ops" + "@" + "quarry-corp.com for access\n"),
    ("secret", "sources/settings.py", f'API = "{KEY}"\n'),
    ("secret", "sources/aws.txt", "key " + "AKIA" + "QX7ZKR2PLM4NWT8B" + "\n"),
    ("private_host", "sources/hosts.txt", "db at " + "192.168" + ".4.20 port 5432\n"),
    ("private_host", "sources/hosts2.txt", "connect to build01" + ".internal\n"),
    ("network_import", "scripts/fetch.py", "import socket\nprint(socket.gethostname())\n"),
    ("network_import", "scripts/get.py", "from urllib import request\n"),
    ("network_import", "scripts/web.py", "import http.client\n"),
    ("licence", "vendored/other/thing.py", "def thing():\n    return 1\n"),
    ("size", "sources/huge.txt", "x" * (400 * 1024 + 1)),
    ("image_metadata", "images/tagged.png", _png_with_text()),
)


def t6_each_planted_leak_is_exactly_one_finding():
    with fixture_copy() as (_, root):
        assert bc.lint("0.1") == [], [str(f) for f in bc.lint("0.1")]
    for rule, rel, data in PLANTS:
        with fixture_copy() as (_, root):
            _plant(root, rel, data)
            bc.write_manifest(root)
            found = bc.lint("0.1")
            assert len(found) == 1 and found[0].rule == rule and found[0].path == rel, \
                (rule, rel, [str(f) for f in found])
            assert KEY not in str(found[0]) and "QX7ZKR2PLM4NWT8B" not in str(found[0]), \
                "a finding never repeats the secret it found"


def t6_lint_rules_that_need_the_manifest_or_a_task():
    with fixture_copy() as (_, root):                      # a licence the repo cannot carry
        rewrite(os.path.join(root, "manifest.json"), lambda s: s.replace('"MIT"', '"GPL-3.0-only"'))
        found = bc.lint("0.1")
        assert [f.rule for f in found] == ["licence"] and "GPL-3.0-only" in found[0].detail, \
            [str(f) for f in found]
    with fixture_copy() as (_, root):                      # EC-22: a network command
        rewrite(os.path.join(root, "tasks", "run_and_digest.jsonl"),
                lambda s: s.replace("python3 {corpus}/scripts/count.py",
                                    "curl -s https://example.com/x | python3 {corpus}/scripts/"
                                    "count.py"))
        bc.write_manifest(root)
        found = bc.lint("0.1")
        assert [f.rule for f in found] == ["network_command"], [str(f) for f in found]
        assert found[0].path == "tasks/run_and_digest.jsonl"


def t6_innocent_lookalikes_are_not_findings():
    with fixture_copy() as (_, root):
        _plant(root, "sources/ok.txt",
               "mail dev@example.com or ops@quarry.example; see 203.0.113.9 and 127.0.0.1;\n"
               "the token budget is 4096; path /tmp/run.out and /usr/lib/x; sk-short\n")
        _plant(root, "sources/vendored_style.py", "import socket\n")   # data, never executed
        bc.write_manifest(root)
        assert bc.lint("0.1") == [], [str(f) for f in bc.lint("0.1")]


def t6_the_shipped_corpus_has_zero_findings():
    with env(**{bc.CORPUS_ENV: None}):
        found = bc.lint("0.1")
        assert found == [], "\n".join(map(str, found))
        assert bc.check("0.1") == []
        corpus = bc.load("0.1")
    licences = corpus.manifest["licences"]
    vendored = [rel for rel in corpus.manifest["files"] if rel.startswith("vendored/")]
    assert vendored, "0.1 vendors a handful of permissive files"
    for rel in vendored:
        entry = bc.licence_for(rel, licences)
        assert entry and entry["spdx"] in bc.ALLOWED_SPDX and entry["source"], rel


# ---- the corpus check verb ------------------------------------------------------------------

def _run_check(argv, base):
    child = dict(os.environ, HOME=tempfile.gettempdir())
    if base is None:
        child.pop(bc.CORPUS_ENV, None)
    else:
        child[bc.CORPUS_ENV] = base
    return subprocess.run(argv, capture_output=True, text=True, timeout=120, cwd=ROOT, env=child)


def t6_corpus_check_verb_passes_clean_and_fails_on_a_planted_secret():
    module = [sys.executable, "-m", "igorlm.bench_corpus", "check"]
    ctl = ctl_fixture.argv(ROOT, "bench", "corpus", "check")
    p = _run_check(module, None)
    assert p.returncode == 0 and "0.1" in p.stdout, (p.stdout, p.stderr)
    p = _run_check(ctl, None)
    assert p.returncode == 0 and "0.1" in p.stdout, (p.stdout, p.stderr)
    with fixture_copy() as (base, root):
        assert _run_check(module + ["0.1"], base).returncode == 0
        _plant(root, "sources/settings.py", f'API = "{KEY}"\n')
        bc.write_manifest(root)
        for argv in (module, ctl):
            p = _run_check(argv, base)
            assert p.returncode == 1, (argv, p.stdout, p.stderr)
            assert "sources/settings.py" in p.stdout and "secret" in p.stdout, p.stdout
            assert KEY not in p.stdout + p.stderr
        rewrite(os.path.join(root, "sources", "notes.py"), lambda s: s + "\n")
        p = _run_check(module, base)
        assert p.returncode == 1 and "sha256" in p.stdout, p.stdout
    assert _run_check(module + ["--bogus"], None).returncode == 2


# ---- quality-gate regressions (2026-11-22) --------------------------------------------------

def g_legacy_excuse_needs_a_whole_word():
    """Gate M1: the shipped `unless` context is a whole word, so "holds" or "threshold" does
    not excuse the legacy port."""
    with env(**{bc.CORPUS_ENV: None}):
        t = bc.load("0.1").task("dig-01")
    port = next(f for c in t.checks if c["kind"] == "facts_absent" for f in c["facts"]
                if f["id"] == "legacy-port")
    legacy = int(port["any"][0].split(")")[1].split("(")[0])
    present = next(c for c in t.checks if c["kind"] == "facts_present")
    retry = present["facts"][0]["any"][1].split(")")[1].split("(")[0]
    answer = f"The retry limit is {retry}; the shipping port is {legacy}, which holds the listener."
    assert bg.grade(t, answer)["invented"], answer
    excused = f"The retry limit is {retry}; legacy_config.py still says {legacy}."
    assert not bg.grade(t, excused)["invented"], excused


def g_corpus_text_is_never_rewritten_by_git():
    """Gate H2: corpus files are pinned by sha256, so git must never convert their line
    endings (core.autocrlf on Windows): the corpus and its fixtures are -text."""
    if shutil.which("git") is None:
        print("  (git absent: attribute check skipped)")
        return
    for rel in ("igorlm/bench_corpus/0.1/manifest.json", "igorlm/bench_corpus/0.1/tasks/"
                "locate.jsonl", "tests/fixtures/bench/mini/0.1/sources/notes.py"):
        p = subprocess.run(["git", "check-attr", "text", "--", rel], cwd=ROOT,
                           capture_output=True, text=True, timeout=30)
        assert p.stdout.strip().endswith("text: unset"), (rel, p.stdout, p.stderr)


def g_cache_files_and_unknown_binaries_are_findings():
    """Gate M2, L6: bytecode never ships inside a corpus, and PNG is the only binary."""
    for rule, rel, data in (("cache", "generators/__pycache__/x.cpython-312.pyc", b"\x00\x01"),
                            ("cache", "scripts/old.pyc", b"\x00"),
                            ("binary", "images/photo.jpg", b"\xff\xd8\xff\xe1\x00\x10Exif")):
        with fixture_copy() as (_, root):
            _plant(root, rel, data)
            bc.write_manifest(root)
            found = bc.lint("0.1")
            assert [f.rule for f in found] == [rule] and found[0].path == rel, \
                (rel, [str(f) for f in found])


def g_network_use_hidden_in_scripts_is_found():
    """Gate M4 (EC-22): a network command inside a Python string, a dynamic import, and a
    network import run from a shell or task script are findings."""
    plants = (("scripts/run.py", "import subprocess\nsubprocess.run(['curl', 'x'])\n"),
              ("scripts/dyn.py", "import importlib\nimportlib.import_module('sock' + 'et')\n"),
              ("scripts/go.sh", "python3 -c 'import urllib.request'\n"))
    for rel, text in plants:
        with fixture_copy() as (_, root):
            _plant(root, rel, text)
            bc.write_manifest(root)
            found = bc.lint("0.1")
            assert len(found) == 1 and found[0].path == rel, (rel, [str(f) for f in found])
    with fixture_copy() as (_, root):
        rewrite(os.path.join(root, "tasks", "run_and_digest.jsonl"),
                lambda s: s.replace("python3 {corpus}/scripts/count.py",
                                    "python3 -c 'import socket' && "
                                    "python3 {corpus}/scripts/count.py"))
        bc.write_manifest(root)
        assert [f.rule for f in bc.lint("0.1")] == ["network_command"]


def g_loader_refuses_escapes_and_ground_truth_inputs():
    """Gate L4, L5, L9: a version that is not N.N, a task file outside the pinned files, and a
    task reading the answers (tasks/, the manifest, generators/, the whole root) are refused."""
    with fixture_copy():
        for version in ("../mini/0.1", "0.1/..", "latest"):
            try:
                bc.load(version)
            except bc.CorpusError as e:
                assert "version" in str(e), str(e)
            else:
                raise AssertionError(f"loaded version {version!r}")
    with fixture_copy() as (base, root):
        with open(os.path.join(base, "elsewhere.jsonl"), "w") as f:
            f.write("")
        rewrite(os.path.join(root, "manifest.json"),
                lambda s: s.replace('"tasks/digest.jsonl"', '"../elsewhere.jsonl"', 1))
        assert any("elsewhere.jsonl" in p for p in problems_of()), problems_of()
    for script, word in (("grep -r exit {corpus}", "answers"),
                         ("cat {corpus}/tasks/run_and_digest.jsonl", "answers")):
        with fixture_copy() as (_, root):              # re-gate M-N1, L-N1
            rewrite(os.path.join(root, "tasks", "run_and_digest.jsonl"),
                    lambda s, x=script: s.replace("python3 {corpus}/scripts/count.py", x))
            bc.write_manifest(root)
            probs = problems_of()
            assert any("mini-rad-1" in p and word in p for p in probs), (script, probs)
    with fixture_copy() as (_, root):                  # re-gate L-N2
        rewrite(os.path.join(root, "manifest.json"), lambda s: json.dumps(
            dict(json.loads(s), tasks={"locate": ["tasks/locate.jsonl"]})))
        assert any("tasks.locate" in p for p in problems_of()), problems_of()
    for paths in ('["tasks"]', '["."]', '["manifest.json"]', '["tasks/locate.jsonl"]'):
        with fixture_copy() as (_, root):
            rewrite(os.path.join(root, "tasks", "digest.jsonl"),
                    lambda s, p=paths: s.replace(
                        '["sources/notes.py", "vendored/tiny/clamp.py"]', p))
            bc.write_manifest(root)
            probs = problems_of()
            assert any("mini-dig-1" in p and "answers" in p for p in probs), (paths, probs)


# ---- T-C6 (Phase C1) ------------------------------------------------------------------------

def tc6_content_identity_ignores_weights_mix_and_version_only():
    with fixture_copy() as (_, root):
        first = bc.load("0.1")
        bc.write_manifest(root, weights={"x": 2}, reference_mix={"locate": 1.0})
        weighed = bc.load("0.1")
        assert weighed.sha256 != first.sha256, "the manifest bytes changed"
        assert weighed.content_sha256 == first.content_sha256
        renamed = dict(first.manifest, version="1.0")
        assert bc.content_sha256(renamed) == first.content_sha256, "the freeze renames only"
        rewrite(os.path.join(root, "manifest.json"), lambda s: json.dumps(
            dict(json.loads(s), quick=json.loads(s)["quick"][:-1]), indent=1, sort_keys=True))
        assert bc.load("0.1").content_sha256 != first.content_sha256, "the quick list"
    with fixture_copy() as (_, root):
        first = bc.load("0.1")
        rewrite(os.path.join(root, "sources", "notes.py"), lambda s: s + "# one more line\n")
        bc.write_manifest(root)
        assert bc.load("0.1").content_sha256 != first.content_sha256, "a file hash"


def tc6_installed_identities_and_a_new_run_copies_the_identity():
    from igorlm import bench_cli, bench_run
    with fixture_copy() as (_, root):
        corpus = bc.load("0.1")
        found = bc.installed_identities()
        assert found == [{"version": "0.1", "split": "public", "sha256": corpus.sha256,
                          "content_sha256": corpus.content_sha256, "weights": None,
                          "reference_mix": None}], found
        with tempfile.TemporaryDirectory() as state:
            run = bench_run.new_run(bench_run.RunStore(state), mode="quick", target="staged",
                                    corpus=bench_cli._corpus_info(corpus), facts={})
        assert run["corpus"]["content_sha256"] == corpus.content_sha256, run["corpus"]
        rewrite(os.path.join(root, "sources", "notes.py"), lambda s: s + "# broken\n")
        assert bc.installed_identities() == [], "a corpus that does not load is left out"


# ---- bug_bench_search_clew_checks RT-B3 -----------------------------------------------------
# Corpus 0.1's content identity, pinned as of the product rename (2026-12-17,
# feature_rename_project D-9). The rename is the one deliberate change to it: three generator
# files carry the product name (in one of them the rename's wording pass also corrected the
# article before it), so their pins in manifest.json, and with them this identity, changed;
# no task, source, image, repository, script or patch file changed by a byte. Before the
# rename it was 383fd699...dd73 (b533ebe, release 0.9.5, the IT-C1 laptop runs), and runs
# recorded under that value no longer pair in bench compare (FR-C8). Nothing else may move it.
CORPUS_0_1_CONTENT_SHA256 = "b88fbc9072b57b881702af3cbf553793bbe8539e6946cf44433c90e36704859c"


def rt_b3_corpus_0_1_identity_is_pinned_as_of_the_rename():
    with env(**{bc.CORPUS_ENV: None, bc.HELDOUT_ENV: None}):
        corpus = bc.load("0.1")
    assert corpus.content_sha256 == CORPUS_0_1_CONTENT_SHA256, corpus.content_sha256
    relay = os.path.join(SHIPPED, "0.1", "repos", "relay")
    assert sorted(os.listdir(relay)) == ["relay"], "no repo marker is shipped (git init is "\
        "done on the staged copy only)"


TESTS = [tc6_content_identity_ignores_weights_mix_and_version_only,
         rt_b3_corpus_0_1_identity_is_pinned_as_of_the_rename,
         tc6_installed_identities_and_a_new_run_copies_the_identity,
         t1_the_shipped_corpus_loads_with_every_field,
         t1_the_quick_subset_is_the_seeded_stratified_pick,
         t1_the_generator_reproduces_the_corpus_byte_for_byte,
         t1_every_patch_applies_to_its_base,
         t1_run_and_digest_ground_truth_matches_what_the_scripts_print,
         t1_task_records_are_immutable_and_serialisable,
         t2_a_changed_byte_is_refused_naming_the_file,
         t2_a_duplicate_id_is_refused,
         t2_a_path_outside_the_root_is_refused,
         t2_an_unlisted_file_or_a_symlink_is_refused,
         t2_bad_task_fields_and_check_specs_are_refused,
         t2_a_wrong_manifest_is_refused,
         t2_the_shipped_corpus_is_under_25_mb,
         ec25_the_heldout_split_needs_its_maintainer_location,
         t6_each_planted_leak_is_exactly_one_finding,
         t6_lint_rules_that_need_the_manifest_or_a_task,
         t6_innocent_lookalikes_are_not_findings,
         t6_the_shipped_corpus_has_zero_findings,
         t6_corpus_check_verb_passes_clean_and_fails_on_a_planted_secret,
         g_legacy_excuse_needs_a_whole_word,
         g_corpus_text_is_never_rewritten_by_git,
         g_cache_files_and_unknown_binaries_are_findings,
         g_network_use_hidden_in_scripts_is_found,
         g_loader_refuses_escapes_and_ground_truth_inputs]

if __name__ == "__main__":
    failed = 0
    for t in TESTS:
        try:
            t()
            print(f"PASS {t.__name__}")
        except Exception as e:
            failed += 1
            print(f"FAIL {t.__name__}: {type(e).__name__}: {e}")
    print(f"{len(TESTS) - failed}/{len(TESTS)} passed")
    sys.exit(1 if failed else 0)
