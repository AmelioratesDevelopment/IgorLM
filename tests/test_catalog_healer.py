#!/usr/bin/env python3
"""feature_lmstudio_model_catalog Phase 3, slice 3b: the healer's catalog load (Task 3.4), the
one catalog identity ("Catalog identity and instance view") and the catalog-only stack-failure
branch, on the REAL igorlm/server.py.

Covers T-26 (_load_spec's argv and refusals, resolved through the real _autoload_engine() over a
staged models.json, the `ps`/`ls` rows passed in directly), T-32 (the healer path through the
real, unchanged _load_chat -> _chat_load_with_recovery -> the changed _chat_load_once, on TM-2's
fake `lms`), T-40 (_is_stack_failure over real HTTPError/URLError objects), T-41 (the unchanged
_chat_model_loaded() agrees with catalog.instance_view() on every fixture row set), T-42 (one
identity: _catalog_identity()'s behaviour and the source rule), EC-16, EC-17, EC-18, EC-22,
EC-24, EC-28 and EC-32 (the healer halves), and the K/V merge at load time (T-47's wiring).
bug_mmproj_beside_chat_entry RT-02's load half: the real install job's projector verdict and
_catalog_load_spec agree on the approved 172K entry (no stand-in: the files are on disk and the
hash cache proves them, so the job never reaches LM Studio).

The plan files these under tests/test_daemon_selection.py; they are a suite of their own here
because they stage a catalog, a temp LM Studio home and a hash cache that the selection suite
does not, and its staging stays untouched.

HERMETIC: `balancer_stage.stage()` points HOME (so the state directory: the hash cache, the
GPU-placement lock, the K/V backup), IGORLM_BACKENDS, IGORLM_MODELS_FILE and the mode file
into a throwaway directory before anything is imported. IGORLM_LMS and IGORLM_NVIDIA_SMI name
missing files except where TM-2's fake `lms` is installed as server.LMS_BIN, IGORLM_LMSTUDIO
names a closed port except where TM-1's stand-in answers /v1/models, IGORLM_LMSTUDIO_HOME is a
temp LM Studio home (sparse model files of the pinned size; LM Studio's per-model defaults file
is written there, never in ~/.lmstudio), and the balancer address is a closed port. No real
`lms`, LM Studio, balancer or service is touched; nothing is started or stopped.

MOCKING (RULE 5): only the plan's two approved stand-ins (tests/catalog_fakes.py):
  - TM-2 (APPROVED 2026-11-14; re-scoped to the healer and option (a) approved 2026-11-16,
    "Both"): the fake `lms` executable. T-32 uses option (a), `ps` answered per call by call
    order and a `load` that blocks until the test releases it; T-41 uses one static `ps`.
  - TM-1's stand-in (APPROVED; its GET /v1/models route approved 2026-11-16, "Approve")
    answers the `lms` wake gate's probe, so IGORLM_LMS_WAKE_GATE stays on (FR-A3).
T-26, T-40 and T-42 use no stand-in: rows and HTTP errors are plain data.

Run: .venv/bin/python tests/test_catalog_healer.py (from the repo root)
"""
import ast
import atexit
import contextlib
import copy
import io
import json
import os
import socket
import shutil
import sys
import tempfile
import threading
import time
import urllib.error

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))
import balancer_stage as st  # noqa: E402
import sparse_file  # noqa: E402
from catalog_fakes import FakeLMStudio, fake_lms  # noqa: E402  TM-1 and TM-2 (approved)
from catalog_fakes import tree as _tree  # noqa: E402  RT-08's snapshot (not a stand-in)

FILES = st.stage("igorlm-cat3b-healer-")
os.environ["USERPROFILE"] = os.environ["HOME"]     # what "~" means on Windows: the staged home
LOCAL_URL = st.closed_url()
FILES.write_toml(st.toml_engine("local", LOCAL_URL, "box-test-local", budget=65536))
_NOWHERE = os.path.join(tempfile.gettempdir(), "no-such-dir-igorlm-cat3b-test")
_LMS_HOME = tempfile.mkdtemp(prefix="igorlm-cat3b-lms-home-")
atexit.register(shutil.rmtree, _LMS_HOME, True)     # it holds the placeholder model files
CLOSED_LMSTUDIO = st.closed_url() + "/v1"
os.environ.update({
    "IGORLM_LMS": os.path.join(_NOWHERE, "lms"),
    "IGORLM_NVIDIA_SMI": os.path.join(_NOWHERE, "nvidia-smi"),
    "IGORLM_LMSTUDIO": CLOSED_LMSTUDIO,
    "IGORLM_BALANCER": st.closed_url() + "/v1",          # T-39: never the user's balancer
    "IGORLM_VISION_PORT": st.closed_url().rsplit(":", 1)[1],
    "IGORLM_DAEMON_PORT": st.closed_url().rsplit(":", 1)[1],
    "IGORLM_LMSTUDIO_HOME": _LMS_HOME,
    "IGORLM_BALANCER_UNIT": "igorlm-test-no-such-unit.service",
    "IGORLM_AUTORESOLVE": "0",
    "IGORLM_EVIDENCE_HOLDOUT": "0",
})
for _k in ("IGORLM_CHAT_MODEL", "IGORLM_CHAT_CTX", "IGORLM_CHAT_PARALLEL",
           "IGORLM_LMS_WAKE_GATE", "IGORLM_CATALOG_FILE", "IGORLM_CATALOG_CANDIDATES"):
    os.environ.pop(_k, None)
from igorlm import briefing_log  # noqa: E402
from igorlm import catalog  # noqa: E402
from igorlm import lmstudio_locate  # noqa: E402
from igorlm import server  # noqa: E402
from igorlm import vram_tiers  # noqa: E402

SERVER_PY = os.path.join(ROOT, "igorlm", "server.py")
CHAT_ID = "qwen3.6-35b-a3b-ud-iq3xxs-172k"
CHAT_KEY = "qwen3.6-35b-a3b"
OTHER_FILE = "unsloth/Qwen3.6-35B-A3B-GGUF/Qwen3.6-35B-A3B-Q8_0.gguf"
PEER = "a1b2c3d4e5f60718293a4b5c6d7e8f90"
VISION = server.VISION_MODEL
OOM = "error: unable to allocate CUDA0 buffer\n"


# ---- staging ---------------------------------------------------------------------------------
def chat():
    return catalog.entry(CHAT_ID)


def identity():
    """This host's catalog identifier for the chat entry, from the real _catalog_identity()
    over the real hostname function (never typed in, never patched)."""
    got = server._catalog_identity(entry_id=CHAT_ID)
    assert got is not None and got[0]["id"] == CHAT_ID, got
    return got[1]


def models_dir():
    return os.path.join(_LMS_HOME, "models")


def chat_path():
    return os.path.join(models_dir(), *chat()["files"][0]["path"].split("/"))


def cache_file():
    return os.path.join(briefing_log.state_dir(), catalog.HASH_CACHE_FILE)


def kv_file():
    return os.path.join(_LMS_HOME, *catalog.MODEL_DEFAULT_CONFIG_DIR.split("/"),
                        *chat()["files"][0]["path"].split("/")) + ".json"


@contextlib.contextmanager
def verified():
    """The chat entry's pinned file as a sparse file of its size in the temp models folder,
    and the hash-cache row the install job would have written. Removed afterwards (and the
    per-model defaults file and its backup, so each test starts clean)."""
    path = chat_path()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    sparse_file.make(path, chat()["files"][0]["size"])    # stores nothing on either system
    s = os.stat(path)
    os.makedirs(os.path.dirname(cache_file()), exist_ok=True)
    with open(cache_file(), "w") as f:
        json.dump({"schema": 1, "files": {path: {
            "size": s.st_size, "mtime_ns": s.st_mtime_ns, "sha256": chat()["files"][0]["sha256"],
            "verified_at": "2026-11-22T00:00:00Z"}}}, f)
    backup = os.path.join(briefing_log.state_dir(), catalog.BACKUP_DIR)
    try:
        yield path
    finally:
        for p in (path, cache_file(), kv_file()):
            with contextlib.suppress(FileNotFoundError):
                os.unlink(p)
        import shutil
        shutil.rmtree(backup, True)


def autoload_entry(model, name="cat"):
    return {"name": name, "model": model, "url": LOCAL_URL, "enabled": True, "parallel": 1,
            "context_budget": 172032, "autoload": True, "location": "local"}


@contextlib.contextmanager
def saved_autoload(model, vision="off"):
    """A saved models.json whose enabled autoload entry is `model` at this host's URL."""
    FILES.write_models({"schema": 1, "version": 1, "connection": {}, "spread": "fill-first",
                        "vision": vision, "entries": [autoload_entry(model)]})
    try:
        yield
    finally:
        FILES.remove_models()


@contextlib.contextmanager
def env(**changes):
    saved = {k: os.environ.get(k) for k in changes}
    for k, v in changes.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v
    try:
        yield
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


@contextlib.contextmanager
def server_attrs(**changes):
    """Set server.py's configuration constants (LMS_BIN, LMSTUDIO, VRAM_RELEASE_S) for the
    block: configuration, as the selection suite's own `stubbed` does for LMS_BIN."""
    old = {k: getattr(server, k) for k in changes}
    for k, v in changes.items():
        setattr(server, k, v)
    try:
        yield
    finally:
        for k, v in old.items():
            setattr(server, k, v)


def ps_row(identifier, model_key=CHAT_KEY, path=None, device=None, status="idle", kind="llm"):
    """A RAW `lms ps --json` row (the fields instance_view and the healer read)."""
    path = chat()["files"][0]["path"] if path is None else path
    return {"type": kind, "identifier": identifier, "modelKey": model_key,
            "path": f"{PEER}:{path}" if device else path, "deviceIdentifier": device,
            "status": status, "contextLength": 172032, "parallel": 1}


def ls_row(model_key=CHAT_KEY, path=None, device=None):
    return {"type": "llm", "modelKey": model_key, "deviceIdentifier": device,
            "path": chat()["files"][0]["path"] if path is None else path}


def rows_of(ps=(), ls=None):
    """_load_spec's `rows` port over plain data: cmd -> rows (None = the read failed)."""
    answers = {"ps": ps if ps is None else list(ps),
               "ls": [ls_row()] if ls is None else ls}
    return lambda cmd: answers[cmd]


def never(cmd):
    raise AssertionError(f"lms {cmd} must not be read for a non-catalog identifier")


def plain_argv(model, ctx, par):
    """Today's non-catalog argv (server.py before this phase), byte for byte."""
    return ["load", model, "--yes", "--context-length", str(ctx), "--parallel", str(par)]


def engine():
    e = server._autoload_engine()
    assert e is not None, "a staged autoload entry"
    return e


# ---- T-42: one identity ----------------------------------------------------------------------
def t42_catalog_identity_forward_reverse_and_the_none_cases():
    e, ident = server._catalog_identity(entry_id=CHAT_ID)
    assert ident == catalog.identifier_for(e, lmstudio_locate.hostname()), ident
    assert server._catalog_identity(ident) == (e, ident)
    for other in ("box-test-local", CHAT_KEY, "nohost-zz9-" + CHAT_KEY,
                  catalog.identifier_for(e, lmstudio_locate.hostname() + "x")):
        assert server._catalog_identity(other) is None, other
    vision = next(x for x in catalog.load()[0] if x["role"] == "vision")
    with env(IGORLM_CATALOG_CANDIDATES="on"):
        v_ident = server._catalog_identity(entry_id=vision["id"])[1]
        assert server._catalog_identity(v_ident) is None, "a vision entry is never a chat one"
    with tempfile.TemporaryDirectory() as d:
        doc = json.load(open(catalog.CATALOG_FILE))
        cand = copy.deepcopy(doc["entries"][0])
        cand.update(id="cand-chat", status="candidate", model_key="cand-key")
        cand["files"][0]["path"] = "x/Cand/cand.gguf"
        doc["entries"].append(cand)
        path = os.path.join(d, "cat.json")
        with open(path, "w") as f:
            json.dump(doc, f)
        c_ident = catalog.identifier_for(cand, lmstudio_locate.hostname())
        with env(IGORLM_CATALOG_FILE=path, IGORLM_CATALOG_CANDIDATES="off"):
            assert server._catalog_identity(c_ident) is None, "a hidden candidate"
            assert server._catalog_identity(entry_id="cand-chat") is None
        with env(IGORLM_CATALOG_FILE=path, IGORLM_CATALOG_CANDIDATES="on"):
            assert server._catalog_identity(c_ident)[0]["id"] == "cand-chat"
        with open(path, "w") as f:
            f.write("{not json")
        with env(IGORLM_CATALOG_FILE=path):
            assert server._catalog_identity(ident) is None, "an invalid catalog"
            assert server._catalog_identity(entry_id=CHAT_ID) is None


def t42_the_shared_identifier_names_the_approved_entry_in_any_order():
    """feature_igorlm_bench OD-C4 (a): the shipped 64K candidate shares the approved entry's
    file and model key, so one identifier. The REAL _catalog_identity() names the approved
    entry for it in either catalog order, with candidates on or off, and gives the candidate
    by entry id only while candidates are on (the bench session's _bench_entry)."""
    ctx_id = "qwen3.6-35b-a3b-ud-iq3xxs-64k"
    with open(catalog.CATALOG_FILE) as f:
        doc = json.load(f)
    host = lmstudio_locate.hostname()
    with tempfile.TemporaryDirectory() as d:
        for order in (doc["entries"], list(reversed(doc["entries"]))):
            path = os.path.join(d, "cat.json")
            with open(path, "w") as f:
                json.dump(dict(doc, entries=order), f)
            ident = catalog.identifier_for(next(e for e in order if e["id"] == ctx_id), host)
            for knob in ("off", "on"):
                with env(IGORLM_CATALOG_FILE=path, IGORLM_CATALOG_CANDIDATES=knob):
                    found = server._catalog_identity(ident)
                    assert found[0]["id"] == CHAT_ID, (knob, [e["id"] for e in order])
                    by_id = server._catalog_identity(entry_id=ctx_id)
                    if knob == "off":
                        assert by_id is None, "a hidden candidate"
                    else:
                        assert by_id == (by_id[0], ident) and by_id[0]["id"] == ctx_id, by_id


def _future_catalog_doc() -> dict:
    """The shipped catalog after feature_vram_tiers' reviewed edit (user decision 2026-11-25
    (1)): the 64K entry approved with a capped 16 GB pass record, the 172K re-classed to 24 GB+
    by requires.min_vram_mib. Both keep one model key, so one identifier."""
    with open(catalog.CATALOG_FILE) as f:
        doc = json.load(f)
    by_id = {e["id"]: e for e in doc["entries"]}
    ctx, big = by_id["qwen3.6-35b-a3b-ud-iq3xxs-64k"], by_id[CHAT_ID]
    floor16, floor24 = catalog.class_floor_mib(16), catalog.class_floor_mib(24)
    run_cap = dict(vram_tiers.verdict(13900, 16), runs=["run-a", "run-b"])
    ctx.update(status="approved")
    ctx["requires"]["min_vram_mib"] = floor16
    ctx["tested"] = [dict(big["tested"][0], vram_mib=16303, cap=run_cap,
                          evidence="bench run-a, run-b")]
    big["requires"]["min_vram_mib"] = floor24
    return doc


def t42_the_shared_identifier_of_two_approved_classes_follows_this_gpu():
    """feature_vram_tiers decision (1): the REAL _catalog_identity() passes this machine's GPU
    (server._machine_accelerator, the panel's cache) to entry_for_identifier, so the identifier
    the 64K and 172K entries share names the 64K on a 16 GB card and the 172K on a 24 GB one.
    No stand-in: the panel's cache holds a plain accelerator dict, as after an nvidia-smi read,
    and is restored after."""
    doc = _future_catalog_doc()
    assert catalog.validate_doc(doc) == [], catalog.validate_doc(doc)
    panel = server._SETTINGS.panel
    with panel._lock:
        saved = panel._cache.get("accelerator")
    host = lmstudio_locate.hostname()
    ident = catalog.identifier_for(doc["entries"][0], host)
    try:
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "cat.json")
            with open(path, "w") as f:
                json.dump(doc, f)
            for mib, want in ((16303, "qwen3.6-35b-a3b-ud-iq3xxs-64k"), (24576, CHAT_ID)):
                acc = {"kind": "cuda", "vram_mib": mib, "unified_mib": None, "gpu": "test"}
                with panel._lock:
                    panel._cache["accelerator"] = (panel._clock() + 3600, acc)
                with env(IGORLM_CATALOG_FILE=path, IGORLM_CATALOG_CANDIDATES="off"):
                    found = server._catalog_identity(ident)
                assert found and found[0]["id"] == want, (mib, found and found[0]["id"])
    finally:
        with panel._lock:
            if saved is None:
                panel._cache.pop("accelerator", None)
            else:
                panel._cache["accelerator"] = saved


def _calls(tree, name):
    """(enclosing function name, line) of every call of `name` (a bare or attribute call)."""
    out = []

    def walk(node, func):
        for child in ast.iter_child_nodes(node):
            inner = child.name if isinstance(child, (ast.FunctionDef,
                                                     ast.AsyncFunctionDef)) else func
            if isinstance(child, ast.Call):
                f = child.func
                called = f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", None)
                if called == name:
                    out.append((func, child.lineno))
            walk(child, inner)
    walk(tree, None)
    return out


def t42_the_source_rule_one_identity_one_hostname_reader():
    pkg = os.path.join(ROOT, "igorlm")
    for fname in sorted(os.listdir(pkg)):
        if not fname.endswith(".py") or fname == "catalog.py":
            continue
        with open(os.path.join(pkg, fname), encoding="utf-8") as f:
            text = f.read()
        tree = ast.parse(text)
        for name in ("identifier_for", "entry_for_identifier"):
            for func, line in _calls(tree, name):
                assert fname == "server.py" and func == "_catalog_identity", \
                    f"{fname}:{line} calls {name} outside _catalog_identity"
        if fname != "lmstudio_locate.py":
            for func, line in _calls(tree, "hostname"):
                assert fname == "server.py" and func == "_catalog_identity", \
                    f"{fname}:{line} calls hostname() outside _catalog_identity"
        if fname in ("model_select.py", "catalog_panel.py"):
            for word in ("gethostname", "platform.node", "getfqdn", "hostname()"):
                assert word not in text, f"{fname} reads the hostname ({word})"
    assert _calls(ast.parse(open(SERVER_PY).read()), "hostname"), "the one reader exists"


def t42_hostname_is_the_short_hostname():
    got = lmstudio_locate.hostname()
    assert got == socket.gethostname().split(".")[0] and "." not in got, got


# ---- T-26: _load_spec ------------------------------------------------------------------------
def t26_the_catalog_identifier_gets_the_catalog_plan():
    ident = identity()
    with verified(), saved_autoload(ident):
        e = engine()
        assert e["model"] == ident
        spec = server._load_spec(e["model"], e["ctx"], e["parallel"], rows_of([]))
        want = catalog.load_plan(chat(), ident, catalog.LMS_CAPS, CHAT_KEY)
        assert spec.argv == want.argv and spec.config == want.config, spec
        assert spec.catalog is True and "--local" in spec.argv, spec
        assert "172032" in spec.detail and "catalog" in spec.detail, spec.detail
        # Two variants on disk: the row's own key@quant (P3-1), with --local.
        two = [ls_row(CHAT_KEY + "@q8_0", OTHER_FILE), ls_row(CHAT_KEY + "@iq3_xxs")]
        spec = server._load_spec(ident, 65536, 4, rows_of([], two))
        assert spec.argv[:2] == ["load", CHAT_KEY + "@iq3_xxs"] and "--local" in spec.argv
        assert spec.argv[spec.argv.index("--context-length") + 1] == "172032", spec.argv
        assert spec.argv[spec.argv.index("--parallel") + 1] == "1", "the pins, not the caller"
        # IGORLM_CHAT_CTX/_PARALLEL do not override a catalog plan, and the detail says so.
        with env(IGORLM_CHAT_CTX="4096", IGORLM_CHAT_PARALLEL="3"):
            e = engine()
            spec = server._load_spec(e["model"], e["ctx"], e["parallel"], rows_of([]))
        assert spec.argv == want.argv and "IGORLM_CHAT_CTX" in spec.detail, spec


def t26_refusals_name_the_reason_and_carry_no_argv():
    ident = identity()
    with verified() as path, saved_autoload(ident):
        # lms ps failed: unknown, refused (the composite rule).
        spec = server._load_spec(ident, 172032, 1, rows_of(None))
        assert spec.argv is None and spec.detail == (
            f"lms ps failed, so whether {CHAT_KEY} is already loaded here is unknown; no "
            "catalog load is attempted"), spec
        # EC-16: the bare key resident.
        spec = server._load_spec(ident, 172032, 1, rows_of([ps_row(CHAT_KEY)]))
        assert spec.argv is None and f"already loaded as {CHAT_KEY}" in spec.detail, spec
        # lms ls names no local row for the verified file.
        spec = server._load_spec(ident, 172032, 1, rows_of([], [ls_row(path=OTHER_FILE)]))
        assert spec.argv is None and chat()["files"][0]["path"] in spec.detail, spec
        # EC-32 / D-C19: a projector beside the GGUF, named; never classified as gpu-oom.
        proj = os.path.join(os.path.dirname(path), "mmproj-Qwen3.6-35B-A3B-F16.gguf")
        open(proj, "wb").close()
        try:
            spec = server._load_spec(ident, 172032, 1, rows_of([]))
            assert spec.argv is None and "mmproj-Qwen3.6-35B-A3B-F16.gguf" in spec.detail, spec
            assert server._classify_load_failure(spec.detail) == "other"
        finally:
            os.unlink(proj)
        # EC-24: the hash cache no longer proves the file (touched): refused, never hashed.
        os.utime(path, ns=(1, 1))
        spec = server._load_spec(ident, 172032, 1, rows_of([]))
        assert spec.argv is None and chat()["files"][0]["path"] in spec.detail, spec
        assert "Install it again in Settings → Model catalog to verify" in spec.detail, spec
        for text in (spec.detail,):
            assert len(text) < 300, "the whole refusal survives the recovery's 300-char cut"


def rt_02_the_install_verdict_and_the_one_catalog_load_agree():
    """bug_mmproj_beside_chat_entry RT-02's load half, on the approved 172K entry (OD-2: it is
    treated as affected; its repo carries mmproj-F32.gguf, 1,786,305,248 B): the folder a
    download leaves (the verified GGUF plus that projector). The real install job's verdict
    (a real Runner over the hash cache, nothing hashed) and server._catalog_load_spec agree:
    the job records exactly the reason the one catalog load refuses with, and that reason
    states the file and its size, never "does not fit". RT-08: nothing moved."""
    from igorlm import catalog_jobs as cj
    ident = identity()
    with verified() as path:
        proj = os.path.join(os.path.dirname(path), "mmproj-F32.gguf")
        sparse_file.make(proj, 1786305248)
        before = _tree(models_dir())
        try:
            runner = cj.Runner(statedir=briefing_log.state_dir, models_dir=models_dir,
                               base_url=lambda: CLOSED_LMSTUDIO.rsplit("/v1", 1)[0],
                               gate=lambda url: catalog.catalog_actions_allowed(True, True, url),
                               poll_s=0.005, enabled=True)
            runner.start(CHAT_ID)
            assert runner.wait(20), "the job did not finish"
            job = runner.job()
            spec = server._catalog_load_spec(chat(), ident, rows_of([]))
            assert job["state"] == cj.VERIFIED, job
            assert spec.argv is None and spec.catalog, spec
            assert job["projector"] == spec.detail, (job, spec)
            assert "mmproj-F32.gguf" in spec.detail and "1.79 GB" in spec.detail, spec
            assert "does not fit" not in spec.detail and len(spec.detail) < 300, spec
            assert _tree(models_dir()) == before, "RT-08: nothing moved"
            runner.dismiss()
        finally:
            os.unlink(proj)
            for name in (cj.JOB_FILE, catalog.SCREENING_FILE):
                with contextlib.suppress(FileNotFoundError):
                    os.unlink(os.path.join(briefing_log.state_dir(), name))


def t26_ordinary_identifiers_keep_todays_argv_byte_for_byte():
    with saved_autoload("box-test-local"):
        e = engine()
        spec = server._load_spec(e["model"], e["ctx"], e["parallel"], never)
        assert spec.argv == plain_argv("box-test-local", 172032, 1), spec
        assert spec.detail == "lms load box-test-local --context-length 172032 --parallel 1"
        assert spec.config is None and spec.catalog is False
        with env(IGORLM_CHAT_MODEL="hand-loaded-model"):
            e = engine()
            assert e["model"] == "hand-loaded-model"
            spec = server._load_spec(e["model"], e["ctx"], e["parallel"], never)
            assert spec.argv == plain_argv("hand-loaded-model", e["ctx"], e["parallel"])
    # An ordinary identifier with a failed ps read: today's argv (ps is never read).
    assert server._load_spec("box-test-local", 8192, 2, never).argv == \
        plain_argv("box-test-local", 8192, 2)
    # EC-28: another host's slug (the home server's srv- identifier) is not ours.
    srv = "srv-" + CHAT_KEY
    if catalog.identifier_for(chat(), lmstudio_locate.hostname()) == srv:
        print("   (this host's short hostname slugs to 'srv': EC-28's case is skipped here)")
    else:
        assert server._load_spec(srv, 172032, 1, never).argv == plain_argv(srv, 172032, 1)


def t26_an_invalid_catalog_keeps_todays_argv_with_a_warning():
    ident = identity()
    with tempfile.TemporaryDirectory() as d:
        bad = os.path.join(d, "bad.json")
        with open(bad, "w") as f:
            f.write('{"schema": 2, "entries": []}')
        with env(IGORLM_CATALOG_FILE=bad):
            spec = server._load_spec(ident, 65536, 1, never)
    assert spec.argv == plain_argv(ident, 65536, 1), spec
    assert "catalog" in spec.detail and "invalid" in spec.detail, spec.detail


# ---- T-40: the catalog-only stack-failure branch ---------------------------------------------
def _http(code, body):
    return urllib.error.HTTPError(LOCAL_URL + "/v1/chat/completions", code, "err", {},
                                  io.BytesIO(body.encode()))


def _not_found(ident):
    return json.dumps({"error": {
        "message": f'Invalid model identifier "{ident}". Please specify a valid downloaded model.',
        "type": "invalid_request_error", "param": "model", "code": "model_not_found"}}, indent=4)


def t40_model_not_found_heals_only_a_catalog_autoload_identifier():
    ident = identity()
    with saved_autoload(ident):
        assert server._is_stack_failure(_http(400, _not_found(ident))) is True
        assert server._is_stack_failure(_http(400, _not_found("someone-else"))) is False
        assert server._is_stack_failure(_http(400, st.MODEL_NOT_FOUND)) is False   # names peer
        assert server._is_stack_failure(
            _http(400, '{"error": {"code": "model_not_found"}}')) is True          # no name
    with saved_autoload("box-test-local"):
        assert server._is_stack_failure(_http(400, _not_found("box-test-local"))) is False
        failed = '{"error":"Failed to load model \\"box-test-local\\". Error: x"}'
        assert server._is_stack_failure(_http(400, failed)) is True
        overflow = ('{"error":"the request exceeds the available context size, try increasing '
                    'it"}')
        assert server._is_stack_failure(_http(400, overflow)) is False
        assert server._is_stack_failure(_http(502, "bad gateway")) is True
        assert server._is_stack_failure(_http(503, "unavailable")) is True
        assert server._is_stack_failure(urllib.error.URLError("refused")) is True
    srv = "srv-" + CHAT_KEY                         # another host's slug: a non-catalog case
    if catalog.identifier_for(chat(), lmstudio_locate.hostname()) != srv:
        with saved_autoload(srv):
            assert server._is_stack_failure(_http(400, _not_found(srv))) is False


# ---- T-41: _chat_model_loaded() agrees with instance_view() (TM-2 static ps, TM-1 gate) ------
def t41_chat_model_loaded_agrees_with_instance_view():
    ident = identity()
    sets = {"none": [], "local idle": [ps_row(ident)],
            "local loading": [ps_row(ident, status="loading")],
            "peer only": [ps_row(ident, device=PEER)],
            "local and peer": [ps_row(ident, device=PEER), ps_row(ident)],
            "bare key only": [ps_row(CHAT_KEY)],
            "non-LLM row": [ps_row(ident, kind="embedding")]}
    lmstudio = FakeLMStudio(os.path.join(_LMS_HOME, "unused"), b"")
    try:
        with saved_autoload(ident), server_attrs(LMSTUDIO=lmstudio.url + "/v1"):
            for label, rows in sets.items():
                with fake_lms({"ps": [rows]}) as lms, server_attrs(LMS_BIN=lms.exe):
                    loaded = server._chat_model_loaded()
                    view = catalog.instance_view(chat(), ident, rows)
                    assert loaded == (view["status"] == "local"), (label, loaded, view)
                    assert lms.argv() and lms.argv()[0][0] == "ps", "the fake really answered"
            with fake_lms({"ps": [None]}) as lms, server_attrs(LMS_BIN=lms.exe):
                assert server._chat_model_loaded() is False
                assert catalog.instance_view(chat(), ident, server._lms_rows("ps"))["status"] \
                    == "unknown"
    finally:
        lmstudio.down()


# ---- T-32: the healer path on TM-2's fake `lms` (option (a)) ---------------------------------
@contextlib.contextmanager
def healer(scenario, ident=None, vision="off"):
    """The staged autoload entry (`ident`, default this host's catalog identifier), the
    verified file, TM-1's /v1/models for the wake gate and TM-2's fake `lms`. The FR-B4
    hold-off and the stack state are reset afterwards."""
    ident = ident or identity()
    lmstudio = FakeLMStudio(os.path.join(_LMS_HOME, "unused"), b"")
    try:
        with verified(), saved_autoload(ident, vision=vision), fake_lms(scenario) as lms, \
                server_attrs(LMS_BIN=lms.exe, LMSTUDIO=lmstudio.url + "/v1", VRAM_RELEASE_S=0):
            yield lms, ident
    finally:
        lmstudio.down()
        server._chat_hold.update(until=0.0, why="")
        server._set_stack_state("unknown", "")


def _run_load_chat():
    out = {}
    t = threading.Thread(target=lambda: out.setdefault("ok", server._load_chat()), daemon=True)
    t.start()
    return t, out


def t32_a_plain_catalog_load_runs_the_plan_with_the_gpu_lock_held():
    ident = identity()
    scenario = {"ps": [[], [], [ps_row(ident)]], "ls": [[ls_row()]],
                "load": [{"rc": 0, "out": "Model loaded.", "block": True}]}
    with healer(scenario, ident) as (lms, _):
        t, out = _run_load_chat()
        assert lms.wait_load_started(), "the load ran"
        with server._gpu_placement(blocking=False) as held:
            assert held is False, "the GPU-placement lock is held during `load`"
        lms.release()
        t.join(60)
        assert out.get("ok") is True, (out, dict(server._stack_state))
        want = catalog.load_plan(chat(), ident, catalog.LMS_CAPS, CHAT_KEY).argv
        assert lms.loads() == [want], lms.loads()
        with open(kv_file()) as f:                        # the K/V pins merged first
            fields = json.load(f)["load"]["fields"]
        assert fields == catalog.load_plan(chat(), ident, {}).config["fields"], fields


def t32_ec17_gpu_oom_then_success_after_unloading_vision_only():
    ident = identity()
    vision_row = ps_row(VISION, model_key=VISION, path="v/V.gguf")
    scenario = {"ps": [[], [vision_row], [vision_row], [], [ps_row(ident)]],
                "ls": [[ls_row()]],
                "load": [{"rc": 1, "out": OOM}, {"rc": 0, "out": "Model loaded."}]}
    with healer(scenario, ident, vision="auto") as (lms, _):
        assert server._load_chat() is True, dict(server._stack_state)
        unloads = [a for a in lms.argv() if a[:1] == ["unload"]]
        assert unloads == [["unload", VISION]], lms.argv()
        assert len(lms.loads()) == 2 and lms.loads()[0] == lms.loads()[1], lms.loads()
        assert server._vision_thread is not None, "vision placement was kicked afterwards"
        server._vision_thread.join(60)


def t32_ec22_gpu_oom_with_a_non_vision_holder_sets_the_hold_off():
    ident = identity()
    holder = ps_row("box-old-model", model_key="old-model", path="o/O.gguf")
    scenario = {"ps": [[], [holder], [holder]], "ls": [[ls_row()]],
                "load": [{"rc": 1, "out": OOM}]}
    with healer(scenario, ident) as (lms, _):
        assert server._load_chat() is False
        state = dict(server._stack_state)
        assert state["state"] == "failed" and state["cause"] == "gpu", state
        assert "box-old-model" in state["detail"] and "no chat load is retried" in \
            state["detail"], state
        assert len(lms.loads()) == 1 and not [a for a in lms.argv() if a[:1] == ["unload"]]


def t32_ec18_the_hold_off_runs_no_load():
    with healer({"ps": [[]], "ls": [[ls_row()]]}) as (lms, _):
        server._chat_hold.update(until=time.monotonic() + 60, why="held by the test")
        assert server._load_chat() is False
        assert "held by the test" in server._stack_state["detail"], dict(server._stack_state)
        assert lms.loads() == [], "no lms load is recorded"


def t32_ec16_a_bare_key_resident_is_refused_before_load():
    ident = identity()
    scenario = {"ps": [[], [ps_row(CHAT_KEY)]], "ls": [[ls_row()]]}
    with healer(scenario, ident) as (lms, _):
        assert server._load_chat() is False
        state = dict(server._stack_state)
        assert state["state"] == "failed" and state["cause"] == "", state
        assert state["detail"].startswith(f"chat load failed (rc={server.CATALOG_REFUSED_RC})")
        assert f"{CHAT_KEY} is already loaded as {CHAT_KEY}" in state["detail"], state
        assert lms.loads() == [] and not os.path.exists(kv_file()), "no load, nothing written"


def t32_rc1_is_a_plain_chat_load_failure():
    ident = identity()
    scenario = {"ps": [[], []], "ls": [[ls_row()]],
                "load": [{"rc": 1, "out": "error: something else went wrong"}]}
    with healer(scenario, ident) as (lms, _):
        assert server._load_chat() is False
        detail = server._stack_state["detail"]
        assert detail.startswith("chat load failed (rc=1)") and "something else" in detail
        assert len(lms.loads()) == 1


def t32_a_failed_kv_merge_refuses_the_load():
    ident = identity()
    with healer({"ps": [[], []], "ls": [[ls_row()]]}, ident) as (lms, _):
        os.makedirs(os.path.dirname(kv_file()), exist_ok=True)
        with open(kv_file(), "w") as f:
            f.write("{not json")
        assert server._load_chat() is False
        assert kv_file() in server._stack_state["detail"] or "K/V" in \
            server._stack_state["detail"], dict(server._stack_state)
        assert lms.loads() == [], "never loaded on a guess"
        with open(kv_file()) as f:
            assert f.read() == "{not json", "the file is untouched"


def t32_non_catalog_loads_are_byte_for_byte_today():
    model = "box-test-local"
    vision_row = ps_row(VISION, model_key=VISION, path="v/V.gguf")
    with healer({"ps": [[], [ps_row(model, model_key=model, path="b/B.gguf")]],
                 "load": [{"rc": 0, "out": "ok"}]}, model) as (lms, _):
        ctx, par = server._chat_load_settings()
        assert server._load_chat() is True, dict(server._stack_state)
        assert lms.loads() == [plain_argv(model, ctx, par)], lms.loads()
        assert [a[0] for a in lms.argv()] == ["ps", "load", "ps"], "no extra lms call"
        assert not os.path.exists(kv_file())
    scenario = {"ps": [[], [vision_row], [ps_row(model, model_key=model, path="b/B.gguf")]],
                "load": [{"rc": 1, "out": OOM}, {"rc": 0, "out": "ok"}]}
    with healer(scenario, model) as (lms, _):
        assert server._load_chat() is True, dict(server._stack_state)
        assert [a for a in lms.argv() if a[:1] == ["unload"]] == [["unload", VISION]]
        assert len(lms.loads()) == 2


# ---- feature_igorlm_bench Phase C2: one catalog load path, the precheck, the heal gate --------
def tc9_the_catalog_load_spec_is_load_plan_and_the_healers_own():
    """T-C9 (NFR-C4): _catalog_load_spec(entry, identifier) is load_plan's argv and config,
    and the healer's _load_spec for that identifier is the same spec (one catalog branch)."""
    ident = identity()
    with verified():
        spec = server._catalog_load_spec(chat(), ident, rows_of([]))
        want = catalog.load_plan(chat(), ident, catalog.LMS_CAPS, CHAT_KEY)
        assert spec.argv == want.argv and spec.config == want.config and spec.catalog, spec
        with saved_autoload(ident):
            e = engine()
            assert server._load_spec(e["model"], e["ctx"], e["parallel"], rows_of([])) == spec
    refused = server._catalog_load_spec(chat(), ident, rows_of([]))
    assert refused.argv is None and refused.catalog, "unverified files: refused, no argv"


def _proc_tree(avail_mib):
    """A /proc-shaped fixture tree holding only a meminfo (a 62,430 MiB host, no swap) with
    `avail_mib` available: the precheck's host-memory facts (bug_bench_host_ram_and_dead_session
    FR-8) are read from it, never from this machine's own /proc."""
    proc = tempfile.mkdtemp(prefix="igorlm-healer-proc-")
    with open(os.path.join(proc, "meminfo"), "w") as f:
        f.write(f"MemTotal: {62430 * 1024} kB\nMemAvailable: {avail_mib * 1024} kB\n")
    return proc


def tc8_the_daemon_precheck_over_the_staged_catalog():
    """T-C8's wiring half: server._bench_precheck() gathers FR-C14's facts (the staged catalog,
    the hash cache, `lms ps` rows as plain data, and a fixture /proc tree's meminfo for the
    host-memory row) and asks bench_session.refusal()."""
    from igorlm import bench_session as bs
    ident = identity()
    roomy, tight = _proc_tree(50000), _proc_tree(4000)
    try:
        verdict, got = server._bench_precheck("no-such-entry", rows=rows_of([]), proc=roomy)
        assert verdict.kind == bs.REFUSE and "not a chat entry" in verdict.reason, verdict
        with saved_autoload(ident):
            verdict, got = server._bench_precheck(CHAT_ID, rows=rows_of([]), proc=roomy)
            assert verdict.kind == bs.REFUSE and "Verify now" in verdict.reason, verdict
            with verified():
                verdict, got = server._bench_precheck(CHAT_ID, rows=rows_of([ps_row(ident)]),
                                                      proc=roomy)
                assert got == ident and verdict.kind == bs.NO_SWAP, verdict    # EC-C7
                small = dict(ps_row(ident), contextLength=8192)
                verdict, _ = server._bench_precheck(CHAT_ID, rows=rows_of([small]), proc=roomy)
                assert verdict.kind == bs.REFUSE and "8192" in verdict.reason, verdict
                hand = ps_row("hand-loaded", model_key="hand")
                verdict, _ = server._bench_precheck(CHAT_ID, rows=rows_of([small, hand]),
                                                    proc=roomy)
                assert verdict.kind == bs.REFUSE and "hand-loaded" in verdict.reason, verdict
                verdict, _ = server._bench_precheck(CHAT_ID, rows=rows_of(None), proc=roomy)
                assert verdict.kind == bs.REFUSE and "lms ps" in verdict.reason, verdict
                verdict, _ = server._bench_precheck(CHAT_ID, rows=rows_of([ps_row(ident)]),
                                                    proc=tight)
                assert verdict.kind == bs.REFUSE and "of host RAM" in verdict.reason, verdict
                verdict, _ = server._bench_precheck(CHAT_ID, rows=rows_of([ps_row(ident)]),
                                                    proc=tight, host_check=False)
                assert verdict.kind == bs.NO_SWAP, f"OD-6: the row skipped: {verdict}"
    finally:
        shutil.rmtree(roomy, ignore_errors=True)
        shutil.rmtree(tight, ignore_errors=True)


def tc7_the_daemon_snapshot_files_cover_fr_c13():
    """T-C7's wiring half: _bench_files() names FR-C13's files (IgorLM's config and state,
    LM Studio's guarded files, the per-model defaults file and its one-time backup) inside the
    throwaway HOME and LM Studio home, and the files a catalog load may write are exactly the
    pin files apply_pin_fields() writes."""
    from igorlm import bench_session as bs
    ident = identity()
    with saved_autoload(ident):
        files, writes = server._bench_files(chat(), ident)
        want = list(catalog.pin_files(_LMS_HOME, catalog.load_plan(
            chat(), ident, catalog.LMS_CAPS).config, briefing_log.state_dir()))
        assert writes == want and writes[0] == kv_file(), (writes, want)
        for label in ("backends.toml", "models.json", "model-overrides.json", "routing mode",
                      "catalog candidates", "lmstudio-hold.json",
                      "LM Studio backend preferences", "LM Studio server config",
                      "LM Studio settings.json"):
            assert label in files, (label, sorted(files))
        assert set(writes) <= set(files.values())
        stage_root = os.path.dirname(FILES.toml)          # HOME and the config live here
        for path in files.values():
            assert os.path.isabs(path) and (path.startswith(stage_root) or
                                            path.startswith(_LMS_HOME)), path
        snap = bs.snapshot(files, [], "cpu")
        assert snap["files"]["lmstudio-hold.json"] is None and snap["instances"] == [], snap


def t_c2_the_session_ports_are_wired_to_the_follower_kick_and_the_shared_runner():
    """The gate's L-c: the daemon's session ports kick the healer through _kick_after_save
    (a follower kick, M1), and the route's service runs sessions in the one job Runner."""
    ports = server._LMSTUDIO_JOBS.ports.session
    assert ports is not None and server._BENCH_SESSIONS._runner is server._LMSTUDIO_JOBS
    seen = []
    old = server._kick_after_save
    server._kick_after_save = lambda: seen.append("follower") or "started"
    try:
        ports.kick()
    finally:
        server._kick_after_save = old
    assert seen == ["follower"], seen


def t_c2_doctor_skips_its_repair_during_a_session():
    from igorlm import lmstudio_jobs
    now = time.time()
    lmstudio_jobs.write_hold(server.LEDGER_DIR, "benchmarking x", "bench", now + 60,
                             extra={"kind": "bench", "entry": "x", "ends_by": now + 99})
    try:
        lines = server._doctor_fix_lines(True)
        assert len(lines) == 1 and "skipped" in lines[0] and "benchmark" in lines[0], lines
        ok, line = server._doctor_chat()
        assert ok and "benchmark session: x" in line, line
    finally:
        lmstudio_jobs.release_hold(server.LEDGER_DIR)
    assert server._doctor_fix_lines(False) == []


def rt_h2_restore_puts_files_back_even_when_lms_ps_cannot_be_read():
    """H2 (FR-C12 step 2): _bench_restore puts the saved files back first, so an unreadable
    `lms ps` (LM Studio quit mid-session) still leaves them as they were, and says why it
    failed; with nothing new loaded it unloads nothing (no `lms` runs) and succeeds."""
    from igorlm import bench_session as bs
    with tempfile.TemporaryDirectory() as d:
        kv = os.path.join(d, "kv.json")
        with open(kv, "w") as f:
            f.write('{"before": true}')
        backup = os.path.join(d, "backup.json")              # absent before the session
        folder = os.path.join(d, "session")
        before = bs.snapshot({}, [ps_row("box-chat")], "cpu")
        session = {"saved": bs.save_files([kv, backup], folder), "folder": folder,
                   "before": before}
        with open(kv, "w") as f:
            f.write('{"merged": true}')
        with open(backup, "w") as f:
            f.write("{}")
        ok, detail = server._bench_restore(session, rows=rows_of(None))
        assert not ok and "lms ps" in detail, detail
        with open(kv) as f:
            assert f.read() == '{"before": true}', "put back although lms ps failed"
        assert not os.path.exists(backup)
        ok, detail = server._bench_restore(session, rows=rows_of([ps_row("box-chat")]))
        assert ok and "unloaded nothing" in detail, detail


def tc12_the_heal_plan_drops_load_chat_only_during_a_bench_session():
    """T-C12 (FR-C15): _heal_plan leaves out load-chat while a bench session holds, and is
    unchanged otherwise (T-17's cases); the wiring reads the hold through _chat_load_applies().
    Edited by reason (feature_shared_lmstudio_keeper Task 3.5, T-K21): a management hold now
    drops load-chat too (no management job loads through the healer while its hold is written:
    a reload job releases its hold before it kicks the healer), so `benching` became `held`."""
    from igorlm import lmstudio_jobs
    full = ("reap", "lmstudio", "load-chat", "balancer", "settle")
    bare = ("reap", "lmstudio", "balancer", "settle")
    auto = {"model": "m"}
    assert server._heal_plan(auto, "saved") == full
    assert server._heal_plan(auto, "default") == full
    assert server._heal_plan(None, "saved") == bare
    assert server._heal_plan(auto, "saved", held=True) == bare
    assert server._heal_plan(None, "default", held=True) == bare
    with saved_autoload(identity()):
        assert server._chat_load_applies()
        now = time.time()
        try:
            lmstudio_jobs.write_hold(server.LEDGER_DIR, "benchmarking x", "bench", now + 60,
                                     extra={"kind": "bench", "entry": "x", "ends_by": now + 99})
            assert not server._chat_load_applies(), "a bench session drops load-chat"
        finally:
            lmstudio_jobs.release_hold(server.LEDGER_DIR)
        assert server._chat_load_applies()


def t_k21_every_hold_kind_drops_load_chat():
    """T-K21 (FR-K15, Task 3.5): while ANY hold is live (a management job's, a bench session's,
    the user's) the healer's call path runs no load-chat step; an expired hold does not count."""
    from igorlm import lmstudio_jobs
    with saved_autoload(identity()):
        now = time.time()
        holds = (("updating LM Studio", "mgmt-1", None),
                 ("benchmarking x", "bench", {"kind": "bench", "entry": "x", "ends_by": now + 99}))
        try:
            for reason, job, extra in holds:
                lmstudio_jobs.write_hold(server.LEDGER_DIR, reason, job, now + 60, extra=extra)
                assert not server._chat_load_applies(), reason
                lmstudio_jobs.release_hold(server.LEDGER_DIR)
                assert server._chat_load_applies(), reason
            lmstudio_jobs.write_user_hold(server.LEDGER_DIR, "gaming", now + 60)  # its own file
            assert not server._chat_load_applies(), "the user's hold"
            lmstudio_jobs.release_user_hold(server.LEDGER_DIR)
            assert server._chat_load_applies()
            lmstudio_jobs.write_hold(server.LEDGER_DIR, "expired", "mgmt-2", now - 1)
            assert server._chat_load_applies(), "an expired hold is no hold"
        finally:
            lmstudio_jobs.release_hold(server.LEDGER_DIR)
            lmstudio_jobs.release_user_hold(server.LEDGER_DIR)


# ---- feature_shared_lmstudio_keeper Phase 2: loading by an identifier that is not a key -------
KEYED_ID = "srv-test-chat"                       # another host's slug: never a catalog identity
BASE_TOML = st.toml_engine("local", LOCAL_URL, "box-test-local", budget=65536)


def keyed_argv(key, ident, ctx, par, gpu="max", local=True):
    """FR-K7's argv (T-K9 fixes the flag order)."""
    return (["load", key, "--identifier", ident] + (["--gpu", gpu] if gpu else [])
            + (["--local"] if local else [])
            + ["--yes", "--context-length", str(ctx), "--parallel", str(par)])


@contextlib.contextmanager
def keyed_autoload(model=KEYED_ID, extra=f'model_key = "{CHAT_KEY}"\ngpu = "max"\n'):
    """backends.toml's [engine.local] serving `model` with `extra` (model_key, gpu) at 172032 /
    parallel 1, and a saved selection whose autoload entry references it."""
    FILES.write_toml(st.toml_engine("local", LOCAL_URL, model, budget=172032, extra=extra))
    FILES.write_models({"schema": 1, "version": 1, "connection": {}, "spread": "fill-first",
                        "vision": "off", "entries": [{"name": "local", "enabled": True,
                                                      "autoload": True, "location": "local"}]})
    try:
        yield
    finally:
        FILES.remove_models()
        FILES.write_toml(BASE_TOML)


def t_k9_a_model_key_engine_loads_the_key_under_its_identifier():
    with keyed_autoload():
        e = engine()
        assert (e["model"], e.get("model_key"), e.get("gpu")) == (KEYED_ID, CHAT_KEY, "max"), e
        spec = server._load_spec(e["model"], e["ctx"], e["parallel"], never)
        assert spec.argv == keyed_argv(CHAT_KEY, KEYED_ID, 172032, 1), spec.argv
        assert spec.config is None and spec.catalog is False
        assert spec.detail.startswith(f"lms load {CHAT_KEY} --identifier {KEYED_ID}"), spec.detail
        saved = catalog.LMS_CAPS
        catalog.LMS_CAPS = dict(saved, local_flag=False)
        try:
            assert server._load_spec(KEYED_ID, 172032, 1, never).argv == \
                keyed_argv(CHAT_KEY, KEYED_ID, 172032, 1, local=False)
        finally:
            catalog.LMS_CAPS = saved
        assert server._load_spec("someone-else", 8192, 1, never).argv == \
            plain_argv("someone-else", 8192, 1), "only the autoload identifier is keyed"
        with env(IGORLM_CHAT_MODEL="hand-loaded-model"):
            e = engine()
            assert "model_key" not in e, "an env model override drops the TOML engine's key"
            assert server._load_spec(e["model"], 8192, 1, never).argv == \
                plain_argv("hand-loaded-model", 8192, 1)
    with keyed_autoload(extra=f'model_key = "{CHAT_KEY}"\n'):
        assert server._load_spec(KEYED_ID, 172032, 1, never).argv == \
            keyed_argv(CHAT_KEY, KEYED_ID, 172032, 1, gpu=None)


def rt_k1_without_model_key_the_argv_is_byte_identical():
    with keyed_autoload(extra=""):
        e = engine()
        assert "model_key" not in e and "gpu" not in e, e
        spec = server._load_spec(e["model"], e["ctx"], e["parallel"], never)
        assert spec.argv == plain_argv(KEYED_ID, 172032, 1), spec.argv
        assert spec.detail == f"lms load {KEYED_ID} --context-length 172032 --parallel 1"


def t_k11_model_not_found_heals_an_identifier_the_healer_can_load():
    with keyed_autoload():
        assert server._autoload_loadable(KEYED_ID) is True, "model_key"
        assert server._is_stack_failure(_http(400, _not_found(KEYED_ID))) is True
        assert server._is_stack_failure(_http(400, _not_found("someone-else"))) is False
        assert server._autoload_loadable("someone-else") is False
    with keyed_autoload(extra=""):
        assert server._autoload_loadable(KEYED_ID) is False, "neither catalog nor model_key"
        assert server._is_stack_failure(_http(400, _not_found(KEYED_ID))) is False
    ident = identity()
    with saved_autoload(ident):
        assert server._autoload_loadable(ident) is True, "a catalog identity (today)"


def tm_k6_a_relayed_model_not_found_heals_with_the_keyed_load():
    """TM-K6 (APPROVED 2026-11-25, OD-K11): TM-2's fake `lms` (the catalog plan's approved
    stand-in, reused) and TM-1's /v1/models for the gate. The relayed 400 is a stack failure,
    and the healer's one load path runs the keyed argv exactly once."""
    lmstudio = FakeLMStudio(os.path.join(_LMS_HOME, "unused"), b"")
    loaded = ps_row(KEYED_ID, model_key=CHAT_KEY, path="q/Q.gguf")
    try:
        with keyed_autoload(), fake_lms({"ps": [[], [loaded]], "load": [{"rc": 0, "out": "ok"}]}) \
                as lms, server_attrs(LMS_BIN=lms.exe, LMSTUDIO=lmstudio.url + "/v1",
                                     VRAM_RELEASE_S=0):
            assert server._is_stack_failure(_http(400, _not_found(KEYED_ID))) is True
            ctx, par = server._chat_load_settings()
            assert server._load_chat() is True, dict(server._stack_state)
            assert lms.loads() == [keyed_argv(CHAT_KEY, KEYED_ID, ctx, par)], lms.loads()
            assert server._chat_model_loaded() is True
    finally:
        lmstudio.down()
        server._chat_hold.update(until=0.0, why="")
        server._set_stack_state("unknown", "")


TESTS = [
    t42_catalog_identity_forward_reverse_and_the_none_cases,
    t42_the_shared_identifier_names_the_approved_entry_in_any_order,
    t42_the_shared_identifier_of_two_approved_classes_follows_this_gpu,
    t42_the_source_rule_one_identity_one_hostname_reader,
    t42_hostname_is_the_short_hostname,
    t26_the_catalog_identifier_gets_the_catalog_plan,
    t26_refusals_name_the_reason_and_carry_no_argv,
    rt_02_the_install_verdict_and_the_one_catalog_load_agree,
    t26_ordinary_identifiers_keep_todays_argv_byte_for_byte,
    t26_an_invalid_catalog_keeps_todays_argv_with_a_warning,
    t40_model_not_found_heals_only_a_catalog_autoload_identifier,
    t41_chat_model_loaded_agrees_with_instance_view,
    t32_a_plain_catalog_load_runs_the_plan_with_the_gpu_lock_held,
    t32_ec17_gpu_oom_then_success_after_unloading_vision_only,
    t32_ec22_gpu_oom_with_a_non_vision_holder_sets_the_hold_off,
    t32_ec18_the_hold_off_runs_no_load,
    t32_ec16_a_bare_key_resident_is_refused_before_load,
    t32_rc1_is_a_plain_chat_load_failure,
    t32_a_failed_kv_merge_refuses_the_load,
    t32_non_catalog_loads_are_byte_for_byte_today,
    tc9_the_catalog_load_spec_is_load_plan_and_the_healers_own,
    tc8_the_daemon_precheck_over_the_staged_catalog,
    tc7_the_daemon_snapshot_files_cover_fr_c13,
    rt_h2_restore_puts_files_back_even_when_lms_ps_cannot_be_read,
    t_c2_the_session_ports_are_wired_to_the_follower_kick_and_the_shared_runner,
    t_c2_doctor_skips_its_repair_during_a_session,
    tc12_the_heal_plan_drops_load_chat_only_during_a_bench_session,
    t_k21_every_hold_kind_drops_load_chat,
    t_k9_a_model_key_engine_loads_the_key_under_its_identifier,
    rt_k1_without_model_key_the_argv_is_byte_identical,
    t_k11_model_not_found_heals_an_identifier_the_healer_can_load,
    tm_k6_a_relayed_model_not_found_heals_with_the_keyed_load,
]

if __name__ == "__main__":
    st.run(TESTS)
