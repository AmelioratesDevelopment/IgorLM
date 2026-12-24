#!/usr/bin/env python3
"""feature_lmstudio_setup_assistant Phase 1: the read-only setup checklist's evaluator.

Covers T-S01 (the CHECKS registry: S0, S1a, S1b, S2-S15 in order, unique, every `needs` an
earlier id), T-S02 (one case per check and status over fact dicts), T-S03 (a failing S6 makes
S7 and S15 `waiting`), T-S04 (a view-only host: S1b n/a, every ACT fix disabled with
catalog.view_only_reason()'s text), T-S05 (structural: setup_check.py derives nothing itself,
and S12's detail is catalog.fit()'s reason verbatim), T-S06 (S7's REST v1 / OpenAI-compatible
truth table), T-S07 (S13's disk verdict), T-S08's rows half (an LM Link peer row means "peers
seen"), T-S09 (setup_fixes.FIXES: a Linux and a Windows row per check; a Windows row is shown
only once it was checked on a real Windows machine, WINDOWS_VERIFIED names those, and a draft
is never shown), T-S16 (the summary file), and the edge cases EC-S1, EC-S2, EC-S3,
EC-S4, EC-S6, EC-S9 (Windows evaluates for real; macOS is "not yet") , EC-S12 and EC-S14.

Linux and Windows: the judges are pure and the same on both. Where a test stages a real tree
it uses the system's own names (the CLI's file name, H1's rule for this system) and asks the
host layer what this system enforces (permission bits).

Also the user's second set of decisions (2026-11-16), "Ready, with a note" (the `ud_` tests): a
view-only host whose engine answers reads ready, with a note that LM Studio is managed
elsewhere, and its local-install rows are for information only; one whose engine does not
answer is not ready and is pointed at the engine. And evaluator finding L2 (the `l2_` test):
"start the server" is not offered where LM Studio is not installed or the host is view-only.

Phase 2b, "every enabled engine gates ready" (FR-S11, FR-S12): T-S23 and T-S24 (the quality
gate's open HIGH: a view-only host with one engine up and one down, or with only the catalog's
discovery address answering, is not ready), T-S25 (one line per engine under S6 and S7),
T-S26 (the fix follows the first failing engine), T-S27 (S7 per engine), T-S28 (the note names
every engine asked), T-S29 (no text anywhere says where an engine is), T-S31's terminal half,
T-S32 (structural) and the edge cases EC-S15, EC-S16 (D-S10 = A), EC-S17, EC-S19, EC-S20,
EC-S21 and EC-S22. T-S33's repo half is the fixture builder below: ready() gives every
existing case the one engine row that matches its lmstudio.api, api_up and compat_api_up, and
the managed-host cases keep their assertions.

Phase 3 (the `phase3_` tests and the reworked T-S02 act case): every act fix carries what
setup_actions.offer() adds (label, will_run, undo, fingerprint, enabled, reason) and is enabled
on a managed host where nothing stops it; S9 offers A3 (turn LM Link on) only after IgorLM
itself turned LM Link off; the terminal shows how to confirm an enabled action. The runner
itself is tested in test_setup_actions.py.

feature_lmstudio_model_catalog Phase 3, slice 3a (the `t45_` tests and the reworked T-S07/EC-S6):
T-45's S13/S14 half. S14 reads the hash cache the install job writes, is `waiting` with the
job's progress (and a link to the card) while it runs, and `fail` with its reason after it failed
or was interrupted; a wrong-size file names "remove it in LM Studio". S13's need is
catalog.disk_need_bytes(), the job's own rule (0 once every file is on disk). Slice 3b (T-45's
S15 half): S15 reads state_of() over the identity fact and RAW `lms ps` rows, with D-C22's rule
(any local instance of the verified file is ok, whatever its identifier).

bug_setup_runtime_and_link_rules (the `rt` tests, user decisions D-1 and D-2 of 2026-11-23):
RT-04 to RT-11, RT-14 and RT-16. A blocking check that warns (S12's newer, untested runtime)
no longer blocks "ready", and every surface reads that one answer; S9 is ok, naming them, when
an enabled engine's row says it is reached over LM Link, and keeps today's warning otherwise.
RT-01 to RT-03 and RT-15 are in test_setup_check_lmmgmt.py, RT-12 and RTM-01 in
test_setup_actions.py, RT-13 in test_model_select.py.

NOT covered here, on purpose: T-S08's `lms link status` text parse. The plan keeps it
xfail until spike step S-13 records that command's real output; no fixture exists, so no
parser and no test were written (D11, "never guess").

HERMETIC: `balancer_stage.stage()` points HOME (so the state directory), IGORLM_BACKENDS,
IGORLM_MODELS_FILE and the mode file into a throwaway directory before anything is imported.
IGORLM_LMS and IGORLM_NVIDIA_SMI name missing files, IGORLM_LMSTUDIO and every engine URL
name closed loopback ports, and IGORLM_LMSTUDIO_HOME is a temp tree per test. No `lms` can
run: the only runner any Panel here is given is setup_facts.gated_runner(None, ...) on a
view-only host, the real refusal, which never calls the runner it wraps (calling None would
raise). Model files are sparse temp files of the pinned size (tests/sparse_file.py: no byte
of them is stored, on Linux or on Windows); nothing is hashed.

MOCKING (RULE 5): none. The fact dicts are plain data, as the plan's "pure over a facts dict"
design intends; every function called is the real one.

Run: python3 tests/test_setup_check.py
"""
import ast
import atexit
import contextlib
import copy
import json
import os
import shutil
import stat
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIXTURES = os.path.join(ROOT, "tests", "fixtures")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))
import balancer_stage as st  # noqa: E402
import sparse_file  # noqa: E402
from igorlm.hostos import WINDOWS  # noqa: E402
from igorlm.hostos import files as hostfiles  # noqa: E402
from igorlm.hostos import procs as hostprocs  # noqa: E402

FILES = st.stage("igorlm-setup-check-")
_TMP = tempfile.mkdtemp(prefix="igorlm-setup-check-trees-")
atexit.register(shutil.rmtree, _TMP, ignore_errors=True)      # the staged model trees
_NOWHERE = os.path.join(_TMP, "no-such-dir")
os.environ.update({
    "IGORLM_LMS": os.path.join(_NOWHERE, "lms"),
    "IGORLM_NVIDIA_SMI": os.path.join(_NOWHERE, "nvidia-smi"),
    "IGORLM_LMSTUDIO": st.closed_url() + "/v1",
    "IGORLM_BALANCER": st.closed_url() + "/v1",      # T-39: never the live balancer
    "IGORLM_LMSTUDIO_HOME": os.path.join(_TMP, "default-lms-home"),
})
for _k in ("IGORLM_CATALOG_FILE", "IGORLM_CATALOG_CANDIDATES"):
    os.environ.pop(_k, None)
from igorlm import catalog  # noqa: E402
from igorlm import catalog_panel as cp  # noqa: E402
from igorlm import lmstudio  # noqa: E402
from igorlm import lmstudio_locate  # noqa: E402
from igorlm import model_select as ms  # noqa: E402
from igorlm import model_profiles as mp  # noqa: E402
try:
    from igorlm import setup_check as sc  # noqa: E402
    from igorlm import setup_facts as sf  # noqa: E402
    from igorlm import setup_fixes as fx  # noqa: E402
except ImportError as _exc:                    # the red phase: every test fails on its own
    print(f"Phase 1 modules not importable: {_exc}")
    sc = sf = fx = None

WANT_IDS = ["S0", "S1a", "S1b"] + [f"S{n}" for n in range(2, 19)]   # S17, S18: the keeper plan
STATUSES = {"ok", "warn", "fail", "waiting", "unknown", "n/a"}
CHAT_ID = "qwen3.6-35b-a3b-ud-iq3xxs-172k"
LOCAL_IDENT = "srv-qwen3.6-35b-a3b"
API = "http://127.0.0.1:1234"
REMOTE = "http://10.50.0.20:1234"      # never contacted: the fact dicts only name it
REMOTE2 = "http://10.50.0.21:1234"     # likewise
BRIDGE = "http://172.17.0.1:1234"         # likewise: a bridge address on this very host
WHERE_CLAIMS = ("elsewhere", "that machine", "another machine", "other machine",
                "remote machine")
LOCAL_ROWS = ("S2", "S3", "S4", "S5", "S8", "S10", "S11", "S12", "S13", "S14", "S15")
# The Windows fix rows checked on a real Windows machine (setup_fixes says what was checked);
# every other Windows row, and every variant's, is a draft that is never shown.
WINDOWS_VERIFIED = {"S0", "S1a", "S2", "S4", "S11", "S13"}
NATIVE = "Windows" if WINDOWS else "Linux"     # the system running this suite: Panel's own
RUNTIME = "llama.cpp-linux-x86_64-nvidia-cuda12-avx2"
GIB = 1024 ** 3


def chat():
    entries, problems = catalog.load()
    assert problems == [], problems
    return next(e for e in entries if e["id"] == CHAT_ID)


def machine(kind="cuda", version="2.31.2", vram=16303):
    runtime = {"name": RUNTIME, "version": version} if version else None
    return {"os": "linux", "runtime": runtime,
            "accelerator": {"kind": kind, "vram_mib": vram, "unified_mib": None, "gpu": "test"}}


def verified_models():
    """(models_dir, hash cache rows): the chat entry's pinned files as sparse files of the
    pinned size, with the cache rows Phase 3's verify step would leave. Built once."""
    if not _VERIFIED:
        folder, rows = os.path.join(_TMP, "verified-models"), {}
        for pin in chat()["files"]:
            path = os.path.join(folder, *pin["path"].split("/"))
            os.makedirs(os.path.dirname(path), exist_ok=True)
            sparse_file.make(path, pin["size"])
            s = os.stat(path)
            rows[path] = {"size": s.st_size, "mtime_ns": s.st_mtime_ns, "sha256": pin["sha256"],
                          "verified_at": "2026-11-16T00:00:00Z"}
        _VERIFIED.extend([folder, rows])
    return _VERIFIED[0], _VERIFIED[1]


_VERIFIED: list = []


def ps_local(identifier=LOCAL_IDENT, model_key=None, path=None, device=None):
    """A RAW `lms ps --json` row of this host (catalog Phase 3: S15 reads state_of() over the
    raw rows and the identity fact, no longer discovery rows)."""
    return {"type": "llm", "identifier": identifier,
            "modelKey": model_key or chat()["model_key"],
            "path": path or chat()["files"][0]["path"], "deviceIdentifier": device,
            "status": "idle", "contextLength": 172032, "parallel": 1}


def v1_for(identifier=LOCAL_IDENT):
    """/api/v1/models listing `identifier` loaded with the approved entry's pins."""
    pins = {k: chat()["load"][k] for k in catalog.VERIFIABLE_PINS}
    return [{"key": chat()["model_key"], "loaded_instances": [{"id": identifier,
                                                               "config": pins}]}]


def local_row(loaded=True, model=LOCAL_IDENT):
    return {"name": None, "model": model, "model_key": chat()["model_key"], "url": API,
            "location": "local", "vision": False, "context_length": 172032, "parallel": 1,
            "status": "idle", "loaded": loaded}


def row(name, url, api_up=True, compat=None, label=None, location="unknown"):
    """One engine row in setup_facts.engine_rows()'s shape (T-S25 holds the two equal):
    `compat` is /v1/models' answer, None when it was not asked (REST v1 answered), and
    `location` model_select's location of the engine (bug_setup_runtime_and_link_rules)."""
    return {"name": name, "label": label or f"{name} engine", "url": url,
            "loopback": lmstudio.is_loopback_url(url), "api_up": api_up,
            "compat_api_up": compat, "location": location}


def one_row(facts):
    """The one engine row that matches a fact dict's lmstudio.api, api_up and compat_api_up
    (T-S33: the cases written for one address keep their meaning), or no row where no engine
    is configured."""
    if not (facts.get("engines") or {}).get("count"):
        return []
    lm_facts = facts.get("lmstudio") or {}
    return [row("local", lm_facts.get("api"), bool(lm_facts.get("api_up")),
                (facts.get("setup") or {}).get("compat_api_up"))]


def ready(engine_rows=None, **over):
    """The facts of a machine where every check is ok (S8 and S10 stay unknown by design),
    in Panel.facts()'s shape plus "approved_chat"; `over` replaces top-level keys.
    `engine_rows` are setup.engines; None is one_row()'s single row."""
    folder, cache = verified_models()
    mach = machine()
    facts = {
        "applies": True, "engines": {"count": 1, "problem": None}, "machine": mach,
        "rows": [local_row()], "v1_models": v1_for(), "models_dir": folder,
        "hash_cache": cache, "ps_rows": [ps_local()], "identifiers": {CHAT_ID: LOCAL_IDENT},
        "autoload": LOCAL_IDENT, "stack": {"state": "ready", "detail": "chat stack healthy"},
        "listed": {LOCAL_IDENT}, "actions": {"ok": True, "reason": ""},
        "lmstudio": {"supported": True, "found": True, "lms": "/u/.lmstudio/bin/lms",
                     "home": "/u/.lmstudio", "kind": "app", "app": "/u/LM-Studio.AppImage",
                     "installs": [{"kind": "app", "path": "/u/LM-Studio.AppImage"}],
                     "models_dir": folder, "running": True, "runtime": mach["runtime"],
                     "guidance": None, "api": API, "api_up": True,
                     "machine": {"os": "linux", "accelerator": mach["accelerator"]}},
        "setup": {"cli_on_path": "/usr/local/bin/lms", "disk_free_mib": 500000,
                  "compat_api_up": None, "link": {"state": "off", "reason": "",
                                                  "peers_seen": False},
                  "launch": None, "link_last": None},
        "approved_chat": chat(),
        "profiles": [mp.resolve(chat(), mach["accelerator"], overrides=({}, []), env={},
                                host=mach)],
    }
    facts.update(over)
    rows = one_row(facts) if engine_rows is None else list(engine_rows)
    facts["setup"] = dict(facts["setup"], engines=rows)
    return facts


def lm(**over):
    return dict(ready()["lmstudio"], **over)


def setup(**over):
    return dict(ready()["setup"], **over)


def checks(facts, system="Linux"):
    result = sc.evaluate(facts, system)
    return {c["id"]: c for c in result["checks"]}


def status_of(facts, check_id, system="Linux"):
    return checks(facts, system)[check_id]["status"]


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


def _exe(path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write("#!/bin/sh\nexit 1\n")              # never run by anything here
    os.chmod(path, 0o755)
    return path


def view_only_panel(state_dir):
    """A real Panel on a view-only host: the runner is the real FR-S9 refusal."""
    ms.clear_discovery()
    return cp.Panel(sf.gated_runner(None, lambda: False), lambda: False,
                    state_dir=lambda: state_dir)


# ---- T-S01: the registry --------------------------------------------------------------------
def t_s01_the_registry_is_s0_to_s15_in_dependency_order():
    ids = [c.id for c in sc.CHECKS]
    assert ids == WANT_IDS, ids
    for i, c in enumerate(sc.CHECKS):
        assert c.title and isinstance(c.blocking, bool) and callable(c.judge), c
        assert set(c.needs) <= set(ids[:i]), (c.id, c.needs)
    blocking = {c.id for c in sc.CHECKS if c.blocking}
    assert blocking == {"S0", "S1a", "S2", "S3", "S6", "S7", "S11", "S12", "S13", "S14",
                        "S15"}, blocking


def t_s01_evaluate_returns_the_ordered_checklist():
    result = sc.evaluate(ready(), "Linux")
    assert [c["id"] for c in result["checks"]] == WANT_IDS
    for c in result["checks"]:
        assert set(c) >= {"id", "title", "blocking", "status", "detail", "fix"}, c
        assert c["status"] in STATUSES and c["detail"], c
    by = {c["id"]: c["status"] for c in result["checks"]}
    unknown = {i for i, s in by.items() if s != "ok"}
    assert unknown == {"S8", "S10", "S17", "S18"} and by["S8"] == by["S10"] == "unknown", by
    assert by["S17"] == by["S18"] == "n/a", \
        "no owner fact: not read (feature_shared_lmstudio_keeper)"
    assert result["ready"] is True and result["counts"]["ok"] == 16, result["counts"]
    assert sum(result["counts"].values()) == len(WANT_IDS), result["counts"]
    assert sc.exit_code(result) == 0
    again = sc.evaluate(ready(), "Linux")
    assert result["fingerprint"] == again["fingerprint"] and len(result["fingerprint"]) >= 16
    changed = sc.evaluate(ready(lmstudio=lm(running=False)), "Linux")
    assert changed["fingerprint"] != result["fingerprint"]
    json.dumps(result)                              # the payload must be plain JSON


# ---- T-S02: one case per check and status ---------------------------------------------------
def _cases():
    reason = "Locating LM Studio is not supported on this OS yet (Plan9)"
    old = machine(version="2.30.0")
    no_runtime = machine(version=None)
    return [
        ("S0", ready(), "ok", "supported"),
        ("S0", ready(lmstudio={"supported": False, "reason": reason, "guidance": {}}), "n/a",
         reason),
        ("S1a", ready(), "ok", "1 engine"),
        ("S1a", ready(engines={"count": 0, "problem": "no engine config at /x/backends.toml"},
                      applies=False), "fail", "no engine config at /x/backends.toml"),
        ("S1b", ready(), "ok", "this machine"),
        ("S1b", ready(applies=False), "n/a", catalog.MANAGED_ELSEWHERE),
        ("S2", ready(), "ok", "/u/LM-Studio.AppImage"),
        ("S2", ready(lmstudio=lm(found=False, lms=None, kind=None, app=None, installs=[])),
         "fail", "not found"),
        ("S3", ready(), "ok", "/u/.lmstudio/bin/lms"),
        ("S3", ready(lmstudio=lm(lms=None)), "fail", "lms"),
        ("S4", ready(), "ok", "/usr/local/bin/lms"),
        ("S4", ready(setup=setup(cli_on_path=None)), "warn", "PATH"),
        ("S5", ready(), "ok", "running"),
        ("S5", ready(lmstudio=lm(running=False)), "warn", "not running"),
        ("S6", ready(), "ok", API),
        ("S6", ready(lmstudio=lm(api_up=False), setup=setup(compat_api_up=False)), "fail", API),
        ("S7", ready(), "ok", "0.4"),
        ("S7", ready(lmstudio=lm(api_up=False), setup=setup(compat_api_up=True)), "fail",
         "older than 0.4"),
        ("S8", ready(), "unknown", "not checked"),
        ("S9", ready(), "ok", "off"),
        ("S9", ready(setup=setup(link={"state": "on", "reason": "", "peers_seen": True})),
         "warn", "other devices"),
        ("S9", ready(setup=setup(link={"state": "unknown", "reason": "why it is not known",
                                       "peers_seen": False})), "unknown", "why it is not known"),
        ("S10", ready(), "unknown", "not checked"),
        ("S11", ready(), "ok", "test"),
        ("S11", ready(machine=machine(kind="unknown")), "unknown", "not known"),
        ("S11", ready(machine=machine(kind="none")), "fail", "no supported GPU"),
        ("S12", ready(), "ok", RUNTIME),
        ("S12", ready(machine=old), "fail", catalog.runtime_verdict(
            chat(), old["runtime"], [t["runtime"] for t in chat()["tested"]])[1]),
        ("S12", ready(machine=no_runtime), "unknown", catalog.fit(chat(), no_runtime)[1]),
        ("S13", ready(), "ok", "downloaded"),
        ("S14", ready(), "ok", "verified"),
        ("S14", ready(models_dir=_NOWHERE, hash_cache={}), "fail", catalog.NOT_DOWNLOADED),
        ("S15", ready(), "ok", LOCAL_IDENT),
        ("S15", ready(ps_rows=[], listed=set()), "fail", "not in your list"),
        ("S15", ready(ps_rows=[]), "waiting", "healer"),
        ("S15", ready(ps_rows=[], listed={chat()["model_key"]}), "waiting", "healer"),
        ("S15", ready(ps_rows=[], listed={"some-other-model"}), "fail", "not in your list"),
        ("S16", ready(), "ok", "approved profile"),
        ("S16", ready(profiles=[_custom_profile()]), "warn",
         "Custom configuration: not approved: " + CHAT_ID + ": parallel requests 1 -> 2"),
        ("S16", ready(profiles=[]), "n/a", "No approved profile"),
        ("S16", ready(machine=machine(kind="unknown"), profiles=[
            mp.resolve(chat(), machine(kind="unknown")["accelerator"], overrides=({}, []),
                       env={})]), "n/a", "No approved profile"),
        # feature_shared_lmstudio_keeper Phase 5: no owner fact (an own host's facts here) is
        # n/a; every owner and keeper case is in test_setup_check_keeper.py (T-K23).
        ("S17", ready(), "n/a", "not read"),
        ("S18", ready(), "n/a", "not read"),
    ]


def _custom_profile():
    """A resolved chat row with one difference, as a later build's stored override makes it
    (feature_model_profiles T-20: the judge reads resolve()'s rows, never re-derives)."""
    row = mp.resolve(chat(), machine()["accelerator"], overrides=({}, []), env={})
    row = copy.deepcopy(row)
    row["status"] = mp.CUSTOM
    row["diffs"] = [{"key": "parallel", "label": "parallel requests", "approved": 1,
                     "effective": 2, "approved_display": "1", "effective_display": "2",
                     "source": "override"}]
    return row


def _with_runtime(version, kind="cuda", vram=16303, installed=None):
    """ready()'s facts on a machine whose LM Studio selected `version` (its folder present
    unless `installed` is False), with the profile rows Panel.facts builds for it
    (model_profiles.resolve() over the same machine facts)."""
    mach = machine(kind=kind, version=version, vram=vram)
    host = dict(mach, selected_installed=installed)
    rows = [mp.resolve(chat(), mach["accelerator"], overrides=({}, []), env={}, host=host)]
    over = {"runtimes": {"selected_installed": installed}} if installed is not None else {}
    return ready(machine=mach, profiles=rows, **over)


def it4_s12_and_s16_judge_the_runtime_alike():
    """feature_lmstudio_management IT-4 / feature_model_profiles (user decision 2026-11-23):
    approved is the whole tested combination, so S16 warns whenever S12 does, naming the
    runtime; on the tested runtime both are ok."""
    by = checks(_with_runtime("2.80.1"))
    assert by["S12"]["status"] == "warn" and by["S16"]["status"] == "warn", (by["S12"], by["S16"])
    assert "2.80.1" in by["S12"]["detail"] and "2.80.1" in by["S16"]["detail"], by["S16"]
    assert by["S16"]["detail"].startswith("Custom configuration: not approved: " + CHAT_ID +
                                          ": runtime "), by["S16"]["detail"]
    by = checks(_with_runtime("2.31.2"))
    assert by["S12"]["status"] == "ok" and by["S16"]["status"] == "ok", (by["S12"], by["S16"])
    by = checks(_with_runtime("2.25.2"))
    assert by["S12"]["status"] == "fail" and by["S16"]["status"] == "warn", (by["S12"], by["S16"])


def it4_a_missing_runtime_folder_fails_s12_and_makes_s16_warn():
    """Merge gate M1 (EC-2): the selected runtime's folder is gone. S12 fails, and the
    profile is no longer the approved combination, so S16 warns, both naming it."""
    by = checks(_with_runtime("2.31.2", installed=False))
    assert by["S12"]["status"] == "fail" and "is not installed" in by["S12"]["detail"], by["S12"]
    assert by["S16"]["status"] == "warn" and "folder is missing" in by["S16"]["detail"], \
        by["S16"]
    # Re-gate H1: the advice never asks for the missing runtime itself; with no other tested
    # runtime installed it says to download the tested one again or pick another installed one.
    assert "download a tested one (llama.cpp-linux-x86_64-nvidia-cuda12-avx2 2.31.2) again" \
        in by["S12"]["detail"], by["S12"]["detail"]
    # S12 only: the selected runtime changes here without rebuilding S16's profile rows.
    other = _with_runtime("2.31.2", installed=False)
    other["machine"]["runtime"] = {"name": RUNTIME, "version": "2.80.1"}
    other["runtimes"]["installed"] = [f"{RUNTIME} 2.31.2"]
    by = checks(other)
    assert "a tested one (llama.cpp-linux-x86_64-nvidia-cuda12-avx2 2.31.2) in LM Studio" \
        in by["S12"]["detail"], by["S12"]["detail"]
    by = checks(_with_runtime("2.31.2", installed=True))
    assert by["S12"]["status"] == "ok" and by["S16"]["status"] == "ok", (by["S12"], by["S16"])


def it4_with_no_approved_profile_s16_is_na_and_s12_still_checks_the_catalog():
    by = checks(_with_runtime("2.80.1", vram=12288))          # below the tested 16 GB class
    assert by["S16"]["status"] == "n/a", by["S16"]
    assert by["S12"]["status"] == "warn" and "2.80.1" in by["S12"]["detail"], by["S12"]
    by = checks(_with_runtime("2.31.2", vram=12288))
    assert by["S16"]["status"] == "n/a" and by["S12"]["status"] == "ok", (by["S12"], by["S16"])


def t20_s16_a_custom_warn_never_changes_readiness():
    """feature_model_profiles T-20: S16 is not blocking; its warn changes "N of M ok" only."""
    result = sc.evaluate(ready(profiles=[_custom_profile()]), "Linux")
    by = {c["id"]: c for c in result["checks"]}
    assert by["S16"]["status"] == "warn" and by["S16"]["blocking"] is False, by["S16"]
    assert result["ready"] is True, result["counts"]
    assert by["S16"]["fix"]["kind"] == "link" and by["S16"]["fix"]["href"] == "#home", by["S16"]
    assert "Use approved settings" in by["S16"]["fix"]["text"], by["S16"]["fix"]


def t_s02_each_check_yields_the_tables_status_and_detail():
    seen = set()
    for check_id, facts, want, text in _cases():
        got = checks(facts)[check_id]
        assert got["status"] == want, (check_id, want, got)
        assert text in got["detail"], (check_id, text, got["detail"])
        seen.add((check_id, want))
    assert {i for i, _s in seen} == set(WANT_IDS), "every check has a case"


def t_s02_no_approved_chat_entry_is_unknown_never_a_guess():
    by = checks(ready(approved_chat=None))
    for check_id in ("S11", "S12", "S13", "S14", "S15"):
        assert by[check_id]["status"] == "unknown", by[check_id]
        assert "approved chat model" in by[check_id]["detail"], by[check_id]


def t_s02_fixes_are_shown_only_for_what_needs_one():
    by = checks(ready())
    assert all(by[i]["fix"] is None for i in WANT_IDS if by[i]["status"] == "ok"), by
    assert by["S8"]["fix"]["kind"] == "guide" and by["S10"]["fix"]["kind"] == "guide"
    by = checks(ready(lmstudio=lm(found=False, lms=None, installs=[], running=False)))
    fix = by["S2"]["fix"]
    assert fix["kind"] == "guide" and fix["url"] == "https://lmstudio.ai/download", fix
    assert catalog.install_guidance("Linux")["text"] in fix["text"], fix
    assert by["S3"]["status"] == "waiting" and by["S3"]["fix"] is None, by["S3"]
    by = checks(ready(models_dir=_NOWHERE, hash_cache={}))
    assert by["S14"]["fix"] == dict(by["S14"]["fix"], kind="link", href="#catalog")
    by = checks(ready(ps_rows=[], listed=set()))
    assert by["S15"]["fix"]["kind"] == "link" and by["S15"]["fix"]["href"] == "#catalog"
    assert "Add to my list" in by["S15"]["fix"]["text"] and "Load now" in \
        by["S15"]["fix"]["text"], by["S15"]["fix"]
    by = checks(ready(machine=machine(version="2.30.0")))
    assert chat()["runtime"]["engine"] in by["S12"]["fix"]["text"], by["S12"]["fix"]
    by = checks(ready(setup=setup(cli_on_path=None)))
    assert catalog.install_guidance("Linux")["bootstrap"] in by["S4"]["fix"]["text"]


def t_s02_act_fixes_say_what_runs_and_are_enabled_on_a_managed_host():
    """Phase 3: every act fix carries its label, what IgorLM will run, the undo and the
    confirmation fingerprint, and can run where nothing stops it."""
    down = ready(lmstudio=lm(running=False, api_up=False), setup=setup(
        compat_api_up=False, link={"state": "on", "reason": "", "peers_seen": True},
        launch={"plan": "server-start", "detail": "server-start", "in_progress": False}))
    by = checks(down)
    for check_id in ("S5", "S6", "S9"):
        fix = by[check_id]["fix"]
        assert fix["kind"] == "act" and fix["action"], (check_id, fix)
        assert fix["enabled"] is True and fix["reason"] is None, (check_id, fix)
        for key in ("label", "will_run", "undo", "fingerprint"):
            assert fix[key], (check_id, key, fix)
    assert by["S5"]["fix"]["action"] == by["S6"]["fix"]["action"], "one shared Start action"
    assert by["S9"]["fix"]["action"] == fx.LINK_OFF, by["S9"]["fix"]
    assert "server start" in by["S6"]["fix"]["will_run"], by["S6"]["fix"]
    # Without a launch preview (a Panel given none) the start action says it cannot run.
    nopreview = checks(ready(lmstudio=lm(running=False, api_up=False),
                             setup=setup(compat_api_up=False)))
    assert nopreview["S6"]["fix"]["enabled"] is False and nopreview["S6"]["fix"]["reason"]


def phase3_s9_offers_link_on_only_after_igorlm_turned_it_off():
    turned_off = {"action": fx.LINK_OFF, "t": "2026-11-17T10:00:00Z"}
    unknown = {"state": "unknown", "reason": "no LM Link device is in use", "peers_seen": False}
    by = checks(ready(setup=setup(link=unknown, link_last=turned_off)))
    s9 = by["S9"]
    assert s9["status"] == "unknown" and s9["fix"]["action"] == fx.LINK_ON, s9
    assert s9["fix"]["enabled"] is True and "turned LM Link off" in s9["detail"], s9
    assert "link enable" in s9["fix"]["will_run"], s9["fix"]
    assert "S-13" in s9["detail"] or "not read" in s9["detail"], "no parse yet: said plainly"
    for last in (None, {"action": fx.LINK_ON, "t": "x"}):
        s9 = checks(ready(setup=setup(link=unknown, link_last=last)))["S9"]
        assert s9["status"] == "unknown" and s9["fix"] is None, (last, s9)
    on = {"state": "on", "reason": "", "peers_seen": True}
    s9 = checks(ready(setup=setup(link=on, link_last=turned_off)))["S9"]
    assert s9["status"] == "warn" and s9["fix"]["action"] == fx.LINK_OFF, s9


def phase3_the_terminal_shows_how_to_confirm_an_enabled_action():
    down = ready(lmstudio=lm(running=False, api_up=False), setup=setup(
        compat_api_up=False,
        launch={"plan": "server-start", "detail": "server-start", "in_progress": False}))
    text = sc.render_text(sc.evaluate(down, "Linux"))
    assert "igorlmctl setup --fix S6" in text, text
    assert "IgorLM will run:" in text and "To undo:" in text, text
    assert "next update" not in text and "not yet" not in text, "the actions are here now"
    off = sc.render_text(sc.evaluate(ready(applies=False, lmstudio=lm(api=REMOTE), setup=setup(
        link={"state": "on", "reason": "", "peers_seen": True})), "Linux"))
    assert catalog.view_only_reason(False) in off and "--fix S9" not in off, off


# ---- T-S03: waiting on a prerequisite -------------------------------------------------------
def t_s03_a_failing_s6_makes_s7_and_s15_wait():
    by = checks(ready(lmstudio=lm(api_up=False), setup=setup(compat_api_up=False)))
    assert by["S6"]["status"] == "fail", by["S6"]
    for check_id in ("S7", "S15"):
        assert by[check_id]["status"] == "waiting", by[check_id]
        assert "S6" in by[check_id]["detail"], by[check_id]
        assert by[check_id]["fix"] is None, by[check_id]
    result = sc.evaluate(ready(lmstudio=lm(api_up=False), setup=setup(compat_api_up=False)),
                         "Linux")
    assert result["ready"] is False and sc.exit_code(result) == 1


def t_s03_exit_codes_blocking_fail_then_warnings_then_ready():
    assert sc.exit_code(sc.evaluate(ready(), "Linux")) == 0
    warn = sc.evaluate(ready(setup=setup(cli_on_path=None)), "Linux")
    assert warn["ready"] is True and sc.exit_code(warn) == 2
    unknown = sc.evaluate(ready(machine=machine(kind="unknown")), "Linux")
    assert unknown["ready"] is False and sc.exit_code(unknown) == 2, "a blocking unknown"
    fail = sc.evaluate(ready(lmstudio=lm(lms=None)), "Linux")
    assert fail["ready"] is False and sc.exit_code(fail) == 1
    # Listed but idle-unloaded: IgorLM loads it itself, so nothing failed (2, never 1), and
    # the short summary still names the row that keeps "ready" false.
    idle = sc.evaluate(ready(ps_rows=[]), "Linux")
    assert idle["ready"] is False and sc.exit_code(idle) == 2
    brief = sc.render_text(idle, brief=True)
    assert "S15" in brief and "healer" in brief, brief
    held = sc.render_text(fail, brief=True)
    assert "S3" in held and " S4 " not in held, "a held-back row is not repeated"


# ---- T-S04: a view-only host ----------------------------------------------------------------
def t_s04_view_only_disables_every_act_fix_with_the_gates_reason():
    reason = catalog.view_only_reason(False)
    down = dict(lmstudio=lm(running=False, api_up=False, api=REMOTE))
    # A link state that says "on" cannot come from a view-only host (link_fact() never reads
    # it there); given one anyway, its action is still refused with the gate's reason.
    by = checks(ready(applies=False, **down, setup=setup(
        compat_api_up=False, link={"state": "on", "reason": "", "peers_seen": True})))
    assert by["S1b"]["status"] == "n/a" and by["S1b"]["detail"] == reason, by["S1b"]
    assert by["S1b"]["fix"]["kind"] == "link" and by["S1b"]["fix"]["href"] == "#models"
    acts = {i: c["fix"] for i, c in by.items() if c["fix"] and c["fix"]["kind"] == "act"}
    assert set(acts) == {"S9"}, "L2: no Start action on a view-only host"
    for fix in acts.values():
        assert fix["enabled"] is False and fix["reason"] == reason, fix
    by = checks(ready(applies=False, **down, setup=setup(
        compat_api_up=False, link=sf.link_fact(False, [local_row()]))))
    assert not [c for c in by.values() if c["fix"] and c["fix"]["kind"] == "act"], by
    assert by["S9"]["status"] == "unknown", by["S9"]
    assert "not read on a view-only host" in by["S9"]["detail"], by["S9"]
    assert by["S2"]["status"] == "ok", "file-based facts are still shown (FR-S9)"


# ---- "Ready, with a note": a view-only host (user decision, 2026-11-16) ---------------------
def _nothing_local(compat=None, engine_rows=None, **lm_over):
    """The facts of a view-only host with no LM Studio, GPU or model of its own, whose engine
    is at REMOTE: `lm_over` and `compat` say whether that engine answers. `engine_rows`
    replaces that one engine."""
    return ready(
        engine_rows, applies=False, machine=machine(kind="none", version=None, vram=None),
        models_dir=_NOWHERE, hash_cache={}, rows=[], listed=set(),
        lmstudio=lm(**dict({"found": False, "lms": None, "kind": None, "app": None,
                            "installs": [], "running": False, "runtime": None,
                            "api": REMOTE, "api_up": True}, **lm_over)),
        setup=setup(cli_on_path=None, disk_free_mib=None, compat_api_up=compat,
                    link=sf.link_fact(False, [])))


def _fix_texts(result):
    return "\n".join(c["fix"]["text"] for c in result["checks"] if c["fix"])


def _no_local_install_advice(result):
    text = _fix_texts(result)
    assert catalog.install_guidance("Linux")["text"] not in text, text
    assert fx.DOWNLOAD_PAGE not in json.dumps(result), "no advice to install LM Studio here"
    assert "server start" not in text and "ubuntu-drivers" not in text, text
    assert "Serve on Local Network" not in text, "that would cut IgorLM off from its engine"
    assert "another machine" not in json.dumps(result), "the gate does not know which machine"


def ud_view_only_with_healthy_engines_reads_ready_with_a_note():
    result = sc.evaluate(_nothing_local(), "Linux")
    by = {c["id"]: c for c in result["checks"]}
    assert result["ready"] is True and sc.exit_code(result) == 0, sc.render_text(result)
    assert catalog.MANAGED_ELSEWHERE in result["note"], result["note"]
    assert REMOTE in result["note"], "the note names the engine that was asked"
    assert "REST v1" in result["note"], "what S6 and S7 asked of it"
    assert "None" not in sc.evaluate(_nothing_local(engine_rows=[]), "Linux")["note"]
    assert by["S1b"]["status"] == "n/a" and by["S1b"]["fix"]["kind"] == "link", by["S1b"]
    for check_id in ("S0", "S1a", "S6", "S7"):
        assert by[check_id]["status"] == "ok" and by[check_id]["blocking"] is True, by[check_id]
    assert REMOTE in by["S6"]["detail"], by["S6"]
    for check_id in LOCAL_ROWS:
        row = by[check_id]
        assert row["blocking"] is False and row["status"] == "n/a", row
        assert row["fix"] is None, row
    assert "not found" in by["S2"]["detail"], "the fact is still shown, for information"
    assert sc.INFO_ONLY in by["S2"]["detail"] and sc.INFO_ONLY in by["S11"]["detail"], by["S2"]
    assert result["counts"]["fail"] == result["counts"]["warn"] == 0, result["counts"]
    _no_local_install_advice(result)
    for text in (sc.render_text(result), sc.render_text(result, brief=True)):
        head = text.splitlines()[0]
        assert head.endswith(", ready") and catalog.MANAGED_ELSEWHERE in text, text
    with tempfile.TemporaryDirectory() as d:
        assert sc.write_summary(result, d) is True
        doc, line = sc.read_summary(d), sc.doctor_line(d)
    assert doc["ready"] is True and doc["failing"] == [] and doc["note"] == result["note"], doc
    assert ", ready" in line and "not ready" not in line, line
    assert f"; note: {catalog.MANAGED_ELSEWHERE} — " in line, "the short form, on one line"
    assert REMOTE not in line and len(line) < 160, line
    with tempfile.TemporaryDirectory() as d:
        with open(os.path.join(d, sc.SUMMARY_FILE), "w") as f:
            json.dump(dict(doc, note=""), f)
        assert "note" not in sc.doctor_line(d), "an empty note is no note"


def ud_view_only_local_rows_that_are_fine_stay_ok_and_never_block():
    result = sc.evaluate(ready(applies=False, lmstudio=lm(api=REMOTE)), "Linux")
    by = {c["id"]: c for c in result["checks"]}
    assert result["ready"] is True and sc.exit_code(result) == 0, sc.render_text(result)
    for check_id in LOCAL_ROWS:
        want = "n/a" if check_id in ("S8", "S10") else "ok"      # those two are never read
        assert by[check_id]["status"] == want and by[check_id]["blocking"] is False, by[check_id]
        assert by[check_id]["fix"] is None, by[check_id]
    # What would be a warning or a failure of this machine's own LM Studio is not one here.
    odd = sc.evaluate(ready(applies=False, lmstudio=lm(api=REMOTE, running=False),
                            setup=setup(cli_on_path=None), listed=set(), ps_rows=[],
                            machine=machine(version="2.30.0")), "Linux")
    by = {c["id"]: c for c in odd["checks"]}
    assert odd["ready"] is True and sc.exit_code(odd) == 0, sc.render_text(odd)
    for check_id in ("S4", "S5", "S12", "S15"):
        assert by[check_id]["status"] == "n/a" and by[check_id]["fix"] is None, by[check_id]
        assert by[check_id]["detail"].startswith(sc.INFO_ONLY), by[check_id]


def ud_view_only_with_unhealthy_engines_is_not_ready_and_points_at_the_engines():
    for facts in (_nothing_local(compat=False, api_up=False),
                  ready(applies=False, setup=setup(compat_api_up=False),
                        lmstudio=lm(api=REMOTE, api_up=False, running=False))):
        result = sc.evaluate(facts, "Linux")
        by = {c["id"]: c for c in result["checks"]}
        assert result["ready"] is False and sc.exit_code(result) == 1, sc.render_text(result)
        assert by["S6"]["status"] == "fail" and by["S6"]["blocking"] is True, by["S6"]
        fix = by["S6"]["fix"]
        assert fix["kind"] == "link" and fix["href"] == "#models", fix
        assert REMOTE in fix["text"] and "Where that engine runs" in fix["text"], fix
        assert [c["id"] for c in result["checks"] if c["status"] == "fail"] == ["S6"], by
        assert catalog.MANAGED_ELSEWHERE in result["note"], result["note"]
        _no_local_install_advice(result)
        with tempfile.TemporaryDirectory() as d:
            assert sc.write_summary(result, d) is True
            line = sc.doctor_line(d)
        assert "not ready yet; failing: S6" in line, line
    result = sc.evaluate(_nothing_local(compat=True, api_up=False), "Linux")
    by = {c["id"]: c for c in result["checks"]}
    assert by["S6"]["status"] == "ok" and by["S7"]["status"] == "fail", (by["S6"], by["S7"])
    assert result["ready"] is False and sc.exit_code(result) == 1
    fix = by["S7"]["fix"]
    assert fix["kind"] == "guide" and REMOTE in fix["text"], fix
    assert "daemon update" not in fix["text"], "no command to run on this machine"
    _no_local_install_advice(result)


def ud_a_host_igorlm_manages_is_judged_as_before():
    result = sc.evaluate(ready(), "Linux")
    assert "note" not in result, "the note is a view-only host's"
    registry = {c.id: c.blocking for c in sc.CHECKS}
    bare = sc.evaluate(ready(
        machine=machine(kind="none"), models_dir=_NOWHERE, hash_cache={},
        lmstudio=lm(found=False, lms=None, kind=None, app=None, installs=[], running=False),
        setup=setup(cli_on_path=None)), "Linux")
    for res in (result, bare):
        assert {c["id"]: c["blocking"] for c in res["checks"]} == registry
        assert sc.INFO_ONLY not in json.dumps(res) and "note" not in res
    by = {c["id"]: c for c in bare["checks"]}
    assert by["S2"]["status"] == "fail" and by["S11"]["status"] == "fail", (by["S2"], by["S11"])
    assert catalog.install_guidance("Linux")["text"] in by["S2"]["fix"]["text"], by["S2"]
    assert bare["ready"] is False and sc.exit_code(bare) == 1
    with tempfile.TemporaryDirectory() as d:
        assert sc.write_summary(bare, d) is True
        doc, line = sc.read_summary(d), sc.doctor_line(d)
    assert "note" not in doc and catalog.MANAGED_ELSEWHERE not in line, (doc, line)
    assert catalog.MANAGED_ELSEWHERE not in sc.render_text(bare)
    # No engine configured is not a view-only host either: nothing there is for information.
    none = sc.evaluate(ready(applies=False, engines={"count": 0, "problem": "no config"},
                             lmstudio=lm(found=False, lms=None, installs=[])), "Linux")
    assert "note" not in none and none["checks"][3]["status"] == "fail", none["checks"][3]
    assert none["checks"][3]["blocking"] is True and none["checks"][3]["fix"]["kind"] == "guide"


# ---- evaluator finding L2: "start the server" needs an LM Studio IgorLM manages -----------
def l2_start_the_server_is_not_offered_without_lm_studio_or_on_a_view_only_host():
    down = dict(running=False, api_up=False)
    by = checks(ready(lmstudio=lm(**down), setup=setup(compat_api_up=False)))
    assert by["S6"]["fix"]["kind"] == "act" and by["S6"]["fix"]["enabled"] is False, by["S6"]
    assert "server start" in by["S6"]["fix"]["text"], "installed and managed: as before"
    absent = checks(ready(lmstudio=lm(found=False, lms=None, installs=[], **down),
                          setup=setup(compat_api_up=False)))
    assert absent["S6"]["status"] == "fail" and absent["S6"]["fix"] is None, absent["S6"]
    assert absent["S5"]["fix"] is None and absent["S2"]["fix"]["kind"] == "guide", absent["S5"]
    assert "server start" not in json.dumps(absent), "nothing to start: install it first (S2)"
    remote = checks(ready(applies=False, lmstudio=lm(api=REMOTE, **down),
                          setup=setup(compat_api_up=False)))
    assert remote["S6"]["fix"]["kind"] != "act" and "action" not in remote["S6"]["fix"]
    assert remote["S5"]["fix"] is None, remote["S5"]
    assert "server start" not in json.dumps(remote), remote["S6"]


# ---- T-S05: no re-derivation ----------------------------------------------------------------
def t_s05_setup_check_derives_nothing_itself():
    path = os.path.join(ROOT, "igorlm", "setup_check.py")
    with open(path, encoding="utf-8") as f:
        source = f.read()
    tree = ast.parse(source, path)
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            imported |= {f"{node.module}.{a.name}" for a in node.names} | {node.module}
    banned = {"subprocess", "platform", "shutil", "igorlm.lmstudio_locate",
              "igorlm.lmstudio", "lmstudio_locate"}
    assert not imported & banned, imported & banned
    names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)} | {
        n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
    assert not names & {"read_json", "disk_usage", "which", "runtime_selected", "urlopen"}, names
    literals = {n.value for n in ast.walk(tree)
                if isinstance(n, ast.Constant) and isinstance(n.value, str)}
    assert not literals & {"Linux", "Windows", "Darwin", "linux", "win32"}, "no OS branch"


def t_s05_s12s_detail_is_fits_reason_verbatim():
    """S12's detail is runtime_verdict()'s reason, which fit() gives too; since the merge
    gate's M2 a too-old reason also names the approved profile's tested runtimes."""
    tested = [t["runtime"] for t in chat()["tested"]]
    for mach in (machine(version="2.30.0"), machine(version=None),
                 dict(machine(), runtime={"name": "mlx-llm", "version": "9.9.9"})):
        verdict, plain = catalog.fit(chat(), mach)
        assert (verdict, plain) == catalog.runtime_verdict(chat(), mach["runtime"])
        reason = catalog.runtime_verdict(chat(), mach["runtime"], tested)[1]
        got = checks(ready(machine=mach))["S12"]
        assert got["detail"] == reason, (got, reason)
        want = "fail" if verdict == catalog.RUNTIME_TOO_OLD else "unknown"
        assert got["status"] == want, (verdict, got)
        assert got["fix"]["kind"] == "guide", "a runtime problem always shows where to fix it"
    # S12 is the runtime axis alone: an unknown GPU or too little VRAM is not its business.
    for mach in (machine(kind="unknown"), machine(vram=1000), machine(vram=None)):
        assert catalog.fit(chat(), mach)[0] != catalog.FITS
        assert checks(ready(machine=mach))["S12"]["status"] == "ok", mach
    assert "None" not in checks(ready(machine=machine(vram=None)))["S11"]["detail"]


# ---- T-S06: S7's truth table ----------------------------------------------------------------
def t_s06_the_rest_v1_and_compat_truth_table():
    def s7(api_up, compat):
        by = checks(ready(lmstudio=lm(api_up=api_up), setup=setup(compat_api_up=compat)))
        return by["S6"]["status"], by["S7"]
    for compat in (True, False, None):
        assert s7(True, compat)[1]["status"] == "ok", compat
    s6, got = s7(False, True)
    assert got["status"] == "fail" and "older than 0.4" in got["detail"], got
    assert got["fix"]["kind"] == "guide" and "pdate" in got["fix"]["text"], got["fix"]
    assert s6 == "ok", "the server does answer: S6 must not offer to start it"
    for compat in (False, None):
        s6, got = s7(False, compat)
        assert s6 == "fail" and got["status"] == "waiting" and "S6" in got["detail"], got


# ---- T-S07, EC-S6: S13's disk verdict -------------------------------------------------------
# (catalog Phase 3, T-45) S13's need is catalog.disk_need_bytes(), the install job's own rule:
# max(min_free_disk_mib, what is still to download + the margin), and 0 once every file is on
# disk at its pinned size.
def t_s07_disk_verdict():
    need = catalog.disk_need_bytes(chat(), _NOWHERE)
    size = sum(f["size"] for f in chat()["files"])
    assert need == max(chat()["requires"]["min_free_disk_mib"] * 1024 * 1024,
                       size + catalog.DISK_MARGIN_BYTES), need
    need_mib = -(-need // (1024 * 1024))
    missing = {"models_dir": _NOWHERE, "hash_cache": {}}

    def s13(free, **over):
        return checks(ready(setup=setup(disk_free_mib=free), **over))["S13"]
    assert s13(need_mib - 1, **missing)["status"] == "fail"
    assert s13(need_mib, **missing)["status"] == "ok"
    assert s13(0)["status"] == "ok", "S14 verified: the space is no longer needed"
    assert s13(None)["status"] == "ok"
    got = s13(None, **missing)
    assert got["status"] == "unknown" and "not known" in got["detail"], got


def ec_s6_a_full_disk_fails_with_the_needed_gb():
    need_gb = f"{catalog.disk_need_bytes(chat(), _NOWHERE) / GIB:.1f} GB"
    got = checks(ready(setup=setup(disk_free_mib=0), models_dir=_NOWHERE, hash_cache={}))["S13"]
    assert got["status"] == "fail" and need_gb in got["detail"], (got, need_gb)
    assert got["fix"]["kind"] == "guide" and need_gb in got["fix"]["text"], got["fix"]


# ---- T-45 (catalog Phase 3, slice 3a): S13 and S14 over the job and the shared disk rule -----
def _unverified_models():
    """The chat entry's pinned file on disk at its size with no hash-cache row: the laptop's
    state before Verify (spike Part C)."""
    folder = os.path.join(_TMP, "unverified-models")
    for pin in chat()["files"]:
        path = os.path.join(folder, *pin["path"].split("/"))
        os.makedirs(os.path.dirname(path), exist_ok=True)
        sparse_file.make(path, pin["size"])
    return folder


def _job(state, error=None, **over):
    return dict({"id": "j1", "entry": CHAT_ID, "state": state, "error": error,
                 "bytes_done": 3 * GIB, "bytes_total": chat()["files"][0]["size"],
                 "bytes_hashed": 0, "lm_status": "downloading", "step_detail": ""}, **over)


def t45_s14_follows_the_hash_cache_and_the_job():
    folder = _unverified_models()
    # bug_release_install_fresh_findings D3: every file on disk at its pinned size with no
    # record is "on disk, not verified yet", fixed by the confirmed Verify now (A5;
    # test_setup_verify_chat.py). Files that are not all on disk keep the catalog link.
    got = checks(ready(models_dir=folder, hash_cache={}))["S14"]
    assert got["status"] == "fail" and sc.ON_DISK_UNVERIFIED in got["detail"], got
    assert got["fix"]["kind"] == "act" and got["fix"]["action"] == "A5", got["fix"]
    assert "sha256" in got["fix"]["text"], got["fix"]
    got = checks(ready(models_dir=_NOWHERE, hash_cache={}))["S14"]
    assert got["fix"]["kind"] == "link" and got["fix"]["href"] == "#catalog", got["fix"]
    assert "Install" in got["fix"]["text"] and "Verify" in got["fix"]["text"], got["fix"]
    assert checks(ready())["S14"]["status"] == "ok", "the Runner-written row: ok"
    got = checks(ready(models_dir=_NOWHERE, hash_cache={}, job=_job("downloading")))["S14"]
    assert got["status"] == "waiting" and "downloading" in got["detail"], got
    assert "3.0 GB of" in got["detail"], got["detail"]
    assert got["fix"]["kind"] == "link" and got["fix"]["href"] == "#catalog", \
        "a running job still links to the card that shows its progress"
    got = checks(ready(models_dir=folder, hash_cache={},
                       job=_job("verifying", bytes_hashed=GIB)))["S14"]
    assert got["status"] == "waiting" and "verifying" in got["detail"], got
    got = checks(ready(models_dir=folder, hash_cache={}, job=_job("checking")))["S14"]
    assert got["status"] == "waiting", got
    reason = ("wrong size: /m/x.gguf, 5 of 9 bytes; LM Studio reports it as downloaded, so "
              "remove it in LM Studio (My Models) and press Install again")
    got = checks(ready(models_dir=folder, hash_cache={}, job=_job("failed", reason)))["S14"]
    assert got["status"] == "fail" and reason in got["detail"], got
    got = checks(ready(models_dir=folder, hash_cache={},
                       job=_job("interrupted", "LM Studio stopped downloading (last status: "
                                "failed); press Install to continue")))["S14"]
    assert got["status"] == "fail" and "stopped downloading" in got["detail"], got
    # A job for another entry, or a dismissed one (None), does not decide S14.
    got = checks(ready(models_dir=folder, hash_cache={},
                       job=_job("downloading", entry="another-entry")))["S14"]
    assert got["status"] == "fail" and sc.ON_DISK_UNVERIFIED in got["detail"], got
    # A verified file wins over an old failed job.
    assert checks(ready(job=_job("failed", "hash mismatch: x")))["S14"]["status"] == "ok"
    # S15 still needs S14 (its rule is slice 3b's).
    assert checks(ready(models_dir=folder, hash_cache={}))["S15"]["status"] == "waiting"


def t45_s14_names_a_wrong_size_file_with_no_job():
    folder = os.path.join(_TMP, "wrong-size-models")
    pin = chat()["files"][0]
    path = os.path.join(folder, *pin["path"].split("/"))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    sparse_file.make(path, pin["size"] - 7)
    got = checks(ready(models_dir=folder, hash_cache={}))["S14"]
    assert got["status"] == "fail" and catalog.WRONG_SIZE in got["detail"], got
    assert "remove it in LM Studio" in got["detail"], got["detail"]


def t45_s13_reads_the_jobs_own_disk_rule():
    folder = _unverified_models()
    got = checks(ready(setup=setup(disk_free_mib=1), models_dir=folder, hash_cache={}))["S13"]
    assert catalog.disk_need_bytes(chat(), folder) == 0
    assert got["status"] == "ok", "every file on disk: nothing left to download"
    need = catalog.disk_need_bytes(chat(), _NOWHERE)
    got = checks(ready(setup=setup(disk_free_mib=need // (1024 * 1024) + 1),
                       models_dir=_NOWHERE, hash_cache={}))["S13"]
    assert got["status"] == "ok" and f"{need / GIB:.1f} GB" in got["detail"], got
    assert got["detail"].endswith(catalog.disk_note(chat())), got["detail"]
    assert catalog.PROJECTOR_DISK_NOTE in got["detail"], "the uncounted projector is named"
    assert not hasattr(sc, "DISK_MARGIN_BYTES"), "one disk rule: catalog's"
    assert not hasattr(sc, "_disk_need_bytes"), "one disk rule: catalog's"


# ---- T-S08 (rows half): LM Link peers seen in discovery --------------------------------------
def t_s08_a_peer_row_means_peers_seen():
    with open(os.path.join(FIXTURES, "lms_ps_idle_remote.json")) as f:
        ps = json.load(f)
    rows = ms.merge_discovery(API, True, ms.Listings(ps=ps, ls=[]))["rows"]
    assert any(str(r["location"]).startswith("link:") for r in rows), "the fixture has a peer"
    link = sf.link_fact(True, rows)
    assert link["state"] == "on" and link["peers_seen"] is True, link
    by = checks(ready(setup=setup(link=link)))
    assert by["S9"]["status"] == "warn", by["S9"]           # D-S8 = B: a privacy warning
    local_only = sf.link_fact(True, [r for r in rows if r["location"] == "local"])
    assert local_only["state"] == "unknown" and local_only["peers_seen"] is False, local_only
    assert local_only["reason"], "an unknown always says why"
    assert sf.link_fact(False, rows) == {
        "state": "unknown", "peers_seen": False, "reason": sf.NOT_READ_VIEW_ONLY}, "FR-S9"


# ---- T-S09: the per-OS fix table ------------------------------------------------------------
def t_s09_every_check_has_a_linux_and_a_windows_fix_row():
    assert set(fx.FIXES) == {"Linux", "Windows"}, set(fx.FIXES)
    for system in ("Linux", "Windows"):
        table = fx.FIXES[system]
        assert set(table) == set(WANT_IDS), (system, set(table) ^ set(WANT_IDS))
        for check_id, fix in table.items():
            assert fix.kind in ("act", "guide", "link") and fix.text, (system, check_id)
            verified = system == "Linux" or check_id in WINDOWS_VERIFIED
            assert fix.verified is verified, (system, check_id)
            assert (fix.action_id is not None) == (fix.kind == "act"), (system, check_id)
            assert (fix.href is not None) == (fix.kind == "link"), (system, check_id)
        kinds = {i: f.kind for i, f in table.items()}
        assert {i for i, k in kinds.items() if k == "act"} == {"S5", "S6", "S9"}, kinds
        assert {i for i, k in kinds.items() if k == "link"} == {"S1b", "S14", "S15", "S16"}, \
            kinds
    windows = fx.FIXES["Windows"]
    assert {i for i, f in windows.items() if f.verified} == WINDOWS_VERIFIED
    assert all(windows[i].kind == "guide" for i in WINDOWS_VERIFIED), \
        "no Windows action is offered before it was run there"
    # The owner's decision: IgorLM's config is under the user's profile on Windows too.
    assert ".config" in windows["S1a"].text and "LOCALAPPDATA" not in windows["S1a"].text
    assert fx.FIXES["Linux"]["S0"].text == windows["S0"].text and "Windows" in windows["S0"].text
    # Phase 2b: the rows for an engine IgorLM does not manage, and for no enabled engine.
    wanted = {fx.OFF_LOOPBACK: {"S6", "S7"}, fx.NONE_ENABLED: {"S6"}}
    assert set(fx.ENGINE_FIXES) == set(wanted), set(fx.ENGINE_FIXES)
    for variant, ids in wanted.items():
        assert set(fx.ENGINE_FIXES[variant]) == set(fx.FIXES), variant
        for system, verified in (("Linux", True), ("Windows", False)):
            table = fx.ENGINE_FIXES[variant][system]
            assert set(table) == ids, (variant, system, set(table))
            for check_id, fix in table.items():
                assert fix.kind in ("guide", "link") and fix.text, "never an action there"
                assert fix.verified is verified and fix.action_id is None, (system, check_id)
                assert (fix.href is not None) == (fix.kind == "link"), (system, check_id)
                assert "{api}" not in fix.text, "these rows name the engine, not one address"
            assert fx.fix_for(system, "S2", variant) == fx.fix_for(system, "S2")
    off = fx.ENGINE_FIXES[fx.OFF_LOOPBACK]["Linux"]
    assert fx.fix_for("Linux", "S6", fx.OFF_LOOPBACK) is off["S6"]
    assert "{engine_label}" in off["S6"].text and "{engine_url}" in off["S6"].text, off["S6"]
    assert "{engine_label}" in off["S7"].text and "{engine_url}" in off["S7"].text, off["S7"]
    assert fx.fix_for("Linux", "S6") is fx.FIXES["Linux"]["S6"]
    # Phase 3: turning LM Link on again (A3) is S9's row once IgorLM turned it off.
    assert set(fx.LINK_FIXES) == {fx.LINK_ON}, set(fx.LINK_FIXES)
    for system, verified in (("Linux", True), ("Windows", False)):
        row = fx.LINK_FIXES[fx.LINK_ON][system]["S9"]
        assert row.kind == "act" and row.action_id == fx.LINK_ON and row.verified is verified
    assert fx.fix_for("Linux", "S9", fx.LINK_ON).action_id == fx.LINK_ON
    assert fx.fix_for("Windows", "S9", fx.LINK_ON) is None, "a draft is never shown"


def t_s09_unverified_windows_rows_are_never_shown():
    broken = ready(lmstudio=lm(found=False, lms=None, installs=[], running=False,
                               api_up=False), setup=setup(compat_api_up=False))
    linux = checks(broken, "Linux")
    assert any(c["fix"] for c in linux.values())
    for system, shown in (("Windows", WINDOWS_VERIFIED), ("Plan9", set())):
        by = checks(broken, system)
        fixed = {c["id"] for c in by.values() if c["fix"] is not None}
        assert fixed <= shown, (system, fixed - shown)
        assert {i: c["status"] for i, c in by.items()} == \
            {i: c["status"] for i, c in linux.items()}, "the judges do not depend on the system"
        assert by["S2"]["status"] == "fail" and by["S6"]["status"] == "fail", by
        assert by["S6"]["fix"] is None, "S6's Windows row is a draft: starting LM Studio"
        remote = checks(_nothing_local(api_up=False), system)
        assert [c["id"] for c in remote.values() if c["fix"] is not None] == [], (system, remote)
        assert remote["S6"]["status"] == "fail", remote["S6"]
    # A verified Windows row is shown, with Windows' own text and never Linux's.
    s2 = checks(broken, "Windows")["S2"]["fix"]
    assert s2["kind"] == "guide" and s2["url"] == fx.WINDOWS_DOWNLOAD, s2
    assert fx.WINDOWS_DOWNLOAD in s2["text"] and "curl" not in s2["text"], s2
    off_path = checks(ready(setup=setup(cli_on_path=None)), "Windows")["S4"]
    assert off_path["status"] == "warn", off_path
    assert catalog.install_guidance("Windows")["bootstrap"] in off_path["fix"]["text"], off_path
    assert "lms.exe bootstrap" in off_path["fix"]["text"], off_path
    no_gpu = checks(ready(machine=machine(kind="unknown")), "Windows")["S11"]
    assert no_gpu["status"] == "unknown" and fx.NVIDIA_DRIVERS in no_gpu["fix"]["text"], no_gpu
    assert "sudo" not in no_gpu["fix"]["text"], no_gpu


# ---- T-S16, EC-S14: the summary file --------------------------------------------------------
def t_s16_the_summary_file_is_written_atomically():
    with tempfile.TemporaryDirectory() as d:
        state = os.path.join(d, "state")
        result = sc.evaluate(ready(lmstudio=lm(lms=None), setup=setup(cli_on_path=None)),
                             "Linux")
        assert sc.write_summary(result, state) is True
        assert os.listdir(state) == [sc.SUMMARY_FILE], os.listdir(state)
        path = os.path.join(state, sc.SUMMARY_FILE)
        if hostfiles.MODES_ENFORCED:       # elsewhere the user's profile keeps it private
            assert stat.S_IMODE(os.stat(path).st_mode) == 0o600
        with open(path) as f:
            doc = json.load(f)
        assert doc["counts"] == result["counts"] and doc["ready"] is False, doc
        assert doc["failing"] == ["S3"], doc
        assert doc["time"].endswith("Z") and doc["fingerprint"] == result["fingerprint"], doc
        assert sc.read_summary(state) == doc
        assert sc.write_summary(sc.evaluate(ready(), "Linux"), state) is True
        assert os.listdir(state) == [sc.SUMMARY_FILE], "no .bak and no tmp left behind"
        assert sc.read_summary(state)["ready"] is True
        line = sc.doctor_line(state)
        assert line.startswith("setup      : 16 of 18 checks ok, ready — "), line
        assert "igorlmctl setup" in line
        with open(path, "w") as f:
            json.dump(dict(doc, failing=7), f)
        assert sc.read_summary(state) is None, "an odd summary file is not trusted"
        assert "setup summary not written" in sc.doctor_line(state)


def _unwritable(folder):
    """Stage `folder` so that no summary can be written in it or below it, the way this
    system can be made to refuse that; returns the undo. Linux: the folder's mode refuses
    both. Windows, where a folder's mode stops nobody: a folder holds the summary's own name,
    so the finished file cannot take its place, and a file holds the name `sub`, so no state
    folder can be made below it."""
    if hostfiles.MODES_ENFORCED:
        os.chmod(folder, 0o500)
        return lambda: os.chmod(folder, 0o700)
    blocker, sub = os.path.join(folder, sc.SUMMARY_FILE), os.path.join(folder, "sub")
    os.makedirs(blocker)
    open(sub, "w").close()
    return lambda: (os.rmdir(blocker), os.remove(sub))


def ec_s14_an_unwritable_summary_never_breaks_the_evaluation():
    if hostfiles.MODES_ENFORCED and hostprocs.me() == 0:
        print("   (running as root: a read-only directory cannot be staged, skipped)")
        return
    with tempfile.TemporaryDirectory() as d:
        locked = os.path.join(d, "locked")
        os.makedirs(locked)
        undo = _unwritable(locked)
        try:
            result = sc.evaluate(ready(), "Linux")
            assert sc.write_summary(result, locked) is False
            assert sc.write_summary(result, os.path.join(locked, "sub", "state")) is False
            assert sc.read_summary(locked) is None
            line = sc.doctor_line(locked)
            assert line.startswith("setup      : ") and "setup summary not written" in line
            with open(os.path.join(d, "junk.json"), "w") as f:
                f.write("{not json")
            os.makedirs(os.path.join(d, "bad"))
            os.replace(os.path.join(d, "junk.json"), os.path.join(d, "bad", sc.SUMMARY_FILE))
            assert sc.read_summary(os.path.join(d, "bad")) is None
            assert "setup summary not written" in sc.doctor_line(os.path.join(d, "bad"))
        finally:
            undo()
        panel = view_only_panel(locked)
        undo = _unwritable(locked)
        try:
            assert panel.state()["setup"]["checks"], "Panel.state() still answers"
        finally:
            undo()


# ---- the edge cases over real temp trees ----------------------------------------------------
def _panel_setup(state_dir, **environ):
    """(checks by id, Panel.state()'s payload) of a real view-only Panel under `environ`.
    The payload's checklist is judged with this system's own fix table (Panel passes the
    system it runs on). The checks returned are the SAME facts judged with Linux's table, the
    one whose every row is verified, so what a test says about a fix holds on either system;
    the statuses and details are the same in both, which is asserted here."""
    with env(**environ):
        panel = view_only_panel(state_dir)
        payload = panel.state()
        facts = panel.facts()
    native = payload["setup"]
    assert native["system"] == NATIVE, native["system"]
    result = sc.evaluate(cp.setup_input(facts, catalog.load()[0]), "Linux")
    told = [(c["id"], c["status"], c["detail"]) for c in result["checks"]]
    assert told == [(c["id"], c["status"], c["detail"]) for c in native["checks"]], \
        "the judges do not depend on the system"
    for check in native["checks"]:
        row = fx.fix_for(NATIVE, check["id"])
        assert check["fix"] is None or (row is not None and row.verified), check
    return {c["id"]: c for c in result["checks"]}, payload


def ec_s1_lms_present_but_lm_studio_home_missing():
    with tempfile.TemporaryDirectory() as d:
        lms = _exe(os.path.join(d, "cli", "bin", "lms"))
        by, payload = _panel_setup(os.path.join(d, "state"), IGORLM_LMS=lms,
                                   IGORLM_LMSTUDIO_HOME=os.path.join(d, "absent-home"))
        assert by["S2"]["status"] == "ok" and by["S3"]["status"] == "ok", (by["S2"], by["S3"])
        assert payload["lmstudio"]["models_dir"] == os.path.join(d, "absent-home", "models")
        assert by["S13"]["status"] == "unknown", by["S13"]
        assert by["S14"]["status"] == "fail", by["S14"]


def ec_s2_a_malformed_settings_json_falls_back():
    with tempfile.TemporaryDirectory() as d:
        home = os.path.join(d, "lms-home")
        os.makedirs(os.path.join(home, "models"))
        with open(os.path.join(home, "settings.json"), "w") as f:
            f.write("{ this is not json")
        lms = _exe(os.path.join(home, "bin", "lms"))
        by, payload = _panel_setup(os.path.join(d, "state"), IGORLM_LMS=lms,
                                   IGORLM_LMSTUDIO_HOME=home)
        assert payload["lmstudio"]["models_dir"] == os.path.join(home, "models")
        assert list(by) == WANT_IDS, "the checklist is complete"
        assert by["S13"]["status"] in ("ok", "fail"), "a real disk reading of the fallback dir"
        assert "GB free" in by["S13"]["detail"], by["S13"]


def ec_s3_no_nvidia_smi_is_unknown_not_fail():
    with tempfile.TemporaryDirectory() as d:
        home = os.path.join(d, "lms-home")
        lms = _exe(os.path.join(home, "bin", "lms"))
        by, payload = _panel_setup(os.path.join(d, "state"), IGORLM_LMS=lms,
                                   IGORLM_LMSTUDIO_HOME=home,
                                   IGORLM_NVIDIA_SMI=os.path.join(_NOWHERE, "nvidia-smi"))
        assert payload["lmstudio"]["machine"]["accelerator"]["kind"] == "unknown"
        assert by["S11"]["status"] == "unknown", by["S11"]
        assert by["S12"]["status"] == "unknown", by["S12"]
        assert by["S12"]["detail"] == catalog.runtime_verdict(chat(), None)[1], by["S12"]


def ec_s4_a_bridge_address_engine_is_view_only_and_reads_no_lms():
    applies = lmstudio.applies(["http://172.17.0.1:1234/v1"])       # pure: no network
    assert applies is False
    runner = sf.gated_runner(None, lambda: applies)   # None: a call through would raise
    rc, out = runner("link", "status")
    assert rc != 0 and out == sf.NOT_READ_VIEW_ONLY, (rc, out)
    assert runner("ps", "--json")[0] != 0, "no lms verb at all on a view-only host"
    with tempfile.TemporaryDirectory() as d:
        host = sf.host_facts(lmstudio_locate, {"supported": True, "models_dir": d},
                             env={"PATH": d, "HOME": d})
        extra = sf.extra(host, applies, [local_row()], None)
    assert extra["link"]["state"] == "unknown", extra
    assert extra["link"]["reason"] == sf.NOT_READ_VIEW_ONLY, extra
    by = checks(ready(applies=applies, setup=extra, lmstudio=lm(
        api="http://172.17.0.1:1234", api_up=False, running=False)))
    assert by["S1b"]["status"] == "n/a", by["S1b"]
    assert by["S9"]["status"] == "unknown", by["S9"]
    assert "not read on a view-only host" in by["S9"]["detail"], by["S9"]
    assert by["S5"]["status"] == "n/a" and by["S5"]["fix"] is None, by["S5"]
    fix = by["S6"]["fix"]
    assert by["S6"]["status"] == "fail" and fix["kind"] == "link", by["S6"]
    assert "http://172.17.0.1:1234" in fix["text"] and "action" not in fix, fix
    # A bridge address is this machine's own LM Studio: nothing may say it is somewhere else.
    assert "another machine" not in json.dumps(by) and "that machine" not in fix["text"], by


def ec_s9_macos_is_not_yet_and_shows_nothing():
    with tempfile.TemporaryDirectory() as d:
        lm_facts = catalog.lmstudio_facts(lmstudio_locate, lmstudio.runtime_selected,
                                          env={"HOME": d, "PATH": d}, system="Darwin", home=d)
        assert lm_facts["supported"] is False
        host = sf.host_facts(lmstudio_locate, lm_facts, env={"PATH": d, "HOME": d},
                             system="Darwin")
        extra = sf.extra(host, False, [], None)
    assert extra["cli_on_path"] is None and extra["disk_free_mib"] is None, extra
    facts = ready(lmstudio=cp.lmstudio_section(lm_facts, API, False, machine(kind="unknown")),
                  setup=extra, applies=False)
    result = sc.evaluate(facts, "Darwin")
    by = {c["id"]: c for c in result["checks"]}
    assert by["S0"]["status"] == "n/a" and "not supported on this OS yet" in by["S0"]["detail"]
    assert {c["status"] for c in by.values()} == {"n/a"}, by
    assert all(c["fix"] is None for c in by.values()), "no other system's text is shown"
    text = json.dumps(result)
    for table in fx.FIXES.values():
        for row in table.values():
            assert row.text not in text
    assert result["ready"] is False and sc.exit_code(result) == 1


def ec_s9_windows_evaluates_over_a_real_tree_read_by_windows_rules():
    """Windows is judged for real: an LM Studio home laid out as LM Studio lays it out on
    Windows (bin\\lms.exe, the location file's keys as LM Studio 0.3.39 wrote them), read by
    the locator's Windows rules (so this runs on Linux too), judged by the same judges, with
    Windows' own fix rows and never Linux's text."""
    with tempfile.TemporaryDirectory() as d:
        user = os.path.join(d, "u")
        lm_home = os.path.join(user, ".lmstudio")
        lms = _exe(os.path.join(lm_home, "bin", "lms.exe"))
        app = _exe(os.path.join(d, "Program Files", "LM Studio", "LM Studio.exe"))
        os.makedirs(os.path.join(lm_home, "models"))
        os.makedirs(os.path.join(lm_home, ".internal"))
        with open(os.path.join(lm_home, ".internal", "app-install-location.json"), "w") as f:
            json.dump({"path": app, "argv": [app, "--run-as-service"], "cwd": d}, f)
        environ = {"HOME": user, "PATH": os.path.dirname(lms)}
        lm_facts = catalog.lmstudio_facts(lmstudio_locate, lmstudio.runtime_selected,
                                          env=environ, system="Windows", home=user)
        assert lm_facts["supported"] is True and lm_facts["guidance"] is None, lm_facts
        assert (lm_facts["lms"], lm_facts["app"], lm_facts["kind"]) == \
            (lms, app, "desktop-app"), lm_facts
        host = sf.host_facts(lmstudio_locate, lm_facts, env=environ, system="Windows")
        assert host["cli_on_path"] == lms and isinstance(host["disk_free_mib"], int), host
        off_path = sf.host_facts(lmstudio_locate, lm_facts, env={"HOME": user, "PATH": d},
                                 system="Windows")
        assert off_path["cli_on_path"] is None, off_path
    section = cp.lmstudio_section(lm_facts, API, True, machine())
    result = sc.evaluate(ready(lmstudio=section, setup=setup(**host)), "Windows")
    by = {c["id"]: c for c in result["checks"]}
    assert result["system"] == "Windows" and by["S0"]["status"] == "ok", by["S0"]
    assert by["S2"]["status"] == "ok" and app in by["S2"]["detail"], by["S2"]
    assert by["S3"]["status"] == "ok" and lms in by["S3"]["detail"], by["S3"]
    assert by["S4"]["status"] == "ok" and lms in by["S4"]["detail"], by["S4"]
    assert by["S5"]["status"] == "warn" and by["S5"]["fix"] is None, \
        "not running; and starting it is not offered on Windows before that was run there"
    assert {c["status"] for c in by.values()} <= {"ok", "warn", "unknown", "n/a"}, by
    assert result["ready"] is True and sc.exit_code(result) == 2, result["counts"]
    # The same machine with lms off PATH: the warning carries Windows' own verified fix.
    warned = sc.evaluate(ready(lmstudio=section, setup=setup(**off_path)), "Windows")
    s4 = {c["id"]: c for c in warned["checks"]}["S4"]
    assert s4["status"] == "warn" and lms in s4["detail"], s4
    assert "cmd /c %USERPROFILE%/.lmstudio/bin/lms.exe bootstrap" in s4["fix"]["text"], s4
    text = json.dumps([result, warned])
    for linux_only in ("sudo", "./install.sh", "~/.lmstudio", "curl ", "app menu"):
        assert linux_only not in text, linux_only
    for check_id, row in fx.FIXES["Windows"].items():
        if not row.verified:
            assert row.text not in text, (check_id, "a draft is never shown")


def ec_s12_no_backends_toml_is_s1as_failure_not_view_only():
    with tempfile.TemporaryDirectory() as d:
        absent = dict(IGORLM_BACKENDS=os.path.join(d, "absent", "backends.toml"),
                      IGORLM_LMSTUDIO_HOME=os.path.join(d, "no-lms-home"))
        bare, _payload = _panel_setup(os.path.join(d, "state"), **absent)
        by, payload = _panel_setup(os.path.join(d, "state"), **absent,
                                   IGORLM_LMS=_exe(os.path.join(d, "cli", "bin", "lms")))
    # L2: without LM Studio there is nothing to start, so S6 offers no action at all.
    assert bare["S2"]["status"] == "fail" and bare["S6"]["status"] == "fail", bare["S6"]
    assert bare["S6"]["fix"] is None and bare["S1b"]["status"] == "n/a", bare["S6"]
    assert by["S2"]["status"] == "ok" and "note" not in payload["setup"], by["S2"]
    assert by["S1a"]["status"] == "fail", by["S1a"]
    assert "./install.sh" in by["S1a"]["fix"]["text"], by["S1a"]["fix"]
    shown = {c["id"]: c for c in payload["setup"]["checks"]}["S1a"]["fix"]   # this system's
    assert shown is not None, "this system's own S1a row is shown: both name a real installer"
    installer = "install.cmd" if NATIVE == "Windows" else "./install.sh"
    assert installer in shown["text"], shown
    assert by["S1b"]["status"] == "n/a", by["S1b"]
    assert catalog.MANAGED_ELSEWHERE not in by["S1b"]["detail"], by["S1b"]
    fix = by["S6"]["fix"]
    assert by["S6"]["status"] == "fail" and fix["kind"] == "act", by["S6"]
    assert fix["enabled"] is False and catalog.MANAGED_ELSEWHERE not in fix["reason"], fix
    assert fix["reason"] == by["S1a"]["detail"], (fix, by["S1a"])
    assert payload["setup"]["ready"] is False


def t_task14_panel_facts_carry_the_new_facts_and_write_the_summary():
    with tempfile.TemporaryDirectory() as d:
        state = os.path.join(d, "state")
        with env(IGORLM_LMSTUDIO_HOME=os.path.join(d, "no-lms-home")):
            panel = view_only_panel(state)
            facts = panel.facts()
            payload = panel.state()
        assert set(facts["setup"]) == {"cli_on_path", "disk_free_mib", "compat_api_up", "link",
                                       "engines", "launch", "link_last", "owner", "interfaces"}
        assert facts["setup"]["owner"] is None, "no owner port on this Panel: S17/S18 not read"
        assert facts["setup"]["launch"] is None, "view-only: no launch preview is asked"
        assert facts["setup"]["link_last"] is None, "no setup action was ever journaled here"
        assert facts["setup"]["engines"] == [], "no backends.toml here: no engine to ask"
        assert facts["setup"]["compat_api_up"] is False, "REST v1 down: the compat API was asked"
        assert facts["applies"] is False and facts["engines"]["count"] >= 0, facts["engines"]
        assert sc.read_summary(state)["fingerprint"] == payload["setup"]["fingerprint"]
        before = copy.deepcopy(payload["setup"])
        assert sc.evaluate(dict(facts, approved_chat=chat()), NATIVE)["checks"] == \
            before["checks"], "Panel.state() is evaluate() over Panel.facts()"


# ---- Phase 2b: every enabled engine gates "ready" (FR-S11, D-S10 = A) -----------------------
HOME_SERVER = dict(name="home", url=REMOTE, label="Home server")
SPARE = dict(name="spare", url=REMOTE2, label="Spare box")


def up(engine=HOME_SERVER, **over):
    return row(**dict(engine, **over))


def down(engine=SPARE, **over):
    return row(**dict(engine, api_up=False, compat=False, **over))


def pre04(engine=SPARE, **over):
    return row(**dict(engine, api_up=False, compat=True, **over))


def loop(**over):
    return row(**dict({"name": "local", "url": API}, **over))


def _result(facts, system="Linux"):
    result = sc.evaluate(facts, system)
    return result, {c["id"]: c for c in result["checks"]}


def t_s23_view_only_with_one_engine_up_and_one_down_is_not_ready():
    """The quality gate's open HIGH, case (a)."""
    result, by = _result(_nothing_local(engine_rows=[up(), down()]))
    s6 = by["S6"]
    assert s6["status"] == "fail" and s6["blocking"] is True, s6
    assert "Spare box" in s6["detail"] and REMOTE2 in s6["detail"], s6
    assert "Home server" not in s6["detail"] and REMOTE not in s6["detail"], s6
    assert "1 of 2" in s6["detail"], s6
    assert result["ready"] is False and sc.exit_code(result) == 1, sc.render_text(result)
    assert "S6" in sc.summary_document(result)["failing"]
    # The order does not matter: the engine that is down is the one named.
    result, by = _result(_nothing_local(engine_rows=[down(), up()]))
    assert by["S6"]["status"] == "fail" and result["ready"] is False, by["S6"]
    assert "Spare box" in by["S6"]["detail"] and "Home server" not in by["S6"]["detail"]


def t_s24_the_discovery_address_no_longer_decides_ready():
    """The HIGH's case (b), and its mirror EC-S19."""
    rows = [down(HOME_SERVER), down()]
    for applies in (False, True):
        result, by = _result(ready(rows, applies=applies, lmstudio=lm(api=API, api_up=True)))
        assert by["S6"]["status"] == "fail" and result["ready"] is False, (applies, by["S6"])
        assert API not in by["S6"]["detail"], "the address that answers is not an engine"
        assert "2 of 2" in by["S6"]["detail"], by["S6"]
    # EC-S19: the discovery address is no engine's and does not answer; every engine does.
    result, by = _result(_nothing_local(engine_rows=[up(), up(SPARE)], compat=False,
                                        api=BRIDGE, api_up=False))
    assert by["S6"]["status"] == "ok" and by["S7"]["status"] == "ok", (by["S6"], by["S7"])
    assert result["ready"] is True and sc.exit_code(result) == 0, sc.render_text(result)
    ok, reason = catalog.catalog_actions_allowed(True, False, BRIDGE)
    assert ok is False and BRIDGE in reason, "the catalog's own gate still judges its address"


def t_s25_s6_and_s7_carry_one_line_per_engine_in_rank_order():
    engines = [{"name": "local", "url": API}, dict(HOME_SERVER), dict(SPARE)]
    rows = sf.engine_rows(engines, {API: (True, None), REMOTE: (True, None),
                                    REMOTE2: (True, None)})
    assert [r["label"] for r in rows] == ["local engine", "Home server", "Spare box"], rows
    assert [r["loopback"] for r in rows] == [True, False, False], rows
    assert set(rows[0]) == {"name", "label", "url", "loopback", "api_up", "compat_api_up",
                            "location"}
    assert rows == [loop(), up(), up(SPARE)], "the fixture rows are the real function's"
    assert sf.engine_rows([dict(SPARE)], {REMOTE2: (False, True)}) == [pre04()]
    result, by = _result(ready(rows))
    for check_id in ("S6", "S7"):
        lines = by[check_id]["engines"]
        assert [e["label"] for e in lines] == ["local engine", "Home server", "Spare box"]
        assert [e["url"] for e in lines] == [API, REMOTE, REMOTE2], lines
        for line in lines:
            assert set(line) == {"label", "url", "status", "detail"}, line
            assert line["status"] == "ok" and line["detail"], line
    assert by["S6"]["status"] == "ok" and "3" in by["S6"]["detail"], by["S6"]
    assert result["ready"] is True, sc.render_text(result)
    assert [c["id"] for c in result["checks"] if "engines" in c] == ["S6", "S7"]
    # A line says what was found at that engine, and how long IgorLM waited for one that
    # does not answer.
    _result2, by = _result(ready([loop(), down(), pre04(HOME_SERVER)]))
    s6 = {e["label"]: e for e in by["S6"]["engines"]}
    assert s6["local engine"]["status"] == "ok" and s6["Spare box"]["status"] == "fail", s6
    assert "does not answer" in s6["Spare box"]["detail"], s6
    assert f"{sf.API_TIMEOUT_S:g} s" in s6["Spare box"]["detail"], s6
    assert s6["Home server"]["status"] == "ok", "an older LM Studio still answers (S7's fact)"
    s7 = {e["label"]: e for e in by["S7"]["engines"]}
    assert s7["local engine"]["status"] == "ok" and s7["Home server"]["status"] == "fail", s7
    assert s7["Spare box"]["status"] == "waiting", s7
    json.dumps(by)


def t_s26_the_fix_follows_the_first_failing_engine():
    # Not on loopback: the link text, naming that engine and how to stop it counting.
    _r, by = _result(ready([loop(), down(), down(HOME_SERVER)]))
    fix = by["S6"]["fix"]
    assert fix["kind"] == "link" and fix["href"] == "#models" and "action" not in fix, fix
    assert "Spare box" in fix["text"] and REMOTE2 in fix["text"], fix
    assert "disable it" in fix["text"] and "Home server" not in fix["text"], fix
    assert "server start" not in fix["text"], fix
    # On loopback, on a managed host with LM Studio installed: the start action (disabled
    # here only because this fact dict carries no launch preview).
    _r, by = _result(ready([loop(api_up=False, compat=False), down()]))
    fix = by["S6"]["fix"]
    assert fix["kind"] == "act" and fix["action"] == fx.START_SERVER, fix
    assert fix["enabled"] is False and "server start" in fix["text"], fix
    # On loopback, LM Studio not installed: nothing to start (L2).
    _r, by = _result(ready([loop(api_up=False, compat=False)],
                           lmstudio=lm(found=False, lms=None, installs=[], running=False)))
    assert by["S6"]["status"] == "fail" and by["S6"]["fix"] is None, by["S6"]
    # A view-only host: never an action, for any mix of rows.
    for rows in ([down()], [loop(api_up=False, compat=False)], [up(), down()],
                 [loop(api_up=False, compat=False), down()], [pre04()], [loop(), pre04()],
                 [loop(api_up=False, compat=True)]):
        result, by = _result(ready(rows, applies=False))
        fixes = [c["fix"] for c in by.values() if c["fix"]]
        assert not [f for f in fixes if f["kind"] == "act"], (rows, fixes)
        assert "server start" not in json.dumps(result), rows
        failing = "S6" if by["S6"]["status"] == "fail" else "S7"
        assert by[failing]["status"] == "fail" and rows[-1]["url"] in json.dumps(by[failing])
    # S7's fix follows the first engine that is older than 0.4, the same way.
    _r, by = _result(ready([loop(), pre04()]))
    assert by["S7"]["fix"]["kind"] == "guide", by["S7"]
    assert "Spare box" in by["S7"]["fix"]["text"] and REMOTE2 in by["S7"]["fix"]["text"]
    assert "daemon update" not in by["S7"]["fix"]["text"], "no command for this machine"
    _r, by = _result(ready([loop(api_up=False, compat=True), up()]))
    assert "daemon update" in by["S7"]["fix"]["text"], "this machine's own LM Studio: as before"


def t_s27_s7_is_judged_per_engine():
    result, by = _result(ready([up(), pre04()], applies=False))
    assert by["S6"]["status"] == "ok", by["S6"]
    s7 = by["S7"]
    assert s7["status"] == "fail" and "older than 0.4" in s7["detail"], s7
    assert "Spare box" in s7["detail"] and REMOTE2 in s7["detail"], s7
    assert "Home server" not in s7["detail"], s7
    assert result["ready"] is False and sc.exit_code(result) == 1
    result, by = _result(ready([up(), pre04(), down(dict(name="third", url=BRIDGE))],
                               applies=False))
    assert by["S6"]["status"] == "fail" and BRIDGE in by["S6"]["detail"], by["S6"]
    assert by["S7"]["status"] == "waiting" and by["S7"]["held_back"] is True, by["S7"]
    assert by["S7"]["fix"] is None, by["S7"]


def t_s28_the_note_names_every_engine_that_was_asked():
    result, _by = _result(_nothing_local(engine_rows=[up(), up(SPARE)]))
    note = result["note"]
    for needle in ("Home server", REMOTE, "Spare box", REMOTE2, catalog.MANAGED_ELSEWHERE):
        assert needle in note, (needle, note)
    assert "the engine address that was asked" not in note, note
    assert note.index("Home server") < note.index("Spare box"), "rank order"
    assert sc.summary_document(result)["note"] == note
    assert note in sc.render_text(result) and note in sc.render_text(result, brief=True)
    # It names them whether or not they answer: it says what was asked, not what was found.
    result, _by = _result(_nothing_local(engine_rows=[up(), down()]))
    assert "Spare box" in result["note"] and REMOTE2 in result["note"], result["note"]
    assert "note" not in sc.evaluate(ready([loop(), up()]), "Linux"), "a managed host has none"


def _strings(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from _strings(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _strings(item)


def _claims_where(text):
    return [w for w in WHERE_CLAIMS if w in text.lower()]


def t_s29_no_text_says_where_an_engine_is():
    """FR-S12, over the whole result: a view-only host's engine may be on another machine or
    behind a bridge address on this one, and every text must be true in both cases."""
    seen = 0
    for url in (BRIDGE, REMOTE):
        engine = dict(name="served", url=url, label="Served")
        for rows in ([up(engine)], [down(engine)], [pre04(engine)],
                     [up(engine), down()], []):
            for local in (True, False):
                facts = ready(rows, applies=False) if local else \
                    _nothing_local(engine_rows=rows)
                result = sc.evaluate(facts, "Linux")
                assert result["note"], "a view-only host"
                texts = list(_strings(result)) + [
                    sc.render_text(result), sc.render_text(result, brief=True)]
                texts += list(_strings(sc.summary_document(result)))
                for text in texts:
                    assert not _claims_where(text), (_claims_where(text), text)
                    seen += 1
                by = {c["id"]: c for c in result["checks"]}
                assert "loopback address" in by["S1b"]["fix"]["text"], by["S1b"]["fix"]
    assert seen > 500, seen
    tables = [fx.FIXES] + list(fx.ENGINE_FIXES.values())
    for table in tables:
        assert set(table) == {"Linux", "Windows"}, set(table)
        for system, rows in table.items():
            for check_id, fix in rows.items():
                assert not _claims_where(fix.text), (system, check_id, fix.text)
    for system in ("Linux", "Windows"):
        assert "loopback address" in fx.FIXES[system]["S1b"].text, system
    assert not _claims_where(catalog.view_only_reason(False)), catalog.view_only_reason(False)
    assert not _claims_where(catalog.MANAGED_ELSEWHERE)


def t_s31_the_terminal_prints_a_line_per_engine_when_it_matters():
    def engine_lines(result, brief=False):
        return [ln for ln in sc.render_text(result, brief).splitlines()
                if ln.startswith("         ") and ("http://" in ln) and "Fix" not in ln
                and ln.lstrip()[0] in "✓✗…!"]

    one = sc.evaluate(ready(), "Linux")
    assert engine_lines(one) == [], "one engine that answers: the row already says it"
    two = sc.evaluate(ready([loop(), up()]), "Linux")
    lines = engine_lines(two)
    assert len(lines) == 4, lines                       # two under S6, two under S7
    assert "local engine" in lines[0] and API in lines[0], lines
    assert "Home server" in lines[1] and REMOTE in lines[1], lines
    text = sc.render_text(two).splitlines()
    s6 = next(i for i, ln in enumerate(text) if " S6 " in ln)
    assert text[s6 + 2] == lines[0] and text[s6 + 3] == lines[1], text[s6:s6 + 5]
    failing = sc.evaluate(ready([loop(api_up=False, compat=False)]), "Linux")
    lines = engine_lines(failing)
    assert len(lines) == 2 and lines[0].lstrip().startswith("✗"), lines   # S6's and S7's
    assert "does not answer" in lines[0], lines
    assert engine_lines(two, brief=True) == [], "the short summary stays one line a check"


def t_s32_the_judges_read_the_rows_and_the_task_leaves_the_balancer_alone():
    path = os.path.join(ROOT, "igorlm", "setup_check.py")
    with open(path, encoding="utf-8") as f:
        tree = ast.parse(f.read(), path)
    functions = {n.name: n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
    readers = sorted(name for name, node in functions.items() if any(
        isinstance(n, ast.Constant) and n.value in ("api_up", "compat_api_up")
        for n in ast.walk(node)))
    # One function reads the discovery address's answer, and one reads a row's; _s6 and _s7
    # read neither themselves.
    assert readers == ["_discovery_row", "_engine_state"], readers
    assert hasattr(sc, "gates_ready"), "D-S10's one rule"
    callers = sorted(name for name, node in functions.items() if any(
        isinstance(n, ast.Call) and getattr(n.func, "id", None) == "_discovery_row"
        for n in ast.walk(node)))
    assert callers == ["_judged_rows"], callers
    # Behaviour: with S1a ok the discovery address is ignored, with S1a not ok it is judged.
    by = checks(ready([down()], lmstudio=lm(api_up=True)))
    assert by["S6"]["status"] == "fail", by["S6"]
    none = dict(engines={"count": 0, "problem": "no config"})
    assert status_of(ready(**none), "S6") == "ok"
    by = checks(ready(lmstudio=lm(api_up=False), setup=setup(compat_api_up=False), **none))
    assert by["S6"]["status"] == "fail" and API in by["S6"]["detail"], by["S6"]
    assert by["S6"]["engines"] == [] and by["S6"]["fix"]["kind"] == "act", by["S6"]
    for name in ("server.py", "balancer.py"):
        with open(os.path.join(ROOT, "igorlm", name), encoding="utf-8") as f:
            text = f.read()
        assert "enabled_engines" not in text and "engine_rows" not in text, name


def ec_s15_no_enabled_engine_is_a_failure_never_ready():
    for applies in (True, False):
        result, by = _result(ready([], applies=applies))
        s6 = by["S6"]
        assert by["S1a"]["status"] == "ok", by["S1a"]
        assert s6["status"] == "fail" and s6["detail"] == sc.NO_ENGINE_ENABLED, s6
        assert "No engine is enabled in your list" in s6["detail"], s6
        assert s6["fix"]["kind"] == "link" and s6["fix"]["href"] == "#models", s6["fix"]
        assert s6["engines"] == [] and by["S7"]["status"] == "waiting", (s6, by["S7"])
        assert result["ready"] is False and sc.exit_code(result) == 1, sc.render_text(result)


def ec_s16_a_managed_host_with_a_remote_engine_down_is_not_ready():
    """D-S10 = A: one rule on every host."""
    result, by = _result(ready([loop(), down()]))
    s6 = by["S6"]
    assert s6["status"] == "fail" and result["ready"] is False, s6
    assert sc.exit_code(result) == 1, sc.render_text(result)
    assert "Spare box" in s6["detail"] and REMOTE2 in s6["detail"], s6
    assert API not in s6["detail"], "the engine that answers is not named as failing"
    assert s6["fix"]["kind"] == "link" and "disable it" in s6["fix"]["text"], s6["fix"]
    assert "note" not in result, "a managed host"
    for view_only in (True, False):
        assert sc.gates_ready(down(), view_only) is True
        assert sc.gates_ready(loop(api_up=False, compat=False), view_only) is True


def ec_s17_a_loopback_and_a_remote_engine_both_down():
    _r, by = _result(ready([loop(api_up=False, compat=False), down()]))
    s6 = by["S6"]
    assert s6["status"] == "fail" and "2 of 2" in s6["detail"], s6
    for needle in ("local engine", API, "Spare box", REMOTE2):
        assert needle in s6["detail"], (needle, s6)
    assert s6["fix"]["kind"] == "act", "the first failing engine, in rank order, is on loopback"
    _r, by = _result(ready([down(), loop(api_up=False, compat=False)]))
    assert by["S6"]["fix"]["kind"] == "link" and "Spare box" in by["S6"]["fix"]["text"]


def ec_s20_a_bridge_address_engine_is_not_on_loopback():
    bridge = row("docker", BRIDGE, api_up=False, compat=False)
    assert bridge["loopback"] is False and lmstudio.applies([BRIDGE + "/v1"]) is False
    result, by = _result(_nothing_local(engine_rows=[bridge]))
    assert result["note"] and by["S1b"]["status"] == "n/a", by["S1b"]
    fix = by["S6"]["fix"]
    assert by["S6"]["status"] == "fail" and fix["kind"] == "link", by["S6"]
    assert BRIDGE in fix["text"] and "docker engine" in fix["text"], fix
    for text in list(_strings(result)) + [sc.render_text(result)]:
        assert not _claims_where(text), text


def ec_s21_a_label_is_shown_as_it_is_and_never_used_as_a_template():
    odd = "{api} 100% {engine_url!r} {0} {} ✓ <b>"
    rows = [row("odd", REMOTE, api_up=False, compat=False, label=odd),
            row("plain", REMOTE2, api_up=False, compat=False)]
    result, by = _result(_nothing_local(engine_rows=rows))
    assert rows[1]["label"] == "plain engine", "no label: `<name> engine`"
    s6 = by["S6"]
    assert odd in s6["detail"] and "plain engine" in s6["detail"], s6
    assert odd in s6["fix"]["text"] and REMOTE in s6["fix"]["text"], s6["fix"]
    assert [e["label"] for e in s6["engines"]] == [odd, "plain engine"], s6["engines"]
    assert odd in result["note"] and odd in sc.render_text(result), result["note"]
    _r, by = _result(_nothing_local(engine_rows=[
        pre04(dict(name="odd", url=REMOTE, label=odd)), up(SPARE)]))
    assert odd in by["S7"]["detail"] and odd in by["S7"]["fix"]["text"], by["S7"]
    # One engine alone: the row reads as it did for one address, and the engine's own line
    # and the fix carry its label.
    _r, by = _result(_nothing_local(engine_rows=[pre04(dict(name="odd", url=REMOTE, label=odd))]))
    assert REMOTE in by["S7"]["detail"] and odd in by["S7"]["fix"]["text"], by["S7"]
    assert by["S7"]["engines"][0]["label"] == odd, by["S7"]["engines"]


def ec_s22_disabling_the_engine_that_is_down_turns_the_next_evaluation_ready():
    before, by = _result(_nothing_local(engine_rows=[up(), down()]))
    assert before["ready"] is False and len(by["S6"]["engines"]) == 2
    after, by = _result(_nothing_local(engine_rows=[up()]))
    assert after["ready"] is True and len(by["S6"]["engines"]) == 1, sc.render_text(after)
    assert REMOTE2 not in json.dumps(after), "the old address's answer is simply not read"
    assert before["fingerprint"] != after["fingerprint"]
    other, _by = _result(_nothing_local(engine_rows=[down(HOME_SERVER), up(SPARE)]))
    assert other["fingerprint"] != before["fingerprint"], "which engine is down is in it"


def t_rt13_s15_sees_the_approved_variant_listed_under_key_at_quant():
    """RT-13 (bug_vision_two_variants, blast radius #18, FR-8): with a second quantization of
    the chat key on disk, LM Studio lists the approved IQ3_XXS as `qwen3.6-35b-a3b@iq3_xxs`
    (the naming V-1 recorded for the vision key). Loaded (from the verified file) and listed
    under that name, S15 is ok; listed but not loaded, it waits; another variant of the key is
    not the approved one. (catalog Phase 3: RAW `lms ps` rows.)"""
    key = chat()["model_key"]
    pinned, other = f"{key}@iq3_xxs", f"{key}@q4_k_m"
    other_file = "unsloth/Qwen3.6-35B-A3B-GGUF/Qwen3.6-35B-A3B-Q4_K_M.gguf"
    rows = [ps_local(pinned, pinned)]
    got = checks(ready(ps_rows=rows, listed={pinned}))["S15"]
    assert got["status"] == "ok" and pinned in got["detail"], got
    assert status_of(ready(ps_rows=[], listed={pinned}), "S15") == "waiting"
    rows = [ps_local(other, other, path=other_file)]
    got = checks(ready(ps_rows=rows, listed={other}))["S15"]
    assert got["status"] == "fail" and "not in your list" in got["detail"], got


def t45_s15_reads_state_of_and_d_c22():
    """T-45's slice-3b half: S15 over state_of()'s result (the identity fact and RAW `lms ps`
    rows) and the healer's stack state; D-C22 (2026-11-20): ANY local instance loaded from the
    verified file is ok, whatever its identifier (the laptop's bare-key instance)."""
    key, mine = chat()["model_key"], LOCAL_IDENT
    other_file = "unsloth/Qwen3.6-35B-A3B-GGUF/Qwen3.6-35B-A3B-Q8_0.gguf"
    got = checks(ready())["S15"]                                           # in your list
    assert got["status"] == "ok" and mine in got["detail"], got
    # Loaded as pinned but not listed: still a local instance of the verified file (D-C22).
    got = checks(ready(listed=set()))["S15"]
    assert got["status"] == "ok" and "not in your list" in got["detail"], got
    # Loaded differently: fail naming the diff (a file, then a pin).
    got = checks(ready(ps_rows=[ps_local(path=other_file)]))["S15"]
    assert got["status"] == "fail" and other_file in got["detail"], got
    changed = v1_for()
    changed[0]["loaded_instances"][0]["config"]["parallel"] = 2
    got = checks(ready(v1_models=changed))["S15"]
    assert got["status"] == "fail" and "parallel" in got["detail"], got
    # Listed (autoload), not loaded, the healer failed: its text (EC-16, EC-24, D-C19).
    refusal = (f"{key} is already loaded as {key}; unload it in LM Studio, then press Load now "
               "in Settings → Model catalog (or IgorLM loads it on the next chat call)")
    got = checks(ready(ps_rows=[], stack={"state": "failed",
                                          "detail": f"chat load failed (rc=78): {refusal}"}))
    assert got["S15"]["status"] == "fail" and refusal in got["S15"]["detail"], got["S15"]
    assert got["S15"]["fix"]["href"] == "#catalog", got["S15"]
    # Listed, not loaded, nothing failed: waiting on the healer.
    assert status_of(ready(ps_rows=[]), "S15") == "waiting"
    # Listed but not the autoload model (or disabled): the healer never loads it (gate M1).
    got = checks(ready(ps_rows=[], autoload="some-other-model"))["S15"]
    assert got["status"] == "fail" and "not the model IgorLM loads" in got["detail"], got
    # D-C22: the laptop's bare-key instance of the verified file, catalog identifier absent.
    got = checks(ready(ps_rows=[ps_local(key)], listed={key}))["S15"]
    assert got["status"] == "ok" and key in got["detail"], got
    got = checks(ready(ps_rows=[ps_local(key)], listed=set()))["S15"]
    assert got["status"] == "ok", got                    # whatever its identifier or listing
    # Another local instance of ANOTHER file: fail with the Add guidance.
    got = checks(ready(ps_rows=[ps_local(key, path=other_file)], listed=set()))["S15"]
    assert got["status"] == "fail" and f"loaded as {key}, not as {mine}" in got["detail"], got
    # lms ps failed: not known.
    got = checks(ready(ps_rows=None, listed=set()))["S15"]
    assert got["status"] == "unknown" and "lms ps failed" in got["detail"], got
    # Not listed and not loaded.
    assert status_of(ready(ps_rows=[], listed=set()), "S15") == "fail"
    # is_ready() needs S14 and S15 ok.
    assert sc.evaluate(ready(), "Linux")["ready"] is True
    assert sc.evaluate(ready(ps_rows=[ps_local(key)], listed={key}), "Linux")["ready"] is True
    assert sc.evaluate(ready(ps_rows=[], listed=set()), "Linux")["ready"] is False


def rt_02_setup_shows_verified_projector_beside():
    """bug_mmproj_beside_chat_entry OD-3 in setup: the approved entry verified with an
    undeclared projector beside it (OD-2: treated as affected) is S14 warn "verified,
    projector beside" with the load's own reason and no fix (IgorLM moves nothing); S15
    waits for S14 (it never offers Add, which the card disables with the same reason); an
    instance already loaded from the verified file stays a fact (S14 and S15 ok)."""
    folder, _cache = verified_models()
    proj = os.path.join(folder, *os.path.dirname(chat()["files"][0]["path"]).split("/"),
                        "mmproj-F32.gguf")
    sparse_file.make(proj, 1786305248)
    try:
        reason = catalog.projector_reason(chat(), folder)
        assert "mmproj-F32.gguf" in reason and "1.79 GB" in reason, reason
        for listed in (set(), {LOCAL_IDENT}):
            got = checks(ready(ps_rows=[], listed=listed))
            assert got["S14"]["status"] == "warn", got["S14"]
            assert got["S14"]["detail"] == (f"{chat()['display_name']}: verified, projector "
                                            f"beside: {reason}"), got["S14"]
            assert not got["S14"]["fix"], got["S14"]
            assert got["S15"]["status"] == "waiting" and not got["S15"]["fix"], got["S15"]
            assert sc.evaluate(ready(ps_rows=[], listed=listed), "Linux")["ready"] is False
        loaded = checks(ready())
        assert loaded["S14"]["status"] == "ok" and loaded["S15"]["status"] == "ok", loaded
    finally:
        os.unlink(proj)


def t45_s15_review_round_after_add_and_unknown_config():
    """Whole-phase review: (HIGH-1) after Add on the laptop the catalog identifier is the
    listed autoload model, not loaded, and the healer refused (EC-16) while the bare-key
    instance of the verified file is still resident: S15 fails with the healer's text, never
    ok through D-C22; (MEDIUM-2) a failed /api/v1/models read (None) leaves the loaded
    catalog instance's settings unknown: S15 unknown, never "loaded differently"; (MEDIUM-3)
    without the daemon's stack state (the CLI) the waiting text says it cannot see it."""
    key, mine = chat()["model_key"], LOCAL_IDENT
    refusal = (f"chat load failed (rc=78): {key} is already loaded as {key}; unload it in LM "
               "Studio, then press Load now in Settings → Model catalog")
    after_add = ready(ps_rows=[ps_local(key)], listed={mine, key},
                      stack={"state": "failed", "detail": refusal})
    got = checks(after_add)["S15"]
    assert got["status"] == "fail" and refusal in got["detail"], got
    got = checks(ready(ps_rows=[ps_local(key)], listed={mine, key}))["S15"]
    assert got["status"] == "waiting", got
    # Before Add (catalog identifier not listed): D-C22 still reads ok.
    assert status_of(ready(ps_rows=[ps_local(key)], listed={key}), "S15") == "ok"
    got = checks(ready(v1_models=None))["S15"]
    assert got["status"] == "unknown" and "/api/v1/models" in got["detail"], got
    got = checks(ready(ps_rows=[], stack=None))["S15"]
    assert got["status"] == "waiting" and "not visible" in got["detail"], got


# ---- bug_setup_runtime_and_link_rules (user decisions D-1, D-2, 2026-11-23) -----------------
# D-1: a blocking check that warns (S12's untested but newer runtime) no longer blocks "ready".
# D-2: S9 knows the enabled engines IgorLM reaches over LM Link (an engine row's "location"
# starts with "link:") and is then ok, naming them, with no offer to turn LM Link off.
LINK_ON = {"state": "on", "reason": "discovery lists models served by other devices over "
                                     "LM Link", "peers_seen": True}
LINK_UNREAD = {"state": "unknown", "reason": "no LM Link device is in use right now",
               "peers_seen": False}
LINK_ENGINE = row("remote", API, label="Home box", location="link:peer1")
SERVER_READ = {"local_network": False, "jit": True, "jit_ttl_s": 3600,
               "listen": ["127.0.0.1:1234"], "source": "listener", "problem": None}


def _laptop():
    """The laptop's shape on 2026-11-23: LM Studio's runtime auto-updated to 2.81.0, LM Link
    on, and engine 2 (Home box) reached over it at the local LM Studio's address; S8 and
    S10 read from LM Studio's server settings."""
    facts = _with_runtime("2.81.0")
    return dict(facts, server_settings=SERVER_READ,
                setup=dict(facts["setup"], link=LINK_ON, engines=[loop(), LINK_ENGINE]))


def rt04_no_approved_profile_a_newer_runtime_warns_and_setup_is_ready():
    """RT-04 (EC-7): below the tested GPU class S16 is n/a and S12 judges the entry's own
    records; a newer runtime there warns and does not block."""
    result, by = _result(_with_runtime("2.81.0", vram=12288))
    assert by["S16"]["status"] == "n/a", by["S16"]
    assert by["S12"]["status"] == "warn" and "2.81.0" in by["S12"]["detail"], by["S12"]
    assert by["S12"]["blocking"] is True, by["S12"]
    assert result["ready"] is True and sc.exit_code(result) == 2, sc.render_text(result)


def rt05_is_ready_lets_a_blocking_warning_through_and_nothing_else():
    """RT-05 (FR-1): the one readiness rule over synthetic rows."""
    def rows(status, first="ok"):
        return [{"id": "S0", "status": first, "blocking": True},
                {"id": "S12", "status": status, "blocking": True},
                {"id": "S9", "status": "warn", "blocking": False}]
    for status in ("warn", "ok", "n/a"):
        assert sc.is_ready(rows(status)) is True, status
    for status in ("fail", "unknown", "waiting"):
        assert sc.is_ready(rows(status)) is False, status
    for first in ("fail", "warn", "unknown"):
        assert sc.is_ready(rows("ok", first=first)) is False, first


def rt06_every_surface_reads_the_one_ready():
    """RT-06 (NFR-1, EC-14): the laptop-shaped result reads "16 of 18 checks ok, ready" in
    summary(), the terminal headline, the summary file and the doctor line."""
    result = sc.evaluate(_laptop(), "Linux")
    counts = result["counts"]
    assert (counts["ok"], len(result["checks"]) - counts["n/a"]) == (16, 18), counts
    numbers = sc.summary(result)
    assert numbers["ready"] is True and numbers["text"] == "16 of 18 checks ok", numbers
    headline = sc.render_text(result).splitlines()[0]
    assert headline == "LM Studio setup: 16 of 18 checks ok, ready", headline
    assert sc.exit_code(result) == 2, "warnings remain"
    with tempfile.TemporaryDirectory() as d:
        assert sc.write_summary(result, d)
        line = sc.doctor_line(d)
        cached = sc.summary_of_file(sc.read_summary(d))
    assert "16 of 18 checks ok, ready" in line and "failing:" not in line, line
    assert cached["ready"] is True and cached["text"] == numbers["text"], cached


def rt07_s9_is_ok_when_an_enabled_engine_uses_lm_link():
    """RT-07 (FR-5): LM Link on, and Home box is reached over it."""
    result, by = _result(ready([loop(), LINK_ENGINE], setup=setup(link=LINK_ON)))
    s9 = by["S9"]
    assert s9["status"] == "ok", s9
    assert s9["detail"] == "LM Link is on: IgorLM uses it for Home box", s9
    assert s9["fix"] is None and s9["link_engines"] == ["Home box"], s9
    text = sc.render_text(result)
    assert "--fix S9" not in text and "link disable" not in text, text


def rt08_without_a_known_lm_link_engine_s9_warns_and_offers_a2_as_before():
    """RT-08 (guard; Q-3): rows with no location, "local" or "unknown" are not LM Link
    engines, so S9 keeps today's warning and A2."""
    bare = {k: v for k, v in loop().items() if k != "location"}
    for rows in ([bare], [loop(location="local")], [loop(location="unknown")],
                 [loop(location="local"), up(location="unknown")]):
        s9 = checks(ready(rows, setup=setup(link=LINK_ON)))["S9"]
        assert s9["status"] == "warn" and s9["fix"]["action"] == fx.LINK_OFF, (rows, s9)
        assert s9["detail"].startswith("LM Link is on ("), s9
        assert not s9.get("link_engines"), s9


def rt09_s9_names_every_lm_link_engine_in_rank_order():
    """RT-09 (EC-9): two LM Link engines (ranks 1 and 3) and a local one; a disabled engine
    has no row (engine_rows() holds the enabled ones), so it is never named."""
    spare = row("spare", REMOTE2, label="Spare box", location="link:box2")
    rows = [LINK_ENGINE, loop(location="local"), spare]
    s9 = checks(ready(rows, setup=setup(link=LINK_ON)))["S9"]
    assert s9["status"] == "ok" and s9["fix"] is None, s9
    assert s9["detail"] == "LM Link is on: IgorLM uses it for Home box, Spare box", s9
    assert s9["link_engines"] == ["Home box", "Spare box"], s9
    s9 = checks(ready([loop(location="local")], setup=setup(link=LINK_ON)))["S9"]
    assert s9["status"] == "warn" and s9["link_engines"] == [], s9


def rt10_link_state_unknown_or_off_with_an_lm_link_engine():
    """RT-10 (EC-11): LM Link's state not read: S9 stays unknown, offers no disable, and
    names the LM Link engine; A3 is still offered when IgorLM turned LM Link off. "off"
    (not produced until spike S-13) with an LM Link engine warns, with no A2."""
    s9 = checks(ready([loop(), LINK_ENGINE], setup=setup(link=LINK_UNREAD)))["S9"]
    assert s9["status"] == "unknown" and s9["fix"] is None, s9
    assert s9["detail"].endswith("; IgorLM uses LM Link for Home box"), s9
    assert s9["link_engines"] == ["Home box"], s9
    turned_off = {"action": fx.LINK_OFF, "t": "2026-11-23T10:00:00Z"}
    facts = ready([loop(), LINK_ENGINE], setup=setup(link=LINK_UNREAD, link_last=turned_off))
    s9 = checks(facts)["S9"]
    assert s9["status"] == "unknown" and s9["fix"]["action"] == fx.LINK_ON, s9
    assert s9["fix"]["enabled"] is True, s9["fix"]
    assert "IgorLM uses LM Link for Home box" in s9["detail"], s9
    off = {"state": "off", "reason": "", "peers_seen": False}
    s9 = checks(ready([loop(), LINK_ENGINE], setup=setup(link=off)))["S9"]
    assert s9["status"] == "warn" and s9["fix"] is None, s9
    assert s9["detail"] == "LM Link is off, but IgorLM uses it for Home box", s9


def rt11_s9_never_says_where_an_engine_is():
    """RT-11 (NFR-3, FR-S12): S9's texts name the engine's label only."""
    spare = row("spare", REMOTE2, label="Spare box", location="link:box2")
    turned_off = {"action": fx.LINK_OFF, "t": "x"}
    cases = [setup(link=LINK_ON), setup(link=LINK_UNREAD),
             setup(link=LINK_UNREAD, link_last=turned_off),
             setup(link={"state": "off", "reason": "", "peers_seen": False})]
    for case in cases:
        s9 = checks(ready([LINK_ENGINE, loop(), spare], setup=case))["S9"]
        assert s9["link_engines"] == ["Home box", "Spare box"], s9
        text = json.dumps(s9).lower()
        assert not [w for w in WHERE_CLAIMS if w in text], s9


def rt14_engine_rows_carry_each_engines_location():
    """RT-14 (FR-4): engine_rows() takes the {engine name: location} map; a missing entry
    is "unknown" (never a guess)."""
    engines = [{"name": "local", "url": API}, dict(HOME_SERVER, name="remote")]
    answers = {API: (True, None), REMOTE: (True, None)}
    rows = sf.engine_rows(engines, answers, locations={"remote": "link:peer1"})
    assert [r["location"] for r in rows] == ["unknown", "link:peer1"], rows
    assert [r["location"] for r in sf.engine_rows(engines, answers)] == ["unknown"] * 2


def rt16_s9s_title_no_longer_says_lm_link_is_off():
    """RT-16 (FR-7, Q-2): the title fits an ok row that says LM Link is on."""
    title = {c.id: c.title for c in sc.CHECKS}["S9"]
    assert title == "LM Link is off, or on only for IgorLM's own engines", title


def buc_an_older_clew_adds_one_warning_line_and_nothing_else():
    """bug_bench_unverified_citations (CLEW_TESTED = 2.1.0): `igorlmctl setup` prints one
    warning line after the checklist when the installed clew-trace is older than the tested
    one, with the upgrade command. The checklist itself (rows, counts, ready, exit code) is
    the LM Studio one and is not changed; a tested clew and no clew print nothing more. The
    "install" is real files (a venv script and its dist-info), read and never run."""
    from clew_install import installed_clew
    from igorlm import clew_state
    with tempfile.TemporaryDirectory() as d:
        home, empty = os.path.join(d, "home"), os.path.join(d, "empty")
        old = sc.clew_upgrade_line({"HOME": home, "PATH": empty,
                                    "IGORLM_CLEW_MCP": installed_clew(d, "1.3.0")})
        new = sc.clew_upgrade_line({"HOME": home, "PATH": empty,
                                    "IGORLM_CLEW_MCP": installed_clew(d, "2.1.0")})
        none = sc.clew_upgrade_line({"HOME": home, "PATH": empty})
    assert old.startswith("  ! clew") and clew_state.CLEW_UPGRADE in old, old
    assert "1.3.0" in old and "\n" not in old, old
    assert new == "" and none == "", (new, none)
    import inspect
    assert "clew_upgrade_line(" in inspect.getsource(sc.main)


TESTS = [t_s01_the_registry_is_s0_to_s15_in_dependency_order,
         buc_an_older_clew_adds_one_warning_line_and_nothing_else,
         t20_s16_a_custom_warn_never_changes_readiness,
         it4_s12_and_s16_judge_the_runtime_alike,
         it4_with_no_approved_profile_s16_is_na_and_s12_still_checks_the_catalog,
         it4_a_missing_runtime_folder_fails_s12_and_makes_s16_warn,
         t_s01_evaluate_returns_the_ordered_checklist,
         t_s02_each_check_yields_the_tables_status_and_detail,
         t_s02_no_approved_chat_entry_is_unknown_never_a_guess,
         t_s02_fixes_are_shown_only_for_what_needs_one,
         t_s02_act_fixes_say_what_runs_and_are_enabled_on_a_managed_host,
         phase3_s9_offers_link_on_only_after_igorlm_turned_it_off,
         phase3_the_terminal_shows_how_to_confirm_an_enabled_action,
         t_s03_a_failing_s6_makes_s7_and_s15_wait,
         t_s03_exit_codes_blocking_fail_then_warnings_then_ready,
         t_s04_view_only_disables_every_act_fix_with_the_gates_reason,
         ud_view_only_with_healthy_engines_reads_ready_with_a_note,
         ud_view_only_local_rows_that_are_fine_stay_ok_and_never_block,
         ud_view_only_with_unhealthy_engines_is_not_ready_and_points_at_the_engines,
         ud_a_host_igorlm_manages_is_judged_as_before,
         l2_start_the_server_is_not_offered_without_lm_studio_or_on_a_view_only_host,
         t_s05_setup_check_derives_nothing_itself, t_s05_s12s_detail_is_fits_reason_verbatim,
         t_s06_the_rest_v1_and_compat_truth_table, t_s07_disk_verdict,
         ec_s6_a_full_disk_fails_with_the_needed_gb, t45_s14_follows_the_hash_cache_and_the_job,
         t45_s14_names_a_wrong_size_file_with_no_job, t45_s13_reads_the_jobs_own_disk_rule,
         t_s08_a_peer_row_means_peers_seen,
         t_s09_every_check_has_a_linux_and_a_windows_fix_row,
         t_s09_unverified_windows_rows_are_never_shown,
         t_s16_the_summary_file_is_written_atomically,
         ec_s14_an_unwritable_summary_never_breaks_the_evaluation,
         ec_s1_lms_present_but_lm_studio_home_missing,
         ec_s2_a_malformed_settings_json_falls_back, ec_s3_no_nvidia_smi_is_unknown_not_fail,
         ec_s4_a_bridge_address_engine_is_view_only_and_reads_no_lms,
         ec_s9_macos_is_not_yet_and_shows_nothing,
         ec_s9_windows_evaluates_over_a_real_tree_read_by_windows_rules,
         ec_s12_no_backends_toml_is_s1as_failure_not_view_only,
         t_task14_panel_facts_carry_the_new_facts_and_write_the_summary,
         t_s23_view_only_with_one_engine_up_and_one_down_is_not_ready,
         t_s24_the_discovery_address_no_longer_decides_ready,
         t_s25_s6_and_s7_carry_one_line_per_engine_in_rank_order,
         t_s26_the_fix_follows_the_first_failing_engine, t_s27_s7_is_judged_per_engine,
         t_s28_the_note_names_every_engine_that_was_asked,
         t_s29_no_text_says_where_an_engine_is,
         t_s31_the_terminal_prints_a_line_per_engine_when_it_matters,
         t_s32_the_judges_read_the_rows_and_the_task_leaves_the_balancer_alone,
         ec_s15_no_enabled_engine_is_a_failure_never_ready,
         ec_s16_a_managed_host_with_a_remote_engine_down_is_not_ready,
         ec_s17_a_loopback_and_a_remote_engine_both_down,
         ec_s20_a_bridge_address_engine_is_not_on_loopback,
         ec_s21_a_label_is_shown_as_it_is_and_never_used_as_a_template,
         ec_s22_disabling_the_engine_that_is_down_turns_the_next_evaluation_ready,
         t_rt13_s15_sees_the_approved_variant_listed_under_key_at_quant,
         t45_s15_reads_state_of_and_d_c22,
         rt_02_setup_shows_verified_projector_beside,
         t45_s15_review_round_after_add_and_unknown_config,
         rt04_no_approved_profile_a_newer_runtime_warns_and_setup_is_ready,
         rt05_is_ready_lets_a_blocking_warning_through_and_nothing_else,
         rt06_every_surface_reads_the_one_ready,
         rt07_s9_is_ok_when_an_enabled_engine_uses_lm_link,
         rt08_without_a_known_lm_link_engine_s9_warns_and_offers_a2_as_before,
         rt09_s9_names_every_lm_link_engine_in_rank_order,
         rt10_link_state_unknown_or_off_with_an_lm_link_engine,
         rt11_s9_never_says_where_an_engine_is,
         rt14_engine_rows_carry_each_engines_location,
         rt16_s9s_title_no_longer_says_lm_link_is_off]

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
