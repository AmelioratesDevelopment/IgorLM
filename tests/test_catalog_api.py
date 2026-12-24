#!/usr/bin/env python3
"""feature_lmstudio_model_catalog Phase 2, Task 2.1/2.3: the catalog state API on the REAL daemon.

Covers T-22 (the GET half: GET /settings/api/catalog passes the one Settings guard, a loopback
Host on any port, no token needed for a GET, a cross-site Sec-Fetch-Site refused, the FR-12
headers with a fresh nonce), T-24 (build_state() with a catalog: the matching verified row is
`approved`, a model of the catalog's key that is not verified here says so, the rest `not in
catalog`; and the same badges through /settings/api/state), T-25 (the `catalog-candidates`
Setting: off hides candidate entries, on shows them as candidates that cannot be installed),
EC-01 (a corrupt or schema-2 catalog: the panel gets the error and no entries, the daemon and
the Models API are unaffected), EC-10's display half (an unfit entry's Install is disabled with
the fit reason), the catalog_actions_allowed() gate this phase defines (FR-10; its full truth
table is T-17 in Phase 3), the LM Studio and About payloads, and NFR-2's 1 s answer.
feature_model_profiles Phase 1: the shipped vision entry is approved, so T-25 serves a temp
catalog with one candidate added (IGORLM_CATALOG_FILE), and RT-4 pins that the approved vision
entry is still never installable from the catalog (ROLE_REFUSAL).

HERMETIC: `balancer_stage.stage()` points HOME (so the state directory), IGORLM_BACKENDS,
IGORLM_MODELS_FILE and the mode file into a throwaway directory before anything is imported.
IGORLM_LMS and IGORLM_NVIDIA_SMI name missing files (no `lms` and no GPU query can run),
IGORLM_LMSTUDIO, every engine URL and IGORLM_VISION_PORT name closed loopback ports (so the
LM Studio API "is not answering"), IGORLM_LMSTUDIO_HOME is a temp dir holding only what a test
writes into it (sparse model files of the pinned sizes), and the hash cache is a file the test
writes into the staged state directory. The daemon is igorlm/server.py's own app on an
ephemeral port (tests/settings_daemon.py); the balancer is the REAL igorlm/balancer.py
in-process. Discovery is the real merge of captured fixture rows seeded through
model_select.seed_discovery() (multi_engine's T-23 pattern). The About commit is compared with
a real `git rev-parse --short HEAD` of this checkout.

Phase 3, slice 3a: T-10 (the install route refuses anything but exactly a catalog id with 400,
and a real Runner stays idle), T-22 for the install/dismiss/stop routes (the unchanged guard, on
the pure function and on the real daemon), T-27 and T-29 (`igorlmctl catalog` with the daemon
down, and against the real daemon: the token from GET /settings, the page's Origin), EC-06 (a
second Install while a job runs: 409 naming it), EC-15 (a 256 MB verify does not block the
event loop), the card's Install/Verify states over state_of() and the job (EC-31's card half,
D-C21's `wrong size`), and the payload's "job"/"poll" keys.

Phase 3, slice 3b: T-23 (Add to my list's plan validates and saves a local, pinned, autoload
entry, with G9's second copies disabled), T-31 (the pins rule), T-36 and T-39 (FR-17's location
rule through the real validate() and state API, one call site; filed here because they need the
real server._catalog_identity), T-22/T-29 for the Load now route and verb, T-34 and EC-23 (a save
that changes autoload starts exactly one resolution, observed on the real stack state while the
test holds the real LM Studio launch lock), EC-14 and the card's Add / Load now states.

MOCKING (RULE 5): none. TM-1 and TM-2 are approved for this plan; TM-1 is used only in
test_catalog_jobs.py and test_catalog_healer.py. The Runners built here take the FR-10 gate
over fixed facts (applies, api_up) as their gate port, and a hasher port that waits or sleeps around the real
catalog_jobs.sha256_file (test_catalog_jobs.py's PORTS note).

Run: .venv/bin/python tests/test_catalog_api.py (from the repo root)
"""
import ast
import atexit
import contextlib
import copy
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIXTURES = os.path.join(ROOT, "tests", "fixtures")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))
import balancer_stage as st  # noqa: E402
import ctl_fixture  # noqa: E402
import sparse_file  # noqa: E402
import catalog_candidate  # noqa: E402

FILES = st.stage("igorlm-catalog-api-")
LOCAL_URL = st.closed_url()
LOCAL_MODEL, REMOTE_MODEL = "qwen3.6-35b-a3b", "remote-qwen3.6-35b-a3b"
TWO = (st.toml_engine("local", LOCAL_URL, LOCAL_MODEL, budget=65536)
       + st.toml_engine("remote", LOCAL_URL, REMOTE_MODEL, budget=32768))
FILES.write_toml(TWO)
_NOWHERE = os.path.join(tempfile.gettempdir(), "no-such-dir-igorlm-catalog-api-test")
_LMS_HOME = tempfile.mkdtemp(prefix="igorlm-catalog-api-lms-home-")
atexit.register(shutil.rmtree, _LMS_HOME, True)     # it holds the placeholder model files
os.environ.update({
    "IGORLM_LMS": os.path.join(_NOWHERE, "lms"),
    "IGORLM_NVIDIA_SMI": os.path.join(_NOWHERE, "nvidia-smi"),
    "IGORLM_LMSTUDIO": st.closed_url() + "/v1",
    "IGORLM_VISION_PORT": st.closed_url().rsplit(":", 1)[1],
    "IGORLM_LMSTUDIO_HOME": _LMS_HOME,
    "IGORLM_BALANCER_UNIT": "igorlm-test-no-such-unit.service",
    "IGORLM_AUTORESOLVE": "0",
    "IGORLM_EVIDENCE_HOLDOUT": "0",
})
for _k in ("IGORLM_CHAT_MODEL", "IGORLM_CHAT_CTX", "IGORLM_CHAT_PARALLEL",
           "IGORLM_LMS_WAKE_GATE", "IGORLM_BALANCER_PORT", "IGORLM_CATALOG_FILE",
           "IGORLM_CATALOG_CANDIDATES"):
    os.environ.pop(_k, None)
from igorlm import backends  # noqa: E402
from igorlm import balancer as bal  # noqa: E402
from igorlm import briefing_log  # noqa: E402
from igorlm import catalog  # noqa: E402
from igorlm import model_select as ms  # noqa: E402
from igorlm import server  # noqa: E402
import settings_daemon as sd  # noqa: E402
try:
    from igorlm import catalog_panel as cp  # noqa: E402
    from igorlm import settings_page as sp  # noqa: E402
except ImportError as _exc:                    # the red phase: every test fails on its own
    print(f"Phase 2 modules not importable: {_exc}")
    cp = sp = None

BAL_SRV, BAL_BASE = st.serve(bal.Handler)
os.environ["IGORLM_BALANCER"] = BAL_BASE + "/v1"
server.BALANCER = BAL_BASE + "/v1"
DAEMON = sd.Daemon(server.server)
HOST = DAEMON.host
CATALOG = "/settings/api/catalog"
CSP = re.compile(r"frame-ancestors 'none'; default-src 'none'; "
                 r"script-src 'nonce-([A-Za-z0-9_-]+)'; "
                 r"style-src 'nonce-([A-Za-z0-9_-]+)'; connect-src 'self'; frame-src 'self'"
                 r"; img-src data:")    # FR-17: the tab icon is a data: URI
CHAT_ID = "qwen3.6-35b-a3b-ud-iq3xxs-172k"
VISION_ID = "qwen3-vl-4b-instruct-q4km-8k"
TIER_12_ID = "qwen3.5-9b-q8_0-64k"       # 12B, approved for the 12 GB tier (feature_vram_tiers 3.3)
CREDIT = "IgorLM, created by Blake Azuela"
# The system this suite runs on, in the catalog's own word for it (catalog.OSES).
THIS_OS = {"Linux": "linux", "Windows": "windows", "Darwin": "darwin"}[platform.system()]
with open(os.path.join(FIXTURES, "lmstudio_ps_ls_server.json")) as _f:
    SERVER_PS_LS = json.load(_f)
LOCAL_IDENT = SERVER_PS_LS["ps"][0]["identifier"]


def request(method, path, host=HOST, **kw):
    return sd.request(DAEMON.port, method, path, host, **kw)


def get_json(path):
    status, _h, body = request("GET", path)
    assert status == 200, (path, status, body[:300])
    return json.loads(body)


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


def shipped():
    entries, problems = catalog.load()
    assert problems == [], problems
    return {e["id"]: e for e in entries}


def server_rows():
    found = ms.merge_discovery(LOCAL_URL, True,
                               ms.Listings(ps=SERVER_PS_LS["ps"], ls=SERVER_PS_LS["ls"]))
    return found


def models_dir():
    return os.path.join(_LMS_HOME, "models")


def hash_cache_path():
    return os.path.join(briefing_log.state_dir(), catalog.HASH_CACHE_FILE)


@contextlib.contextmanager
def verified_chat_files():
    """The chat entry's pinned files as sparse files of the pinned size under LM Studio's
    models folder, and a hash-cache file in the state directory vouching for them: the shape
    Phase 3's verify step leaves behind. Removed afterwards."""
    chat, rows = shipped()[CHAT_ID], {}
    made = []
    for pin in chat["files"]:
        path = os.path.join(models_dir(), *pin["path"].split("/"))
        os.makedirs(os.path.dirname(path), exist_ok=True)
        sparse_file.make(path, pin["size"])
        made.append(path)
        s = os.stat(path)
        rows[path] = {"size": s.st_size, "mtime_ns": s.st_mtime_ns, "sha256": pin["sha256"],
                      "verified_at": "2026-11-15T00:00:00Z"}
    os.makedirs(os.path.dirname(hash_cache_path()), exist_ok=True)
    with open(hash_cache_path(), "w") as f:
        json.dump({"schema": 1, "files": rows}, f)
    try:
        yield rows
    finally:
        for path in made + [hash_cache_path()]:
            with contextlib.suppress(FileNotFoundError):
                os.unlink(path)


@contextlib.contextmanager
def seeded():
    ms.clear_discovery()
    ms.seed_discovery(LOCAL_URL, server_rows(), ttl=600)
    try:
        yield
    finally:
        ms.clear_discovery()


def machine(vram=16303, os_name="linux", kind="cuda", version="2.31.2"):
    return {"os": os_name, "accelerator": {"kind": kind, "vram_mib": vram, "unified_mib": None,
                                           "gpu": "NVIDIA test GPU"},
            "runtime": {"name": "llama.cpp-linux-x86_64-nvidia-cuda12-avx2", "version": version}}


# ---- FR-10: the one actions gate (defined in this phase; T-17 is Phase 3's full table) --------
def fr10_catalog_actions_allowed_truth_table():
    got = {(a, u): catalog.catalog_actions_allowed(a, u, "http://172.17.0.1:1234")
           for a in (True, False) for u in (True, False)}
    assert got[(True, True)] == (True, ""), got
    for key in ((True, False), (False, True), (False, False)):
        assert got[key][0] is False and got[key][1], (key, got[key])
    assert "LM Studio is managed outside IgorLM on this host" in got[(False, True)][1]
    assert "LM Studio is managed outside IgorLM on this host" in got[(False, False)][1]
    assert "LM Studio's API is not answering" in got[(True, False)][1]
    assert "172.17.0.1:1234" in got[(True, False)][1], "the reason names where it looked"


# ---- T-22 (GET half): the guard on the new route ---------------------------------------------
def t22_the_catalog_route_joins_routes_and_the_guard():
    assert sp.ROUTES.get(CATALOG) == "GET", sp.ROUTES
    for host in ("127.0.0.1:1236", "localhost:11236", "[::1]:1236", "localhost"):
        assert sp.guard("GET", CATALOG, host, None, None, None, peer="127.0.0.1",
                        forwarded=False) is None, host
    for host in ("evil.example:1236", "", "127.0.0.1.evil.example:1236", "localhost.evil:1236"):
        assert sp.guard("GET", CATALOG, host, None, None, None, peer="127.0.0.1",
                        forwarded=False)[0] == 403, host


def t22_the_real_daemon_guards_the_catalog_route():
    status, _h, _b = request("GET", CATALOG, host="evil.example:1236")
    assert status == 403, status
    status, _h, _b = request("GET", CATALOG, host="localhost:11236")
    assert status == 200, "a loopback Host on another port (an ssh -L) is allowed"
    status, _h, body = request("GET", CATALOG)
    assert status == 200 and json.loads(body)["entries"], "a GET needs no token"
    status, _h, _b = request("GET", CATALOG, headers={"Sec-Fetch-Site": "cross-site"})
    assert status == 403, "a foreign page cannot make the daemon gather facts"
    status, _h, _b = request("GET", CATALOG, headers={"Sec-Fetch-Site": "same-origin"})
    assert status == 200, status
    status, _h, _b = request("POST", CATALOG, origin=f"http://{HOST}", ctype="application/json",
                             body=b"{}")
    assert status == 405, "the catalog route takes no POST in this phase"


def t22_every_catalog_response_carries_the_headers():
    responses = [request("GET", CATALOG), request("GET", CATALOG),
                 request("GET", CATALOG, host="evil.example")]
    nonces = []
    for status, h, _b in responses:
        assert h.get("x-frame-options") == "DENY", (status, h)
        assert h.get("cache-control") == "no-store", (status, h)
        m = CSP.fullmatch(h.get("content-security-policy", ""))
        assert m and m.group(1) == m.group(2), h.get("content-security-policy")
        nonces.append(m.group(1))
        assert not any(k.startswith("access-control-") for k in h), h
    assert len(set(nonces)) == len(nonces), "a fresh nonce per response"


# ---- the payload on the real daemon -----------------------------------------------------------
def t20_the_payload_shape_lmstudio_actions_and_about():
    d = get_json(CATALOG)
    assert set(d) >= {"catalog", "entries", "lmstudio", "actions", "job", "about"}, sorted(d)
    assert d["job"] is None, "no install job has run in this staged daemon (Phase 3: the Runner)"
    lm = d["lmstudio"]
    assert lm["supported"] is True and lm["found"] is False and lm["lms"] is None, lm
    assert lm["home"] == _LMS_HOME and lm["models_dir"] == models_dir(), lm
    assert lm["api_up"] is False and lm["api"] == LOCAL_URL, lm
    assert lm["guidance"] and "lmstudio.ai" in lm["guidance"]["text"], "FR-4: the guide"
    assert lm["machine"]["os"] == THIS_OS and lm["machine"]["accelerator"]["kind"] == "unknown"
    assert d["actions"]["ok"] is False, d["actions"]
    assert "LM Studio's API is not answering" in d["actions"]["reason"], d["actions"]
    about = d["about"]
    assert about["credit"] == CREDIT and about["licence"] == "MIT"
    r = subprocess.run(["git", "-C", ROOT, "rev-parse", "--short", "HEAD"],
                       capture_output=True, text=True, timeout=10)
    want = r.stdout.strip() if r.returncode == 0 else "unknown"
    assert about["commit"] == want, (about, want)
    assert about["docs"]["file"] == os.path.join(ROOT, "README.md"), about["docs"]
    assert about["docs"]["section"] == "Settings: the ordered model list", about["docs"]


def fr5_an_entry_card_carries_fit_state_tested_on_and_a_disabled_install():
    d = get_json(CATALOG)
    cards = {c["id"]: c for c in d["entries"]}
    # feature_model_profiles Phase 1: the approved entries show with the candidates Setting off
    # (since feature_vram_tiers Task 3.3 also 12B, the 12 GB tier's); every card's Install is
    # disabled here.
    assert list(cards) == [CHAT_ID, TIER_12_ID, VISION_ID], list(cards)
    for eid in (TIER_12_ID, VISION_ID):
        assert cards[eid]["status"] == "approved", cards[eid]
        assert cards[eid]["install"]["enabled"] is False, cards[eid]["install"]
    card, chat = cards[CHAT_ID], shipped()[CHAT_ID]
    assert card["status"] == "approved" and card["display_name"] == chat["display_name"]
    assert card["size"] == sum(f["size"] for f in chat["files"]), card["size"]
    assert card["load"] == chat["load"] and card["runtime"] == chat["runtime"], card
    assert card["tested_on"] and card["tested_on"][0]["os"] == "linux", card["tested_on"]
    assert card["tested_on"][0]["accelerator"] == "cuda", card["tested_on"]
    assert card["fit"]["verdict"] == catalog.UNKNOWN and card["fit"]["reason"], card["fit"]
    assert card["state"]["state"] == catalog.NOT_DOWNLOADED, card["state"]
    assert card["install"]["enabled"] is False, card["install"]
    assert card["install"]["reason"] == d["actions"]["reason"], "the gate's reason comes first"


def t_nfr2_a_warm_answer_comes_within_one_second():
    get_json(CATALOG)
    t0 = time.monotonic()
    get_json(CATALOG)
    took = time.monotonic() - t0
    assert took < 1.0, f"GET {CATALOG} took {took:.2f} s"


# ---- T-25: the catalog-candidates Setting -----------------------------------------------------
def _ids(d):
    return {c["id"]: c for c in d["entries"]}


@contextlib.contextmanager
def catalog_with_a_candidate():
    """The shipped catalog plus one candidate (the vision entry as it was before
    feature_model_profiles Phase 1, unpinned), served through IGORLM_CATALOG_FILE: the
    shipped catalog has no candidate any more. Yields the candidate entry."""
    with open(catalog.CATALOG_FILE) as f:
        doc = json.load(f)
    cand = catalog_candidate.demote(next(e for e in doc["entries"] if e["role"] == "vision"))
    doc["entries"].append(cand)
    assert catalog.validate_doc(doc) == []
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "with_candidate.json")
        with open(path, "w") as f:
            json.dump(doc, f)
        with env(IGORLM_CATALOG_FILE=path):
            yield cand


def t25_candidates_appear_only_when_the_setting_is_on():
    with catalog_with_a_candidate() as vision:
        _t25_with(vision)


def _t25_with(vision):
    with env(IGORLM_CATALOG_CANDIDATES=None):
        d = get_json(CATALOG)
        assert vision["id"] not in _ids(d), "off by default (D-C7)"
        assert d["catalog"]["candidates"]["on"] is False
        # The fixture's candidate, the shipped 64K candidate (feature_igorlm_bench OD-C4),
        # the 12 GB campaign's two left (feature_vram_tiers Task 3.1; 12B was approved in
        # Task 3.3) and the 8 and 4 GB campaigns' two each (Tasks 4.1 and 4.2).
        assert d["catalog"]["candidates"]["hidden"] == 8, d["catalog"]
    with env(IGORLM_CATALOG_CANDIDATES="on"):
        d = get_json(CATALOG)
        card = _ids(d)[vision["id"]]
        assert card["status"] == "candidate" and d["catalog"]["candidates"]["on"] is True
        assert card["install"]["enabled"] is False and card["install"]["reason"], card
        assert CHAT_ID in _ids(d), "approved entries stay"
    setting = catalog.candidates_setting(briefing_log.state_dir())
    try:
        setting.write("on")
        with env(IGORLM_CATALOG_CANDIDATES="off"):
            assert vision["id"] in _ids(get_json(CATALOG)), "the state file wins over the env"
        with open(setting.path, "w") as f:
            f.write("maybe\n")
        with env(IGORLM_CATALOG_CANDIDATES=None):
            d = get_json(CATALOG)
            assert vision["id"] not in _ids(d), "garbage falls to the default (off)"
            assert "maybe" in d["catalog"]["candidates"]["note"], d["catalog"]
    finally:
        setting.clear()


# ---- EC-01: a corrupt or schema-2 catalog -----------------------------------------------------
def ec01_a_bad_catalog_fails_closed_and_nothing_else_breaks():
    with open(catalog.CATALOG_FILE) as f:
        doc = json.load(f)
    with tempfile.TemporaryDirectory() as d:
        corrupt = os.path.join(d, "corrupt.json")
        with open(corrupt, "w") as f:
            f.write('{"schema": 1, "entries": [')
        schema2 = os.path.join(d, "schema2.json")
        with open(schema2, "w") as f:
            json.dump(dict(copy.deepcopy(doc), schema=2), f)
        for path in (corrupt, schema2):
            with env(IGORLM_CATALOG_FILE=path):
                got = get_json(CATALOG)
                assert got["entries"] == [], (path, got["entries"])
                assert got["catalog"]["problems"], path
                assert any(path in p for p in got["catalog"]["problems"]), got["catalog"]
                state = get_json("/settings/api/state")
                assert state["models"], "the Models API still answers"
                assert all("catalog" not in m for m in state["models"]), \
                    "no badges from an invalid catalog (no false 'not in catalog')"
                status, _h, page = request("GET", "/settings")
                assert status == 200 and CREDIT.encode() in page, status


# ---- EC-10 (display half): an unfit entry's Install is disabled with the reason ---------------
def _card(entry, mach, actions=(True, ""), **over):
    facts = {"machine": mach, "rows": [], "v1_models": [], "models_dir": None,
             "hash_cache": {}, "listed": (), "actions": {"ok": actions[0], "reason": actions[1]},
             "job": None}
    facts.update(over)
    return cp.entry_card(entry, facts)


def ec10_unfit_entries_show_the_fit_reason_on_a_disabled_install():
    chat = shipped()[CHAT_ID]
    cases = {catalog.RUNTIME_TOO_OLD: machine(version="2.25.2"),
             catalog.TOO_LITTLE_VRAM: machine(vram=12288),
             catalog.UNTESTED: machine(os_name="darwin", kind="metal")}
    for verdict, mach in cases.items():
        card = _card(chat, mach)
        assert card["fit"]["verdict"] == verdict, (verdict, card["fit"])
        assert card["install"]["enabled"] is False, card["install"]
        assert card["install"]["reason"] == card["fit"]["reason"], card["install"]
    assert "2.25.2" in _card(chat, cases[catalog.RUNTIME_TOO_OLD])["install"]["reason"]
    assert "12288" in _card(chat, cases[catalog.TOO_LITTLE_VRAM])["install"]["reason"]
    gated = _card(chat, cases[catalog.TOO_LITTLE_VRAM], actions=(False, "the gate says no"))
    assert gated["install"]["reason"] == "the gate says no", "the gate's reason comes first"
    fits = _card(chat, machine())
    assert fits["fit"]["verdict"] == catalog.FITS, fits["fit"]
    assert fits["install"]["enabled"] is True and fits["install"]["label"] == "Install", \
        fits["install"]


def rt4_the_approved_vision_entry_is_never_installable_from_the_catalog():
    """feature_model_profiles RT-4 (D-15): approving the vision entry does not make it
    installable or loadable through the catalog. With the gate open, no job and a fitting
    machine, install_refusal() still answers ROLE_REFUSAL, and the card's Install is disabled
    with that reason (the one rule the card and the install route share)."""
    vision = shipped()[VISION_ID]
    assert vision["status"] == "approved" and vision["role"] == "vision"
    for mach in (machine(), machine(vram=16311), machine(vram=None, version="2.79.0")):
        fit = catalog.fit(vision, mach)
        assert fit[0] == catalog.FITS, (mach, fit)
        assert cp.install_refusal(vision, fit, {"ok": True}, None) == cp.ROLE_REFUSAL
        card = _card(vision, mach)
        assert card["fit"]["verdict"] == catalog.FITS, card["fit"]
        assert card["install"]["enabled"] is False, card["install"]
        assert card["install"]["reason"] == cp.ROLE_REFUSAL, card["install"]


def t_vision_with_its_files_present_offers_verify_and_reaches_verified():
    """User scope (2026-11-22): the approved vision entry may be Verified (checksum only, no
    download, no load) once its files are on disk, so its badge can reach `verified`; Install
    (a download) stays chat-only. The role refusal applies to a download only, and it comes
    before the fit's reason, so an unfit machine is never told vision could be installed."""
    vision = shipped()[VISION_ID]
    fit_ok = catalog.fit(vision, machine())
    assert cp.install_refusal(vision, fit_ok, {"ok": True}, None, files_present=True) is None
    assert cp.install_refusal(vision, fit_ok, {"ok": True}, None) == cp.ROLE_REFUSAL
    unfit = (catalog.TOO_LITTLE_VRAM, "needs more GPU memory")
    assert cp.install_refusal(vision, unfit, {"ok": True}, None) == cp.ROLE_REFUSAL
    assert cp.install_refusal(vision, unfit, {"ok": True}, None, files_present=True) is None
    chat = shipped()[CHAT_ID]
    assert cp.install_refusal(chat, unfit, {"ok": True}, None, files_present=True) == unfit[1]
    with tempfile.TemporaryDirectory() as models:
        card = _card(vision, machine(), models_dir=models)
        assert card["install"]["enabled"] is False, card["install"]
        assert card["install"]["reason"] == cp.ROLE_REFUSAL, card["install"]
        cache = {}
        for pin in vision["files"]:
            path = os.path.join(models, *pin["path"].split("/"))
            os.makedirs(os.path.dirname(path), exist_ok=True)
            sparse_file.make(path, pin["size"])
            cache[path] = catalog.cache_row(os.stat(path), pin["sha256"], "2026-11-22")
        card = _card(vision, machine(), models_dir=models)
        assert card["install"]["label"] == "Verify" and card["install"]["enabled"], \
            card["install"]
        card = _card(vision, machine(), models_dir=models, hash_cache=cache)
        assert card["state"]["state"] == catalog.VERIFIED, card["state"]
        assert card["add"]["shown"] is False, "Add (a load) stays chat-only"


# ---- T-24: the FR-14 badge ---------------------------------------------------------------------
def _engines():
    engines, problem = ms.engines_or_note()
    assert engines and not problem, problem
    return engines


def t24_build_state_badges_with_a_catalog():
    with verified_chat_files() as cache:
        index = cp.badge_index(list(shipped().values()), models_dir(), cache)
        assert [(e["id"], v) for e, v in index] == \
            [(CHAT_ID, True), (TIER_12_ID, False), (VISION_ID, False)], \
            "approved entries only (12B's and the vision files are not on disk here)"
        doc = ms.editable()[0]
        disc = server_rows()
        state = ms.build_state((doc, 0, "migrated", None), _engines(), disc, None,
                               catalog_index=index)
        badges = {m["name"]: m["catalog"]["badge"] for m in state["models"]}
        by_model = {m["model"]: m for m in state["models"]}
        assert by_model[LOCAL_IDENT]["catalog"] == {"badge": catalog.BADGE_APPROVED,
                                                    "entry": CHAT_ID}, by_model[LOCAL_IDENT]
        assert badges["local"] == catalog.BADGE_APPROVED, \
            "[engine.local] is this machine (the Models tab's own location) with verified files"
        assert badges["remote"] == catalog.BADGE_NONE, badges
        # feature_model_profiles Phase 1: the vision entry is approved, but its files are not
        # verified here, so its model row carries the entry's key only: not 'approved'.
        assert by_model["qwen3-vl-4b-instruct"]["catalog"] == {
            "badge": catalog.BADGE_UNVERIFIED, "entry": VISION_ID}, by_model["qwen3-vl-4b-instruct"]
        unverified = cp.badge_index(list(shipped().values()), models_dir(), {})
        state = ms.build_state((doc, 0, "migrated", None), _engines(), disc, None,
                               catalog_index=unverified)
        assert {m["model"]: m for m in state["models"]}[LOCAL_IDENT]["catalog"]["badge"] \
            == catalog.BADGE_UNVERIFIED, "no hash-cache proof, no approved badge"
        plain = ms.build_state((doc, 0, "migrated", None), _engines(), disc, None)
        assert all("catalog" not in m for m in plain["models"]), "unchanged without a catalog"


def t24_a_stored_catalog_id_is_approved():
    index = [(shipped()[CHAT_ID], False)]
    got = catalog.badge({"model_key": "anything", "location": "link:x"}, CHAT_ID, index)
    assert got == {"badge": catalog.BADGE_APPROVED, "entry": CHAT_ID}, got
    got = catalog.badge({"model_key": "anything", "location": "local"}, "other-id", index)
    assert got == {"badge": catalog.BADGE_NONE, "entry": None}, got


def t24_the_state_api_carries_the_badges_and_the_catalog_sees_the_files():
    with verified_chat_files(), seeded():
        state = get_json("/settings/api/state")
        by_model = {m["model"]: m for m in state["models"]}
        assert by_model[LOCAL_IDENT]["catalog"]["badge"] == catalog.BADGE_APPROVED, by_model
        names = {m["name"]: m for m in state["models"]}
        assert names["remote"]["catalog"]["badge"] == catalog.BADGE_NONE, names["remote"]
        card = _ids(get_json(CATALOG))[CHAT_ID]
        assert card["state"]["state"] in catalog.VERIFIED_STATES, card["state"]
        # The card judges this host's catalog identifier (slice 3b); the server's srv-
        # instance of the verified file is another instance of it (D-C22's file instance).
        assert card["state"]["identifier"] == mine(), card["state"]
        assert all(f["status"] == "ok" for f in card["state"]["files"]), card["state"]


# ---- NFR-2 / gate M2: the GPU is read once per daemon, but only once it was read ------------
def nfr2_a_failed_gpu_read_is_retried_a_good_one_kept():
    # Real reads only: IGORLM_NVIDIA_SMI names a missing file (unknown), then this host's own
    # nvidia-smi when it has one (a read-only query, as test_lmstudio_locate's H5 test does).
    # The injected clock stands in for waiting out the 5 s TTL.
    now = [1000.0]
    panel = cp.Panel(None, lambda: False, clock=lambda: now[0])
    assert panel.machine({})["accelerator"]["kind"] == "unknown"
    exe = shutil.which("nvidia-smi")
    with env(IGORLM_NVIDIA_SMI=exe or os.path.join(_NOWHERE, "nvidia-smi")):
        assert panel.machine({})["accelerator"]["kind"] == "unknown", "kept within the TTL"
        now[0] += cp.FACTS_TTL_S + 1
        if exe is None:
            print("   (no nvidia-smi on this host: the retry's real read is skipped)")
            return
        assert panel.machine({})["accelerator"]["kind"] == "cuda", "an unknown is retried"
    now[0] += 10 ** 6
    assert panel.machine({})["accelerator"]["kind"] == "cuda", "a good read lasts the daemon"


# ---- Phase 3, slice 3a: the install routes, the card's Install/Verify, the CLI ----------------
INSTALL, DISMISS, STOP = ("/settings/api/catalog/install", "/settings/api/catalog/dismiss",
                          "/settings/api/catalog/stop")


def token():
    from igorlm import settings_client as sc
    status, _h, page = request("GET", "/settings")
    assert status == 200, status
    return sc.parse_token(page.decode())


def post(path, body=b"{}", **kw):
    kw.setdefault("origin", f"http://{HOST}")
    kw.setdefault("ctype", "application/json")
    return request("POST", path, body=body, **kw)


def t10_install_refuses_bad_ids_and_never_calls_the_runner():
    settings, jobs = server._SETTINGS, server._CATALOG_JOBS
    for bad in ["../x", "qwen3.6-35b-a3b; rm", "--yes", "", 7, None, "no-such-entry",
                CHAT_ID + " ", CHAT_ID.upper()]:
        status, payload = settings.install({"entry": bad, "extra": "ignored"})
        assert status == 400 and payload.get("error"), (bad, status, payload)
    status, payload = settings.install({"other": CHAT_ID})
    assert status == 400, (status, payload)
    assert jobs.job() is None, "the Runner was never called: its state stays idle"
    status, payload = settings.install({"entry": CHAT_ID, "extra": [1, 2]})
    assert status == 409 and "not answering" in payload["error"], (status, payload)
    assert jobs.job() is None, "a gate refusal creates nothing"


def t22_the_new_routes_join_routes_and_the_guard():
    tok = sp.TOKEN
    for path in (INSTALL, DISMISS, STOP):
        assert sp.ROUTES.get(path) == "POST", (path, sp.ROUTES.get(path))
        g = lambda **kw: sp.guard(**dict(dict(  # noqa: E731
            method="POST", path=path, host=HOST, origin=f"http://{HOST}",
            content_type="application/json", token=tok, peer="127.0.0.1", forwarded=False),
            **kw))
        assert g() is None, path
        assert g(host="evil.example:1236")[0] == 403, path
        assert g(origin="http://evil.example")[0] == 403, path
        assert g(token=None)[0] == 403, path
        assert g(content_type="text/plain")[0] == 415, path
    assert "/settings/api/stop" in sp.ROUTES, "the daemon's own stop route is unchanged"
    tok = token()
    for path in (INSTALL, DISMISS, STOP):
        assert post(path, token=tok, host="evil.example:1236",
                    origin="http://evil.example:1236")[0] == 403, path
        assert post(path, token=tok, origin="http://evil.example")[0] == 403, path
        assert post(path)[0] == 403, "no token"
        assert post(path, token=tok, ctype="text/plain")[0] == 415, path
        assert post(path, token=tok, body=b"{" + b" " * (70 * 1024) + b"}")[0] == 413, path
        assert request("GET", path)[0] == 405, "POST only"
    status, _h, body = post(DISMISS, token=tok)
    assert status == 200 and json.loads(body)["job"] is None, (status, body)
    status, _h, body = post(STOP, token=tok)
    assert status == 409 and "downloading" in json.loads(body)["error"], (status, body)
    status, _h, body = post(INSTALL, token=tok, body=json.dumps({"entry": CHAT_ID}).encode())
    assert status == 409 and "not answering" in json.loads(body)["error"], (status, body)


def _cli(*args, port=None):
    env = dict(os.environ, IGORLM_DAEMON_PORT=str(port or DAEMON.port))
    return subprocess.run(ctl_fixture.argv(ROOT, "catalog", *args), cwd=ROOT, env=env,
                          capture_output=True, text=True, timeout=60)


def _guard_refusals():
    """Every reason the real Settings guard refuses a POST with (each one a 403), asked of the
    guard itself: another machine's peer, a forwarding header, a foreign Host, a foreign
    Origin, a missing token."""
    good = {"host": HOST, "origin": f"http://{HOST}", "content_type": "application/json",
            "token": "t", "expected": "t", "peer": "127.0.0.1", "forwarded": False}
    assert sp.guard("POST", INSTALL, **good) is None, "the good request passes"
    reasons = []
    for bad in ({"peer": "203.0.113.9"}, {"forwarded": True}, {"host": "evil.example:1236"},
                {"origin": "http://evil.example"}, {"token": None}):
        status, reason = sp.guard("POST", INSTALL, **{**good, **bad})
        assert status == 403 and reason, (bad, status, reason)
        reasons.append(reason)
    return reasons


def _passed_the_guard(output):
    """True when the CLI's output reports no refusal by the Settings guard (a 403): none of
    the guard's own reasons, which the CLI prints as it gets them, and not "HTTP 403", the
    client's words for a 403 without a JSON body. The digits alone prove nothing: a named
    refusal holds an address, and its port is drawn at random for each run."""
    return "HTTP 403" not in output and not any(r in output for r in _guard_refusals())


def m6_a_port_holding_the_digits_403_is_not_a_guard_refusal():
    """The CLI's named refusal holds the address LM Studio was asked at, and that port is drawn
    at random for each run. Its real text, with the port made one that holds the digits 403,
    still passed the guard; the guard's own refusals and the client's "HTTP 403" did not."""
    r = _cli("install", CHAT_ID)
    out = r.stdout + r.stderr
    assert r.returncode == 1 and "not answering" in out, (r.stdout, r.stderr)
    ports = set(re.findall(r"127\.0\.0\.1:(\d+)", out))
    assert len(ports) == 1, f"the refusal names one address: {out}"
    for digits in ("40399", "14030", "54403"):
        forced = out.replace(ports.copy().pop(), digits)
        assert "403" in forced and "not answering" in forced, forced
        assert _passed_the_guard(forced), f"a port is not a status: {forced}"
    for reason in _guard_refusals():
        assert not _passed_the_guard(f"igorlmctl catalog: {reason}"), reason
    assert not _passed_the_guard("igorlmctl catalog: HTTP 403"), "a 403 with no JSON body"
    assert _passed_the_guard("igorlmctl catalog: HTTP 409")


def t27_the_cli_with_the_daemon_down():
    closed = st.closed_url().rsplit(":", 1)[1]
    for args in (["status"], ["list"], ["install", CHAT_ID], ["dismiss"], ["stop"]):
        r = _cli(*args, port=closed)
        assert r.returncode != 0, (args, r)
        assert "the daemon is not running" in (r.stdout + r.stderr), (args, r.stdout, r.stderr)


def t29_the_cli_posts_through_the_unchanged_guard():
    r = _cli("status")
    assert r.returncode == 0 and "no install job" in r.stdout, (r.stdout, r.stderr)
    r = _cli("list")
    assert r.returncode == 0 and CHAT_ID in r.stdout, (r.stdout, r.stderr)
    assert "not downloaded" in r.stdout, r.stdout
    r = _cli("install", CHAT_ID)
    assert r.returncode == 1 and "not answering" in (r.stdout + r.stderr), (r.stdout, r.stderr)
    assert _passed_the_guard(r.stdout + r.stderr), "the CLI's POST passed the guard (a named 409)"
    r = _cli("dismiss")
    assert r.returncode == 0, (r.stdout, r.stderr)
    r = _cli("stop")
    assert r.returncode == 1 and "downloading" in (r.stdout + r.stderr), (r.stdout, r.stderr)
    r = _cli("install")
    assert r.returncode == 2, "install needs an entry id"
    r = _cli("nonsense")
    assert r.returncode == 2, r
    # The same POST without the token, and with a foreign Origin: 403.
    body = json.dumps({"entry": CHAT_ID}).encode()
    assert post(INSTALL, body=body)[0] == 403
    assert post(INSTALL, body=body, token=token(), origin="http://localhost:1")[0] == 403


def rt_s14_screening_through_the_route_and_the_cli_keeps_the_gate():
    """feature_vram_tiers screening downloads (user decision 2026-11-26): the install route takes
    an optional boolean "screening" (anything else is 400, before the Runner is asked); the
    route hands it to the panel's decision (an approved entry, or a candidate while the
    catalog-candidates Setting is off, is refused for screening before the gate is asked); a
    screenable request still meets the FR-10 gate (LM Studio is not answering here), and
    `igorlmctl catalog install ID --screening` posts it through the unchanged guard. The
    gate cannot be opened here without an LM Studio stand-in, so the 202 path is covered by
    test_catalog_screening.py's Runner and decision tests."""
    settings, jobs = server._SETTINGS, server._CATALOG_JOBS
    gemma = "gemma-4-12b-it-q5km-64k"
    for bad in ("yes", 1, None, [True]):
        status, payload = settings.install({"entry": gemma, "screening": bad})
        assert status == 400 and "screening" in payload.get("error", ""), (bad, status, payload)
    status, payload = settings.install({"entry": CHAT_ID, "screening": True})
    assert status == 409 and "only a candidate" in payload["error"], (status, payload)
    status, payload = settings.install({"entry": gemma, "screening": True})
    assert status == 409 and "catalog-candidates" in payload["error"], (status, payload)
    with env(IGORLM_CATALOG_CANDIDATES="on"):
        status, payload = settings.install({"entry": gemma, "screening": True})
        assert status == 409 and "not answering" in payload["error"], (status, payload)
        r = _cli("install", gemma, "--screening")
        assert r.returncode == 1 and "not answering" in (r.stdout + r.stderr), \
            (r.stdout, r.stderr)
        assert _passed_the_guard(r.stdout + r.stderr), \
            "the CLI's POST passed the guard (a named 409)"
    status, payload = settings.install({"entry": CHAT_ID, "screening": False})
    assert status == 409 and "not answering" in payload["error"], "false is a normal install"
    r = _cli("install", CHAT_ID, "--screening")
    assert r.returncode == 1 and "only a candidate" in (r.stdout + r.stderr), (r.stdout, r.stderr)
    assert jobs.job() is None, "no refusal created a job"


def _blocked_runner(stage_dir, content=b"x" * 4096, slow=None, hasher=None, closed=None):
    """A real Runner over a temp catalog/state whose hasher waits on `slow` (an Event)."""
    import hashlib
    from igorlm import catalog_jobs as cj
    entry = copy.deepcopy(shipped()[CHAT_ID])
    entry["files"] = [dict(entry["files"][0], size=len(content),
                           sha256=hashlib.sha256(content).hexdigest())]
    cat = os.path.join(stage_dir, "catalog.json")
    with open(cat, "w") as f:
        json.dump({"schema": 1, "entries": [entry]}, f)
    models = os.path.join(stage_dir, "models")
    path = os.path.join(models, *entry["files"][0]["path"].split("/"))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(content)

    def waiting(p, on_chunk=None):
        if slow is not None:
            slow.wait(30)
        return cj.sha256_file(p, on_chunk)
    closed = closed or st.closed_url()
    return cj.Runner(statedir=lambda: os.path.join(stage_dir, "state"),
                     models_dir=lambda: models, entries=lambda: catalog.load(cat),
                     base_url=lambda: closed, poll_s=0.005, enabled=True,
                     gate=lambda url: catalog.catalog_actions_allowed(True, True, url),
                     hasher=hasher or waiting)


def ec06_two_tabs_press_install_and_the_second_gets_409():
    import threading
    gate = threading.Event()
    with tempfile.TemporaryDirectory() as d:
        runner = _blocked_runner(d, slow=gate)
        settings = sp.Settings(None, server._SETTINGS.panel, catalog_jobs=runner)
        runner.start(CHAT_ID)                       # the first tab's job
        status, payload = settings.install({"entry": CHAT_ID})
        assert status == 409, (status, payload)
        assert CHAT_ID in payload["error"] and "running" in payload["error"], payload
        assert payload["job"]["state"] in ("checking", "verifying"), payload
        gate.set()
        assert runner.wait(20) and runner.job()["state"] == "verified"


def h1_an_orphaned_job_is_taken_over_through_the_route():
    """Gate finding H1: a non-terminal job no worker holds never sticks the slot. The route
    hands it to start()'s take-over (409 "resuming the earlier ... job"), which runs it."""
    from igorlm import catalog_jobs as cj
    with tempfile.TemporaryDirectory() as d:
        closed = st.closed_url()
        runner = _blocked_runner(d, closed=closed)
        state = os.path.join(d, "state")
        os.makedirs(state)
        with open(os.path.join(state, cj.JOB_FILE), "w") as f:
            json.dump({"schema": 1, "job": {
                "id": "orphan1", "entry": CHAT_ID, "state": "checking", "step_detail": "",
                "lmstudio_job_id": None, "lmstudio_url": closed, "lm_status": None,
                "bytes_done": 0, "bytes_total": 4096, "bytes_hashed": 0,
                "last_progress_at": None, "started_at": 1.0, "updated_at": 1.0, "error": None,
                "verify": {}}}, f)
        assert runner.job()["resuming"] is True
        settings = sp.Settings(None, server._SETTINGS.panel, catalog_jobs=runner)
        status, payload = settings.install({"entry": CHAT_ID})
        assert status == 409 and payload["error"] == f"resuming the earlier {CHAT_ID} job", \
            (status, payload)
        assert runner.wait(20) and runner.job()["id"] == "orphan1", runner.job()
        assert runner.job()["state"] == "verified", runner.job()


def ec15_hashing_a_large_file_does_not_block_the_event_loop():
    import hashlib
    from igorlm import catalog_jobs as cj
    big = 256 * 1024 * 1024
    with tempfile.TemporaryDirectory() as d:
        zeros = hashlib.sha256()
        for _ in range(big // (8 << 20)):
            zeros.update(bytes(8 << 20))

        def slow_hasher(p, on_chunk=None):
            def chunk(n):
                time.sleep(0.01)                     # a slow disk: about 0.3 s more
                if on_chunk:
                    on_chunk(n)
            return cj.sha256_file(p, chunk)
        runner = _blocked_runner(d, content=b"\0", hasher=slow_hasher)
        entry = catalog.load(os.path.join(d, "catalog.json"))[0][0]
        path = os.path.join(d, "models", *entry["files"][0]["path"].split("/"))
        sparse_file.make(path, big)                          # sparse: 256 MB of zeros
        entry["files"][0].update(size=big, sha256=zeros.hexdigest())
        with open(os.path.join(d, "catalog.json"), "w") as f:
            json.dump({"schema": 1, "entries": [entry]}, f)
        runner.start(CHAT_ID)
        answered, worst = 0, 0.0
        # One read per turn: the worker re-saves the job file at every step, so two reads
        # of runner.job() may give two different answers.
        while True:
            job = runner.job()
            if not job or job["state"] not in ("checking", "verifying"):
                break
            t0 = time.monotonic()
            status, _h, _b = request("GET", "/settings/api/state")
            worst = max(worst, time.monotonic() - t0)
            if job["state"] == "verifying":
                answered += status == 200
        assert runner.wait(60) and runner.job()["state"] == "verified", runner.job()
        assert answered >= 1, "a GET was answered while the verify ran"
        assert worst < 2.0, worst


def install_card_states_follow_state_of_and_the_job():
    chat = shipped()[CHAT_ID]
    pin = chat["files"][0]
    with tempfile.TemporaryDirectory() as models:
        card = _card(chat, machine(), models_dir=models)
        inst = card["install"]
        assert inst["enabled"] and inst["label"] == "Install", inst
        assert inst["download_bytes"] == pin["size"] and inst["folder"] == models, inst
        path = os.path.join(models, *pin["path"].split("/"))
        os.makedirs(os.path.dirname(path))
        part = catalog.partial_path(models, pin)
        sparse_file.make(part, 1000)
        inst = _card(chat, machine(), models_dir=models)["install"]
        assert inst["enabled"] and inst["label"] == "Install", inst
        assert inst["download_bytes"] == pin["size"] - 1000, inst
        assert "continue" in inst["note"], inst
        os.unlink(part)
        sparse_file.make(path, pin["size"])
        card = _card(chat, machine(), models_dir=models)
        assert card["state"]["state"] == catalog.UNVERIFIED
        inst = card["install"]
        assert inst["enabled"] and inst["label"] == "Verify" and inst["download_bytes"] == 0, \
            "the file is on disk: the button says what it does (no download)"
        s_ = os.stat(path)
        cache = {path: catalog.cache_row(s_, pin["sha256"], "2026-11-20")}
        card = _card(chat, machine(), models_dir=models, hash_cache=cache)
        assert card["state"]["state"] == catalog.VERIFIED
        assert card["install"]["enabled"] is False, card["install"]
        cache = {path: catalog.cache_row(s_, "0" * 64, "2026-11-20")}
        card = _card(chat, machine(), models_dir=models, hash_cache=cache)
        assert card["state"]["state"] == catalog.HASH_MISMATCH
        assert card["install"]["enabled"] is False and path in card["install"]["reason"], card
        sparse_file.make(path, pin["size"] - 5)
        card = _card(chat, machine(), models_dir=models)
        assert card["state"]["state"] == catalog.WRONG_SIZE, card["state"]
        inst = card["install"]
        assert inst["enabled"] is False, "D-C21: Install cannot repair a wrong-size file"
        assert ("LM Studio reports this file as downloaded, so pressing Install cannot repair "
                "it: remove it in LM Studio (My Models), then press Install") in inst["reason"]
        os.unlink(path)
        running = {"id": "j", "entry": CHAT_ID, "state": "downloading"}
        inst = _card(chat, machine(), models_dir=models, job=running)["install"]
        assert inst["enabled"] is False and "running" in inst["reason"], inst
        done = dict(running, state="failed", error="gate: x")
        inst = _card(chat, machine(), models_dir=models, job=done)["install"]
        assert inst["enabled"] is True, "a terminal job shown on the card does not disable it"
        vision = next(e for e in shipped().values() if e["role"] == "vision")
        inst = _card(vision, machine(), models_dir=models)["install"]
        assert inst["enabled"] is False, inst


def t20_the_payload_carries_the_runners_job():
    d = get_json(CATALOG)
    assert d["job"] is None and d.get("poll") is False, d.get("poll")


# ---- Phase 3, slice 3b: Add to my list, the location rule, the pins, Load now ----------------
LOAD = "/settings/api/catalog/load"
LAN_URL = "http://10.50.0.20:1234"            # never contacted: only named in entries
CHAT_FILE = "unsloth/Qwen3.6-35B-A3B-GGUF/Qwen3.6-35B-A3B-UD-IQ3_XXS.gguf"


def mine():
    """This host's catalog identifier for the chat entry, from the real _catalog_identity()."""
    return server._catalog_identity(entry_id=CHAT_ID)[1]


def raw_ps(identifier, model_key=LOCAL_MODEL, device=None, path=CHAT_FILE):
    return {"type": "llm", "identifier": identifier, "modelKey": model_key,
            "deviceIdentifier": device, "path": path, "status": "idle",
            "contextLength": 172032, "parallel": 1}


@contextlib.contextmanager
def seeded_ps(ps):
    """Discovery of this host seeded from the fixture rows, with `ps` as the RAW `lms ps`
    rows the same read returned (the FR-17 predicate's and the card's residency input)."""
    found = ms.merge_discovery(LOCAL_URL, True, ms.Listings(ps=ps, ls=SERVER_PS_LS["ls"]))
    found["lms_ps"] = ps
    ms.clear_discovery()
    ms.seed_discovery(LOCAL_URL, found, ttl=600)
    try:
        yield found
    finally:
        ms.clear_discovery()


def stored_g9():
    """A saved list with the migrated `local` entry (the bare key) holding autoload, the
    pinned variant `key@iq3_xxs` and another quant at this host's URL, and the key at another
    host's URL (G9's cases, T-23)."""
    return {"schema": 1, "version": 5, "connection": {}, "spread": "fill-first",
            "vision": "auto", "entries": [
                {"name": "local", "enabled": True, "autoload": True, "location": "local"},
                {"name": "remote", "enabled": True, "autoload": False, "location": "unknown"},
                {"name": "pinned-variant", "model": LOCAL_MODEL + "@iq3_xxs", "url": LOCAL_URL,
                 "enabled": True, "autoload": False, "parallel": 1, "context_budget": 65536,
                 "location": "local"},
                {"name": "other-quant", "model": LOCAL_MODEL + "@q8_0", "url": LOCAL_URL,
                 "enabled": True, "autoload": False, "parallel": 1, "context_budget": 65536,
                 "location": "local"},
                {"name": "peer-copy", "model": LOCAL_MODEL, "url": LAN_URL, "enabled": True,
                 "autoload": False, "parallel": 1, "context_budget": 65536,
                 "location": "link:9f3a"}]}


@contextlib.contextmanager
def saved(doc):
    FILES.write_models(doc)
    try:
        yield doc
    finally:
        FILES.remove_models()
        bal.reload()


def _plan(doc=None):
    doc = doc if doc is not None else ms.editable()[0]
    engines, _problem = ms.engines_or_note()
    return cp.add_plan(shipped()[CHAT_ID], mine(), doc, engines, LOCAL_URL)


def _validate(selection, stored=None, rule=True):
    stored = stored if stored is not None else ms.editable()[0]
    engines, _problem = ms.engines_or_note()
    found = ms.discovery_for(stored, engines, server._SETTINGS.runner)
    port = server._SETTINGS.panel.location_rule(found) if rule else None
    return ms.validate(selection, found, stored, engines, catalog=port)


def _entry(doc, name):
    return next(e for e in doc["entries"] if e["name"] == name)


def t23_add_to_my_list_saves_a_local_pinned_autoload_entry():
    with verified_chat_files(), seeded_ps([]), saved(stored_g9()):
        stored = ms.editable()[0]
        plan = _plan(stored)
        new = plan["entry"]
        assert new["model"] == mine() and mine().endswith("-" + LOCAL_MODEL), new
        assert plan["selection"]["entries"][0] == new, "rank 0"
        assert plan["autoload_from"] == "local", plan
        assert [d["name"] for d in plan["disabled"]] == ["local", "pinned-variant"], plan
        assert any("disabled: local" in line and "JIT" in line for line in plan["review"])
        v = _validate(plan["selection"], stored)
        assert v.errors == [], v.errors
        assert not any(ms.PRIVACY_WARNING in w for w in v.warnings), v.warnings
        got = _entry(v.doc, new["name"])
        assert got["context_budget"] == 172032 and got["parallel"] == 1, got
        assert got["autoload"] is True and got["location"] == "local", got
        assert backends.fast_method(got) == "reasoning-effort", got
        assert "catalog" not in got, "no catalog key is stored"
        assert _entry(v.doc, "local")["autoload"] is False
        assert _entry(v.doc, "local")["enabled"] is False
        assert _entry(v.doc, "pinned-variant")["enabled"] is False
        assert _entry(v.doc, "other-quant")["enabled"] is True, "another quant stays"
        assert _entry(v.doc, "peer-copy")["enabled"] is True, "another host's URL stays"
        with env(IGORLM_BALANCER=st.closed_url() + "/v1"):
            out = ms.save(v.doc, 5)
        assert out.version == 6, out
        back, note = backends.stored_selection()
        assert note is None and _entry(back, new["name"])["location"] == "local", (note, back)
        backends.effective(mode=backends.MIGRATION_DEFAULT_MODE)       # the loader accepts it


def t31_validate_holds_a_catalog_identifier_to_its_pins():
    with verified_chat_files(), seeded_ps([]), saved(stored_g9()):
        plan = _plan()

        def with_new(**fields):
            sel = copy.deepcopy(plan["selection"])
            sel["entries"][0].update(fields)
            return _validate(sel)
        v = with_new(parallel=2)
        assert any("parallel" in e and "1" in e for e in v.errors), v.errors
        v = with_new(context_budget=200000)
        assert any("172032" in e for e in v.errors), v.errors
        v = with_new(context_budget=100000)
        assert v.errors == [], v.errors
        assert any("the model stays loaded at 172032; a lower budget frees no VRAM" in w
                   for w in v.warnings), v.warnings
        v = with_new()
        assert v.errors == [] and not any("172032" in w for w in v.warnings), v


def t36_the_location_rule_through_validate():
    def sel(model, url=LOCAL_URL):
        return {"connection": {}, "spread": "fill-first", "vision": "auto", "entries": [
            {"name": "new-one", "model": model, "url": url, "enabled": True, "autoload": True,
             "context_budget": 172032, "parallel": 1, "suppresses_reasoning": True},
            {"name": "local", "enabled": True, "autoload": False}]}
    autoload_error = "autoload is only for a model on this machine"
    with verified_chat_files():
        with seeded_ps([]):
            v = _validate(sel(mine()), ms.editable()[0])
            assert v.errors == [], v.errors
            assert _entry(v.doc, "new-one")["location"] == "local"
            assert not any(ms.PRIVACY_WARNING in w for w in v.warnings), v.warnings
            v = _validate(sel("box-new-model"), ms.editable()[0])
            assert any(autoload_error in e for e in v.errors), v.errors
            v = _validate(sel(mine(), LAN_URL), ms.editable()[0])
            assert any(autoload_error in e for e in v.errors), v.errors
            v = _validate(sel(mine()), ms.editable()[0], rule=False)       # no predicate wired
            assert any(autoload_error in e for e in v.errors), "today's behaviour"
        # D-C20 (G2 (a)): the key on an LM Link peer does not block it (the load is --local).
        with seeded_ps([raw_ps("peer-" + LOCAL_MODEL, device="9f3a")]):
            v = _validate(sel(mine()), ms.editable()[0])
            assert v.errors == [] and _entry(v.doc, "new-one")["location"] == "local", v
    with seeded_ps([]):                                       # unverified: no hash cache
        v = _validate(sel(mine()), ms.editable()[0])
        assert any(autoload_error in e for e in v.errors), v.errors


def t39_one_call_site_and_discovery_wins():
    entry = {"name": "cat", "model": mine(), "url": LOCAL_URL, "enabled": True,
             "autoload": True, "parallel": 1, "context_budget": 172032, "location": "unknown"}
    doc = dict(stored_g9(), entries=[entry, {"name": "local", "enabled": True,
                                              "autoload": False, "location": "local"}])
    with verified_chat_files(), saved(doc):
        with seeded_ps([]):
            item = next(m for m in server._SETTINGS.state()["models"] if m["name"] == "cat")
            assert item["location"] == "local" and item["badge"] == "this machine", item
        with seeded_ps([raw_ps(mine(), device="9f3a")]):
            item = next(m for m in server._SETTINGS.state()["models"] if m["name"] == "cat")
            assert item["location"] == "link:9f3a", item
            v = _validate(copy.deepcopy(doc), doc)
            assert _entry(v.doc, "cat")["location"] == "link:9f3a", v
    with open(os.path.join(ROOT, "igorlm", "model_select.py"), encoding="utf-8") as f:
        tree = ast.parse(f.read())
    sites = []
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            sites += [node.name for sub in ast.walk(node) if isinstance(sub, ast.Call)
                      and getattr(sub.func, "attr", None) == "counts_as_local"]
    assert sites == ["location"], sites


def t22_the_load_route_joins_routes_and_the_guard():
    assert sp.ROUTES.get(LOAD) == "POST", sp.ROUTES.get(LOAD)
    g = lambda **kw: sp.guard(**dict(dict(  # noqa: E731
        method="POST", path=LOAD, host=HOST, origin=f"http://{HOST}",
        content_type="application/json", token=sp.TOKEN, peer="127.0.0.1", forwarded=False),
        **kw))
    assert g() is None
    assert g(host="evil.example:1236")[0] == 403 and g(origin="http://evil.example")[0] == 403
    assert g(token=None)[0] == 403 and g(content_type="text/plain")[0] == 415
    tok = token()
    assert post(LOAD)[0] == 403, "no token"
    assert post(LOAD, token=tok, body=b"{" + b" " * (70 * 1024) + b"}")[0] == 413
    assert request("GET", LOAD)[0] == 405
    status, _h, body = post(LOAD, token=tok)
    assert status == 409 and "not answering" in json.loads(body)["error"], (status, body)


def t29_igorlmctl_catalog_load():
    r = _cli("load")
    assert r.returncode == 1 and "not answering" in (r.stdout + r.stderr), (r.stdout, r.stderr)
    assert _passed_the_guard(r.stdout + r.stderr), "the CLI's POST passed the guard"
    r = _cli("load", port=st.closed_url().rsplit(":", 1)[1])
    assert r.returncode != 0 and "the daemon is not running" in (r.stdout + r.stderr)


def _wait_resolution(timeout=60):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        t = server._stack_thread
        if t is not None and not t.is_alive() and server._stack_state["state"] in ("ready",
                                                                                   "failed"):
            return t
        time.sleep(0.05)
    raise AssertionError(f"no resolution settled: {dict(server._stack_state)}")


def t34_a_save_that_changes_autoload_starts_exactly_one_resolution():
    from igorlm import statefile
    tok = token()

    def save(sel):
        version = ms.editable()[1]
        status, _h, body = post("/settings/api/selection", token=tok, body=json.dumps(
            {"version": version, "selection": sel}).encode())
        assert status == 200, (status, body[:400])
        return json.loads(body)
    with verified_chat_files(), seeded_ps([]), saved(stored_g9()):
        plan = _plan()
        before = server._stack_state["ts"]
        answer = save(plan["selection"])
        assert answer["kick"] == "started", answer.get("kick")
        first = _wait_resolution()
        assert server._stack_state["ts"] > before, "the stack state left its idle value"
        ts = server._stack_state["ts"]
        answer = save(ms.editable()[0] | {"spread": "least-busy"})    # autoload unchanged
        assert answer["kick"] is None and server._stack_state["ts"] == ts, answer.get("kick")
        assert server._stack_thread is first
        # EC-23: a resolution already running (it waits on the real launch lock the test
        # holds) when the autoload model changes: exactly one more starts after the save.
        doc = ms.editable()[0]
        back = copy.deepcopy(doc)
        for e in back["entries"]:
            e["autoload"] = e["name"] == "other-quant"
        with statefile.state_lock(server._launch_state_path(), timeout=5) as held:
            assert held
            assert server._kick_stack_resolution() == "started"
            running = server._stack_thread
            saved_at = time.monotonic()
            answer = save(back)
            assert answer["kick"] == "queued", answer.get("kick")
            assert running.is_alive() and server._stack_thread is running
        running.join(60)
        deadline = time.monotonic() + 60
        while server._stack_thread is running and time.monotonic() < deadline:
            time.sleep(0.05)
        follower = _wait_resolution()
        assert follower is not running and follower is not first, "one resolution after it"
        assert time.monotonic() > saved_at
    server._set_stack_state("unknown", "")


def t_cat3b_the_cards_add_and_load_now_states():
    chat = shipped()[CHAT_ID]
    ident = mine()
    engines, _problem = ms.engines_or_note()
    with tempfile.TemporaryDirectory() as models:
        path = os.path.join(models, *CHAT_FILE.split("/"))
        os.makedirs(os.path.dirname(path))
        sparse_file.make(path, chat["files"][0]["size"])
        cache = {path: catalog.cache_row(os.stat(path), chat["files"][0]["sha256"], "x")}
        rule = cp.LocationRule(server._catalog_identity, models, cache, [])
        base = dict(models_dir=models, hash_cache=cache, ps_rows=[],
                    identifiers={CHAT_ID: ident}, location_rule=rule,
                    selection=stored_g9(), engine_list=engines, discovery_url=LOCAL_URL,
                    stack={"state": "ready", "detail": ""}, autoload=None)
        card = _card(chat, machine(), **base)
        assert card["add"]["shown"] and card["add"]["enabled"], card["add"]
        assert card["add"]["plan"]["entry"]["model"] == ident, card["add"]
        assert card["load_now"]["shown"] is False
        # EC-14: the gate closed: no Add, its reason shown.
        card = _card(chat, machine(), actions=(False, "LM Studio's API is not answering"),
                     **base)
        assert card["add"]["enabled"] is False and "not answering" in card["add"]["reason"]
        # The bare key resident here: said BEFORE Add, and Add stays offered.
        card = _card(chat, machine(), **dict(base, ps_rows=[raw_ps(LOCAL_MODEL)]))
        assert card["add"]["enabled"] and f"loaded as {LOCAL_MODEL}" in card["add"]["note"]
        # Listed as the autoload model, not loaded: the healer's stack state and Load now.
        failed = {"state": "failed", "detail": "chat load failed (rc=78): it is refused"}
        card = _card(chat, machine(), **dict(base, listed={ident}, autoload=ident, stack=failed))
        assert card["add"]["shown"] is False, card["add"]
        assert card["load_now"]["shown"] and card["load_now"]["enabled"], card["load_now"]
        assert card["load_now"]["stack"] == failed, card["load_now"]
        card = _card(chat, machine(), actions=(False, "closed"),
                     **dict(base, listed={ident}, autoload=ident))
        assert card["load_now"]["enabled"] is False and card["load_now"]["reason"] == "closed"
        # Listed but not the autoload model (gate M1): Load now is shown disabled, saying why.
        card = _card(chat, machine(), **dict(base, listed={ident}, autoload="other-model"))
        assert card["load_now"]["shown"] and not card["load_now"]["enabled"], card["load_now"]
        assert "not the model IgorLM loads" in card["load_now"]["reason"], card["load_now"]
        # In your list (loaded as pinned): neither action.
        v1 = [{"key": LOCAL_MODEL, "loaded_instances": [{"id": ident, "config": {
            "context_length": 172032, "parallel": 1, "flash_attention": True,
            "offload_kv_cache_to_gpu": True}}]}]
        card = _card(chat, machine(), **dict(base, listed={ident}, autoload=ident,
                                             ps_rows=[raw_ps(ident)], v1_models=v1))
        assert card["state"]["state"] == catalog.IN_LIST, card["state"]
        assert not card["add"]["shown"] and not card["load_now"]["shown"]
        assert card["state"]["kv_note"] == catalog.KV_NOTE
        # Without the slice-3b facts (older callers), nothing is offered.
        assert _card(chat, machine(), models_dir=models, hash_cache=cache)["add"]["shown"] \
            is False


def t_cat3b_igorlmctl_setup_judges_s15_with_the_one_identity():
    """Gate H1: `igorlmctl setup` (setup_facts.local_panel()) judges S15 over the same
    identity port as the page, so a listed, not-loaded catalog autoload model waits on the
    healer there too (it read "not in your list" without the port)."""
    from igorlm import setup_facts
    entry = {"name": "cat", "model": mine(), "url": LOCAL_URL, "enabled": True,
             "autoload": True, "parallel": 1, "context_budget": 172032, "location": "local"}
    doc = dict(stored_g9(), entries=[entry])          # no bare-key entry to lean on
    from igorlm import setup_check
    with verified_chat_files(), saved(doc), seeded_ps([]):
        facts = setup_facts.local_panel().facts()
    assert facts["identifiers"][CHAT_ID] == mine(), facts["identifiers"]
    # S15's own judge (the closed LM Studio port holds the row back behind S6 in the checklist).
    verdict = setup_check._s15(dict(facts, approved_chat=shipped()[CHAT_ID]))
    assert verdict.status == "waiting", verdict


def t_cat3b_the_payload_polls_while_a_listed_identifier_is_not_loaded():
    d = get_json(CATALOG)
    assert d["poll"] is False
    card = _ids(d)[CHAT_ID]
    assert "add" in card and "load_now" in card, sorted(card)
    assert card["state"]["identifier"] == mine(), card["state"]


def t_review_round_route_decision_and_card_rules():
    """Re-gate M2: the install route's decision (catalog_panel.install_decision, which
    Panel.install_check runs over facts read now) gives the vision entry the role refusal with
    a file missing and lets a Verify start with every file present. Re-gate L1 / review LOW-4:
    Load now is chat-only and polled only for the autoload model. Review LOW-6: only chat
    entries get a catalog identifier."""
    vision, chat = shipped()[VISION_ID], shipped()[CHAT_ID]
    shown = {CHAT_ID, VISION_ID}
    with tempfile.TemporaryDirectory() as models:
        facts = {"machine": machine(), "actions": {"ok": True, "reason": ""},
                 "models_dir": models, "hash_cache": {}}
        assert cp.install_decision(vision, facts, shown) == cp.ROLE_REFUSAL
        for pin in vision["files"]:
            path = os.path.join(models, *pin["path"].split("/"))
            os.makedirs(os.path.dirname(path), exist_ok=True)
            sparse_file.make(path, pin["size"])
        assert cp.install_decision(vision, facts, shown) is None
        assert cp.install_decision(vision, facts, {CHAT_ID}) == cp.HIDDEN_REFUSAL
        state = {"state": catalog.VERIFIED, "identifier": "box-v", "listed": True}
        assert cp.load_now_state(vision, state, {"autoload": "box-v"})["shown"] is False
    ids = server._SETTINGS.panel._identifiers()
    assert CHAT_ID in ids and VISION_ID not in ids, ids
    card_state = {"state": catalog.VERIFIED, "identifier": "box-c", "listed": True}
    off = cp.load_now_state(chat, card_state, {"autoload": "other"})
    assert off["shown"] and not off["enabled"] and not cp.polls_for(off), off
    on = cp.load_now_state(chat, card_state, {"autoload": "box-c",
                                              "actions": {"ok": True, "reason": ""},
                                              "ps_rows": []})
    assert on["enabled"] and cp.polls_for(on), on


def t_review_round_the_cli_panel_reads_the_job_and_the_healers_model():
    """Review MEDIUM-3 / LOW-5: `igorlmctl setup`'s panel reads the persisted install job
    (so S14 shows a running download as waiting), and every panel's autoload model is the
    healer's own (_chat_model, which honours IGORLM_CHAT_MODEL)."""
    from igorlm import setup_facts
    job_file = os.path.join(briefing_log.state_dir(), "catalog-job.json")
    os.makedirs(os.path.dirname(job_file), exist_ok=True)
    with open(job_file, "w") as f:
        json.dump({"schema": 1, "job": {
            "id": "p1", "entry": CHAT_ID, "state": "downloading", "step_detail": "",
            "lmstudio_job_id": "j", "lmstudio_url": LOCAL_URL, "lm_status": "downloading",
            "bytes_done": 1, "bytes_total": 2, "bytes_hashed": 0, "last_progress_at": 1.0,
            "started_at": 1.0, "updated_at": 1.0, "error": None, "verify": {}}}, f)
    try:
        with seeded_ps([]):
            facts = setup_facts.local_panel().facts()
        assert (facts["job"] or {}).get("state") == "downloading", facts["job"]
        with saved(stored_g9()), env(IGORLM_CHAT_MODEL="hand-model"), seeded_ps([]):
            assert server._SETTINGS.panel.facts()["autoload"] == "hand-model"
    finally:
        os.unlink(job_file)


TESTS = [fr10_catalog_actions_allowed_truth_table,
         t22_the_catalog_route_joins_routes_and_the_guard,
         t22_the_real_daemon_guards_the_catalog_route,
         t22_every_catalog_response_carries_the_headers,
         t20_the_payload_shape_lmstudio_actions_and_about,
         fr5_an_entry_card_carries_fit_state_tested_on_and_a_disabled_install,
         t_nfr2_a_warm_answer_comes_within_one_second,
         t25_candidates_appear_only_when_the_setting_is_on,
         rt4_the_approved_vision_entry_is_never_installable_from_the_catalog,
         ec01_a_bad_catalog_fails_closed_and_nothing_else_breaks,
         ec10_unfit_entries_show_the_fit_reason_on_a_disabled_install,
         t24_build_state_badges_with_a_catalog, t24_a_stored_catalog_id_is_approved,
         t24_the_state_api_carries_the_badges_and_the_catalog_sees_the_files,
         nfr2_a_failed_gpu_read_is_retried_a_good_one_kept,
         t10_install_refuses_bad_ids_and_never_calls_the_runner,
         t22_the_new_routes_join_routes_and_the_guard, t27_the_cli_with_the_daemon_down,
         t29_the_cli_posts_through_the_unchanged_guard,
         m6_a_port_holding_the_digits_403_is_not_a_guard_refusal,
         rt_s14_screening_through_the_route_and_the_cli_keeps_the_gate,
         ec06_two_tabs_press_install_and_the_second_gets_409,
         h1_an_orphaned_job_is_taken_over_through_the_route,
         ec15_hashing_a_large_file_does_not_block_the_event_loop,
         install_card_states_follow_state_of_and_the_job,
         t20_the_payload_carries_the_runners_job,
         t23_add_to_my_list_saves_a_local_pinned_autoload_entry,
         t31_validate_holds_a_catalog_identifier_to_its_pins,
         t36_the_location_rule_through_validate, t39_one_call_site_and_discovery_wins,
         t22_the_load_route_joins_routes_and_the_guard, t29_igorlmctl_catalog_load,
         t34_a_save_that_changes_autoload_starts_exactly_one_resolution,
         t_cat3b_the_cards_add_and_load_now_states,
         t_cat3b_igorlmctl_setup_judges_s15_with_the_one_identity,
         t_vision_with_its_files_present_offers_verify_and_reaches_verified,
         t_cat3b_the_payload_polls_while_a_listed_identifier_is_not_loaded,
         t_review_round_route_decision_and_card_rules,
         t_review_round_the_cli_panel_reads_the_job_and_the_healers_model]

if __name__ == "__main__":
    failed = 0
    try:
        for t in TESTS:
            try:
                t()
                print(f"PASS {t.__name__}")
            except Exception as e:
                failed += 1
                print(f"FAIL {t.__name__}: {type(e).__name__}: {e}")
    finally:
        DAEMON.stop()
        BAL_SRV.shutdown()
    print(f"{len(TESTS) - failed}/{len(TESTS)} passed")
    sys.exit(1 if failed else 0)
