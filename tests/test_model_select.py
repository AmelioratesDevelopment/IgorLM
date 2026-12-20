#!/usr/bin/env python3
"""feature_lmstudio_multi_engine Phase 4, Task 4.1 (and the stdlib halves of 4.3/4.4): the
Settings writer `igorlm/model_select.py` — discovery merge, validation, save with its CAS
and `_commit()` reload, the CLI — plus `igorlmctl mode`'s pre-save boundary.

Covers T-20, T-21, T-24, T-25 (logic half; feature_dashboard FR-17 removed the AST half),
T-26, T-27, T-28, T-31, T-33, T-34 (the 17-entry half), T-49, T-50 (save and CLI halves), the
FR-3/EC-18 `mode` refusal and the igorlmctl wrappers, and bug_setup_runtime_and_link_rules
RT-13 (engine_locations(), the setup rows' view of _Context.location()). The venv halves
(the guard, the real daemon routes, TM-3) are in tests/test_settings_api.py.

HERMETIC: `balancer_stage.stage()` points HOME, IGORLM_BACKENDS, IGORLM_MODELS_FILE and the
mode file into a throwaway directory BEFORE any igorlm import. IGORLM_BALANCER names a
closed port unless a test points it at the REAL in-process balancer; IGORLM_DAEMON_PORT,
IGORLM_LMSTUDIO name closed ports; IGORLM_LMS names a missing file. No test reaches
LM Studio, the live balancer, the live daemon or the user's state.

MOCKING (RULE 5): none. Discovery is tested through its pure merge over the captured fixture
rows (data, not doubles). Every balancer `_commit()` talks to is real code: the in-process
igorlm/balancer.py; a stdlib SimpleHTTPRequestHandler (an unrelated real service, nothing
scripted) for "another error answer"; a closed port for "stopped". A slow balancer is the
real one with its reload mutex held by the test.

NOT TESTED HERE: a save against a balancer older than this feature, whose /status has no
selection field (model_select's refusal before anything is written, and its "older" answer
to a reload). The one real older balancer is in a commit the public repository does not
have, and a stand-in for it would be a mock, so that case has no test.

Run: python3 tests/test_model_select.py (from the repo root)
"""
import ast
import contextlib
import copy
import hashlib
import http.server
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIXTURES = os.path.join(ROOT, "tests", "fixtures")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))
import balancer_stage as st  # noqa: E402
import bench_fixture as fx  # noqa: E402
import file_trouble  # noqa: E402

FILES = st.stage("igorlm-p4-select-")
LOCAL_URL, TUNNEL_URL = st.closed_url(), st.closed_url()
LOCAL_MODEL, REMOTE_MODEL = "qwen3.6-35b-a3b", "remote-qwen3.6-35b-a3b"   # the fixture's two
REMOTE_HASH = "0123456789abcdef0123456789abcdef"
# `remote` is a smart-only tunnel engine discovery does not list; the fixture's LM Link
# instance (REMOTE_MODEL) is a discovered candidate.
TWO = (st.toml_engine("local", LOCAL_URL, LOCAL_MODEL, budget=65536)
       + st.toml_engine("remote", TUNNEL_URL, "tunnel-model", budget=32768, extra=st.NO_FAST))
FILES.write_toml(TWO)
_NOWHERE = os.path.join(tempfile.gettempdir(), "no-such-dir-igorlm-p4-test")
os.environ.update({
    "IGORLM_LMS": os.path.join(_NOWHERE, "lms"),
    "IGORLM_LMSTUDIO": st.closed_url() + "/v1",
    "IGORLM_DAEMON_PORT": st.closed_url().rsplit(":", 1)[1],
})
os.environ.pop("IGORLM_BALANCER_PORT", None)
CLOSED_BALANCER = os.environ["IGORLM_BALANCER"]          # stage(): a closed port + /v1
from igorlm import backends  # noqa: E402
from igorlm import balancer as bal  # noqa: E402
from igorlm import routing_mode  # noqa: E402
from igorlm import statefile  # noqa: E402
try:
    from igorlm import model_select as ms  # noqa: E402
except ImportError as _exc:                    # the red phase: every test fails on its own
    print(f"model_select not importable: {_exc}")
    ms = None

BAL_SRV, BAL_BASE = st.serve(bal.Handler)
MS_PY = os.path.join(ROOT, "igorlm", "model_select.py")
with open(os.path.join(FIXTURES, "lms_ps_idle_remote.json")) as _f:
    PS = json.load(_f)
with open(os.path.join(FIXTURES, "lms_ls_vision.json")) as _f:
    LS = json.load(_f)


# ---- helpers ------------------------------------------------------------------------------
@contextlib.contextmanager
def env(**changes):
    saved_env = {k: os.environ.get(k) for k in changes}
    for k, v in changes.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v
    try:
        yield
    finally:
        for k, v in saved_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


@contextlib.contextmanager
def balancer(url):
    """IGORLM_BALANCER at `url` (+/v1) for the block."""
    with env(IGORLM_BALANCER=url + "/v1"):
        yield


def _remove(path, wait_s=5.0):
    """Unlink `path` if it is there. The in-process balancer may still be reading it (a
    reload a test left to time out finishes in its own thread), and Windows does not remove
    a file that is open: that refusal is waited out."""
    deadline = time.monotonic() + wait_s
    while True:
        try:
            os.unlink(path)
            return
        except FileNotFoundError:
            return
        except PermissionError:
            if time.monotonic() >= deadline:
                raise
            time.sleep(0.05)


@contextlib.contextmanager
def clean_models():
    """No models.json (nor .bak) before and after; the in-process balancer back on the
    migrated tables afterwards."""
    for p in (FILES.models, FILES.models + ".bak"):
        _remove(p)
    try:
        yield
    finally:
        for p in (FILES.models, FILES.models + ".bak"):
            _remove(p)
        FILES.write_toml(TWO)
        bal.reload()


def engines():
    return backends.load()


def prefill():
    """The migrated prefill as the page and the CLI edit it (no `engine` keys)."""
    sel = backends.migrate_mode(engines(), "local-first")
    return dict(sel, entries=[{k: v for k, v in e.items() if k != "engine"}
                              for e in sel["entries"]])


def doc(*entries, spread="fill-first", vision="auto", connection=None):
    return {"connection": connection or {}, "spread": spread, "vision": vision,
            "entries": [copy.deepcopy(e) for e in entries]}


def ref(name, enabled=True, autoload=False, **extra):
    return dict({"name": name, "enabled": enabled, "autoload": autoload}, **extra)


def found(name, model, url=LOCAL_URL, enabled=True, autoload=False, **extra):
    """A discovered entry as the page submits it (no location: validate() decides it)."""
    return dict({"name": name, "model": model, "url": url, "enabled": enabled,
                 "autoload": autoload}, **extra)


def ps_row(identifier, model_key, device=None, ctx=65536, vision=False, kind="llm"):
    row = copy.deepcopy(PS[0])
    row.update(identifier=identifier, modelKey=model_key, deviceIdentifier=device,
               contextLength=ctx, vision=vision, type=kind)
    return row


def ls_row(model_key, device=None, vision=False):
    row = copy.deepcopy(LS[0])
    row.update(modelKey=model_key, deviceIdentifier=device, vision=vision)
    return row


def here(ps=PS, ls=LS, api=None, v1=None, url=LOCAL_URL):
    """Discovery of this host's LM Studio from fixture rows (the pure merge)."""
    return ms.merge_discovery(url, True, ms.Listings(ps=ps, ls=ls, api=api, v1=v1))


def errors_of(selection, discovered=None, stored=None):
    v = ms.validate(selection, discovered, stored if stored is not None else prefill(),
                    engines())
    return " | ".join(v.errors)


def models_bytes():
    try:
        with open(FILES.models, "rb") as f:
            return f.read()
    except FileNotFoundError:
        return None


def saved_doc():
    with open(FILES.models) as f:
        return json.load(f)


def run_cli(*args, extra_env=None):
    """`python3 -m igorlm.model_select ...` with a PATH holding no `lms`."""
    empty = tempfile.mkdtemp(prefix="igorlm-p4-path-")
    e = dict(os.environ, PATH=empty, **(extra_env or {}))
    r = subprocess.run([sys.executable, "-m", "igorlm.model_select", *args], cwd=ROOT,
                       env=e, capture_output=True, text=True, timeout=60)
    shutil.rmtree(empty, True)
    return r


class PlainHTTP:
    """A stdlib SimpleHTTPRequestHandler on an ephemeral port: a real, unrelated service
    (it answers POST with 501). Nothing is scripted."""

    def __init__(self):
        d = tempfile.mkdtemp(prefix="igorlm-p4-plain-")

        class H(http.server.SimpleHTTPRequestHandler):
            def __init__(self, *a, **k):
                super().__init__(*a, directory=d, **k)

            def log_message(self, *args):
                pass

        self.srv, self.base = st.serve(H)

    def stop(self):
        self.srv.shutdown()
        self.srv.server_close()


# ---- T-20: the state API's JSON shape ------------------------------------------------------
def t20_state_shape_from_fixture_discovery():
    disc = here()
    health = {"backends": [{"name": "local", "model": LOCAL_MODEL, "context_budget": 60000,
                            "budget_source": "min", "healthy": True, "rank": 0}],
              "selection_source": "migrated", "generation": 1, "selection_version": 0}
    sel = prefill()
    state = ms.build_state((sel, 0, "migrated", None), engines(), disc, health)
    json.dumps(state)                                   # the API serves it as JSON
    by = {m["name"]: m for m in state["models"]}
    local, remote = by["local"], by["remote"]
    assert local["in_selection"] and local["kind"] == "toml", local
    assert (local["location"], local["badge"]) == ("local", "this machine"), local
    assert local["present"] is True and local["loaded"] is True, local
    assert local["budget_source"] == "backends.toml" and local["context_budget"] == 65536, local
    assert (local["live_context"], local["live_source"]) == (60000, "min"), local
    assert (remote["location"], remote["badge"]) == ("unknown", "unknown"), remote
    assert remote["present"] is False and remote["fast_method"] is None, remote
    cands = [m for m in state["models"] if not m["in_selection"]]
    peer = next(m for m in cands if m["model"] == REMOTE_MODEL)
    assert (peer["location"], peer["badge"]) == (f"link:{REMOTE_HASH}", "LM Link peer"), peer
    assert (peer["context_budget"], peer["budget_source"]) == (172032, "discovery"), peer
    assert peer["fast_method"] == backends.PREFILL, "a Qwen3 LM Link model: the prefill"
    assert all(m["enabled"] is False for m in cands), "discovery never enables (FR-16)"
    vl = [m for m in cands if m["model"] == "qwen3-vl-4b-instruct"]
    assert len(vl) == 1, "one candidate per bare key, whatever the device count"
    assert vl[0]["location"] == "unknown" and vl[0]["badge"] == "unknown", \
        "a bare key on two devices has no single location"
    assert vl[0]["context_budget"] is None and vl[0]["budget_source"] is None, \
        "an unloaded model has no context length to offer"
    assert not any(m["model"] == "remote-embed" for m in state["models"]), "embeddings left out"
    assert state["vision_choices"][:2] == ["auto", "off"], state["vision_choices"]
    assert "qwen3-vl-4b-instruct" in state["vision_choices"], "the vision filter"
    assert LOCAL_MODEL not in state["vision_choices"], "a non-vision model is filtered out"
    assert state["source"] == "migrated" and state["version"] == 0
    assert state["spreads"] == list(backends.SPREADS)
    assert state["privacy_warning"] == ms.PRIVACY_WARNING
    assert state["discovery"]["lms"] is True and state["selection"]["entries"], state["discovery"]


def t20_candidate_budget_source_is_discovery():
    disc = here(ps=[ps_row("box-b-model", "gemma-3-27b", device=REMOTE_HASH, ctx=40960)], ls=[])
    state = ms.build_state((prefill(), 0, "migrated", None), engines(), disc, None)
    cand = next(m for m in state["models"] if m["model"] == "box-b-model")
    assert (cand["context_budget"], cand["budget_source"]) == (40960, "discovery"), cand
    assert cand["name"] == "box-b-model" and not backends.name_problem(cand["name"]), cand
    by = {m["name"]: m for m in state["models"]}
    assert by["local"]["present"] is False, "discovery ran and does not list it"


def t20_without_discovery_presence_is_unknown():
    state = ms.build_state((prefill(), 0, "migrated", None), engines(), None, None)
    assert {m["present"] for m in state["models"]} == {None}, state["models"]
    assert state["vision_choices"] == ["auto", "off"]


# ---- T-49 / H2-13: the location rule --------------------------------------------------------
def t49_is_this_host():
    lm = "http://127.0.0.1:1234/v1"
    box = "http://172.17.0.1:1234"
    assert ms.is_this_host("http://127.0.0.1:1234", lmstudio=lm)
    assert ms.is_this_host("http://localhost:9", lmstudio=lm)
    assert ms.is_this_host("http://[::1]:9", lmstudio=lm)
    assert ms.is_this_host("http://127.0.0.2:9", lmstudio=lm), "the loopback range"
    # feature_shared_lmstudio_keeper OD-K5: H2-13's implicit "[engine.local].url is this host"
    # rule is gone (one predicate, lmstudio.this_host); a docker-bridge URL is this host only
    # through an explicit IGORLM_LMSTUDIO (or the loopback shim in front of it).
    assert not ms.is_this_host(box, lmstudio=lm), "a docker-bridge URL alone is not this host"
    assert ms.is_this_host(box, lmstudio=box + "/v1"), "named by IGORLM_LMSTUDIO"
    assert ms.is_this_host("http://10.7.7.7:1234", lmstudio="http://10.7.7.7:1234/v1")
    assert not ms.is_this_host("http://10.9.9.9:1234", lmstudio=lm)
    assert not ms.is_this_host("not a url", lmstudio=lm)


def t49_a_foreign_url_makes_every_row_unknown():
    foreign = "http://10.9.9.9:1234"
    rows = [ps_row(LOCAL_MODEL, LOCAL_MODEL, device=None)]           # null device: "this host"
    disc = ms.merge_discovery(foreign, False,
                              ms.Listings(ps=rows, ls=LS, api=None, v1=[LOCAL_MODEL, REMOTE_MODEL]))
    assert disc["rows"] and {r["location"] for r in disc["rows"]} == {"unknown"}, disc["rows"]
    assert disc["lms"] is False, "lms rows describe this host, never another URL"
    v = ms.validate(doc(ref("local", autoload=True), ref("remote"),
                        found("peer", REMOTE_MODEL, url=foreign, context_budget=32768)),
                    disc, prefill(), engines())
    assert not v.errors, v.errors
    assert any(ms.PRIVACY_WARNING in w for w in v.warnings), v.warnings
    entry = next(e for e in v.doc["entries"] if e["name"] == "peer")
    assert entry["location"] == "unknown", entry


def t49_this_hosts_url_lets_lms_rows_set_the_location():
    box = "http://172.17.0.1:1234"
    assert ms.is_this_host(box, lmstudio=box + "/v1"), "OD-K5: named by IGORLM_LMSTUDIO"
    disc = ms.merge_discovery(box, True, ms.Listings(ps=PS, ls=[], api=None, v1=None))
    loc = {r["model"]: r["location"] for r in disc["rows"]}
    assert loc == {LOCAL_MODEL: "local", REMOTE_MODEL: f"link:{REMOTE_HASH}"}, loc


def rt13_engine_locations_is_the_one_location_rule():
    """bug_setup_runtime_and_link_rules RT-13 (FR-4): engine_locations() gives every ENABLED
    entry _Context.location()'s answer, the one the Settings badge shows: discovery's row
    first (a peer's `link:<device>` even over a stored "unknown"), else the stored location,
    else "unknown"; "local" only for a URL that is this host."""
    far = "http://10.50.0.20:1234"            # never contacted: a value in a dict only
    selection = doc(ref("local"), found("peer", REMOTE_MODEL, location="unknown"),
                    found("peer1", "peer1-model", location="link:peer1"),
                    found("nowhere", "other-model"),
                    found("far", "far-model", url=far, location="local"),
                    found("off", "off-model", enabled=False, location="link:peer1"))
    got = ms.engine_locations(here(), selection, engines())
    assert got == {"local": "local", "peer": f"link:{REMOTE_HASH}", "peer1": "link:peer1",
                   "nowhere": "unknown", "far": "unknown"}, got
    assert ms.engine_locations(None, selection, engines())["peer"] == "unknown", \
        "no discovery: the stored location"
    page = {m["name"]: m["location"] for m in ms.build_state(
        (selection, 1, "saved", None), engines(), here(), None)["models"] if m["in_selection"]}
    assert all(page[name] == where for name, where in got.items()), (page, got)


def t49_slugs_are_unique_valid_names():
    rows = [ps_row("Qwen/Model:A", "k1"), ps_row("qwen-model-a", "k2"),
            ps_row("ordered", "k3"), ps_row("balanced-x", "k4"), ps_row("engine-y", "k5")]
    disc = ms.merge_discovery(LOCAL_URL, True, ms.Listings(ps=rows, ls=[]),
                              taken=("local", "qwen-model-a"))
    names = [r["name"] for r in disc["rows"]]
    assert len(set(names)) == len(names), names
    assert "local" not in names and "qwen-model-a" not in names, names
    for n in names:
        assert not backends.name_problem(n), (n, backends.name_problem(n))


# ---- T-26: validate() refusals and the H2-15 acceptance ----------------------------------
def t26_zero_enabled_and_no_fast_capable():
    assert "at least one" in errors_of(doc(ref("local", False), ref("remote", False)))
    # remote cannot suppress reasoning (suppresses_reasoning = false, no prefill)
    msg = errors_of(doc(ref("local", False, autoload=True), ref("remote")))
    assert "fast" in msg and "reasoning" in msg, msg


def t26_two_autoload():
    msg = errors_of(doc(ref("local", autoload=True), ref("remote", autoload=True)), here())
    assert "autoload" in msg, msg


def t26_autoload_newly_on_link_unknown_or_disabled():
    link = found("peer", REMOTE_MODEL, autoload=True)
    assert "autoload" in errors_of(doc(ref("local"), ref("remote"), link), here())
    unknown = found("foggy", "foggy-model", url="http://10.9.9.9:1234", autoload=True,
                    context_budget=4096)
    disc = ms.merge_discovery("http://10.9.9.9:1234", False,
                              ms.Listings(ps=[], ls=[], api=None, v1=["foggy-model"]))
    assert "autoload" in errors_of(doc(ref("local"), ref("remote"), unknown), disc)
    msg = errors_of(doc(ref("local"), ref("remote", enabled=False, autoload=True)), here(),
                    stored=dict(prefill(), entries=[ref("local", location="local"),
                                                    ref("remote", location="unknown")]))
    assert "autoload" in msg and "disabled" in msg, msg


def t26_bare_model_key_not_proven_single_device():
    vl = found("qwen3-vl", "qwen3-vl-4b-instruct", context_budget=8192, enabled=False)
    msg = errors_of(doc(ref("local", autoload=True), ref("remote"), vl), here())
    assert "model key" in msg, msg
    api = [{"id": "qwen3-vl-4b-instruct", "type": "vlm", "state": "not-loaded"}]
    disc = ms.merge_discovery("http://10.9.9.9:1234", False, ms.Listings(ps=[], ls=[], api=api))
    vl2 = dict(vl, url="http://10.9.9.9:1234")
    msg = errors_of(doc(ref("local", autoload=True), ref("remote"), vl2), disc)
    assert "model key" in msg, f"all-unknown discovery proves nothing: {msg}"
    one = here(ls=[ls_row("qwen3-vl-4b-instruct", vision=True)], ps=PS)
    assert not errors_of(doc(ref("local", autoload=True), ref("remote"), vl), one), \
        "a bare key on exactly one device is accepted"


def t26_duplicate_identity_and_missing_budget():
    dup = found("again", LOCAL_MODEL, enabled=False, context_budget=4096)
    msg = errors_of(doc(ref("local", autoload=True), ref("remote"), dup), here())
    assert "same url and model" in msg, msg
    nobudget = found("nob", "nob-model", enabled=False)
    disc = here(ps=PS, ls=[], v1=["nob-model"])
    msg = errors_of(doc(ref("local", autoload=True), ref("remote"), nobudget), disc)
    assert "context budget" in msg, msg


def t26_connection_urls():
    for url in ("file:///etc/passwd", "http://user:pw@127.0.0.1:1234", "http://127.0.0.1:1234/x",
                "http://127.0.0.1:1234?q=1", "http://127.0.0.1"):
        msg = errors_of(doc(ref("local", autoload=True), ref("remote"),
                            connection={"url": url}), here())
        assert "connection" in msg, (url, msg)
    v = ms.validate(doc(ref("local", autoload=True), ref("remote"),
                        connection={"url": "http://127.0.0.1:1234/"}), here(), prefill(),
                    engines())
    assert not v.errors and v.doc["connection"] == {"url": "http://127.0.0.1:1234"}, v


def t26_renamed_entry_label_and_names():
    stored = dict(prefill(), entries=prefill()["entries"] + [
        dict(found("peer", REMOTE_MODEL, enabled=False, context_budget=32768, parallel=1),
             location=f"link:{REMOTE_HASH}", suppresses_reasoning=False)])
    renamed = dict(stored["entries"][2], name="peer2")
    del renamed["location"]
    msg = errors_of(doc(ref("local", autoload=True), ref("remote"), renamed), here(), stored)
    assert "immutable" in msg, msg
    long_label = ref("remote", label="x" * 65)
    assert "label" in errors_of(doc(ref("local", autoload=True), long_label), here())
    for bad in ("Bad", "a\nb", "a\r", "-x", "ordered", "balanced", "engine-x"):
        e = found(bad, "m-" + str(abs(hash(bad))), enabled=False, context_budget=4096)
        msg = errors_of(doc(ref("local", autoload=True), ref("remote"), e), None)
        assert "name" in msg, (bad, msg)
    clash = found("remote", "other-model", enabled=False, context_budget=4096)
    msg = errors_of(doc(ref("local", autoload=True), ref("remote"), clash), None)
    assert "unique" in msg, msg


def t26_h2_15_a_save_with_discovery_down_that_only_disables():
    peer = dict(found("peer", REMOTE_MODEL, context_budget=32768, parallel=1),
                location=f"link:{REMOTE_HASH}", suppression=backends.PREFILL,
                suppression_prefill=ms.QWEN3_PREFILL, suppresses_reasoning=False)
    stored = dict(prefill(), entries=[ref("local", autoload=True, location="local"),
                                      ref("remote", enabled=False, location="unknown"), peer])
    sub = doc(ref("local", autoload=True), ref("remote", enabled=False),
              dict({k: v for k, v in peer.items() if k != "location"}, enabled=False))
    v = ms.validate(sub, None, stored, engines())
    assert not v.errors, v.errors
    locs = {e["name"]: e["location"] for e in v.doc["entries"]}
    assert locs == {"local": "local", "remote": "unknown", "peer": f"link:{REMOTE_HASH}"}, locs


def t26_a_submitted_location_is_never_trusted():
    sneaky = dict(found("peer", REMOTE_MODEL, autoload=True), location="local")
    msg = errors_of(doc(ref("local"), ref("remote"), sneaky), here())
    assert "autoload" in msg, f"the page cannot claim 'local' for an LM Link model: {msg}"


# ---- T-34 (validation half): at most 16 entries -------------------------------------------
def t34_a_17_entry_selection_is_refused():
    many = [found(f"m{i}", f"model-{i}", enabled=False, context_budget=4096) for i in range(15)]
    msg = errors_of(doc(ref("local", autoload=True), ref("remote"), *many), None)
    assert "16" in msg, msg


# ---- T-27: defaults for a newly added LM Link entry ---------------------------------------
def t27_qwen3_link_entry_gets_the_prefill_and_its_budget():
    v = ms.validate(doc(ref("local", autoload=True), ref("remote"),
                        found("peer", REMOTE_MODEL)), here(), prefill(), engines())
    assert not v.errors, v.errors
    e = next(x for x in v.doc["entries"] if x["name"] == "peer")
    assert e["suppression"] == backends.PREFILL and e["suppression_prefill"] == ms.QWEN3_PREFILL
    assert e["suppresses_reasoning"] is False and e["context_budget"] == 172032, e
    assert e["parallel"] == 1 and e["location"] == f"link:{REMOTE_HASH}", e


def t27_other_families_are_smart_only_with_a_warning():
    disc = here(ps=PS + [ps_row("box-b-gemma", "gemma-3-27b", device=REMOTE_HASH, ctx=40960)])
    v = ms.validate(doc(ref("local", autoload=True), ref("remote"),
                        found("gem", "box-b-gemma")), disc, prefill(), engines())
    assert not v.errors, v.errors
    e = next(x for x in v.doc["entries"] if x["name"] == "gem")
    assert e["suppresses_reasoning"] is False and "suppression" not in e, e
    assert e["context_budget"] == 40960, e
    assert any("smart" in w and "gem" in w for w in v.warnings), v.warnings


# ---- T-28: discovery never enables; enabling a remote model warns -------------------------
def t28_privacy():
    assert all(r.get("enabled") is not True for r in here()["rows"]), "no row is enabled"
    v = ms.validate(doc(ref("local", autoload=True), ref("remote"), found("peer", REMOTE_MODEL)),
                    here(), prefill(), engines())
    assert any(w.startswith("peer") and ms.PRIVACY_WARNING in w for w in v.warnings), v.warnings
    disc = here(ps=PS + [ps_row("mine-b", "llama-x", device=None, ctx=8192)])
    v = ms.validate(doc(ref("local", autoload=True), ref("remote"), found("mine", "mine-b")),
                    disc, prefill(), engines())
    assert not any(w.startswith("mine") and ms.PRIVACY_WARNING in w for w in v.warnings), \
        v.warnings
    stored = dict(prefill(), entries=[ref("local", autoload=True, location="local"),
                                      ref("remote", location="unknown")])
    v = ms.validate(doc(ref("local", autoload=True), ref("remote")), here(), stored, engines())
    assert not any(ms.PRIVACY_WARNING in w for w in v.warnings), \
        f"an entry already enabled is not newly enabled: {v.warnings}"


# ---- T-21: save(), the CAS, _commit() and balancer_base() ---------------------------------
def t21_balancer_base():
    with env(IGORLM_BALANCER="http://127.0.0.1:41235/v1", IGORLM_BALANCER_PORT=None):
        assert ms.balancer_base() == "http://127.0.0.1:41235"
    with env(IGORLM_BALANCER=None, IGORLM_BALANCER_PORT="41235"):
        assert ms.balancer_base() == "http://127.0.0.1:41235"
    with env(IGORLM_BALANCER=None, IGORLM_BALANCER_PORT=None):
        assert ms.balancer_base() == "http://127.0.0.1:1235"


def _valid():
    v = ms.validate(doc(ref("remote"), ref("local", autoload=True)), None, prefill(), engines())
    assert not v.errors, v.errors
    return v.doc


def t21_save_writes_and_bumps_the_version_and_one_of_two_racers_wins():
    with clean_models(), balancer(CLOSED_BALANCER.rsplit("/v1", 1)[0]):
        out = ms.save(_valid(), 0)
        assert out.status == "pending" and out.ok, out
        assert saved_doc()["version"] == 1 and saved_doc()["entries"][0]["name"] == "remote"
        assert ms.save(_valid(), 1).version == 2 and saved_doc()["version"] == 2
        results, barrier = [], threading.Barrier(2)

        def racer():
            barrier.wait()
            try:
                results.append(ms.save(_valid(), 2).status)
            except ms.Stale as e:
                results.append(("stale", e.current_version))
        threads = [threading.Thread(target=racer) for _ in range(2)]
        for th in threads:
            th.start()
        for th in threads:
            th.join(30)
        assert sorted(map(str, results)) == sorted(["pending", str(("stale", 3))]), results
        assert saved_doc()["version"] == 3


def t21_applied_against_the_real_balancer_and_reset():
    with clean_models(), balancer(BAL_BASE):
        out = ms.save(_valid(), 0)
        assert out.status == "applied" and out.ok, out
        status = st.get(BAL_BASE, "/status")
        assert status["selection_source"] == "saved" and status["selection_version"] == 1, status
        out = ms.reset(1)
        assert out.status == "applied", out
        assert not os.path.exists(FILES.models)
        assert st.get(BAL_BASE, "/status")["selection_source"] == "migrated"


def t21_a_save_and_a_reset_land_while_another_process_reads_the_model_list():
    """The daemon, the balancer and every hook read models.json while Settings or the CLI
    writes it. A reader process holds it for a second: the save and the reset's move to .bak
    both land (on Windows a plain rename fails for as long as the reader has the file).
    Against the running in-process balancer and with the list validated beforehand, so each
    write begins within milliseconds of the reader being seen alive."""
    with clean_models(), balancer(BAL_BASE):
        selection = _valid()
        ms.save(selection, 0)
        for write, version in ((lambda: ms.save(selection, 1), 2), (lambda: ms.reset(2), None)):
            with file_trouble.reader(FILES.models, hold_s=1.0) as holder:
                assert holder.poll() is None, "the reader had gone before the write"
                t0 = time.monotonic()
                out = write()
                waited = time.monotonic() - t0
            assert out.ok and waited < 1.0 + statefile.hostfiles.REPLACE_WAIT_S, (out, waited)
            if version:
                assert out.version == version and saved_doc()["version"] == version, out
        assert not os.path.exists(FILES.models)
        with open(FILES.models + ".bak") as f:
            assert json.load(f)["version"] == 2, "the reset keeps the list as .bak"


def t21_an_older_ack_a_timeout_and_an_error_are_not_applied():
    with clean_models(), balancer(BAL_BASE):
        ms.save(_valid(), 0)
        out = ms._commit(99)
        assert out.status == "not-applied" and "igorlmctl reload" in out.message, out
        before = ms.RELOAD_TIMEOUT_S
        ms.RELOAD_TIMEOUT_S = 0.5
        bal._reload_mutex.acquire()
        try:
            out = ms._commit(1)
        finally:
            bal._reload_mutex.release()
            ms.RELOAD_TIMEOUT_S = before
        assert out.status == "not-applied" and "timed out" in out.message, out
        assert "igorlmctl reload" in out.message, out
    plain = PlainHTTP()
    try:
        with balancer(plain.base):
            out = ms._commit(1)
        assert out.status == "not-applied" and "501" in out.message, out
        assert "igorlmctl reload" in out.message, out
    finally:
        plain.stop()


def t21_degraded_ack_names_backends_toml():
    with clean_models(), balancer(BAL_BASE):
        ms.save(_valid(), 0)
        FILES.write_toml("[engine.local\nbroken")
        out = ms.save(dict(_valid_after_break()), 1)
        assert out.status == "not-applied" and "backends.toml" in out.message, out
        assert saved_doc()["version"] == 2, "written, not applied"


def _valid_after_break():
    """A structurally valid doc (validate() needs backends.toml; save() does not)."""
    return {"connection": {}, "spread": "fill-first", "vision": "auto",
            "entries": [ref("local", autoload=True, location="local"),
                        ref("remote", enabled=False, location="unknown")]}


def t21_state_lock_is_released_before_the_post():
    with clean_models(), balancer(BAL_BASE):
        before = ms.RELOAD_TIMEOUT_S
        ms.RELOAD_TIMEOUT_S = 5
        got = {}
        bal._reload_mutex.acquire()
        try:
            th = threading.Thread(target=lambda: got.update(out=ms.save(_valid(), 0)))
            th.start()
            deadline = time.monotonic() + 5
            while models_bytes() is None and time.monotonic() < deadline:
                time.sleep(0.02)
            assert models_bytes() is not None, "written before the post"
            time.sleep(0.2)
            with statefile.state_lock(FILES.models, timeout=0.5) as held:
                assert held, "save() holds state_lock while it waits on the balancer"
        finally:
            bal._reload_mutex.release()
            th.join(15)
            ms.RELOAD_TIMEOUT_S = before
        assert got["out"].status == "applied", got


def t21_a_stopped_balancer_is_pending_and_a_closed_port_says_when():
    with clean_models(), balancer(CLOSED_BALANCER.rsplit("/v1", 1)[0]):
        out = ms.save(_valid(), 0)
        assert out.status == "pending" and out.ok and "starts" in out.message, out
        out = ms.reset(1)
        assert out.status == "pending" and not os.path.exists(FILES.models), out


# ---- T-50: Busy, and the corrupt-file CAS ----------------------------------------------------
@contextlib.contextmanager
def held_lock(seconds):
    """Another holder keeps state_lock for `seconds` (a real flock, in a thread)."""
    started = threading.Event()

    def hold():
        with statefile.state_lock(FILES.models) as ok:
            assert ok
            started.set()
            time.sleep(seconds)
    th = threading.Thread(target=hold)
    th.start()
    started.wait(5)
    try:
        yield
    finally:
        th.join(seconds + 5)


def t50_busy_when_the_lock_is_held_nothing_written():
    with clean_models(), balancer(CLOSED_BALANCER.rsplit("/v1", 1)[0]):
        before = ms.LOCK_TIMEOUT_S
        ms.LOCK_TIMEOUT_S = 0.2
        try:
            with held_lock(1.5):
                try:
                    ms.save(_valid(), 0)
                    raise AssertionError("Busy expected")
                except ms.Busy:
                    pass
                assert models_bytes() is None
                rc = ms.main(["disable", "remote"])
                assert rc != 0 and models_bytes() is None, rc
        finally:
            ms.LOCK_TIMEOUT_S = before


def t50_a_corrupt_file_is_repaired_only_against_its_own_bytes():
    with clean_models(), balancer(CLOSED_BALANCER.rsplit("/v1", 1)[0]):
        os.makedirs(os.path.dirname(FILES.models), exist_ok=True)
        raw = b"{not json"
        with open(FILES.models, "wb") as f:
            f.write(raw)
        token = "corrupt:" + hashlib.sha256(raw).hexdigest()
        cur_doc, version, source, _note = ms.editable()
        assert (version, source) == (token, "saved"), (version, source)
        try:
            ms.save(_valid(), "corrupt:" + "0" * 64)
            raise AssertionError("Stale expected")
        except ms.Stale as e:
            assert e.current_version == token
        assert models_bytes() == raw
        ms.save(_valid(), token)
        assert saved_doc()["version"] == 1 and not backends.selection_problem(saved_doc())


# ---- gate round 1: H1 (a non-HTTP service), M1 (CAS monotonic across a reset) ---------------
class EchoService:
    """An RFC 862 echo service on an ephemeral port (socketserver, stdlib): a real service that
    does not speak HTTP. Nothing in it imitates LM Studio or the balancer."""

    def __init__(self):
        import socketserver

        class Echo(socketserver.BaseRequestHandler):
            def handle(self):
                data = self.request.recv(65536)
                if data:
                    self.request.sendall(data)

        self.srv = socketserver.ThreadingTCPServer(("127.0.0.1", 0), Echo)
        self.srv.daemon_threads = True
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()
        self.base = f"http://127.0.0.1:{self.srv.server_address[1]}"

    def stop(self):
        self.srv.shutdown()
        self.srv.server_close()


def g1_h1_a_non_http_service_is_an_error_answer_not_a_crash():
    echo = EchoService()
    try:
        assert ms.probe_connection(echo.base)["ok"] is False
        with balancer(echo.base):
            assert ms.balancer_health() is None
            with clean_models():
                out = ms.save(_valid(), 0)       # the pre-check does not crash; nothing to reload
                assert out.status == "not-applied", out
        errs = []                              # discovery's HTTP leg, no runner at all
        assert ms._http_listing(ms._get_json, echo.base + "/v1/models", "data", errs) is None
        assert errs and "not an HTTP answer" in errs[0], errs
    finally:
        echo.stop()
        ms.clear_discovery()


def g1_m1_a_reset_never_lets_an_old_version_win():
    with clean_models(), balancer(CLOSED_BALANCER.rsplit("/v1", 1)[0]):
        ms.save(_valid(), 0)                                  # page A read version 1
        ms.reset(1)
        ms.save(dict(_valid(), spread="round-robin"), 0)      # user B saves after the reset
        assert saved_doc()["version"] > 1, "versions keep counting across a reset"
        try:
            ms.save(_valid(), 1)                              # page A, still at version 1
            raise AssertionError("page A's stale version must not win")
        except ms.Stale:
            pass
        assert saved_doc()["spread"] == "round-robin", "B's list kept"


# ---- T-24: the CLI ---------------------------------------------------------------------------
def t24_cli_subcommands_with_the_daemon_down():
    closed = {"IGORLM_BALANCER": CLOSED_BALANCER}
    with clean_models():
        r = run_cli("list", extra_env=closed)
        assert r.returncode == 0 and "local" in r.stdout and "migrated" in r.stdout, r
        assert "daemon" in (r.stdout + r.stderr), "says why nothing is discovered"
        r = run_cli("order", "remote", "local", extra_env=closed)
        assert r.returncode == 0, r
        assert "starts" in r.stdout, f"D9(b): a stopped balancer is a note, exit 0: {r.stdout}"
        assert [e["name"] for e in saved_doc()["entries"]] == ["remote", "local"]
        assert run_cli("disable", "remote", extra_env=closed).returncode == 0
        assert saved_doc()["entries"][0]["enabled"] is False
        assert run_cli("enable", "remote", extra_env=closed).returncode == 0
        assert saved_doc()["entries"][0]["enabled"] is True
        before = models_bytes()
        r = run_cli("enable", "peer-x", extra_env=closed)
        assert r.returncode != 0 and "daemon" in (r.stdout + r.stderr), r
        assert models_bytes() == before, "nothing written"
        assert run_cli("spread", "round-robin", extra_env=closed).returncode == 0
        assert saved_doc()["spread"] == "round-robin"
        assert run_cli("vision", "off", extra_env=closed).returncode == 0
        assert saved_doc()["vision"] == "off"
        assert run_cli("vision", "auto", extra_env=closed).returncode == 0
        r = run_cli("connection", "http://127.0.0.1:1234", extra_env=closed)
        assert r.returncode == 0 and saved_doc()["connection"] == {"url": "http://127.0.0.1:1234"}
        before = models_bytes()
        r = run_cli("connection", "file:///etc", extra_env=closed)
        assert r.returncode != 0 and models_bytes() == before, r
        r = run_cli("reset", extra_env=closed)
        assert r.returncode == 0 and models_bytes() is None, r


def t24_the_cli_never_runs_lms():
    with open(MS_PY) as f:
        tree = ast.parse(f.read())
    mods = {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    mods |= {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
    assert not mods & {"subprocess", "pty", "multiprocessing"}, mods
    calls = {ast.unparse(n.func) for n in ast.walk(tree) if isinstance(n, ast.Call)}
    assert not {c for c in calls if c.startswith("os.") and ("exec" in c or "spawn" in c
                                                            or c in ("os.system", "os.popen"))}


def t24_reload_prints_the_ack_and_fails_loud_on_a_closed_port():
    with clean_models():
        r = run_cli("reload", extra_env={"IGORLM_BALANCER": BAL_BASE + "/v1"})
        assert r.returncode == 0 and "generation" in r.stdout and "version" in r.stdout, r
        r = run_cli("reload", extra_env={"IGORLM_BALANCER": CLOSED_BALANCER})
        assert r.returncode != 0, r


# ---- FR-3 / EC-18 / Task 4.4: `mode` after a save; the summary line ------------------------
def mode_bytes():
    try:
        with open(os.environ["IGORLM_MODE_FILE"], "rb") as f:
            return f.read()
    except FileNotFoundError:
        return None


def t4_4_mode_refuses_once_a_selection_is_saved():
    with clean_models():
        routing_mode.write_mode("local-only")               # migrated: today's behaviour
        assert routing_mode.read_mode()[0] == "local-only"
        routing_mode.write_mode("local-first")
        FILES.write_models(dict(prefill(), version=1))
        before = mode_bytes()
        try:
            routing_mode.write_mode("local-only")
            raise AssertionError("refusal expected")
        except ValueError as e:
            assert "routing follows your model list now" in str(e), e
            assert "igorlmctl models" in str(e) and "Settings" in str(e), e
        assert mode_bytes() == before, "nothing written"
        err = io.StringIO()
        with contextlib.redirect_stderr(err), contextlib.redirect_stdout(io.StringIO()):
            assert routing_mode.main(["routing_mode", "set", "local-only"]) != 0
            assert routing_mode.main(["routing_mode", "list"]) != 0
        assert "routing follows your model list now" in err.getvalue(), err.getvalue()


def t25_summary_names_the_first_enabled_model_and_the_count():
    with clean_models():
        assert ms.summary() is None, "migrated: no models line"
        FILES.write_models(dict(prefill(), version=1, entries=[
            ref("remote", enabled=False, location="unknown"),
            ref("local", autoload=True, location="local", label="Box A"),
            dict(found("peer", REMOTE_MODEL, context_budget=4096, parallel=1),
                 location=f"link:{REMOTE_HASH}")]))
        line = ms.summary()
        assert line.startswith("Box A") and "2 enabled" in line, line
        FILES.write_models({"broken": True})
        assert "unusable" in ms.summary(), ms.summary()


def t4_4_igorlmctl_wrappers():
    venv = os.path.join(ROOT, ".venv", "bin", "python")
    if not os.access(venv, os.X_OK):
        raise fx.Skip("no .venv in this checkout, and igorlmctl runs its Python on "
                      "./.venv/bin/python")
    ctl = os.path.join(ROOT, "bin", "igorlmctl")
    e = dict(os.environ, IGORLM_BALANCER=CLOSED_BALANCER)
    e.pop("DISPLAY", None)
    e.pop("WAYLAND_DISPLAY", None)
    with clean_models():
        r = subprocess.run([ctl, "models"], env=e, capture_output=True, text=True, timeout=60)
        assert r.returncode == 0 and "local" in r.stdout, r
        r = subprocess.run([ctl, "settings"], env=e, capture_output=True, text=True, timeout=60)
        port = os.environ["IGORLM_DAEMON_PORT"]
        assert r.returncode == 0 and f"http://127.0.0.1:{port}/settings" in r.stdout, r
        r = subprocess.run([ctl, "reload"], env=e, capture_output=True, text=True, timeout=60)
        assert r.returncode != 0, r
        FILES.write_models(dict(prefill(), version=1))
        r = subprocess.run([ctl, "mode", "local-only"], env=e, capture_output=True, text=True,
                           timeout=60)
        assert r.returncode != 0 and "routing follows your model list now" in r.stderr, r


# ---- T-31 / T-33: stdlib imports and binds -----------------------------------------------
def t31_stdlib_only_imports():
    for mod in ("backends", "balancer", "model_select"):
        code = (f"import sys; sys.path.insert(0, {ROOT!r}); import igorlm.{mod}")
        r = subprocess.run([sys.executable, "-I", "-S", "-c", code], env=dict(os.environ),
                           capture_output=True, text=True, timeout=60)
        assert r.returncode == 0 and "Traceback" not in r.stderr, (mod, r.stderr[-800:])


def t33_binds_are_loopback():
    with open(os.path.join(ROOT, "igorlm", "balancer.py")) as f:
        btree = ast.parse(f.read())
    servers = [n for n in ast.walk(btree) if isinstance(n, ast.Call)
               and ast.unparse(n.func).endswith("ThreadingHTTPServer")]
    assert servers, "the balancer's server"
    for call in servers:
        addr = call.args[0]
        assert isinstance(addr, ast.Tuple) and ast.literal_eval(addr.elts[0]) == "127.0.0.1", \
            ast.unparse(call)
    with open(os.path.join(ROOT, "igorlm", "server.py")) as f:
        src = f.read()
    stree = ast.parse(src)
    hosts = [n for n in ast.walk(stree) if isinstance(n, ast.Call)
             and ast.unparse(n.func).endswith("add_argument") and n.args
             and ast.literal_eval(n.args[0]) == "--host"]
    assert len(hosts) == 1, "one --host option"
    default = {k.arg: ast.literal_eval(k.value) for k in hosts[0].keywords}["default"]
    assert default == "127.0.0.1", default
    runs = [ast.unparse(n) for n in ast.walk(stree) if isinstance(n, ast.Call)
            and ast.unparse(n.func) == "server.run" and n.args
            and ast.literal_eval(n.args[0]) == "streamable-http"]
    assert all("host=a.host" in r for r in runs), runs
    # bug_daemon_slow_stop Task 2.1: the http daemon runs through _serve_http (its own bounded
    # uvicorn server), which must get the validated --host and hand that same host to both the
    # app (its Host-header policy) and uvicorn's bind
    serves = [ast.unparse(n) for n in ast.walk(stree) if isinstance(n, ast.Call)
              and ast.unparse(n.func) == "_serve_http"]
    assert serves and all(r.startswith("_serve_http(a.host,") for r in serves), serves
    assert runs or serves, "the http daemon's run"
    fn = next(n for n in ast.walk(stree) if isinstance(n, ast.FunctionDef)
              and n.name == "_serve_http")
    assert ast.unparse(fn.args.args[0]) == "host: str", ast.unparse(fn.args)
    binds = [ast.unparse(n) for n in ast.walk(fn) if isinstance(n, ast.Call)
             and ast.unparse(n.func) in ("uvicorn.Config", "server.streamable_http_app")]
    assert len(binds) == 2 and all("host=host" in b for b in binds), binds


# ---- feature_lmstudio_setup_assistant Phase 2b, T-S22: the wrapper --------------------------
def t_s22_enabled_engines_or_note_is_effectives_list_or_the_config_error():
    with clean_models():
        got, note = ms.enabled_engines_or_note()
        assert note is None and got == backends.effective().enabled_engines, (got, note)
        assert [e["name"] for e in got] == ["local", "remote"], got
        FILES.write_models(st.selection(st.ref("remote"), st.ref("local", enabled=False)))
        got, note = ms.enabled_engines_or_note()
        assert note is None and [e["name"] for e in got] == ["remote"], (got, note)
        FILES.remove_models()
        FILES.write_toml("this is [not toml")
        got, note = ms.enabled_engines_or_note()
        assert got == [] and note and FILES.toml in note, (got, note)
        assert ms.engines_or_note() == ([], note), "the same text S1a already shows"


TESTS = [
    t20_state_shape_from_fixture_discovery, t20_candidate_budget_source_is_discovery,
    t20_without_discovery_presence_is_unknown,
    t49_is_this_host, t49_a_foreign_url_makes_every_row_unknown,
    t49_this_hosts_url_lets_lms_rows_set_the_location, t49_slugs_are_unique_valid_names,
    rt13_engine_locations_is_the_one_location_rule,
    t26_zero_enabled_and_no_fast_capable, t26_two_autoload,
    t26_autoload_newly_on_link_unknown_or_disabled, t26_bare_model_key_not_proven_single_device,
    t26_duplicate_identity_and_missing_budget, t26_connection_urls,
    t26_renamed_entry_label_and_names, t26_h2_15_a_save_with_discovery_down_that_only_disables,
    t26_a_submitted_location_is_never_trusted, t34_a_17_entry_selection_is_refused,
    t27_qwen3_link_entry_gets_the_prefill_and_its_budget,
    t27_other_families_are_smart_only_with_a_warning, t28_privacy,
    t21_balancer_base, t21_save_writes_and_bumps_the_version_and_one_of_two_racers_wins,
    t21_applied_against_the_real_balancer_and_reset,
    t21_a_save_and_a_reset_land_while_another_process_reads_the_model_list,
    t21_an_older_ack_a_timeout_and_an_error_are_not_applied,
    t21_degraded_ack_names_backends_toml, t21_state_lock_is_released_before_the_post,
    t21_a_stopped_balancer_is_pending_and_a_closed_port_says_when,
    t50_busy_when_the_lock_is_held_nothing_written,
    t50_a_corrupt_file_is_repaired_only_against_its_own_bytes,
    g1_h1_a_non_http_service_is_an_error_answer_not_a_crash,
    g1_m1_a_reset_never_lets_an_old_version_win,
    t24_cli_subcommands_with_the_daemon_down, t24_the_cli_never_runs_lms,
    t24_reload_prints_the_ack_and_fails_loud_on_a_closed_port,
    t4_4_mode_refuses_once_a_selection_is_saved,
    t25_summary_names_the_first_enabled_model_and_the_count, t4_4_igorlmctl_wrappers,
    t31_stdlib_only_imports, t33_binds_are_loopback,
    t_s22_enabled_engines_or_note_is_effectives_list_or_the_config_error,
]

if __name__ == "__main__":
    fx.run(TESTS, cleanup=(BAL_SRV.shutdown,))     # st.run's lines, plus SKIP
