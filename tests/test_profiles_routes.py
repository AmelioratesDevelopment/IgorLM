#!/usr/bin/env python3
"""feature_model_profiles Phase 4, through the real daemon app: the profile routes, Home's
block, doctor's lines and the vision entry's catalog card.

Pinned here (the plan's Test Plan IDs):

  * T-25  GET /settings/api/profiles and POST /settings/api/profiles/set|reset are in ROUTES
          with their methods; guard() refuses a non-loopback peer, a forwarding header, a
          foreign Host, a missing or foreign Origin and the token's absence (403) and a non-JSON
          body (415).
  * IT-1  with a temp HOME and state dir and no LM Studio: GET profiles -> the vision row with
          no override; POST set vision_placement gpu -> 200, the row now carries the override,
          and the daemon's reconcile records the refusal ("no GPU that nvidia-smi can
          measure"); GET Home -> the same block under "profiles"; POST reset -> no override
          left in the file; a bad value -> 400 and nothing written.
  * T-24  the vision entry's catalog card says how the model is served (FR-21), while
          install_refusal() still answers ROLE_REFUSAL for it (RT-4).
  * Task 4.4: doctor prints a profile line per model in use and the placement line.

This test machine has no nvidia-smi (IGORLM_NVIDIA_SMI names a missing binary), so no
approved profile can apply here and every row is "No approved profile"; the approved -> custom
-> approved transitions are pinned with machine facts in tests/test_profiles_api.py (T-18).

MOCKING (RULE 5): none. The daemon, its HTTP stack, the overrides file and the reconcile thread
are real; LM Studio and nvidia-smi are absent by configuration.

Run: .venv/bin/python tests/test_profiles_routes.py (from the repo root)
"""
import json
import os
import shutil
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))
import balancer_stage as st  # noqa: E402

FILES = st.stage("igorlm-profiles-routes-")
LOCAL_URL = st.closed_url()
FILES.write_toml(st.toml_engine("local", LOCAL_URL, "qwen3.6-35b-a3b", budget=65536))
_NOWHERE = os.path.join(tempfile.gettempdir(), "no-such-dir-igorlm-profiles-routes")
os.environ.update({
    "IGORLM_LMS": os.path.join(_NOWHERE, "lms"),
    "IGORLM_NVIDIA_SMI": os.path.join(_NOWHERE, "nvidia-smi"),
    "IGORLM_LMSTUDIO": st.closed_url() + "/v1",
    "IGORLM_VISION_PORT": st.closed_url().rsplit(":", 1)[1],
    "IGORLM_LMSTUDIO_HOME": tempfile.mkdtemp(prefix="igorlm-profiles-lms-home-"),
    "IGORLM_BALANCER_UNIT": "igorlm-test-no-such-unit.service",
    "IGORLM_AUTORESOLVE": "0",
})
for _k in ("IGORLM_LMS_WAKE_GATE", "IGORLM_CATALOG_FILE", "IGORLM_VISION_PLACEMENT",
           "IGORLM_VISION_CTX"):
    os.environ.pop(_k, None)
import profile_fixtures as pf  # noqa: E402
from igorlm import catalog  # noqa: E402
from igorlm import lmstudio_locate  # noqa: E402
# The healer's chat model is the approved entry's catalog identifier on this host (catalog
# slice 3b's identity): configuration, read once by _autoload_engine.
CHAT_IDENT = catalog.identifier_for(pf.chat(), lmstudio_locate.hostname())
os.environ["IGORLM_CHAT_MODEL"] = CHAT_IDENT
from igorlm import catalog_panel as cp  # noqa: E402
from igorlm import model_profiles as mp  # noqa: E402
from igorlm import server  # noqa: E402
from igorlm import settings_page as sp  # noqa: E402
from igorlm import setup_check  # noqa: E402
import settings_daemon as sd  # noqa: E402

DAEMON = sd.Daemon(server.server)
HOST = DAEMON.host
PROFILES, SET, RESET = ("/settings/api/profiles", "/settings/api/profiles/set",
                        "/settings/api/profiles/reset")
VISION = mp.role_entry(catalog.load()[0], "vision", server.VISION_MODEL)


def request(method, path, **kw):
    return sd.request(DAEMON.port, method, path, HOST, **kw)


def token():
    from igorlm import settings_client as sc
    status, _h, page = request("GET", "/settings")
    assert status == 200, status
    return sc.parse_token(page.decode())


def post(path, body, tok):
    return request("POST", path, body=json.dumps(body).encode(), origin=f"http://{HOST}",
                   ctype="application/json", token=tok)


def get_json(path):
    status, _h, body = request("GET", path)
    assert status == 200, (path, status, body[:300])
    return json.loads(body)


def _vision_row(block):
    return next(r for r in block["models"] if r["entry"] == VISION["id"])


# ---- T-25 ---------------------------------------------------------------------------------
def t25_the_routes_join_routes_and_the_guard():
    assert sp.ROUTES.get(PROFILES) == "GET" and sp.ROUTES.get(SET) == "POST"
    assert sp.ROUTES.get(RESET) == "POST"
    tok = sp.TOKEN
    for path in (SET, RESET):
        def g(**kw):
            base = dict(method="POST", path=path, host=HOST, origin=f"http://{HOST}",
                        content_type="application/json", token=tok, peer="127.0.0.1",
                        forwarded=False)
            return sp.guard(**dict(base, **kw))
        assert g() is None, path
        assert g(peer="10.1.0.20")[0] == 403, path
        assert g(forwarded=True)[0] == 403, path
        assert g(host="evil.example:1236")[0] == 403, path
        assert g(origin=None)[0] == 403 and g(origin="http://evil.example")[0] == 403, path
        assert g(token=None)[0] == 403, path
        assert g(content_type="text/plain")[0] == 415, path
    assert sp.guard("GET", PROFILES, HOST, None, None, None, peer="10.0.0.9",
                    forwarded=False)[0] == 403
    status, _h, _b = request("POST", SET, body=b"{}", origin=f"http://{HOST}",
                             ctype="text/plain", token=token())
    assert status == 415, status


# ---- IT-1 ---------------------------------------------------------------------------------
def it1_set_reset_and_home_through_the_daemon():
    tok = token()
    block = get_json(PROFILES)
    row = _vision_row(block)
    assert row["in_use"] == "vision" and row["status"] == "none", row
    assert row["settings"]["vision_placement"]["source"] == "default", row
    assert block["custom_text"] == "Custom configuration: not approved"
    status, _h, body = post(SET, {"entry": VISION["id"], "setting": "vision_placement",
                                  "value": "warp"}, tok)
    assert status == 400 and not os.path.exists(mp.overrides_path(server.LEDGER_DIR)), body
    status, _h, body = post(SET, {"entry": VISION["id"], "setting": "vision_placement",
                                  "value": "gpu"}, tok)
    assert status == 200, body
    row = _vision_row(json.loads(body))
    assert row["settings"]["vision_placement"]["value"] == "gpu", row
    assert row["settings"]["vision_placement"]["source"] == "override", row
    deadline, placement = time.monotonic() + 10, None
    while time.monotonic() < deadline:
        placement = get_json(PROFILES)["placement"]
        if placement and placement["placement"] == "gpu":
            break
        time.sleep(0.1)
    assert placement and placement["refused"] and placement["target"] == "cpu", placement
    assert placement["reason"] == "no GPU that nvidia-smi can measure", placement
    home = get_json("/settings/api/home")
    assert _vision_row(home["profiles"])["settings"]["vision_placement"]["value"] == "gpu"
    status, _h, body = post(RESET, {"entry": VISION["id"]}, tok)
    assert status == 200, body
    assert VISION["id"] not in mp.read_overrides(server.LEDGER_DIR)[0]
    assert _vision_row(json.loads(body))["settings"]["vision_placement"]["source"] == "default"


# ---- T-24 / RT-4 ----------------------------------------------------------------------------
def t24_the_vision_card_says_how_it_is_served_and_install_stays_refused():
    vision = pf.approved_vision()
    mach = {"os": "linux", "accelerator": pf.LAPTOP, "runtime": None}
    row = mp.resolve(vision, pf.LAPTOP, overrides=({}, []), env={})
    facts = {"machine": mach, "rows": [], "v1_models": [], "models_dir": None, "hash_cache": {},
             "listed": (), "actions": {"ok": True, "reason": ""}, "job": None,
             "profiles": [row]}
    card = cp.entry_card(vision, facts)
    served = card["served"]
    assert served["text"].startswith("IgorLM runs this model itself"), served
    assert "placement: CPU (approved profile)" in served["text"], served
    assert served["href"] == "#home", served
    assert cp.entry_card(pf.chat(), dict(facts, profiles=[]))["served"] is None
    assert cp.install_refusal(vision, (catalog.FITS, ""), {"ok": True}, None) == cp.ROLE_REFUSAL
    # Merge gate L5: with every file on disk (no hash yet), 3b's checksum-only Verify and the
    # served line stand on the same card.
    models = tempfile.mkdtemp(prefix="igorlm-models-")
    for pin in vision["files"]:
        path = catalog.pinned_path(models, pin)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            f.truncate(pin["size"])                       # sparse: the size is what counts
    card = cp.entry_card(vision, dict(facts, models_dir=models))
    assert card["install"]["label"] == "Verify" and card["install"]["enabled"], card["install"]
    assert card["served"]["href"] == "#home", card["served"]


# ---- Task 4.4: doctor -------------------------------------------------------------------------
def t44_doctor_prints_the_profile_and_placement_lines():
    lines = server._doctor_profile_lines()
    assert any(x.startswith("profile    : ") and VISION["id"] in x for x in lines), lines
    vision = server._doctor_vision_lines(False)
    assert any("placement  : " in x for x in vision), vision


def t16_the_daemons_own_block_runs_no_subprocess():
    """T-16 through the daemon's real ports (gate L10): with a PATH holding nothing, the block
    builds; a subprocess would fail to find its binary."""
    server._profile_machine()                         # the background GPU read, done first
    if server._warm_thread is not None:
        server._warm_thread.join(15)
    empty = tempfile.mkdtemp(prefix="igorlm-empty-path-")
    saved = os.environ["PATH"]
    os.environ["PATH"] = empty
    try:
        block = server.profiles_api.block(server._profile_ports())
    finally:
        os.environ["PATH"] = saved
    assert any(r["entry"] == VISION["id"] for r in block["models"]), block


def m1_the_chat_model_in_use_comes_from_the_one_catalog_identity():
    """Merge gate M1: _models_in_use() asks server._catalog_identity() for the healer's model,
    and the profile block marks that entry's row as in use; a bare key is not the identifier."""
    use = server._models_in_use()
    assert use["chat"] == CHAT_IDENT and use["chat_entry"] == pf.chat()["id"], use
    block = server.profiles_api.block(server._profile_ports())
    row = next(r for r in block["models"] if r["entry"] == pf.chat()["id"])
    assert row["in_use"] == "chat" and block["unlisted"] == [], (row["in_use"], block["unlisted"])
    assert server._catalog_identity(pf.chat()["model_key"]) is None


def l2_doctor_names_a_model_not_loaded_as_a_catalog_model():
    """Merge gate L2: an in-use model with no catalog identity is named as such."""
    ports = server._profile_ports()
    ports = ports._replace(in_use=lambda: {"chat": "other-host-model", "chat_entry": None,
                                           "vision": None})
    lines = server.profiles_api.doctor_lines(server.profiles_api.block(ports))
    assert ("profile    : other-host-model (chat): No approved profile (not loaded as a "
            "catalog model)") in lines, lines


def h1_the_last_host_read_is_kept_and_refreshed_in_the_background():
    """Runtime gate H1: the profile block reads the panel's last host facts (OS, GPU, LM
    Studio's runtime) whatever their age, so the runtime is judged on every Home poll, and a
    stale read starts at most one background refresh. No double: a real Panel over the
    configured, absent LM Studio."""
    panel = cp.Panel(lambda *a, **k: (1, ""), lambda: True)
    assert panel.host(build=False) is None and panel.host_age() is None
    read = panel.host()
    assert panel.host(build=False) == read and panel.host_age() >= 0
    server._profile_host()                       # a first call starts the read if needed
    if server._warm_thread is not None:
        server._warm_thread.join(15)
    assert server._profile_host() is not None, "the warm thread read the daemon's panel"
    server._warm_profile_facts()
    th = server._warm_thread
    alive = th.is_alive()
    server._warm_profile_facts()
    assert server._warm_thread is th or not alive, "one warm thread at a time"
    if th is not None:
        th.join(15)


def m3_the_panel_joins_s12_the_profiles_and_the_runtimes_card_on_one_inventory():
    """Re-gate M3, through a real Panel (no double): LM Studio selected 2.31.2, whose folder
    is gone, while 2.80.1 is installed. host() carries selected_installed False, S12 fails
    naming it, the profile rows were resolved with the same fact, and the Runtimes card lists
    the tested runtime as not installed. This test machine's GPU is not known, so no approved
    profile applies and S16 is n/a; S12/S16 agreement with a GPU is IT-4 in test_setup_check.

    "The tested runtime" is the record set S12 itself compares with
    (model_profiles.runtime_judgement over the Panel's host facts): the pass records that
    apply to this machine. The catalog's records were measured on Linux, so there it is
    2.31.2 by name; on a system no record was measured on (EC-6, "untested here") the same
    join gives the card nothing to list."""
    home = os.environ["IGORLM_LMSTUDIO_HOME"]
    rt = "llama.cpp-linux-x86_64-nvidia-cuda12-avx2"
    os.makedirs(os.path.join(home, "extensions", "backends", f"{rt}-2.80.1"), exist_ok=True)
    os.makedirs(os.path.join(home, ".internal"), exist_ok=True)
    prefs = os.path.join(home, ".internal", "backend-preferences-v1.json")
    with open(prefs, "w") as f:
        json.dump([{"model_format": "gguf", "name": rt, "version": "2.31.2"}], f)
    folder = os.path.join(home, "extensions", "backends", f"{rt}-2.80.1")
    state = tempfile.mkdtemp(prefix="igorlm-panel-state-")
    try:
        panel = cp.Panel(lambda *a, **k: (1, ""), lambda: True, state_dir=lambda: state)
        assert panel.host()["selected_installed"] is False
        # The judges over the Panel's own facts (the checklist holds S12 back here, since no
        # LM Studio is installed in this test's home).
        facts = dict(panel.facts(), approved_chat=pf.chat())
        judge = {c.id: c.judge for c in setup_check.CHECKS}
        s12, s16 = judge["S12"](facts), judge["S16"](facts)
        assert s12.status == "fail" and "is not installed" in s12.detail, s12
        assert s16.status == "n/a", s16
        card = panel.state()["manage"]["runtimes"]
        assert card["selected"]["installed"] is False, card["selected"]
        chat = cp.machine_chat(catalog.load()[0], facts["machine"])
        tested = mp.runtime_judgement(chat, panel.host())["tested"]
        assert f"{rt} 2.80.1" not in tested, "the one installed runtime is not a tested one"
        assert card["tested_missing"] == tested, (card, tested)
        if facts["machine"]["os"] == "linux":       # where the pass records were measured
            assert tested == [f"{rt} 2.31.2"], tested
    finally:
        os.unlink(prefs)
        os.rmdir(folder)
        shutil.rmtree(state, ignore_errors=True)


TESTS = [t25_the_routes_join_routes_and_the_guard,
         h1_the_last_host_read_is_kept_and_refreshed_in_the_background,
         m3_the_panel_joins_s12_the_profiles_and_the_runtimes_card_on_one_inventory,
         m1_the_chat_model_in_use_comes_from_the_one_catalog_identity,
         l2_doctor_names_a_model_not_loaded_as_a_catalog_model,
         t16_the_daemons_own_block_runs_no_subprocess,
         it1_set_reset_and_home_through_the_daemon,
         t24_the_vision_card_says_how_it_is_served_and_install_stays_refused,
         t44_doctor_prints_the_profile_and_placement_lines]

if __name__ == "__main__":
    failed = 0
    try:
        for t in TESTS:
            try:
                t()
                print(f"PASS {t.__name__}")
            except Exception as e:                       # report every failure, keep going
                failed += 1
                print(f"FAIL {t.__name__}: {type(e).__name__}: {e}")
    finally:
        DAEMON.stop()
    print(f"{len(TESTS) - failed}/{len(TESTS)} passed")
    sys.exit(1 if failed else 0)
