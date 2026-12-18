#!/usr/bin/env python3
"""The LM Studio tab's management payload and route (plan feature_lmstudio_management: IT-1,
FR-13's route half, FR-18 / RT-2, and gate L3's route half).

  IT-1   GET /settings/api/catalog's "manage" block over a temp LM Studio home: the version
         card (package.json's version as "app files"), the runtimes card (the inventory, the
         last check), the server settings card (the confirmed JIT key), the other extensions,
         and the M1 offer
  RT-2   on a view-only host the block shows file facts only, its offer is disabled with the
         view-only reason, and POST /settings/api/lmstudio/act is refused before any port: the
         lms port is never called
  FR-13  the act route: 400 for a malformed body, 409 for a refusal, 503 without action ports
  L3     Load now (POST /settings/api/catalog/load) is refused while a management job holds
         LM Studio, with lmstudio_busy's reason

HERMETIC: balancer_stage.stage() points HOME and the engine config into a throwaway directory;
IGORLM_LMS names a missing file; IGORLM_LMSTUDIO_HOME is a temp tree per test. The Settings
handlers are called directly (no HTTP server). The Panel's runner is setup_facts.gated_runner's
real refusal on the view-only host; the act route's `lms` port is a plain counting function.
No test double beyond those ports; no `lms`, no LM Studio. Needs the venv (settings_page
imports starlette).

Run: .venv/bin/python tests/test_lmstudio_api.py
"""
import json
import os
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))
import balancer_stage as st  # noqa: E402

FILES = st.stage("igorlm-lmstudio-api-")
_TMP = tempfile.mkdtemp(prefix="igorlm-lmstudio-api-trees-")
os.environ.update({"IGORLM_LMS": os.path.join(_TMP, "absent", "lms"),
                   "IGORLM_NVIDIA_SMI": os.path.join(_TMP, "absent", "nvidia-smi"),
                   "IGORLM_LMSTUDIO": st.closed_url() + "/v1",
                   "IGORLM_BALANCER": st.closed_url() + "/v1"})
from igorlm import catalog_panel as cp  # noqa: E402
from igorlm import lmstudio_busy  # noqa: E402
from igorlm import lmstudio_jobs  # noqa: E402
from igorlm import model_select as ms  # noqa: E402
from igorlm import settings_page as sp  # noqa: E402
from igorlm import setup_actions as sa  # noqa: E402
from igorlm import setup_facts as sf  # noqa: E402

FIX = os.path.join(ROOT, "tests", "fixtures", "lmstudio_mgmt")
CUDA12 = "llama.cpp-linux-x86_64-nvidia-cuda12-avx2"


def _home(d):
    """A temp LM Studio home: the V-2 server config and selection (synthetic), two runtimes, and
    a desktop install whose resources/app/package.json says 0.4.23+1."""
    with open(os.path.join(FIX, "server_facts.json")) as f:
        v2 = json.load(f)
    home = os.path.join(d, "lms-home")
    internal = os.path.join(home, ".internal")
    os.makedirs(internal)
    for name, doc in (("http-server-config.json", v2["http_server_config"]),
                      ("backend-preferences-v1.json", v2["backend_preferences"])):
        with open(os.path.join(internal, name), "w") as f:
            json.dump(doc, f)
    for n in (CUDA12 + "-2.80.1", CUDA12 + "-2.79.0"):
        os.makedirs(os.path.join(home, "extensions", "backends", n))
    app_dir = os.path.join(d, "LM-Studio")
    os.makedirs(os.path.join(app_dir, "resources", "app"))
    exe = os.path.join(app_dir, "lm-studio")
    with open(exe, "w") as f:
        f.write("not an app\n")
    with open(os.path.join(app_dir, "resources", "app", "package.json"), "w") as f:
        json.dump({"version": v2["package_json_version"]}, f)
    with open(os.path.join(internal, "app-install-location.json"), "w") as f:
        json.dump({"path": exe, "argv": [exe], "cwd": app_dir}, f)
    return home


class _Env:
    def __init__(self, **values):
        self.values, self.saved = values, {}

    def __enter__(self):
        for k, v in self.values.items():
            self.saved[k] = os.environ.get(k)
            os.environ[k] = v

    def __exit__(self, *_exc):
        for k, v in self.saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def _settings(state, calls, applies=False, identity=None):
    ms.clear_discovery()
    panel = cp.Panel(sf.gated_runner(None, lambda: False), lambda: applies,
                     state_dir=lambda: state, identity=identity)

    def lms(*args, timeout):
        calls.append(args)
        return 1, "lms is not run in this suite"
    ports = sa.Ports(ensure_lmstudio=None, lms=lms, applies=lambda: applies,
                     state_dir=lambda: state)
    return sp.Settings(None, panel, ports, on_autoload_change=lambda: "started")


def it1_the_manage_block_shows_the_cards_from_lm_studios_files():
    with tempfile.TemporaryDirectory() as d, _Env(IGORLM_LMSTUDIO_HOME=_home(d)):
        calls = []
        payload = _settings(os.path.join(d, "state"), calls).catalog()
        manage = payload["manage"]
        version = manage["lmstudio"]
        assert version["app_files"] == "0.4.23+1" and version["guidance"], version
        runtimes = manage["runtimes"]
        names = {f["name"]: f for f in runtimes["families"]}
        assert names[CUDA12]["versions"] == ["2.80.1", "2.79.0"], names
        assert runtimes["selected"]["version"] == "2.80.1"
        assert runtimes["checked_at"] is None and runtimes["other_extensions"] == []
        server = manage["server"]
        assert server["jit"] is True, server
        offer = manage["offers"][sa.CHECK_RUNTIMES]
        assert offer["enabled"] is False and "view-only" in offer["reason"], offer
        assert calls == [], "a GET runs no lms"


_SPAWNED: list = []
_WATCH = {"on": False}


def _audit(event, args):
    """Real instrumentation (Python's audit hooks), not a double: records every process the
    interpreter starts while _WATCH is on."""
    if _WATCH["on"] and (event in ("subprocess.Popen", "os.posix_spawn", "os.system")
                         or event.startswith("os.exec")):
        _SPAWNED.append((event, str(args)[:200]))


sys.addaudithook(_audit)


def nfr2_the_get_starts_no_process():
    """NFR-2 (gate M5): building the catalog payload with its manage block starts no process:
    no lms, no dpkg, no systemctl."""
    with tempfile.TemporaryDirectory() as d, _Env(IGORLM_LMSTUDIO_HOME=_home(d)):
        s = _settings(os.path.join(d, "state"), [])
        _SPAWNED.clear()
        _WATCH["on"] = True
        try:
            s.catalog()
        finally:
            _WATCH["on"] = False
        assert _SPAWNED == [], _SPAWNED


def rt2_view_only_refuses_the_act_route_before_any_port():
    with tempfile.TemporaryDirectory() as d, _Env(IGORLM_LMSTUDIO_HOME=_home(d)):
        calls = []
        s = _settings(os.path.join(d, "state"), calls)
        offer = s.catalog()["manage"]["offers"][sa.CHECK_RUNTIMES]
        status, body = s.manage_act({"action": sa.CHECK_RUNTIMES,
                                     "fingerprint": offer["fingerprint"]})
        assert status == 409 and body["outcome"]["why"] == sa.VIEW_ONLY, (status, body)
        assert calls == [] and "manage" in body, "refused before any port"
        assert s.manage_act({"action": 1})[0] == 400
        assert s.manage_act({"action": "M1", "fingerprint": "x", "when": 7})[0] == 400
        unknown = s.manage_act({"action": "M9", "fingerprint": "x"})
        assert unknown[0] == 400 and unknown[1]["outcome"]["why"] == sa.UNKNOWN_ACTION
        s.actions = None
        assert s.manage_act({"action": "M1", "fingerprint": "x"})[0] == 503
        assert sp.ROUTES[sp.LMSTUDIO_ACT] == "POST"


def l3_load_now_is_refused_while_a_management_job_holds_lm_studio():
    with tempfile.TemporaryDirectory() as d, _Env(IGORLM_LMSTUDIO_HOME=_home(d)):
        state = os.path.join(d, "state")
        os.makedirs(state)
        with open(os.path.join(state, lmstudio_jobs.JOB_FILE), "w") as f:
            json.dump({"schema": lmstudio_jobs.SCHEMA,
                       "job": {"id": "j", "state": lmstudio_jobs.HOLDING, "label": "x"}}, f)
        s = _settings(state, [], identity=lambda *_a, **_k: None)
        status, body = s.load_now({})
        want = lmstudio_busy.reasons({"management_job_running": True})[0]
        assert status == 409 and body["error"] == want, (status, body)


TESTS = [it1_the_manage_block_shows_the_cards_from_lm_studios_files,
         nfr2_the_get_starts_no_process,
         rt2_view_only_refuses_the_act_route_before_any_port,
         l3_load_now_is_refused_while_a_management_job_holds_lm_studio]

if __name__ == "__main__":
    failed = 0
    for t in TESTS:
        try:
            t()
            print(f"PASS {t.__name__}")
        except Exception as e:                           # report every failure, keep going
            failed += 1
            print(f"FAIL {t.__name__}: {type(e).__name__}: {e}")
    print(f"{len(TESTS) - failed}/{len(TESTS)} passed")
    sys.exit(1 if failed else 0)
