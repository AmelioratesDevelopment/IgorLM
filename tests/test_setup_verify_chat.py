#!/usr/bin/env python3
"""bug_release_install_fresh_findings Phase C (defect D3): setup's confirmed "Verify now".

D3: no install path writes the hash cache (catalog-verified.json), so on a fresh install S14
always read "downloaded, not verified" and pointed at the Model catalog tab. Phase C adds
S14's "on disk, not verified yet" variant: when every pinned file of the approved chat entry is
at its pinned size (with no LM Studio .part beside it) and only the record is missing, S14
offers VERIFY_CHAT, a confirmed act (setup_actions) that starts the existing catalog install
job for that entry. The job goes checking -> files_ready -> verifying with no download.

User decision OD-1 (2026-11-23): button only. IgorLM never verifies automatically: judging
the checklist starts nothing (ec_od1_).

Covers RT-16 (the `rt16_` tests: the verdict and its act; a wrong-size file, a missing file, a
.part beside the file and a running job keep today's verdicts; an old failed job keeps its
reason and still offers the act; another entry's running job disables the act; a closed
catalog gate disables it; Windows shows no row), RT-17 (the `rt17_` tests: VERIFY_CHAT
through setup_actions.run() on a real catalog_jobs.Runner writes the hash-cache row, S14
becomes ok, and no download path ran; a second confirmation is refused as already ok; a
read-only Runner fails with its own text and writes no job; the terminal points Verify now at
Settings and a CLI confirmation is refused as daemon-only; a file whose sha256 differs ends
`hash mismatch` and is never verified; a CLI confirmation once S14 is ok says already ok),
EC-16, EC-18 and the daemon's wiring: server._setup_ports passes the install job's start in
its verify-only mode as the install port (read as text, so this suite stays on system
python3).

The verify-only start mode (the `vo_` tests; the Phase C follow-up the user approved
2026-11-23 21:45, closing the quality gate's M2): a job started with verify_only=True never
downloads. A missing file, a wrong-size file or LM Studio's .part beside the file ends it
`failed` with "verify only: ..." naming the file at `checking`, and a file that changes while
it is hashed ends it `failed` instead of going back to `downloading`. The same files under a
plain start (Install) take the download path, so the mode is what makes the difference.

L7 (the `l7_` tests; Phase C's open LOW): after a rollback, a reader that does not know a
persisted Verify now record must never resume it as a plain install (a download). The record
of a verify-only job is written under catalog_jobs.VERIFY_ONLY_SCHEMA, a schema number of its
own, so a reader without the mode refuses it by number. The reader here is today's: given a
persisted verify-only record whose schema number it does not know (the case a rollback between
two releases can still produce), it ends the job failed(internal) with no worker and no
download, and the job can be dismissed. A plain Install's record stays schema 1 exactly, the
number every release reads, and today's reader resumes its own verify-only record in its mode.

HERMETIC: `balancer_stage.stage()` points HOME (so the state directory), IGORLM_BACKENDS and
IGORLM_MODELS_FILE into a throwaway directory before anything is imported. IGORLM_LMS and
IGORLM_NVIDIA_SMI name missing files and IGORLM_LMSTUDIO a closed loopback port. Each test
builds its own temp catalog (a copy of the shipped chat entry whose one pinned file is a small
real file with its real sha256), models folder and state directory. Nothing downloads, no
`lms` runs and no live service is reached: the Runner's base URL is a closed port, so a
download request, had one been made, would end the job `interrupted`.

PORTS, not stand-ins (as tests/test_catalog_jobs.py): the Runner is given its state directory,
models folder, catalog loader, base URL and the FR-10 gate as
catalog.catalog_actions_allowed() over fixed facts (applies=True, api_up=True). The hasher is
the real catalog_jobs.sha256_file (in the one case that changes a file while it is hashed,
behind `Hashing`, which only adds a flag raised when the first piece has been read).
setup_actions.Ports carries the real Runner's start (in its
verify-only mode, as the daemon wires it) as its install port and `lambda: True` as the live
applies gate, as test_setup_actions does.

MOCKING (RULE 5): none. No test double is approved for this phase and none is used.

Run: python3 tests/test_setup_verify_chat.py (from the repo root)
"""
import copy
import hashlib
import json
import os
import shutil
import sys
import tempfile
import threading
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))
import balancer_stage as st  # noqa: E402
import sparse_file  # noqa: E402

FILES = st.stage("igorlm-setup-verify-chat-")
_TMP = tempfile.mkdtemp(prefix="igorlm-setup-verify-chat-trees-")
_NOWHERE = os.path.join(_TMP, "no-such-dir")
CLOSED = st.closed_url()
os.environ.update({
    "IGORLM_LMS": os.path.join(_NOWHERE, "lms"),
    "IGORLM_NVIDIA_SMI": os.path.join(_NOWHERE, "nvidia-smi"),
    "IGORLM_LMSTUDIO": CLOSED + "/v1",
    "IGORLM_BALANCER": st.closed_url() + "/v1",
    "IGORLM_LMSTUDIO_HOME": os.path.join(_TMP, "lms-home"),
})
for _k in ("IGORLM_CATALOG_FILE", "IGORLM_CATALOG_CANDIDATES"):
    os.environ.pop(_k, None)
from igorlm import catalog  # noqa: E402
from igorlm import catalog_jobs as cj  # noqa: E402
from igorlm import model_profiles as mp  # noqa: E402
from igorlm import setup_actions as sa  # noqa: E402
from igorlm import setup_check as sc  # noqa: E402
from igorlm import setup_fixes as fx  # noqa: E402

SERVER_PY = os.path.join(ROOT, "igorlm", "server.py")
CHECK_PY = os.path.join(ROOT, "igorlm", "setup_check.py")
CHAT_ID = "qwen3.6-35b-a3b-ud-iq3xxs-172k"
LOCAL_IDENT = "srv-qwen3.6-35b-a3b"
PIN_PATH = "unsloth/Qwen3.6-35B-A3B-GGUF/Qwen3.6-35B-A3B-UD-IQ3_XXS.gguf"
CONTENT = b"IgorLM setup verify-now test model file\n" * 4000
API = "http://127.0.0.1:1234"            # never contacted: the fact dicts only name it
ON_DISK_TEXT = "on disk, not verified yet"


def shipped_chat():
    entries, problems = catalog.load(catalog.CATALOG_FILE)
    assert problems == [], problems
    return next(e for e in entries if e["id"] == CHAT_ID)


def OPEN_GATE(url):
    """The FR-10 gate over fixed facts: IgorLM manages LM Studio here and its API answers."""
    return catalog.catalog_actions_allowed(True, True, url)


class Stage:
    """A temp catalog (the chat entry pinning `pin_content`), models folder and state dir."""

    def __init__(self, pin_content=CONTENT, pin=None):
        self.root = tempfile.mkdtemp(prefix="stage-", dir=_TMP)
        self.models = os.path.join(self.root, "models")
        self.state = os.path.join(self.root, "state")
        entry = copy.deepcopy(shipped_chat())
        size, sha = pin or (len(pin_content), hashlib.sha256(pin_content).hexdigest())
        entry["files"] = [{"path": PIN_PATH, "size": size, "sha256": sha}]
        entry["requires"]["min_free_disk_mib"] = 1
        self.entry = entry
        self.catalog = os.path.join(self.root, "catalog.json")
        with open(self.catalog, "w") as f:
            json.dump({"schema": 1, "entries": [entry]}, f)

    @property
    def path(self):
        return os.path.join(self.models, *PIN_PATH.split("/"))

    def write(self, data=CONTENT):
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        with open(self.path, "wb") as f:
            f.write(data)
        return self.path

    def write_part(self, n=10):
        part = catalog.partial_path(self.models, self.entry["files"][0])
        with open(part, "wb") as f:
            f.write(b"x" * n)

    def runner(self, enabled=True, hasher=cj.sha256_file):
        """A Runner over this stage (`hasher`: the hasher port, the real sha256_file)."""
        return cj.Runner(statedir=lambda: self.state, models_dir=lambda: self.models,
                         entries=lambda: catalog.load(self.catalog), base_url=lambda: CLOSED,
                         gate=OPEN_GATE, hasher=hasher, poll_s=0.005, enabled=enabled)

    def ports(self, runner):
        """The daemon's ports' shape (server._setup_ports): the install port is the Runner's
        start in its verify-only mode."""
        return sa.Ports(ensure_lmstudio=None, lms=None, applies=lambda: True,
                        state_dir=lambda: self.state,
                        install=lambda e: runner.start(e, verify_only=True))

    def facts(self, job=None, **over):
        """A managed host where every check before S14 is ok, in Panel.facts()'s shape, with
        the hash cache read from this stage's state directory (as the Panel reads it)."""
        mach = {"os": "linux",
                "runtime": {"name": "llama.cpp-linux-x86_64-nvidia-cuda12-avx2",
                            "version": "2.31.2"},
                "accelerator": {"kind": "cuda", "vram_mib": 16303, "unified_mib": None,
                                "gpu": "test"}}
        facts = {
            "applies": True, "engines": {"count": 1, "problem": None}, "machine": mach,
            "rows": [], "v1_models": [], "models_dir": self.models,
            "hash_cache": catalog.read_hash_cache(self.state), "ps_rows": [],
            "identifiers": {CHAT_ID: LOCAL_IDENT}, "autoload": LOCAL_IDENT,
            "stack": {"state": "ready", "detail": "chat stack healthy"}, "listed": set(),
            "actions": {"ok": True, "reason": ""}, "job": job,
            "lmstudio": {"supported": True, "found": True, "lms": "/u/.lmstudio/bin/lms",
                         "home": "/u/.lmstudio", "kind": "app", "app": "/u/LM-Studio.AppImage",
                         "installs": [{"kind": "app", "path": "/u/LM-Studio.AppImage"}],
                         "models_dir": self.models, "running": True,
                         "runtime": mach["runtime"], "guidance": None, "api": API,
                         "api_up": True,
                         "machine": {"os": "linux", "accelerator": mach["accelerator"]}},
            "setup": {"cli_on_path": "/usr/local/bin/lms", "disk_free_mib": 500000,
                      "compat_api_up": None,
                      "link": {"state": "off", "reason": "", "peers_seen": False},
                      "launch": None, "link_last": None,
                      "engines": [{"name": "local", "label": "local engine", "url": API,
                                   "loopback": True, "api_up": True, "compat_api_up": None,
                                   "location": "local"}]},
            "approved_chat": self.entry,
            "profiles": [mp.resolve(self.entry, mach["accelerator"], overrides=({}, []),
                                    env={}, host=mach)],
        }
        facts.update(over)
        return facts

    def s14(self, system="Linux", **facts_over):
        result = sc.evaluate(self.facts(**facts_over), system)
        return next(c for c in result["checks"] if c["id"] == "S14")

    def checklist(self, runner):
        """() -> a FRESH evaluation, as Panel.fresh_checklist: the cache and the job re-read."""
        return lambda: sc.evaluate(self.facts(job=runner.job()), "Linux")


def finished(runner, timeout=20.0):
    assert runner.wait(timeout), "the worker did not finish"
    return runner.job()


def journal(state_dir):
    path = os.path.join(state_dir, sa.JOURNAL_FILE)
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def running_job(entry_id=CHAT_ID, state=cj.VERIFYING):
    return {"id": "j1", "entry": entry_id, "state": state, "error": None, "bytes_done": 0,
            "bytes_total": len(CONTENT), "bytes_hashed": 1000, "lm_status": None,
            "step_detail": ""}


# ---- RT-16: the verdict and its act ------------------------------------------------------------
def rt16_on_disk_with_no_record_offers_verify_now():
    s = Stage()
    s.write()
    got = s.s14()
    assert got["status"] == "fail", got
    assert ON_DISK_TEXT in got["detail"], got["detail"]
    assert "Verify reads" in got["detail"] and "nothing is downloaded" in got["detail"], got
    assert catalog.UNVERIFIED not in got["detail"], "the plain state word is replaced"
    fix = got["fix"]
    assert fix["kind"] == fx.ACT and fix["action"] == sa.VERIFY_CHAT, fix
    assert fix["label"] == "Verify now", fix
    assert fix["enabled"] is True and fix["reason"] is None, fix
    assert "download" in fix["will_run"] and "sha256" in fix["will_run"], fix["will_run"]
    assert s.entry["display_name"] in fix["will_run"], fix["will_run"]
    assert fix["undo"] and fix["fingerprint"], fix
    assert fix["runs"] == {"job": "install", "entry": CHAT_ID}, fix["runs"]


def rt16_wrong_size_keeps_todays_verdict_and_offers_no_verify():
    s = Stage()
    s.write(CONTENT[:-7])
    got = s.s14()
    assert got["status"] == "fail" and catalog.WRONG_SIZE in got["detail"], got
    assert "remove it in LM Studio" in got["detail"], got["detail"]
    assert not got["fix"] or got["fix"]["kind"] != fx.ACT, got["fix"]


def rt16_a_missing_file_keeps_not_downloaded_and_the_catalog_link():
    s = Stage()
    got = s.s14()
    assert got["status"] == "fail" and catalog.NOT_DOWNLOADED in got["detail"], got
    assert got["fix"]["kind"] == fx.LINK and got["fix"]["href"] == "#catalog", got["fix"]


def rt16_a_part_beside_the_file_is_not_on_disk_yet():
    """The job's own rule (catalog.disk_need_bytes): LM Studio is still writing it."""
    s = Stage()
    s.write()
    s.write_part()
    got = s.s14()
    assert ON_DISK_TEXT not in got["detail"], got
    assert not got["fix"] or got["fix"]["kind"] != fx.ACT, got["fix"]


def rt16_a_running_job_for_the_entry_is_waiting_with_no_verify():
    s = Stage()
    s.write()
    got = s.s14(job=running_job())
    assert got["status"] == "waiting" and "verifying" in got["detail"], got
    assert got["fix"]["kind"] == fx.LINK and got["fix"]["href"] == "#catalog", got["fix"]


def rt16_an_old_failed_job_keeps_its_reason_and_still_offers_verify_now():
    """A job that ended failed or interrupted (LM Studio was down at `checking`, or the user
    stopped watching and LM Studio finished the file itself) does not hide Verify now while
    the files are on disk with no record: its reason stays in the detail."""
    s = Stage()
    s.write()
    failed = dict(running_job(state=cj.FAILED), error="gate: LM Studio's API is not answering")
    got = s.s14(job=failed)
    assert got["status"] == "fail" and failed["error"] in got["detail"], got
    assert ON_DISK_TEXT in got["detail"], got["detail"]
    assert got["fix"]["action"] == sa.VERIFY_CHAT and got["fix"]["enabled"], got["fix"]


def ec18_another_entrys_running_job_disables_verify_now():
    """One job slot per host: Verify is shown, not enabled, and says why."""
    s = Stage()
    s.write()
    got = s.s14(job=running_job(entry_id="another-entry", state=cj.DOWNLOADING))
    assert ON_DISK_TEXT in got["detail"], got
    fix = got["fix"]
    assert fix["kind"] == fx.ACT and fix["enabled"] is False, fix
    assert "another-entry" in fix["reason"], fix["reason"]


def rt16_a_closed_catalog_gate_disables_verify_now_with_its_reason():
    s = Stage()
    s.write()
    got = s.s14(actions={"ok": False, "reason": catalog.API_DOWN})
    assert ON_DISK_TEXT in got["detail"], got
    assert got["fix"]["enabled"] is False and catalog.API_DOWN in got["fix"]["reason"], got


def rt16_windows_shows_no_verify_row():
    s = Stage()
    s.write()
    got = s.s14(system="Windows")
    assert ON_DISK_TEXT in got["detail"], "the judges do not depend on the system"
    assert got["fix"] is None, got["fix"]
    for system, verified in (("Linux", True), ("Windows", False)):
        row = fx.VERIFY_FIXES[fx.ON_DISK][system]["S14"]
        assert row.kind == fx.ACT and row.action_id == fx.VERIFY_CHAT, row
        assert row.verified is verified, (system, row)


def ec_od1_judging_the_checklist_starts_nothing():
    """OD-1 = button only: evaluating (and offering) never starts the job or hashes."""
    s = Stage()
    s.write()
    for _ in range(3):
        s.s14()
    assert not os.path.exists(os.path.join(s.state, cj.JOB_FILE)), "no job was started"
    assert catalog.read_hash_cache(s.state) == {}, "nothing was hashed"
    with open(CHECK_PY, encoding="utf-8") as f:
        source = f.read()
    assert ".start(" not in source, "setup_check judges only; it never starts the install job"


# ---- RT-17: VERIFY_CHAT through run() on the real install job ------------------------------
def rt17_verify_now_records_the_hash_with_no_download():
    s = Stage()
    s.write()
    r = s.runner()
    checklist = s.checklist(r)
    before = checklist()
    fix = sa.find_offer(before, sa.VERIFY_CHAT)
    assert fix is not None and fix["enabled"], fix
    out = sa.run(sa.VERIFY_CHAT, fix["fingerprint"], s.ports(r), sa.SETTINGS, checklist)
    assert out["outcome"] == sa.RAN and out["rc"] == 0, out
    job = finished(r)
    assert job["state"] == cj.VERIFIED, job
    # No download path ran: no LM Studio download job, no bytes downloaded, and the base URL is
    # a closed port, so a download request would have ended the job `interrupted`.
    assert job["lmstudio_job_id"] is None and job["lm_status"] is None, job
    assert job["bytes_done"] == 0 and job["verify"] == {PIN_PATH: "ok"}, job
    row = catalog.read_hash_cache(s.state).get(s.path)
    assert row and row["sha256"] == s.entry["files"][0]["sha256"], row
    after = {c["id"]: c for c in checklist()["checks"]}
    assert after["S14"]["status"] == "ok", after["S14"]
    line = journal(s.state)[-1]
    assert line["action"] == sa.VERIFY_CHAT and line["check"] == "S14", line
    assert line["outcome"] == sa.RAN and line["confirmed_by"] == sa.SETTINGS, line
    assert line["job"] == "install" and line["entry"] == CHAT_ID, line
    assert line["before"]["status"] == "fail", line


def rt17_a_second_confirmation_is_refused_as_already_verified():
    s = Stage()
    s.write()
    r = s.runner()
    checklist = s.checklist(r)
    fix = sa.find_offer(checklist(), sa.VERIFY_CHAT)
    sa.run(sa.VERIFY_CHAT, fix["fingerprint"], s.ports(r), sa.SETTINGS, checklist)
    first = finished(r)
    out = sa.run(sa.VERIFY_CHAT, fix["fingerprint"], s.ports(r), sa.SETTINGS, checklist)
    assert out["outcome"] == sa.REFUSED and out["why"] == sa.ALREADY_OK, out
    assert r.job()["id"] == first["id"], "no second job was started"


def rt17_a_stale_confirmation_runs_nothing():
    s = Stage()
    s.write()
    r = s.runner()
    out = sa.run(sa.VERIFY_CHAT, "not-the-fingerprint", s.ports(r), sa.SETTINGS,
                 s.checklist(r))
    assert out["outcome"] == sa.REFUSED and out["why"] == sa.STALE, out
    assert r.job() is None, "nothing was started"


def rt17_a_read_only_runner_fails_with_its_own_text_and_starts_nothing():
    """A process whose Runner is read-only (a stdio server's): the action fails, saying
    install jobs run only in the daemon."""
    s = Stage()
    s.write()
    ro = s.runner(enabled=False)
    checklist = s.checklist(ro)
    fix = sa.find_offer(checklist(), sa.VERIFY_CHAT)
    out = sa.run(sa.VERIFY_CHAT, fix["fingerprint"], s.ports(ro), sa.SETTINGS, checklist)
    assert out["outcome"] == sa.FAILED and out["rc"] == 1, out
    assert cj.READ_ONLY in out["detail"], out["detail"]
    assert not os.path.exists(os.path.join(s.state, cj.JOB_FILE)), "no job was written"
    assert journal(s.state)[-1]["outcome"] == sa.FAILED


def rt17_a_hash_mismatch_ends_failed_and_is_not_verified():
    s = Stage(pin_content=CONTENT)
    s.write(CONTENT[:-1] + b"?")                 # the pinned size, another sha256
    r = s.runner()
    checklist = s.checklist(r)
    fix = sa.find_offer(checklist(), sa.VERIFY_CHAT)
    out = sa.run(sa.VERIFY_CHAT, fix["fingerprint"], s.ports(r), sa.SETTINGS, checklist)
    assert out["outcome"] == sa.RAN, out
    job = finished(r)
    assert job["state"] == cj.FAILED and "hash mismatch" in job["error"], job
    row = catalog.read_hash_cache(s.state).get(s.path)
    assert row and row["sha256"] != s.entry["files"][0]["sha256"], "never recorded as verified"
    assert catalog.state_of(s.entry, s.facts())["state"] == catalog.HASH_MISMATCH
    got = {c["id"]: c for c in checklist()["checks"]}["S14"]
    assert got["status"] == "fail" and "hash mismatch" in got["detail"], got
    assert not got["fix"] or got["fix"]["kind"] != fx.ACT, "a mismatch is not offered again"


def rt17_without_an_install_port_it_fails_and_starts_nothing():
    """A process whose ports carry no install port (a stdio server's): A5 fails with
    catalog_jobs.READ_ONLY and starts nothing."""
    s = Stage()
    s.write()
    ports = sa.Ports(ensure_lmstudio=None, lms=None, applies=lambda: True,
                     state_dir=lambda: s.state)
    checklist = lambda: sc.evaluate(s.facts(), "Linux")  # noqa: E731
    fix = sa.find_offer(checklist(), sa.VERIFY_CHAT)
    out = sa.run(sa.VERIFY_CHAT, fix["fingerprint"], ports, sa.SETTINGS, checklist)
    assert out["outcome"] == sa.FAILED and out["detail"] == cj.READ_ONLY, out
    assert not os.path.exists(os.path.join(s.state, cj.JOB_FILE)), "no job was written"


def l2_a_cli_confirmation_once_verified_says_already_ok():
    """Evaluator L2: `igorlmctl setup --fix A5` after S14 is ok says it is already
    verified, not "press Verify now in Settings" (which Settings no longer shows)."""
    s = Stage()
    s.write()
    r = s.runner()
    checklist = s.checklist(r)
    fix = sa.find_offer(checklist(), sa.VERIFY_CHAT)
    sa.run(sa.VERIFY_CHAT, fix["fingerprint"], s.ports(r), sa.SETTINGS, checklist)
    assert finished(r)["state"] == cj.VERIFIED
    out = sa.run(sa.VERIFY_CHAT, None, s.ports(r), sa.CLI, checklist)
    assert out["outcome"] == sa.REFUSED and out["why"] == sa.ALREADY_OK, out
    assert journal(s.state)[-1]["outcome"] == f"{sa.REFUSED}:{sa.ALREADY_OK}"


def l5_s14_and_verify_now_say_the_size_with_one_formatter():
    s = Stage()
    s.write()
    got = s.s14()
    size = fx.gb_text(len(CONTENT))
    assert f"Verify reads {size}" in got["detail"] and size in got["fix"]["will_run"], got


def rt17_the_terminal_points_verify_now_at_settings_and_refuses_it_from_the_cli():
    """`igorlmctl setup` runs in a process with no enabled Runner, so it never offers
    `--fix S14`; a CLI confirmation is refused (daemon-only) before any port or job."""
    s = Stage()
    s.write()
    result = sc.evaluate(s.facts(), "Linux")
    text = sc.render_text(result)
    assert "igorlmctl setup --fix S14" not in text, text
    assert "igorlmctl settings lmstudio" in text and "Verify now" in text, text
    r = s.runner()
    fix = sa.find_offer(result, sa.VERIFY_CHAT)
    out = sa.run(sa.VERIFY_CHAT, fix["fingerprint"], s.ports(r), sa.CLI, lambda: result)
    assert out["outcome"] == sa.REFUSED and out["why"] == sa.DAEMON_ONLY, out
    assert "igorlmctl settings lmstudio" in out["detail"], out["detail"]
    assert r.job() is None, "nothing was started"
    assert journal(s.state)[-1]["outcome"] == f"{sa.REFUSED}:{sa.DAEMON_ONLY}"


def rt17_the_daemon_wires_a_verify_only_install_port():
    """The approved follow-up: server._setup_ports passes the install job's start in its
    verify-only mode, and catalog_jobs keeps no process-wide Runner handle."""
    with open(SERVER_PY, encoding="utf-8") as f:
        text = f.read()
    start = text.index("def _setup_ports(")
    body = text[start:text.index("\n\n\n", start)]
    assert "install=" in body and "_CATALOG_JOBS.start(" in body, body
    assert "verify_only=True" in body, body
    assert not hasattr(cj, "process_runner") and not hasattr(cj, "_PROCESS_RUNNER")


# ---- the verify-only start mode (M2) ----------------------------------------------------------
def _ended(s, verify_only):
    r = s.runner()
    job = r.start(CHAT_ID, verify_only=verify_only) if verify_only else r.start(CHAT_ID)
    assert job["verify_only"] is verify_only, job
    return finished(r)


def _assert_verify_only_failure(job, *named):
    assert job["state"] == cj.FAILED, job
    assert job["error"].startswith("verify only: "), job["error"]
    assert "never downloads" in job["error"], job["error"]
    for text in named:
        assert text in job["error"], (text, job["error"])
    assert job["lmstudio_job_id"] is None and job["bytes_done"] == 0, job


def vo_a_missing_file_fails_and_never_downloads():
    s = Stage()
    _assert_verify_only_failure(_ended(s, True), s.path, "not in the models folder", "Install")
    plain = _ended(Stage(), False)          # the same files under Install: the download path
    assert plain["state"] in (cj.INTERRUPTED, cj.FAILED), plain
    assert plain["error"].startswith(("download request: ", "disk: ")), plain["error"]


def vo_a_part_beside_the_file_fails_and_never_downloads():
    s = Stage()
    s.write()
    s.write_part()
    part = catalog.partial_path(s.models, s.entry["files"][0])
    _assert_verify_only_failure(_ended(s, True), part, "Install")


def vo_a_wrong_size_file_with_a_part_fails_and_never_downloads():
    s = Stage()
    s.write(CONTENT[:-7])
    s.write_part()
    _assert_verify_only_failure(_ended(s, True), s.path, "Install")


class Hashing:
    """The hasher port for one case: the real catalog_jobs.sha256_file, which also says when
    it has read its first piece. The job's worker opens the file only after verify_file()
    took its "before" stat, so from that moment a change to the file is a change WHILE it is
    hashed. (This process's open files could be listed instead on Linux, /proc/self/fd;
    Windows has no such list to read, and the port says it on both.)"""

    def __init__(self):
        self.reading = threading.Event()

    def __call__(self, path, on_chunk=None):
        def piece(n):
            self.reading.set()
            if on_chunk:
                on_chunk(n)
        return cj.sha256_file(path, piece)


def vo_a_file_that_changes_while_hashed_fails_instead_of_downloading():
    """A real 1 GiB sparse file at its pinned size: while the job hashes it, its mtime is
    moved (a real change on disk), so the hash is not of the file as it now is."""
    size = 1024 ** 3
    digest, zeros = hashlib.sha256(), bytes(8 * 1024 ** 2)
    for _ in range(size // len(zeros)):
        digest.update(zeros)
    s = Stage(pin=(size, digest.hexdigest()))
    os.makedirs(os.path.dirname(s.path), exist_ok=True)
    sparse_file.make(s.path, size)       # no disk on either system (tests/sparse_file.py)
    hashing = Hashing()
    r = s.runner(hasher=hashing)
    r.start(CHAT_ID, verify_only=True)
    assert hashing.reading.wait(20.0), "the job never opened the file to hash it"
    assert (r.job() or {}).get("state") == cj.VERIFYING, r.job()
    st_now = os.stat(s.path)
    os.utime(s.path, ns=(st_now.st_atime_ns, st_now.st_mtime_ns + 10 ** 9))
    job = finished(r, timeout=60)
    _assert_verify_only_failure(job, s.path, "changed while it was checked")
    assert "Verify now again" in job["error"] and "press Install" not in job["error"], job
    assert s.path not in catalog.read_hash_cache(s.state), "EC-17: no record"
    got = s.s14(job=job)
    assert got["status"] == "fail" and "changed while it was checked" in got["detail"], got
    assert got["fix"]["action"] == sa.VERIFY_CHAT and got["fix"]["enabled"], got["fix"]


def vo_a_resumed_verify_only_job_never_downloads():
    """A verify-only job persisted by a daemon that is gone keeps its mode when resumed: a
    job left in `downloading` (it cannot get there, but a resume must not trust that) or in
    `checking` with the file missing ends failed and never asks LM Studio to download."""
    for state, write in ((cj.DOWNLOADING, True), (cj.CHECKING, False)):
        s = Stage()
        if write:
            s.write()
        job = {"id": "persisted1", "entry": CHAT_ID, "state": state, "step_detail": "",
               "lmstudio_job_id": None, "lmstudio_url": CLOSED, "lm_status": None,
               "bytes_done": 0, "bytes_total": len(CONTENT), "bytes_hashed": 0,
               "last_progress_at": None, "started_at": 1.0, "updated_at": 1.0,
               "error": None, "verify": {}, "verify_only": True}
        os.makedirs(s.state)
        with open(os.path.join(s.state, cj.JOB_FILE), "w") as f:
            json.dump({"schema": cj.JOB_SCHEMA, "job": job}, f)
        r = s.runner()
        r.resume()
        _assert_verify_only_failure(finished(r))


# ---- L7: a reader that does not know a verify-only record never resumes it as a download ------
def _persisted_verify_only(s, state, schema=None):
    """Today's Runner writes a real verify-only job (Verify now with the file missing ends it
    failed); the record is then put back to `state`, as a daemon that died mid-job leaves it.
    The document's schema stays exactly as today's writer wrote it, unless `schema` names
    another number (a record from a release this reader does not know). Returns the schema
    the writer used."""
    _ended(s, True)
    path = os.path.join(s.state, cj.JOB_FILE)
    with open(path, encoding="utf-8") as f:
        doc = json.load(f)
    assert doc["job"]["verify_only"] is True, doc
    written = doc["schema"]
    doc["job"].update(state=state, error=None)
    if schema is not None:
        doc["schema"] = schema
    with open(path, "w", encoding="utf-8") as f:
        json.dump(doc, f)
    return written


def l7_an_unknown_schema_does_not_resume_a_verify_only_job_as_a_download():
    """A Verify now job persisted under a schema number the reader does not know (a rollback
    to a release without that record): were the reader to resume it as a plain install it
    would ask LM Studio to download. It must instead refuse the record by its number, end it
    failed(internal) without a worker, and stay up (resume() returns, the job is dismissable)."""
    unknown = max(cj.JOB_SCHEMAS) + 1
    for state in (cj.CHECKING, cj.DOWNLOADING):
        s = Stage()                                    # the file is missing: Install downloads
        _persisted_verify_only(s, state, schema=unknown)
        r = s.runner()
        r.resume()
        job = finished(r)
        assert job is not None, "the reader shows no job at all"
        assert job["state"] == cj.FAILED, (state, job)
        assert not str(job.get("error")).startswith("download request: "), (state, job)
        assert job["error"].startswith("internal: ") and "is not schema" in job["error"], job
        assert job["id"] == "unreadable" and job["entry"] is None, job   # no worker ran
        assert job.get("lmstudio_job_id") is None, job
        assert not os.path.exists(s.path) and not os.path.isdir(s.models), "something was fetched"
        r.dismiss()
        assert r.job() is None, "the refused record could not be cleared"


def l7_a_plain_install_record_stays_schema_1():
    """The separate number is for verify-only jobs only: a plain Install's record is schema 1
    exactly, the number every release's reader knows, and today's reader shows the job."""
    s = Stage()
    plain = _ended(s, False)
    with open(os.path.join(s.state, cj.JOB_FILE), encoding="utf-8") as f:
        assert json.load(f)["schema"] == cj.JOB_SCHEMA == 1
    seen = s.runner(enabled=False).job()
    assert seen is not None and seen["id"] == plain["id"], seen


def l7_today_resumes_its_own_verify_only_record_without_downloading():
    """Today's reader reads the record its writer made for a verify-only job (whatever schema
    that is) and resumes it in its mode: failed "verify only: ...", never a download."""
    for state in (cj.CHECKING, cj.DOWNLOADING):
        s = Stage()
        assert _persisted_verify_only(s, state) == cj.VERIFY_ONLY_SCHEMA != cj.JOB_SCHEMA
        r = s.runner()
        r.resume()
        _assert_verify_only_failure(finished(r))


TESTS = [rt16_on_disk_with_no_record_offers_verify_now,
         rt16_wrong_size_keeps_todays_verdict_and_offers_no_verify,
         rt16_a_missing_file_keeps_not_downloaded_and_the_catalog_link,
         rt16_a_part_beside_the_file_is_not_on_disk_yet,
         rt16_a_running_job_for_the_entry_is_waiting_with_no_verify,
         rt16_an_old_failed_job_keeps_its_reason_and_still_offers_verify_now,
         ec18_another_entrys_running_job_disables_verify_now,
         rt16_a_closed_catalog_gate_disables_verify_now_with_its_reason,
         rt16_windows_shows_no_verify_row,
         ec_od1_judging_the_checklist_starts_nothing,
         rt17_verify_now_records_the_hash_with_no_download,
         rt17_a_second_confirmation_is_refused_as_already_verified,
         rt17_a_stale_confirmation_runs_nothing,
         rt17_a_read_only_runner_fails_with_its_own_text_and_starts_nothing,
         rt17_a_hash_mismatch_ends_failed_and_is_not_verified,
         rt17_without_an_install_port_it_fails_and_starts_nothing,
         l2_a_cli_confirmation_once_verified_says_already_ok,
         l5_s14_and_verify_now_say_the_size_with_one_formatter,
         rt17_the_terminal_points_verify_now_at_settings_and_refuses_it_from_the_cli,
         rt17_the_daemon_wires_a_verify_only_install_port,
         vo_a_missing_file_fails_and_never_downloads,
         vo_a_part_beside_the_file_fails_and_never_downloads,
         vo_a_wrong_size_file_with_a_part_fails_and_never_downloads,
         vo_a_file_that_changes_while_hashed_fails_instead_of_downloading,
         vo_a_resumed_verify_only_job_never_downloads,
         l7_an_unknown_schema_does_not_resume_a_verify_only_job_as_a_download,
         l7_a_plain_install_record_stays_schema_1,
         l7_today_resumes_its_own_verify_only_record_without_downloading]

if __name__ == "__main__":
    failed = 0
    started = time.monotonic()
    try:
        for t in TESTS:
            try:
                t()
                print(f"PASS {t.__name__}")
            except Exception as e:
                failed += 1
                print(f"FAIL {t.__name__}: {type(e).__name__}: {e}")
    finally:
        shutil.rmtree(_TMP, ignore_errors=True)
    print(f"{len(TESTS) - failed}/{len(TESTS)} passed ({time.monotonic() - started:.1f} s)")
    sys.exit(1 if failed else 0)
