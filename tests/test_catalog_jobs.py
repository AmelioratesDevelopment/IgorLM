#!/usr/bin/env python3
"""feature_lmstudio_model_catalog Phase 3, slice 3a: the install job (igorlm/catalog_jobs.py).

Covers T-11 (the pure step() table), T-12 (verify on real temp files), T-13 (the hash cache:
an unchanged file is not read twice), T-14 (the disk rule, catalog.disk_need_bytes()), T-15
(one slot), T-16 (persistence and resume), T-17's port half (lmstudio_gate() over a closed
port), T-28's catalog_jobs half (a stdlib import on system python3), T-30 (two Runners over one
state directory; a read-only Runner), T-44 (the pure watcher, watch_verdict()), T-46 (the
on_verified refresh into a real Settings over a real Panel), TM-1 (the download flow on the
approved stand-in) and the edge cases EC-02, EC-03, EC-04, EC-05, EC-07, EC-11, EC-13, EC-21,
EC-26, EC-27, EC-29, EC-30 and EC-31, and that a request to an LM Studio that is down (a
closed loopback port) is refused at once on both systems.

HERMETIC: `balancer_stage.stage()` points HOME (so the state directory) into a throwaway
directory before anything is imported. IGORLM_LMS and IGORLM_NVIDIA_SMI name missing files,
IGORLM_LMSTUDIO names a closed loopback port, IGORLM_LMSTUDIO_HOME is a temp tree, and each
test builds its own temp catalog (a copy of the shipped chat entry whose one pinned file is a
small real file with its real sha256) and its own temp state directory. Nothing downloads, no
`lms` runs and no live service is reached.

PORTS, not stand-ins (Task 3.1 names them): the Runner is given its state directory, models
folder, catalog loader, base URL, a monotonic clock (StepClock: real values that advance a
fixed step per read, so a 15 min window passes in a few hundred real 5 ms polls) and the FR-10
gate. Where a test needs the gate OPEN without any LM Studio it passes OPEN_GATE, which is
catalog.catalog_actions_allowed() itself over the fixed facts (applies=True, api_up=True), as
T-17's truth table feeds it; where it needs the real probe it passes lmstudio_gate() over the
closed port. A hasher that counts, waits or writes a real .part wraps the real
catalog_jobs.sha256_file (T-13's
"counting reader wraps the real file").

MOCKING (RULE 5): TM-1 only, as approved (2026-11-14; GET /v1/models added 2026-11-16): the
stdlib http.server fake LM Studio (FakeLMStudio, tests/catalog_fakes.py) serving
POST /api/v1/models/download, GET /api/v1/models/download/status/<id>, /api/v1/models,
/api/v0/models and /v1/models from
fixtures (tests/fixtures/lmstudio_download_*.json, captured on the laptop spike), and writing a
small file into the temp models folder on "completion". The `tm1_` tests use it; no other test
does. The byte-movement and `.part` cases are T-44's, on the pure function with no stand-in.
bug_mmproj_beside_chat_entry RTM-01 (APPROVED 2026-11-27) extends that stand-in only: on
"completion" it also places an mmproj-F32.gguf beside the model (`extra`); rtm_01_ uses it.

Plan note (recorded in the report): T-15/EC-26 still say "no new POST" for a taken-over
orphan, but the spike's G7 (resume re-POSTs; the POST is idempotent and returns the running
job's id) supersedes it, so the take-over is the resume rule: one re-POST, the job not
overwritten and its LM Studio id kept (tm1_ec26 counts exactly one POST).

Run: .venv/bin/python tests/test_catalog_jobs.py (from the repo root)
"""
import contextlib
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
FIXTURES = os.path.join(ROOT, "tests", "fixtures")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))
import balancer_stage as st  # noqa: E402
import file_trouble  # noqa: E402  a directory that refuses files, a file that cannot be read
import system_python  # noqa: E402  the system's own Python, in a throwaway home
from catalog_fakes import FakeLMStudio  # noqa: E402  TM-1's approved stand-in

FILES = st.stage("igorlm-catalog-jobs-")
_TMP = tempfile.mkdtemp(prefix="igorlm-catalog-jobs-trees-")
_NOWHERE = os.path.join(_TMP, "no-such-dir")
CLOSED = st.closed_url()
_LMS_HOME = os.path.join(_TMP, "lms-home")
os.makedirs(_LMS_HOME)
os.environ.update({
    "IGORLM_LMS": os.path.join(_NOWHERE, "lms"),
    "IGORLM_NVIDIA_SMI": os.path.join(_NOWHERE, "nvidia-smi"),
    "IGORLM_LMSTUDIO": CLOSED + "/v1",
    "IGORLM_BALANCER": st.closed_url() + "/v1",
    "IGORLM_LMSTUDIO_HOME": _LMS_HOME,
})
for _k in ("IGORLM_CATALOG_FILE", "IGORLM_CATALOG_CANDIDATES"):
    os.environ.pop(_k, None)
from igorlm import catalog  # noqa: E402
try:
    from igorlm import catalog_jobs as cj  # noqa: E402
except ImportError as _exc:                    # the red phase: every test fails on its own
    print(f"catalog_jobs not importable: {_exc}")
    cj = None

CHAT_ID = "qwen3.6-35b-a3b-ud-iq3xxs-172k"
PIN_PATH = "unsloth/Qwen3.6-35B-A3B-GGUF/Qwen3.6-35B-A3B-UD-IQ3_XXS.gguf"
CONTENT = b"IgorLM catalog job test model file\n" * 2000
SHA = hashlib.sha256(CONTENT).hexdigest()
POLL = 0.005
MIB = 1024 ** 2


# ---- staging ----------------------------------------------------------------------------------
class StepClock:
    """A monotonic clock port: each read returns the next value, `step` seconds on."""

    def __init__(self, step=2.0, start=1000.0):
        self.t, self.step, self._lock = start, step, threading.Lock()

    def __call__(self):
        with self._lock:
            self.t += self.step
            return self.t


def OPEN_GATE(url):
    """The FR-10 gate over fixed facts: IgorLM manages LM Studio here and its API answers."""
    return catalog.catalog_actions_allowed(True, True, url)


def shipped_chat():
    entries, problems = catalog.load(catalog.CATALOG_FILE)
    assert problems == [], problems
    return next(e for e in entries if e["id"] == CHAT_ID)


class Stage:
    """A temp catalog (the chat entry pinning CONTENT), models folder and state directory."""

    def __init__(self, content=CONTENT, min_free_mib=1, models=None, role="chat"):
        self.root = tempfile.mkdtemp(prefix="stage-", dir=_TMP)
        self.models = models or os.path.join(self.root, "models")
        self.state = os.path.join(self.root, "state")
        entry = copy.deepcopy(shipped_chat())
        entry["files"] = [{"path": PIN_PATH, "size": len(content),
                           "sha256": hashlib.sha256(content).hexdigest()}]
        entry["requires"]["min_free_disk_mib"] = min_free_mib
        entry["role"] = role
        self.entry = entry
        self.catalog = os.path.join(self.root, "catalog.json")
        with open(self.catalog, "w") as f:
            json.dump({"schema": 1, "entries": [entry]}, f)
        self.content = content

    @property
    def path(self):
        return os.path.join(self.models, *PIN_PATH.split("/"))

    @property
    def part(self):
        return catalog.partial_path(self.models, self.entry["files"][0])

    def write(self, data=None):
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        with open(self.path, "wb") as f:
            f.write(self.content if data is None else data)
        return self.path

    def entries(self):
        return catalog.load(self.catalog)

    def runner(self, **kw):
        ports = dict(statedir=lambda: self.state, models_dir=lambda: self.models,
                     entries=self.entries, base_url=lambda: CLOSED, gate=OPEN_GATE,
                     clock=StepClock(), poll_s=POLL, enabled=True)
        ports.update(kw)
        return cj.Runner(**ports)

    def job_file(self):
        return os.path.join(self.state, cj.JOB_FILE)

    def persist(self, **job):
        """A job file as a daemon that is gone left it."""
        doc = dict({"id": "persisted1", "entry": CHAT_ID, "state": cj.DOWNLOADING,
                    "step_detail": "", "lmstudio_job_id": None, "lmstudio_url": CLOSED,
                    "lm_status": None, "bytes_done": 0, "bytes_total": len(self.content),
                    "bytes_hashed": 0, "last_progress_at": 1.0, "started_at": 1.0,
                    "updated_at": 1.0, "error": None, "verify": {}}, **job)
        os.makedirs(self.state, exist_ok=True)
        with open(self.job_file(), "w") as f:
            json.dump({"schema": 1, "job": doc}, f)

    def cache(self):
        return catalog.read_hash_cache(self.state)


class CountingHasher:
    """The real sha256_file, counting the calls and the bytes it read."""

    def __init__(self, gate=None):
        self.calls, self.bytes, self.gate = 0, 0, gate

    def __call__(self, path, on_chunk=None):
        self.calls += 1
        if self.gate is not None:
            self.gate.wait(30)

        def count(n):
            self.bytes += n
            if on_chunk:
                on_chunk(n)
        return cj.sha256_file(path, count)


def finished(runner, timeout=20.0):
    assert runner.wait(timeout), "the worker did not finish"
    return runner.job()


def until(pred, timeout=20.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if pred():
            return True
        time.sleep(0.01)
    return False


# ---- T-11: the pure transition table ------------------------------------------------------------
def t11_step_follows_every_arrow_of_the_state_machine():
    S = cj
    table = [
        (S.IDLE, "install", S.CHECKING), (S.VERIFIED, "install", S.CHECKING),
        (S.FAILED, "install", S.CHECKING), (S.INTERRUPTED, "install", S.CHECKING),
        (S.CHECKING, "gate_closed", S.FAILED), (S.CHECKING, "wrong_size", S.FAILED),
        (S.CHECKING, "disk_short", S.FAILED), (S.CHECKING, "download", S.DOWNLOADING),
        (S.CHECKING, "files_ready", S.VERIFYING),
        (S.DOWNLOADING, "gate_closed", S.FAILED),
        (S.DOWNLOADING, "request_failed", S.INTERRUPTED),
        (S.DOWNLOADING, "verify", S.VERIFYING), (S.DOWNLOADING, "wrong_size", S.FAILED),
        (S.DOWNLOADING, "stalled", S.INTERRUPTED), (S.DOWNLOADING, "down", S.INTERRUPTED),
        (S.DOWNLOADING, "missing", S.FAILED), (S.DOWNLOADING, "stop", S.INTERRUPTED),
        (S.VERIFYING, "hash_ok", S.VERIFIED), (S.VERIFYING, "hash_mismatch", S.FAILED),
        (S.VERIFYING, "missing", S.FAILED), (S.VERIFYING, "wrong_size", S.FAILED),
        (S.VERIFYING, "part_back", S.DOWNLOADING),
        (S.VERIFIED, "dismiss", S.IDLE), (S.FAILED, "dismiss", S.IDLE),
        (S.INTERRUPTED, "dismiss", S.IDLE),
    ]
    for state in S.NON_TERMINAL:
        table.append((state, "error", S.FAILED))
    for state, event, want in table:
        got = cj.step(state, event, "why")
        assert got.state == want, (state, event, got)
        assert not got.note, (state, event, got)
    texts = {e: cj.step(s, e, "why").error for s, e, _w in table}
    assert texts["gate_closed"] == "gate: why" and texts["disk_short"] == "disk: why"
    assert texts["wrong_size"].startswith("wrong size: why"), texts["wrong_size"]
    assert texts["request_failed"] == "download request: why"
    assert texts["hash_mismatch"] == "hash mismatch: why" and texts["error"] == "internal: why"
    assert texts["stop"] == "stopped watching; LM Studio keeps downloading", texts["stop"]
    assert texts["down"].startswith("LM Studio is not answering"), texts["down"]
    assert cj.step(S.VERIFYING, "hash_ok").error is None
    assert cj.step(S.INTERRUPTED, "install").error is None, "install clears the old reason"
    # Illegal events leave the state unchanged, with a note.
    illegal = [(S.CHECKING, "dismiss"), (S.DOWNLOADING, "dismiss"), (S.VERIFYING, "dismiss"),
               (S.CHECKING, "stop"), (S.VERIFYING, "stop"), (S.VERIFIED, "stop"),
               (S.VERIFIED, "hash_mismatch"), (S.VERIFIED, "error"), (S.VERIFIED, "download"),
               (S.FAILED, "verify"), (S.IDLE, "dismiss"), (S.DOWNLOADING, "install"),
               (S.CHECKING, "no-such-event")]
    for state, event in illegal:
        got = cj.step(state, event, "x")
        assert got.state == state and got.note, (state, event, got)
    # Every non-terminal state has an exit; no state from the old design is named.
    for state in S.NON_TERMINAL:
        assert any(s == state and w != state for s, _e, w in table), state
    names = set(S.NON_TERMINAL) | set(S.TERMINAL) | {S.IDLE}
    assert not names & {"loading", "loaded", "loaded_differently", "stopped"}, names
    assert set(S.TERMINAL) == {S.VERIFIED, S.FAILED, S.INTERRUPTED}


# ---- T-12 / T-13: verify on real files and the hash cache ------------------------------------
def t12_verify_on_real_temp_files():
    s = Stage()
    pin = s.entry["files"][0]
    path = s.write()
    status, row = cj.verify_file(path, pin, {})
    assert status == "ok" and row["sha256"] == SHA and row["size"] == len(CONTENT), row
    flipped = bytearray(CONTENT)
    flipped[100] ^= 0x01
    s.write(bytes(flipped))
    status, row = cj.verify_file(path, pin, {})
    assert status == "mismatch" and row["sha256"] != SHA, (status, row)
    assert os.path.exists(path), "a mismatch keeps the file (D-C6)"
    os.unlink(path)
    assert cj.verify_file(path, pin, {}) == ("missing", None)
    s.write(CONTENT[:-1])
    assert cj.verify_file(path, pin, {})[0] == "wrong_size"


def t13_an_unchanged_file_is_not_read_twice():
    s = Stage()
    pin = s.entry["files"][0]
    path = s.write()
    hasher = CountingHasher()
    status, row = cj.verify_file(path, pin, {}, hasher=hasher)
    assert status == "ok" and hasher.bytes == len(CONTENT), (status, hasher.bytes)
    hasher.bytes = 0
    status, again = cj.verify_file(path, pin, {path: row}, hasher=hasher)
    assert status == "ok" and again == row and hasher.bytes == 0, (status, hasher.bytes)
    st_ = os.stat(path)
    os.utime(path, ns=(st_.st_atime_ns, st_.st_mtime_ns + 10 ** 9))
    status, _row = cj.verify_file(path, pin, {path: row}, hasher=hasher)
    assert status == "ok" and hasher.bytes == len(CONTENT), "a touched file is hashed again"


# ---- T-14 / EC-03: the disk rule --------------------------------------------------------------
def t14_disk_need_bytes_cases():
    s = Stage(min_free_mib=15000)
    size = len(CONTENT)
    pin = s.entry["files"][0]
    margin = catalog.DISK_MARGIN_BYTES
    assert catalog.disk_need_bytes(s.entry, s.models) == max(15000 * MIB, size + margin)
    big = copy.deepcopy(s.entry)
    big["files"][0]["size"] = 13211155424
    os.makedirs(os.path.dirname(s.part), exist_ok=True)
    with open(catalog.partial_path(s.models, big["files"][0]), "wb") as f:
        f.truncate(4 * 1024 ** 3)
    need = catalog.disk_need_bytes(big, s.models)
    assert need == max(15000 * MIB, 13211155424 - 4 * 1024 ** 3 + margin), need
    with open(catalog.partial_path(s.models, big["files"][0]), "wb") as f:
        f.truncate(13211155424 - 1)
    assert catalog.disk_need_bytes(big, s.models) == 15000 * MIB, "never below the minimum"
    os.unlink(catalog.partial_path(s.models, pin))
    unpinned = copy.deepcopy(s.entry)
    unpinned["requires"]["min_free_disk_mib"] = None
    assert catalog.disk_need_bytes(unpinned, s.models) == size + margin, "null: no raise"
    s.write()
    assert catalog.disk_need_bytes(s.entry, s.models) == 0, "every file present: 0 to download"
    assert catalog.partial_path(s.models, pin) == os.path.join(
        os.path.dirname(s.path), "downloading_" + os.path.basename(s.path) + ".part")
    assert catalog.pinned_path(s.models, pin) == s.path


def ec03_a_short_disk_is_refused_before_any_download_request():
    s = Stage(min_free_mib=10 ** 9)               # an injected threshold no disk meets
    r = s.runner()
    r.start(CHAT_ID)
    job = finished(r)
    assert job["state"] == cj.FAILED, job
    assert job["error"].startswith("disk: ") and s.models in job["error"], job["error"]
    assert "GB" in job["error"], "the reason names the bytes needed"
    assert job["error"].endswith(catalog.disk_note(s.entry)) and catalog.disk_note(s.entry), \
        "bug_mmproj_beside_chat_entry: an undeclared projector is not counted, and it says so"
    assert job["lmstudio_job_id"] is None and job["lm_status"] is None, \
        "refused before any request (a POST to the closed port would read interrupted)"


# ---- T-15 / EC-26: one slot --------------------------------------------------------------------
def t15_one_slot():
    s = Stage()
    s.write()
    gate = threading.Event()
    r = s.runner(hasher=CountingHasher(gate))
    r.start(CHAT_ID)
    t0 = time.monotonic()
    try:
        r.start(CHAT_ID)
        raise AssertionError("a second start must raise Busy")
    except cj.Busy as e:
        assert "running" in str(e) and CHAT_ID in str(e), str(e)
    assert time.monotonic() - t0 < 1.0, "Busy without waiting (timeout 0)"
    gate.set()
    assert finished(r)["state"] == cj.VERIFIED
    # Two concurrent starts from two threads: exactly one runs.
    s2 = Stage()
    s2.write()
    gate2 = threading.Event()
    hasher = CountingHasher(gate2)
    r2 = s2.runner(hasher=hasher)
    outcomes = []

    def go():
        try:
            r2.start(CHAT_ID)
            outcomes.append("started")
        except cj.Busy:
            outcomes.append("busy")
    threads = [threading.Thread(target=go) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert sorted(outcomes) == ["busy", "started"], outcomes
    gate2.set()
    assert finished(r2)["state"] == cj.VERIFIED and hasher.calls == 1, hasher.calls


def t15_start_takes_over_an_orphaned_job_instead_of_overwriting_it():
    s = Stage()
    s.persist(state=cj.DOWNLOADING, lmstudio_job_id="job_34acf11ad1")
    r = s.runner()
    try:
        r.start(CHAT_ID)
        raise AssertionError("an orphan must answer Busy")
    except cj.Busy as e:
        assert str(e) == f"resuming the earlier {CHAT_ID} job", str(e)
    job = finished(r)
    assert job["id"] == "persisted1", "the persisted job is resumed, not replaced"
    assert job["lmstudio_job_id"] == "job_34acf11ad1", "its LM Studio id is kept"
    assert job["state"] == cj.INTERRUPTED and job["error"].startswith("download request:"), \
        job


def t15_dismiss_never_writes_idle_over_a_started_job():
    for _ in range(5):
        s = Stage()
        s.write()
        s.persist(state=cj.FAILED, error="gate: earlier")
        gate = threading.Event()
        r = s.runner(hasher=CountingHasher(gate))
        out = {}

        def start():
            try:
                out["start"] = r.start(CHAT_ID)
            except cj.Busy as e:
                out["start"] = e

        def dismiss():
            try:
                r.dismiss()
                out["dismiss"] = "ok"
            except cj.NotAllowed as e:
                out["dismiss"] = e
        a, b = threading.Thread(target=start), threading.Thread(target=dismiss)
        a.start(), b.start()
        a.join(), b.join()
        job = r.job()
        assert job is not None and job["state"] in cj.NON_TERMINAL, (out, job)
        gate.set()
        assert finished(r)["state"] == cj.VERIFIED


def t15_an_unwritable_state_dir_is_named_not_busy():
    s = Stage()
    locked = os.path.join(s.root, "locked")
    os.makedirs(locked)
    with file_trouble.refusing(locked) as refused:
        if not refused:
            print("   (this user is not refused by a directory's permissions (root): the "
                  "case cannot be made here)")
            return
        r = s.runner(statedir=lambda: os.path.join(locked, "state"))
        try:
            r.start(CHAT_ID)
            raise AssertionError("must raise Unwritable")
        except cj.Busy:
            raise AssertionError("an unwritable directory is not Busy")
        except cj.Unwritable as e:
            assert "not writable" in str(e) and locked in str(e), str(e)


# ---- T-16: persistence and resume (closed port, no stand-in) ---------------------------------
def t16_resume_each_persisted_state():
    # downloading with an id, and with a null id: resume re-POSTs (G7); the closed port fails it.
    for job_id in ("job_34acf11ad1", None):
        s = Stage()
        s.persist(state=cj.DOWNLOADING, lmstudio_job_id=job_id)
        r = s.runner()
        r.resume()
        job = finished(r)
        assert job["state"] == cj.INTERRUPTED, (job_id, job)
        assert job["error"].startswith("download request:"), job
        assert job["state"] != cj.VERIFIED
    # checking re-runs (the file is on disk: it verifies).
    s = Stage()
    s.write()
    s.persist(state=cj.CHECKING)
    r = s.runner()
    r.resume()
    assert finished(r)["state"] == cj.VERIFIED
    # verified stays verified; nothing runs.
    s = Stage()
    s.write()
    s.persist(state=cj.VERIFIED)
    before = open(s.job_file()).read()
    hasher = CountingHasher()
    r = s.runner(hasher=hasher)
    r.resume()
    assert finished(r)["state"] == cj.VERIFIED and hasher.calls == 0
    assert open(s.job_file()).read() == before, "nothing was written"
    # a corrupt job file, and an entry no longer in the catalog: failed(internal), no raise.
    s = Stage()
    os.makedirs(s.state, exist_ok=True)
    with open(s.job_file(), "w") as f:
        f.write("{not json")
    r = s.runner()
    r.resume()
    job = finished(r)
    assert job["state"] == cj.FAILED and job["error"].startswith("internal:"), job
    s = Stage()
    s.persist(state=cj.VERIFYING, entry="no-such-entry")
    r = s.runner()
    r.resume()
    job = finished(r)
    assert job["state"] == cj.FAILED and "no-such-entry" in job["error"], job
    # a resumed checking with the gate closed (the real probe of the closed port): failed(gate).
    s = Stage()
    s.persist(state=cj.CHECKING)
    r = s.runner(gate=cj.lmstudio_gate(lambda: True))
    r.resume()
    job = finished(r)
    assert job["state"] == cj.FAILED and job["error"].startswith("gate: "), job
    assert catalog.API_DOWN in job["error"], job["error"]
    assert job["lmstudio_job_id"] is None and job["lm_status"] is None, "no POST"


def t17_the_gate_port_probes_the_jobs_url():
    gate = cj.lmstudio_gate(lambda: True)
    ok, why = gate(CLOSED)
    assert ok is False and catalog.API_DOWN in why and CLOSED.split("//")[1] in why, why
    ok, why = cj.lmstudio_gate(lambda: False)(CLOSED)
    assert ok is False and catalog.MANAGED_ELSEWHERE in why, why


def ec13_a_job_that_finished_with_no_page_open_shows_until_dismissed():
    s = Stage()
    s.write()
    r = s.runner()
    r.start(CHAT_ID)
    assert finished(r)["state"] == cj.VERIFIED
    later = s.runner()                          # a new process reads the file
    assert later.job()["state"] == cj.VERIFIED
    later.dismiss()
    assert later.job() is None and r.job() is None
    assert catalog.state_of(s.entry, {"models_dir": s.models, "hash_cache": s.cache()})[
        "state"] == catalog.VERIFIED, "dismissing changes nothing on disk"


# ---- T-30: two Runners over one state directory; read-only ------------------------------------
def t30_two_runners_one_hashes():
    s = Stage()
    s.write()
    s.persist(state=cj.VERIFYING)
    gate = threading.Event()
    hasher = CountingHasher(gate)
    first, second = s.runner(hasher=hasher), s.runner(hasher=hasher)
    first.resume()
    second.resume()
    try:
        second.start(CHAT_ID)
        raise AssertionError("Busy while the first holds the job")
    except cj.Busy:
        pass
    gate.set()
    assert finished(first)["state"] == cj.VERIFIED and finished(second)["state"] == cj.VERIFIED
    assert hasher.calls == 1, hasher.calls
    ro = s.runner(enabled=False)
    s.persist(state=cj.CHECKING)
    before = open(s.job_file()).read()
    ro.resume()
    try:
        ro.start(CHAT_ID)
        raise AssertionError("a read-only Runner never starts a job")
    except cj.ReadOnly:
        pass
    time.sleep(0.1)
    assert open(s.job_file()).read() == before, "the read-only Runner stepped nothing"
    assert ro.job()["state"] == cj.CHECKING, "but it reads the job for display"


# ---- EC-07 / EC-27 / EC-11 / EC-21 / EC-31: the job on real files ---------------------------
def ec07_a_cache_hit_skips_download_and_hashing():
    s = Stage()
    path = s.write()
    st_ = os.stat(path)
    os.makedirs(s.state, exist_ok=True)
    with open(os.path.join(s.state, catalog.HASH_CACHE_FILE), "w") as f:
        json.dump({"schema": 1, "files": {path: catalog.cache_row(st_, SHA, "2026-11-20")}}, f)
    hasher = CountingHasher()
    r = s.runner(hasher=hasher)
    r.start(CHAT_ID)
    job = finished(r)
    assert job["state"] == cj.VERIFIED and hasher.calls == 0, (job, hasher.calls)
    assert job["lm_status"] is None, "no download request"


def ec27_a_symlinked_pinned_file_is_hashed_through_the_link():
    s = Stage()
    target = os.path.join(s.root, "elsewhere", "real.gguf")
    os.makedirs(os.path.dirname(target))
    with open(target, "wb") as f:
        f.write(CONTENT)
    os.makedirs(os.path.dirname(s.path), exist_ok=True)
    os.symlink(target, s.path)
    r = s.runner()
    r.start(CHAT_ID)
    assert finished(r)["state"] == cj.VERIFIED
    cache = s.cache()
    assert list(cache) == [s.path], "keyed by the models-folder path, never the realpath"
    # (where it leads, not readlink's text: Windows spells that with a prefix of its own)
    assert os.path.islink(s.path) and os.path.realpath(s.path) == os.path.realpath(target), \
        "the link is untouched"
    got = catalog.state_of(s.entry, {"models_dir": s.models, "hash_cache": cache})
    assert got["state"] == catalog.VERIFIED, got


def ec11_a_downloads_folder_with_spaces():
    home = os.path.join(_TMP, "lm home with spaces")
    folder = os.path.join(home, "My Models Folder")
    os.makedirs(folder, exist_ok=True)
    with open(os.path.join(home, "settings.json"), "w") as f:
        json.dump({"downloadsFolder": folder}, f)
    from igorlm import lmstudio_locate
    models = lmstudio_locate.models_dir(home)
    assert models == folder
    s = Stage(models=models)
    s.write()
    r = s.runner()
    r.start(CHAT_ID)
    assert finished(r)["state"] == cj.VERIFIED
    assert list(s.cache()) == [os.path.join(folder, *PIN_PATH.split("/"))]


def ec21_a_models_folder_that_does_not_exist_yet_never_raises():
    s = Stage(models=os.path.join(_TMP, "fresh-lmstudio", "models"))
    assert not os.path.exists(s.models)
    r = s.runner()
    r.start(CHAT_ID)
    job = finished(r)
    assert job["state"] == cj.INTERRUPTED, job          # disk passed; the closed port's POST
    assert job["error"].startswith("download request:"), job


def ec21_a_worker_exception_fails_internal_and_can_be_dismissed():
    s = Stage()
    path = s.write()
    with file_trouble.unreadable(path) as refused:   # a real failure: the real sha256_file
        if not refused:                              # cannot open it
            print("   (root reads a file whatever its permissions: the real read failure is "
                  "skipped)")
            return
        r = s.runner()
        r.start(CHAT_ID)
        job = finished(r)
    assert job["state"] == cj.FAILED and job["error"].startswith("internal: "), job
    assert "Permission denied" in job["error"], job["error"]
    r.dismiss()
    assert r.job() is None
    r2 = s.runner()
    r2.start(CHAT_ID)
    assert finished(r2)["state"] == cj.VERIFIED, "the slot never sticks"


def ec31_a_wrong_size_final_file_fails_and_is_kept():
    s = Stage()
    s.write(CONTENT[: len(CONTENT) // 2])
    r = s.runner()
    r.start(CHAT_ID)
    job = finished(r)
    assert job["state"] == cj.FAILED and job["error"].startswith("wrong size: "), job
    assert s.path in job["error"] and f"{len(CONTENT) // 2} of {len(CONTENT)}" in job["error"]
    assert "remove it in LM Studio" in job["error"], job["error"]
    assert os.path.getsize(s.path) == len(CONTENT) // 2, "never deleted (D-C6)"
    assert job["lm_status"] is None, "no download request: pressing Install cannot repair it"
    got = catalog.state_of(s.entry, {"models_dir": s.models, "hash_cache": {}})
    assert got["state"] == catalog.WRONG_SIZE, got


def ec_part_alone_is_not_downloaded_with_install_continuing_it():
    s = Stage()
    os.makedirs(os.path.dirname(s.part), exist_ok=True)
    with open(s.part, "wb") as f:
        f.write(CONTENT[:100])
    got = catalog.state_of(s.entry, {"models_dir": s.models, "hash_cache": {}})
    assert got["state"] == catalog.NOT_DOWNLOADED, got
    assert got["files"][0]["partial"] == 100, got


def t_verify_a_part_reappearing_goes_back_to_downloading():
    s = Stage()
    s.write()
    gate = threading.Event()
    r = s.runner(hasher=CountingHasher(gate))
    r.start(CHAT_ID)
    assert until(lambda: (r.job() or {}).get("state") == cj.VERIFYING)
    with open(s.part, "wb") as f:
        f.write(b"x")
    gate.set()
    job = finished(r)
    # Back to downloading, whose POST the closed port refuses.
    assert job["state"] == cj.INTERRUPTED and job["error"].startswith("download request:"), job


# ---- T-44 / EC-29 / EC-30 / EC-31: the watcher, pure -----------------------------------------
GB = 1000 ** 3
Q8 = 4280406048


def _obs(status, downloaded=None, part=None, final=None, pinned=Q8, reachable=True):
    return cj.Obs(status=status, downloaded=downloaded, reachable=reachable,
                  files=(cj.FileObs(final=final, part=part, pinned=pinned),),
                  checked="/m/q8.gguf")


def _run(seq, start=0.0, dt=2.0, already=False):
    """Feed (status, downloaded, part, final[, reachable]) tuples every dt seconds."""
    w = cj.watch_start(start, already=already)
    t, out = start, []
    for item in seq:
        t += dt
        v = cj.watch_verdict(w, t, _obs(*item[:4], reachable=item[4] if len(item) > 4 else True))
        w = v.watch
        out.append(v)
    return out


def t44_failed_while_bytes_move_keeps_watching():
    out = _run([("failed", 200 * 10 ** 6, 200 * 10 ** 6, None),
                ("failed", 200 * 10 ** 6, 260 * 10 ** 6, None),
                ("failed", 200 * 10 ** 6, 320 * 10 ** 6, None)])
    assert [v.kind for v in out] == [cj.KEEP] * 3, out
    assert "still downloading" in out[-1].detail, out[-1].detail
    assert out[-1].bytes_done == 320 * 10 ** 6
    # failed, then downloading again with 540 MB more.
    out = _run([("failed", 2.98 * GB, 2.98 * GB, None),
                ("downloading", 3.52 * GB, 3.52 * GB, None)])
    assert [v.kind for v in out] == [cj.KEEP, cj.KEEP]


def t44_only_a_full_steady_final_file_with_no_part_verifies():
    seq = [("failed", 0.95 * Q8, 0.95 * Q8, None)] * 3
    seq += [("failed", 0.95 * Q8, None, Q8), ("failed", 0.95 * Q8, None, Q8)]
    out = _run(seq)
    assert [v.kind for v in out] == [cj.KEEP, cj.KEEP, cj.KEEP, cj.KEEP, cj.VERIFY], out
    # One poll at full size never verifies: the size must hold over two polls. A final file
    # whose size then changes is not steady (and, at another size, is wrong_size).
    out = _run([("downloading", None, None, Q8), ("downloading", None, None, Q8)])
    assert [v.kind for v in out] == [cj.KEEP, cj.VERIFY], out
    out = _run([("downloading", None, None, Q8), ("downloading", None, None, Q8 + 1)])
    assert [v.kind for v in out] == [cj.KEEP, cj.WRONG_SIZE], out


def t44_already_downloaded_or_completed_with_a_part_keeps_watching():
    out = _run([("already_downloaded", None, 0.95 * Q8, None)] * 4, already=True)
    assert all(v.kind == cj.KEEP for v in out), out
    out = _run([("completed", Q8, Q8, None), ("completed", Q8, Q8, None)])
    assert all(v.kind == cj.KEEP for v in out), out


def t44_a_truncated_final_file_is_wrong_size():
    out = _run([("already_downloaded", None, None, 104857600)], already=True)
    assert out[0].kind == cj.WRONG_SIZE and "104857600 of 4280406048" in out[0].detail, out[0]


def t44_no_movement_for_15_minutes_stalls_whatever_the_status():
    for status in ("downloading", "failed"):
        seq = [(status, 10 ** 9, 10 ** 9, None)] * 460       # 920 s at 2 s
        out = _run(seq)
        kinds = [v.kind for v in out]
        first = kinds.index(cj.STALLED)
        assert 440 <= first <= 452, (status, first)
        assert all(k == cj.KEEP for k in kinds[:first]), status
        detail = out[first].detail
        assert f"last status: {status}" in detail and "press Install to continue" in detail


def t44_lm_studio_unreachable_for_10_minutes_is_down():
    seq = [(None, None, 10 ** 9, None, False)] * 310
    out = _run(seq)
    kinds = [v.kind for v in out]
    first = kinds.index(cj.DOWN)
    assert 295 <= first <= 302, first
    assert "no answer" in out[first].detail and "press Install" in out[first].detail
    assert cj.step(cj.DOWNLOADING, "down", out[first].detail).error.startswith(
        "LM Studio is not answering"), "the job's reason names it"


def t44_already_downloaded_with_nothing_on_disk_for_15_minutes_is_missing():
    out = _run([("already_downloaded", None, None, None, None)] * 460, already=True)
    kinds = [v.kind for v in out]
    assert cj.MISSING in kinds and kinds.index(cj.MISSING) >= 440, kinds.index(cj.MISSING)
    assert "/m/q8.gguf" in out[kinds.index(cj.MISSING)].detail


def t44_no_verdict_follows_from_the_status_word_alone():
    for status in ("completed", "already_downloaded", "failed", "downloading"):
        out = _run([(status, Q8, None, None, True)] * 3)
        assert all(v.kind == cj.KEEP for v in out), (status, out)


def t16_windows_start_at_resume_and_restart_after_a_gap():
    # A gap between two polls much longer than the poll (a suspend) restarts the windows.
    w = cj.watch_start(0.0)
    t = 0.0
    for _ in range(400):                       # 800 s without movement
        t += 2.0
        w = cj.watch_verdict(w, t, _obs("downloading", 10, 10, None)).watch
    t += 3600.0                                # an hour-long gap
    v = cj.watch_verdict(w, t, _obs("downloading", 10, 10, None))
    assert v.kind == cj.KEEP, "the gap restarted the stall window"
    w = v.watch
    for _ in range(100):
        t += 2.0
        v = cj.watch_verdict(w, t, _obs("downloading", 10, 10, None))
        w = v.watch
    assert v.kind == cj.KEEP, "200 s after the gap is not 15 min"


# ---- T-46: the on_verified refresh ------------------------------------------------------------
def t46_on_verified_refreshes_the_last_checklist_and_the_summary_file():
    from igorlm import catalog_panel as cp
    from igorlm import settings_page as sp
    from igorlm import setup_check as sc
    from igorlm import setup_facts as sf
    s = Stage(models=os.path.join(_LMS_HOME, "models"))
    s.write()
    # An installed LM Studio as H2 finds it (a location file naming an existing program, never
    # run), so S2 is ok and S14 is judged rather than held back.
    app = os.path.join(_TMP, "opt", "LM Studio", "lm-studio")
    os.makedirs(os.path.dirname(app), exist_ok=True)
    open(app, "w").close()
    os.makedirs(os.path.join(_LMS_HOME, ".internal"), exist_ok=True)
    with open(os.path.join(_LMS_HOME, ".internal", "app-install-location.json"), "w") as f:
        json.dump({"path": app, "argv": [app]}, f)
    with env(IGORLM_CATALOG_FILE=s.catalog):
        panel = cp.Panel(sf.gated_runner(None, lambda: False), lambda: True,
                         state_dir=lambda: s.state)
        r = s.runner()
        settings = sp.Settings(None, panel, catalog_jobs=r)
        sp.wire_catalog_jobs(settings, panel, r)
        before = panel.checklist(write=True)
        by = {c["id"]: c for c in before["checks"]}
        assert by["S14"]["status"] == "fail", by["S14"]
        r.start(CHAT_ID)
        assert finished(r)["state"] == cj.VERIFIED
        assert until(lambda: settings.last_setup is not None), "on_verified ran"
        by = {c["id"]: c for c in settings.last_setup["checks"]}
        assert by["S14"]["status"] == "ok", by["S14"]
        with open(os.path.join(s.state, sc.SUMMARY_FILE)) as f:
            summary = json.load(f)
        assert "S14" not in summary.get("failing", []), summary
        # A raising on_verified leaves the job verified and is logged.
        s2 = Stage()
        s2.write()

        def boom(_entry):
            raise RuntimeError("refresh failed")
        r2 = s2.runner(on_verified=boom)
        err = _capture_stderr(lambda: (r2.start(CHAT_ID), finished(r2)))
        assert r2.job()["state"] == cj.VERIFIED
        assert "refresh failed" in err, err


@contextlib.contextmanager
def env(**changes):
    saved = {k: os.environ.get(k) for k in changes}
    os.environ.update({k: v for k, v in changes.items() if v is not None})
    try:
        yield
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def _capture_stderr(fn):
    r, w = os.pipe()
    saved = os.dup(2)
    os.dup2(w, 2)
    old = sys.stderr
    sys.stderr = os.fdopen(os.dup(2), "w", buffering=1)
    try:
        fn()
    finally:
        sys.stderr.flush()
        sys.stderr = old
        os.dup2(saved, 2)
        os.close(w)
    with os.fdopen(r) as f:
        return f.read()


# ---- a request to an LM Studio that is down -------------------------------------------------
REFUSAL_BUDGET_S = 0.5      # Windows takes two seconds over refusing a loopback connection


def a_request_to_a_closed_loopback_port_is_refused_at_once():
    """Every poll of an LM Studio that is down asks a loopback port nothing listens on. The
    request ends in the refused connection's own error (URLError over ConnectionRefusedError,
    an OSError, which every caller handles) within REFUSAL_BUDGET_S on Linux and on Windows:
    the host layer's one answer to "is this local service down" (hostnet.loopback_down) is
    asked first, and no connection is waited for. The gate port over that port says the API
    is not answering, as promptly."""
    import urllib.error
    for method, path, body in (("GET", "/api/v1/models", None),
                               ("POST", "/api/v1/models/download", {"model": "x"})):
        t0 = time.monotonic()
        try:
            cj.http_json(method, st.closed_url() + path, body)
            raise AssertionError("a closed port answered")
        except urllib.error.URLError as e:
            assert isinstance(e.reason, ConnectionRefusedError), repr(e)
            assert "Connection refused" in str(e), str(e)
        took = time.monotonic() - t0
        assert took < REFUSAL_BUDGET_S, f"{method} took {took:.2f} s"
    t0 = time.monotonic()
    ok, reason = cj.lmstudio_gate(lambda: True)(st.closed_url())
    assert ok is False and catalog.API_DOWN in reason, (ok, reason)
    assert time.monotonic() - t0 < REFUSAL_BUDGET_S, time.monotonic() - t0


# ---- T-28: stdlib import on system python3 ---------------------------------------------------
def t28_catalog_jobs_imports_on_system_python():
    code = ("import sys; sys.path.insert(0, sys.argv[1]); import igorlm.catalog_jobs; "
            "bad = [m for m in ('starlette', 'anyio', 'mcp', 'uvicorn', 'httpx') "
            "if m in sys.modules]; print(bad); sys.exit(1 if bad else 0)")
    with tempfile.TemporaryDirectory() as home:
        r = system_python.run(["-I", "-c", code, ROOT], home)
    assert r.returncode == 0, (r.stdout, r.stderr)


# ---- TM-1: the download flow on the approved stand-in ----------------------------------------
def _fixture(name):
    with open(os.path.join(FIXTURES, name)) as f:
        return json.load(f)


def _tm1_runner(s, fake, **kw):
    return s.runner(base_url=lambda: fake.url, gate=cj.lmstudio_gate(lambda: True), **kw)


def tm1_download_progress_completion_verify_verified():
    s = Stage()
    statuses = [{"status": "downloading", "downloaded_bytes": n} for n in (10, 20, 30, 40)]
    fake = FakeLMStudio(s.path, CONTENT, statuses=statuses, complete_at=5)
    try:
        r = _tm1_runner(s, fake)
        r.start(CHAT_ID)
        seen = []
        until(lambda: seen.append(dict(r.job() or {})) or (r.job() or {}).get(
            "state") in cj.TERMINAL)
        job = finished(r)
        assert job["state"] == cj.VERIFIED, job
        assert job["lmstudio_job_id"] == "job_34acf11ad1" and job["lmstudio_url"] == fake.url
        assert any(j.get("state") == cj.DOWNLOADING and j.get("bytes_done", 0) > 0
                   for j in seen), "downloading with progress"
        assert fake.posts == [{"model": s.entry["source"]["url"],
                               "quantization": s.entry["source"]["quantization"]}], fake.posts
        assert s.cache()[s.path]["sha256"] == SHA
    finally:
        fake.down()


def tm1_already_downloaded_with_the_file_present_skips_to_verify():
    s = Stage()
    fake = FakeLMStudio(s.path, CONTENT, download="already", write_on_post=True)
    try:
        r = _tm1_runner(s, fake)
        r.start(CHAT_ID)
        job = finished(r)
        assert job["state"] == cj.VERIFIED and job["lmstudio_job_id"] is None, job
        assert job["lm_status"] == "already_downloaded" and len(fake.posts) == 1
        assert fake.polls == 0, "no id, so no status poll: the files decide"
    finally:
        fake.down()


def tm1_ec05_a_restart_mid_download_reposts_and_reattaches():
    s = Stage()
    s.persist(state=cj.DOWNLOADING, lmstudio_job_id="job_34acf11ad1")
    fake = FakeLMStudio(s.path, CONTENT, complete_at=3)
    try:
        s.persist(state=cj.DOWNLOADING, lmstudio_job_id="job_34acf11ad1", lmstudio_url=fake.url)
        r = _tm1_runner(s, fake)
        r.resume()
        job = finished(r)
        assert job["state"] == cj.VERIFIED and job["id"] == "persisted1", job
        assert len(fake.posts) == 1, "resume POSTs again (G7) once"
        assert job["lmstudio_job_id"] == "job_34acf11ad1", "the same job id"
    finally:
        fake.down()


def tm1_ec26_start_during_the_boot_window_resumes_with_one_post():
    s = Stage()
    fake = FakeLMStudio(s.path, CONTENT, complete_at=3)
    try:
        s.persist(state=cj.DOWNLOADING, lmstudio_job_id="job_34acf11ad1", lmstudio_url=fake.url)
        r = _tm1_runner(s, fake)
        try:
            r.start(CHAT_ID)
            raise AssertionError("Busy: resuming")
        except cj.Busy as e:
            assert "resuming the earlier" in str(e)
        job = finished(r)
        assert job["state"] == cj.VERIFIED and job["id"] == "persisted1", job
        assert len(fake.posts) == 1, fake.posts
    finally:
        fake.down()


def tm1_ec29_a_failed_answer_is_never_terminal_on_its_own():
    s = Stage()
    fake = FakeLMStudio(s.path, CONTENT,
                        statuses=[{"status": "failed", "downloaded_bytes": 0}])
    try:
        r = _tm1_runner(s, fake)
        r.start(CHAT_ID)
        assert until(lambda: fake.polls >= 20)
        assert r.job()["state"] == cj.DOWNLOADING, "failed is not final"
        job = finished(r, timeout=60)
        assert job["state"] == cj.INTERRUPTED, job
        assert "LM Studio stopped downloading (last status: failed)" in job["error"], job
        assert fake.polls >= 400, "only after the stall window (injected clock)"
    finally:
        fake.down()


def tm1_an_unknown_job_id_keeps_judging_by_the_files():
    s = Stage()
    fake = FakeLMStudio(s.path, CONTENT, known=False, complete_at=4)
    try:
        r = _tm1_runner(s, fake)
        r.start(CHAT_ID)
        job = finished(r)
        assert job["state"] == cj.VERIFIED, job
    finally:
        fake.down()


def rtm_01_the_install_job_names_the_projector_lm_studio_placed():
    """bug_mmproj_beside_chat_entry RTM-01 (APPROVED 2026-11-27): download -> watch -> verify
    on TM-1's stand-in, which "places" the GGUF and an mmproj-F32.gguf beside it (the laptop's
    2026-11-27 observation). The job ends verified with the projector named (file, size,
    measured without it), and the CLI's job line says "verified, projector beside" (FR-4)."""
    from igorlm import catalog_cli
    s = Stage()
    proj = os.path.join(os.path.dirname(s.path), "mmproj-F32.gguf")
    statuses = [{"status": "downloading", "downloaded_bytes": n} for n in (10, 20)]
    fake = FakeLMStudio(s.path, CONTENT, statuses=statuses, complete_at=3,
                        extra=[(proj, 1786305248)])
    try:
        r = _tm1_runner(s, fake)
        r.start(CHAT_ID)
        job = finished(r)
        assert job["state"] == cj.VERIFIED and len(fake.posts) == 1, job
        assert job["projector"] == catalog.projector_refusal(s.entry, proj), job
        assert "mmproj-F32.gguf" in job["projector"] and "1.79 GB" in job["projector"], job
        line = catalog_cli.describe_job(job)
        assert line == f"{CHAT_ID}: verified, projector beside: {job['projector']}", line
    finally:
        fake.down()


def tm1_ec02_a_hash_mismatch_after_download_keeps_the_file():
    s = Stage()
    bad = bytes(len(CONTENT))
    fake = FakeLMStudio(s.path, bad, complete_at=3)
    try:
        r = _tm1_runner(s, fake)
        r.start(CHAT_ID)
        job = finished(r)
        assert job["state"] == cj.FAILED and job["error"] == f"hash mismatch: {s.path}", job
        assert os.path.exists(s.path)
        got = catalog.state_of(s.entry, {"models_dir": s.models, "hash_cache": s.cache()})
        assert got["state"] == catalog.HASH_MISMATCH, got
    finally:
        fake.down()


def tm1_ec04_lm_studio_down_mid_download_holds_then_interrupts():
    s = Stage()
    fake = FakeLMStudio(s.path, CONTENT,
                        statuses=[{"status": "downloading", "downloaded_bytes": 5}])
    r = _tm1_runner(s, fake)
    r.start(CHAT_ID)
    assert until(lambda: fake.polls >= 3)
    fake.down()
    time.sleep(0.2)
    assert r.job()["state"] == cj.DOWNLOADING, "holds for the grace period"
    job = finished(r, timeout=60)
    assert job["state"] == cj.INTERRUPTED and "not answering" in job["error"], job


def tm1_t16_an_hours_old_persisted_progress_does_not_interrupt_at_once():
    s = Stage()
    fake = FakeLMStudio(s.path, CONTENT,
                        statuses=[{"status": "downloading", "downloaded_bytes": 5}])
    try:
        s.persist(state=cj.DOWNLOADING, lmstudio_job_id="job_34acf11ad1", lmstudio_url=fake.url,
                  last_progress_at=time.time() - 5 * 3600, updated_at=time.time() - 5 * 3600)
        r = _tm1_runner(s, fake)
        r.resume()
        assert until(lambda: fake.polls >= 3)
        assert r.job()["state"] == cj.DOWNLOADING, r.job()
        r.stop()
        job = finished(r)
        assert job["state"] == cj.INTERRUPTED, job
        assert job["error"] == "stopped watching; LM Studio keeps downloading", job
    finally:
        fake.down()


def tm1_malformed_download_answer_interrupts_the_request():
    s = Stage()
    fake = FakeLMStudio(s.path, CONTENT, download="malformed")
    try:
        r = _tm1_runner(s, fake)
        r.start(CHAT_ID)
        job = finished(r)
        assert job["state"] == cj.INTERRUPTED, job
        assert job["error"].startswith("download request:") and "malformed" in job["error"]
    finally:
        fake.down()


def t_stop_outside_downloading_is_refused():
    s = Stage()
    r = s.runner()
    try:
        r.stop()
        raise AssertionError("stop with no job must be refused")
    except cj.NotAllowed as e:
        assert "downloading" in str(e), str(e)
    s.persist(state=cj.FAILED, error="gate: x")
    try:
        r.dismiss()
    except cj.NotAllowed:
        raise AssertionError("a terminal job can be dismissed")
    s.persist(state=cj.CHECKING)
    try:
        s.runner(enabled=True).dismiss()
        raise AssertionError("a non-terminal job cannot be dismissed")
    except cj.NotAllowed:
        pass


def t_regate_a_worker_is_counted_only_once_its_thread_started():
    """Re-gate LOW: _spawn counts the worker only after Thread.start() returned, inside the
    worker Condition (so the worker's own decrement cannot run first). A thread that fails to
    start is never counted, and wait() still answers. Structural (house static style): making
    Thread.start fail would need a stand-in the plan does not approve."""
    import ast
    import inspect
    import textwrap
    fn = ast.parse(textwrap.dedent(inspect.getsource(cj.Runner._spawn))).body[0]
    with_blocks = [n for n in ast.walk(fn) if isinstance(n, ast.With)]
    counted = [w for w in with_blocks if any(
        isinstance(b, ast.AugAssign) and getattr(b.target, "attr", "") == "_active"
        for b in w.body)]
    assert len(counted) == 1, "one counting site, inside `with self._workers`"
    body = counted[0].body
    start_at = next(i for i, b in enumerate(body) if ".start()" in ast.unparse(b))
    count_at = next(i for i, b in enumerate(body) if isinstance(b, ast.AugAssign))
    assert start_at < count_at, ast.unparse(counted[0])
    assert not [n for n in fn.body if isinstance(n, ast.AugAssign)], "no count outside it"


# ---- feature_model_profiles scope (user, 2026-11-22): a vision entry is verify-only ---------
def t_vision_files_present_verify_with_no_download():
    """A non-chat entry whose files are all on disk is Verified (checksum only: no download,
    no load) and ends `verified`; the job never asks LM Studio for a download."""
    s = Stage(role="vision")
    s.write()
    r = s.runner()
    r.start(CHAT_ID)
    job = finished(r)
    assert job["state"] == cj.VERIFIED and job["lm_status"] is None, job
    assert job["lmstudio_job_id"] is None, "no download request was made"


def t_vision_files_absent_is_refused_never_downloaded():
    """Install (a download) stays chat-only: a non-chat entry with a file missing fails as
    verify-only in `checking`, before any download request, and a .part reappearing during
    its verify never turns into a download."""
    s = Stage(role="vision")
    r = s.runner()
    r.start(CHAT_ID)
    job = finished(r)
    assert job["state"] == cj.FAILED and job["error"].startswith("verify only: "), job
    assert "only chat models are downloaded" in job["error"], job
    assert job["lmstudio_job_id"] is None and job["lm_status"] is None, job
    assert cj.step(cj.DOWNLOADING, "verify_only", "x")[0] == cj.FAILED


def t_vision_a_resumed_download_never_downloads():
    """Re-gate M1 (a): a persisted `downloading` job for a non-chat entry, resumed by a new
    daemon, fails as verify only before any download request."""
    s = Stage(role="vision")
    s.persist(state=cj.DOWNLOADING)
    r = s.runner()
    r.resume()
    job = finished(r)
    assert job["state"] == cj.FAILED and job["error"].startswith("verify only: "), job
    assert job["lmstudio_job_id"] is None and job["lm_status"] is None, job


def t_vision_a_part_back_during_verify_fails_with_its_cause():
    """Re-gate M1 (b) and L2: a .part that appears while a vision entry's file is hashed fails
    the job as verify only, naming that cause, instead of going to a download."""
    s = Stage(role="vision")
    s.write()

    class PartBack(CountingHasher):
        def __call__(self, path, on_chunk=None):
            with open(s.part, "wb") as f:
                f.write(b"x")
            return super().__call__(path, on_chunk)
    r = s.runner(hasher=PartBack())
    r.start(CHAT_ID)
    job = finished(r)
    assert job["state"] == cj.FAILED and job["error"].startswith("verify only: "), job
    assert "partial" in job["error"] or ".part" in job["error"], job
    assert job["lmstudio_job_id"] is None, job


def t47_the_job_is_never_read_as_none_while_the_file_is_being_saved():
    """Runner.job() answers a job on every read while another thread re-saves the job file
    in a loop (as the worker does at every step). On Windows a read that opens the file at
    the instant of the replace is refused (PermissionError); read as "no job", it made
    tests/test_catalog_api.py ec15 fail on the hosted runner (`runner.job()` was None between
    two reads). Real file, real Runner, real saves; the reads go through
    hostfiles.read_replaced."""
    s = Stage()
    s.persist(state=cj.DOWNLOADING)
    r = s.runner()
    stop = threading.Event()
    saved = []

    def saver():
        n = 0
        while not stop.is_set():
            n += 1
            r._save(dict(r.job(), bytes_done=n))
            saved.append(n)
    t = threading.Thread(target=saver, daemon=True)
    t.start()
    try:
        until(lambda: saved)
        for _ in range(4000):
            job = r.job()
            assert job is not None and job["state"] == cj.DOWNLOADING, job
    finally:
        stop.set()
        t.join(10)
    assert len(saved) > 10, "the saving thread hardly ran"


TESTS = [t47_the_job_is_never_read_as_none_while_the_file_is_being_saved,
         t11_step_follows_every_arrow_of_the_state_machine,
         t12_verify_on_real_temp_files, t13_an_unchanged_file_is_not_read_twice,
         t14_disk_need_bytes_cases, ec03_a_short_disk_is_refused_before_any_download_request,
         t15_one_slot, t15_start_takes_over_an_orphaned_job_instead_of_overwriting_it,
         t15_dismiss_never_writes_idle_over_a_started_job,
         t15_an_unwritable_state_dir_is_named_not_busy,
         t16_resume_each_persisted_state, t17_the_gate_port_probes_the_jobs_url,
         ec13_a_job_that_finished_with_no_page_open_shows_until_dismissed,
         t30_two_runners_one_hashes, ec07_a_cache_hit_skips_download_and_hashing,
         ec27_a_symlinked_pinned_file_is_hashed_through_the_link,
         ec11_a_downloads_folder_with_spaces,
         ec21_a_models_folder_that_does_not_exist_yet_never_raises,
         ec21_a_worker_exception_fails_internal_and_can_be_dismissed,
         ec31_a_wrong_size_final_file_fails_and_is_kept,
         ec_part_alone_is_not_downloaded_with_install_continuing_it,
         t_verify_a_part_reappearing_goes_back_to_downloading,
         t44_failed_while_bytes_move_keeps_watching,
         t44_only_a_full_steady_final_file_with_no_part_verifies,
         t44_already_downloaded_or_completed_with_a_part_keeps_watching,
         t44_a_truncated_final_file_is_wrong_size,
         t44_no_movement_for_15_minutes_stalls_whatever_the_status,
         t44_lm_studio_unreachable_for_10_minutes_is_down,
         t44_already_downloaded_with_nothing_on_disk_for_15_minutes_is_missing,
         t44_no_verdict_follows_from_the_status_word_alone,
         t16_windows_start_at_resume_and_restart_after_a_gap,
         t46_on_verified_refreshes_the_last_checklist_and_the_summary_file,
         a_request_to_a_closed_loopback_port_is_refused_at_once,
         t28_catalog_jobs_imports_on_system_python,
         tm1_download_progress_completion_verify_verified,
         tm1_already_downloaded_with_the_file_present_skips_to_verify,
         tm1_ec05_a_restart_mid_download_reposts_and_reattaches,
         tm1_ec26_start_during_the_boot_window_resumes_with_one_post,
         tm1_ec29_a_failed_answer_is_never_terminal_on_its_own,
         tm1_an_unknown_job_id_keeps_judging_by_the_files,
         tm1_ec02_a_hash_mismatch_after_download_keeps_the_file,
         rtm_01_the_install_job_names_the_projector_lm_studio_placed,
         tm1_ec04_lm_studio_down_mid_download_holds_then_interrupts,
         tm1_t16_an_hours_old_persisted_progress_does_not_interrupt_at_once,
         tm1_malformed_download_answer_interrupts_the_request,
         t_stop_outside_downloading_is_refused,
         t_regate_a_worker_is_counted_only_once_its_thread_started,
         t_vision_files_present_verify_with_no_download,
         t_vision_files_absent_is_refused_never_downloaded,
         t_vision_a_resumed_download_never_downloads,
         t_vision_a_part_back_during_verify_fails_with_its_cause]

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
        shutil.rmtree(_TMP, ignore_errors=True)
    print(f"{len(TESTS) - failed}/{len(TESTS)} passed")
    sys.exit(1 if failed else 0)
