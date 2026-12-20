#!/usr/bin/env python3
"""feature_shared_lmstudio_keeper Phase 4: bench sessions on a shared LM Studio (M5), on the REAL
server.py ports.

Why this exists: on a host whose LM Studio another system owns and shares (an embedding model it
loads, containers and LM Link peers calling the chat model), a bench session used to refuse
because of the foreign instance (EC-C16), and if it had run it would have unloaded what it did
not own on restore. It must swap only IgorLM's own instance, leave the foreign ones, refuse
while another keeper unit could re-pin the chat model, refuse when X will not fit beside what
stays, and tell the user what the other callers will see.

Pinned:
  * TM-K8 (FR-K10, FR-K17; RTM-02 of bug_free_until_needed_unloads_shared_chat): a shared-role
    session's ports: prepare's snapshot marks the embed row foreign, unload_chat keeps the chat
    model (other callers use it: no `lms unload`), restore unloads only X (not the embed row,
    not a foreign newcomer, not the chat model another system loaded meanwhile, which it names
    as kept), the after-snapshot verifies and the newcomer and the kept chat are contention
    notes,
  * TM-K11 (FR-K19): bench begin refuses while a conflicting unit is active (the precheck the
    route's begin asks), and an own host without the table runs no systemctl for it; with
    [lmstudio.lease] (Phase 8, FR-K26) a partner whose handshake is live (real lease and ack
    files) does not refuse, while FR-K32 still refuses the protected chat without a window,
  * FR-K18 wiring: _engine_models() reads a real process's /proc cmdline for its --model path;
    the shared role's begin facts carry the role and (without nvidia-smi) no room reading,
  * room check wiring (user decision 2026-11-26): the shared role's begin facts carry X's
    measured need from the newest bench run stored in this suite's own state dir; an own host's
    facts carry none,
  * bug_bench_host_ram_and_dead_session FR-8/FR-10 wiring: begin's host facts read only a
    /proc-shaped tree and the run store (NFR-5), the freed RSS is the chat engine's, and the
    requested entry's own loaded engine is credited (M1),
  * FR-K20 wiring: the others port (shared role only) with LM Studio's JIT setting,
  * L1 wiring: the job runner's lms_gate port is the shared role's strict gate,
  * RT-K5 / NFR-K6: an own host without the [lmstudio] table snapshots without a foreign
    mark, unloads every new local instance on restore and gets no notice, as in 0.9.7.

HERMETIC: the staging is test_lmstudio_owner.py's (imported first: env before server's import):
IGORLM_LMS and IGORLM_NVIDIA_SMI name missing binaries, IGORLM_LMSTUDIO /
IGORLM_BALANCER / IGORLM_VISION_PORT closed localhost ports, IGORLM_BACKENDS a temp file,
a temp LM Studio home, and each host() block a temp state dir (server.LEDGER_DIR). Before any
of that, this file points HOME and the XDG dirs at a throwaway directory of its own: the session
ports hash IgorLM's state files and put the K/V pin backup files back (briefing_log.state_dir),
so they must never be the user's. No real `lms`, systemctl, nvidia-smi, LM Studio or service is
touched.

MOCKING (RULE 5), APPROVED by the user 2026-11-25 (OD-K11, TM-K1..TM-K11):
  * TM-K8: tests/catalog_fakes.FakeLms (the catalog plan's approved TM-2) as server.LMS_BIN
    answering `lms ps` per call, and the server._url_ok stub ("LM Studio's API answers"); the
    session ports are the real server functions (no ports fake was needed). Its update by
    bug_free_until_needed_unloads_shared_chat (RTM-02: the chat model kept) uses the same doubles
    for the same purpose, APPROVED by the user 2026-11-30.
  * TM-K11: TM-K1's approved server._launcher_cmd recorder answering `systemctl is-active`.
  The same approved doubles serve their approved purposes in the wiring tests (the _url_ok stub
  for "the API answers / does not"; server._detected_owner stubbed to "no foreign unit" on own
  hosts, as test_lmstudio_owner.py's RT-K2 does). The /proc test reads a real child process.

Run: HOME=$(mktemp -d) .venv/bin/python tests/test_bench_shared.py (from the repo root)
"""
import contextlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time

# HOME first (gate H1): every path below server's import resolves under this throwaway home.
_RUNNER_HOME = os.path.expanduser("~")
_HOME = tempfile.mkdtemp(prefix="igorlm-bench-shared-home-")
os.environ["HOME"] = _HOME
if "USERPROFILE" in os.environ:              # Windows: `~` reads this one, not HOME
    os.environ["USERPROFILE"] = _HOME
for _var, _rel in (("XDG_STATE_HOME", ".local/state"), ("XDG_CONFIG_HOME", ".config"),
                   ("XDG_DATA_HOME", ".local/share"), ("XDG_CACHE_HOME", ".cache")):
    os.environ[_var] = os.path.join(_HOME, _rel)
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))
import test_lmstudio_owner as ot  # noqa: E402  the staging (env before server's import)
from catalog_fakes import fake_lms  # noqa: E402  TM-2 of the catalog plan (approved)
from igorlm import bench_host as bh  # noqa: E402
from igorlm import bench_probe  # noqa: E402
from igorlm import bench_run  # noqa: E402
from igorlm import briefing_log  # noqa: E402
from igorlm import bench_session as bs  # noqa: E402
from igorlm import catalog  # noqa: E402
from igorlm import lmstudio_settings  # noqa: E402
from igorlm import server  # noqa: E402
from igorlm.hostos import procs as hostprocs  # noqa: E402

stubbed = ot.stubbed
CHAT = "owner-test-chat"                     # test_lmstudio_owner's [engine.local] model
ENTRY = "qwen3.6-35b-a3b-ud-iq3xxs-172k"     # the catalog's approved chat entry (all pins)
X = "box-entry-x"
EMBED = "srv-other-embed"
PIN_TIMER = "user:lmstudio-model-pin.timer"


def row(ident, ctx=8192, kind="llm", device=None):
    return {"type": kind, "identifier": ident, "modelKey": ident, "path": f"pub/{ident}.gguf",
            "deviceIdentifier": device, "status": "idle", "contextLength": ctx, "parallel": 1}


def _facts(ps, shared):
    """bench_session.Facts as _bench_facts gathers them, for the catalog entry X (its files
    are not on this machine, so the precheck itself would stop at Verify: the session ports
    after the precheck are what TM-K8 drives)."""
    return bs.Facts(entry=catalog.entry(ENTRY), identifier=X, ps_rows=ps, chat=CHAT,
                    chat_load=(8192, 1), vision_ids=(), hold=None, files_why="",
                    vram=(catalog.FITS, ""), entry_id=ENTRY, shared=shared)


def _session(ps, shared):
    state, why = server._bench_session_state(_facts(ps, shared), "job-k8")
    assert state is not None, why
    return {"entry": ENTRY, "identifier": X, **state}


# ---- TM-K8: the session's ports in the shared role (FakeLms + _url_ok stub, approved) ----------
def tm_k8_a_shared_session_swaps_only_its_own_instances():
    """RTM-02 (bug_free_until_needed_unloads_shared_chat, OD-2/OD-3/OD-5): the chat model is
    never unloaded on a shared host, so a session begins only with it not loaded. unload_chat
    answers that a loaded chat was kept (no `lms unload`). When another system loads the chat
    during the session, restore unloads X only and names the chat as kept, and verification
    reports it as a contention note, never a failed restore."""
    before = [row(EMBED, ctx=2048, kind="embedding"), row(CHAT, device="peer1")]
    during = [row(X), row(EMBED, ctx=2048, kind="embedding"), row("someone-else"),
              row(CHAT, ctx=4096)]
    after = [row(EMBED, ctx=2048, kind="embedding"), row("someone-else"), row(CHAT, ctx=4096)]
    with ot.host(ot.SYSTEM_OWNER, alive=True) as _h, \
            fake_lms({"ps": [before, during, after]}) as fake, \
            stubbed(LMS_BIN=fake.exe, _url_ok=lambda url, timeout=3: True):
        session = _session(server._lms_rows("ps"), shared=True)
        assert session["before"]["foreign"] == [EMBED], session["before"]
        assert session["chat"] is None, session
        ok, said = server._bench_unload_chat(dict(session, chat=CHAT))
        assert ok is False and f"kept {CHAT} loaded" in said, said
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            ok, detail = server._bench_restore(session)
        assert ok, detail
        assert f"unloaded {X}" in detail and f"kept {CHAT} loaded" in detail, detail
        # Phase 6 (coordinator L-iv): the restore journals the kept line, never an unload line
        assert f"igorlm: kept {CHAT} loaded (protected): " in err.getvalue(), err.getvalue()
        assert "unload" not in err.getvalue(), err.getvalue()
        assert server._bench_diffs(session) == [], "neither the kept chat nor the foreign " \
            "newcomer is a restore failure"
        assert server._bench_contention(session) == [
            f"contended: instance {CHAT} was not loaded before",
            "contended: instance someone-else was not loaded before"], \
            server._bench_contention(session)
        unloads = [a for a in fake.argv() if a[:1] == ["unload"]]
    assert unloads == [["unload", X]], unloads


def rt_k5_an_own_host_session_restores_as_before():
    before = [row(CHAT)]
    during = [row(X), row("hand-loaded")]
    after = [row(CHAT)]
    with ot.host(None, alive=True) as _h, fake_lms({"ps": [before, during, after]}) as fake, \
            stubbed(LMS_BIN=fake.exe, _url_ok=lambda url, timeout=3: True,
                    _detected_owner=lambda: None):
        session = _session(server._lms_rows("ps"), shared=False)
        assert "foreign" not in session["before"], session["before"]
        assert server._bench_others() is None, "no notice on an own host"
        assert server._bench_restore(session)[0]
        assert server._bench_diffs(session) == [] and server._bench_contention(session) == []
        unloads = [a for a in fake.argv() if a[:1] == ["unload"]]
    assert unloads == [["unload", X], ["unload", "hand-loaded"]], "every new local instance"


# ---- TM-K11: a conflicting unit refuses begin (TM-K1's launcher recorder, approved) -----------
def tm_k11_an_active_conflicting_unit_refuses_begin():
    table = f'{ot.SYSTEM_OWNER}\nconflicting_units = ["{PIN_TIMER}"]'
    for state, refused in (("active\n", True), ("inactive\n", False)):
        rec = ot.Recorder(lambda argv, s=state: (0, s) if "is-active" in argv else (0, ""))
        with ot.host(table, alive=True) as _h, fake_lms({"ps": [[row(CHAT)]]}) as fake, \
                stubbed(LMS_BIN=fake.exe, _url_ok=lambda url, timeout=3: True,
                        _launcher_cmd=rec._launch):
            facts = server._bench_facts(ENTRY, server._lms_rows)
            verdict, _ident = server._bench_precheck(ENTRY)
        assert ["systemctl", "--user", "is-active", "lmstudio-model-pin.timer"] in rec.launcher
        if refused:
            assert facts.conflicting == PIN_TIMER, facts.conflicting
            assert verdict.kind == bs.REFUSE and "lmstudio-model-pin.timer is active" in \
                verdict.reason, verdict
        else:
            assert facts.conflicting is None and "is active" not in verdict.reason, verdict
    rec = ot.Recorder(lambda argv: (0, "active\n"))
    with ot.host(None, alive=True) as _h, fake_lms({"ps": [[row(CHAT)]]}) as fake, \
            stubbed(LMS_BIN=fake.exe, _url_ok=lambda url, timeout=3: True,
                    _launcher_cmd=rec._launch, _detected_owner=lambda: None):
        facts = server._bench_facts(ENTRY, server._lms_rows)
    assert facts.conflicting is None and not facts.shared and facts.room is None, facts
    assert rec.launcher == [], f"an own host without the table asks no unit: {rec.launcher}"


# ---- feature_shared_lmstudio_keeper Phase 8: FR-K19 asks the one handshake predicate ---------
def tm_k11_a_deferring_partner_lets_begin_through_but_protection_still_refuses():
    """FR-K26/FR-K19 (Decision 1): with [lmstudio.lease], an active partner whose handshake is
    live (a real lease file with its claim and a real ack naming it) is not conflicting, so
    FR-K19 no longer refuses; FR-K32 (Phase 6) still needs a maintenance window for the
    protected chat model. Without a live handshake the partner refuses, naming why. The
    doubles are TM-K11's approved launcher recorder and TM-K8's FakeLms and _url_ok stub."""
    from igorlm import keeper as kp
    from igorlm import keeper_lease as kl
    rec = ot.Recorder(lambda argv: (0, "active\n") if "is-active" in argv else (0, ""))
    with tempfile.TemporaryDirectory() as tmp:
        ack, lease = os.path.join(tmp, "ack.json"), os.path.join(tmp, "lease.json")
        # json.dumps writes a path as a TOML string too (a Windows path's "\" escaped)
        table = (f'{ot.SYSTEM_OWNER}\nconflicting_units = ["{PIN_TIMER}"]\n\n'
                 f'[lmstudio.lease]\nack_file = {json.dumps(ack)}\npartners = ["{PIN_TIMER}"]\n'
                 f'file = {json.dumps(lease)}\n')
        with ot.host(table, alive=True) as _h, fake_lms({"ps": [[row(CHAT)]]}) as fake, \
                stubbed(LMS_BIN=fake.exe, _url_ok=lambda url, timeout=3: True,
                        _launcher_cmd=rec._launch):
            cfg = server._owner.read_config().lease
            assert cfg is not None, "staging: the lease table parses"
            now = time.time()
            kl.Writer(cfg, lease, [].append).at(kp.LEASE_START, {"first_by": now + 60}, None,
                                                now)
            with open(lease) as f:
                claim = json.load(f)["claim"]
            facts = server._bench_facts(ENTRY, server._lms_rows)
            assert facts.conflicting == PIN_TIMER, "no ack yet: the partner refuses (FR-K19)"
            with open(ack, "w") as f:
                json.dump({"schema": 1, "kind": kl.ACK_KIND, "written_at": now, "claim": claim,
                           "seq": 1, "deferring": True, "reason": ""}, f)
            facts = server._bench_facts(ENTRY, server._lms_rows)
            assert facts.conflicting is None, "a live handshake: FR-K19 does not refuse"
            verdict = bs.refusal(facts._replace(files_why="", vram=(catalog.FITS, "")))
            assert verdict.kind == bs.REFUSE and "maintenance window" in verdict.reason, \
                verdict
            assert CHAT in verdict.reason, verdict
        assert ot.forbidden(rec) == []


# ---- FR-K18 / FR-K20 / L1 wiring --------------------------------------------------------------
def t_k26_engine_models_read_a_real_process_cmdline():
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)", "--model",
                              "/models/pub/x.gguf"])
    try:
        deadline = time.time() + 10
        while time.time() < deadline:            # the cmdline is set once the exec happened
            if "--model" in (hostprocs.cmdline(child.pid) or ()):
                break
            time.sleep(0.02)
        reading = bench_probe.ComputeApps((
            bench_probe.GpuProcess(child.pid, "/opt/lm/backends/llama.cpp-x/llama-server", 900),
            bench_probe.GpuProcess(child.pid + 10_000_000, "/opt/lm/llama-server", 10),
            bench_probe.GpuProcess(1, "/home/u/.lmstudio/.internal/utils/node", 300)), 0)
        models = server._engine_models(reading)
    finally:
        child.kill()
        child.wait(10)
    assert models == {child.pid: "/models/pub/x.gguf"}, models


def t_shared_begin_facts_carry_the_role():
    with ot.host(ot.SYSTEM_OWNER, alive=True) as _h, \
            fake_lms({"ps": [[row(CHAT), row(EMBED, kind="embedding")]]}) as fake, \
            stubbed(LMS_BIN=fake.exe, _url_ok=lambda url, timeout=3: True):
        facts = server._bench_facts(ENTRY, server._lms_rows)
    assert facts.shared is True and facts.conflicting is None, facts
    assert facts.room is None, "no nvidia-smi here: no reading, no room refusal"


def t_room_the_shared_facts_carry_the_measured_need():
    """The newest stored run of the entry with a measured footprint (the bench CLI's RunStore
    over briefing_log.state_dir(), this suite's throwaway home) sizes X in the shared role."""
    pin = catalog.entry(ENTRY)["files"][0]
    rid = "20261125T101500Z-1a2b3c"
    store = bench_run.RunStore(briefing_log.state_dir())
    store.save({"run_id": rid, "model": {"entry_id": ENTRY, "file": pin["path"].rsplit("/", 1)[-1],
                                         "sha256": pin["sha256"]},
                "profile": {"id": f"{ENTRY}/nvidia-16gb", "status": "approved"},
                "sampler": {"footprint": {"footprint_peak_mib": 14806, "resumed": False}}})
    try:
        with ot.host(ot.SYSTEM_OWNER, alive=True) as _h, \
                fake_lms({"ps": [[row(CHAT), row(EMBED, kind="embedding")]]}) as fake, \
                stubbed(LMS_BIN=fake.exe, _url_ok=lambda url, timeout=3: True):
            shared = server._bench_facts(ENTRY, server._lms_rows)
        with ot.host(None, alive=True) as _h, fake_lms({"ps": [[row(CHAT)]]}) as fake, \
                stubbed(LMS_BIN=fake.exe, _url_ok=lambda url, timeout=3: True,
                        _detected_owner=lambda: None):
            own = server._bench_facts(ENTRY, server._lms_rows)
    finally:
        shutil.rmtree(store.base, ignore_errors=True)
    assert shared.need == bs.Need(14806, rid), shared.need
    assert own.need is None, f"own role: no room check, no need read: {own.need}"


def t_host_facts_read_only_proc_and_the_run_store():
    """bug_bench_host_ram_and_dead_session FR-8/FR-10 wiring (NFR-5): begin's host facts come
    from a /proc-shaped tree (meminfo, pressure/memory, the leaving chat engine's VmRSS matched
    by its --model path) and the run store; no `lms` port is even passed. Without a valid
    measured run the need is the estimate; with one, its engine RSS. An unknown entry has none."""
    entry = catalog.entry(ENTRY)
    proc = tempfile.mkdtemp(prefix="igorlm-bench-shared-proc-")
    pin = entry["files"][0]
    rid = "20261127T101500Z-4a5b6c"
    store = bench_run.RunStore(briefing_log.state_dir())
    try:
        texts = {"meminfo": "MemTotal: 63928320 kB\nMemAvailable: 16896000 kB\n",
                 os.path.join("pressure", "memory"): "some avg10=0.00 avg60=1.50 total=1\n",
                 os.path.join("4186707", "cmdline"):
                     f"/x/llama-server\0--model\0/home/u/.lmstudio/models/pub/{CHAT}.gguf\0",
                 os.path.join("4186707", "status"): "VmRSS:\t6144000 kB\n",
                 os.path.join("4186708", "cmdline"): "/x/llama-server\0--model\0/m/other.gguf\0",
                 os.path.join("4186708", "status"): "VmRSS:\t1024000 kB\n"}
        for rel, text in texts.items():
            os.makedirs(os.path.dirname(os.path.join(proc, rel)), exist_ok=True)
            with open(os.path.join(proc, rel), "w") as f:
                f.write(text)
        got = server._bench_host_facts(entry, [row(CHAT)], CHAT, True, proc=proc)
        assert got["meminfo"] == texts["meminfo"] and "avg60=1.50" in got["psi"], got
        assert got["freed_mib"] == 6000, "only the chat instance's engine is freed"
        assert got["host_need"] == bh.estimate_need(entry) and got["host_check"] is True, got
        assert server._bench_host_facts(entry, [], CHAT, True, proc=proc)["freed_mib"] == 0
        assert server._bench_host_facts(None, [row(CHAT)], CHAT, True, proc=proc) == {}
        assert got["loaded_mib"] == 0, "X is not loaded: nothing held"
        held = server._bench_host_facts(entry, [row(CHAT)], "", True, proc=proc,
                                        identifier=CHAT)
        assert held["loaded_mib"] == 6000 and held["freed_mib"] == 0, \
            "M1: the requested entry's own loaded engine is credited (no chat to unload)"
        twin = os.path.join(proc, "4186709")
        os.makedirs(twin)
        with open(os.path.join(twin, "cmdline"), "w") as f:
            f.write(f"/x/llama-server\0--model\0/home/u/.lmstudio/models/pub/{CHAT}.gguf\0")
        with open(os.path.join(twin, "status"), "w") as f:
            f.write("VmRSS:\t1024000 kB\n")
        twins = server._bench_host_facts(entry, [row(CHAT)], CHAT, True, proc=proc,
                                         identifier=CHAT)
        assert twins["loaded_mib"] == 6000 and twins["freed_mib"] == 6000, \
            "gate M1-1: a second engine on the same file is not this instance's: the largest counts"
        off = server._bench_host_facts(entry, [row(CHAT)], CHAT, False, proc=proc)
        assert off["host_check"] is False
        store.save({"run_id": rid, "model": {"entry_id": ENTRY, "sha256": pin["sha256"],
                                             "file": pin["path"].rsplit("/", 1)[-1]},
                    "profile": {"id": f"{ENTRY}/nvidia-16gb", "status": "approved"},
                    "sampler": {"footprint": {"footprint_peak_mib": 14806, "resumed": False},
                                "host": {"engine_rss_peak_mib": 10612,
                                         "vision_rss_peak_mib": 4100}}})
        got = server._bench_host_facts(entry, [row(CHAT)], CHAT, True, proc=proc)
        assert got["host_need"].run_id == rid and got["host_need"].mib == 10612 + 4100 + 1536
    finally:
        shutil.rmtree(proc, ignore_errors=True)
        shutil.rmtree(store.base, ignore_errors=True)


def _proc_tree(texts):
    """A /proc-shaped fixture tree from {relative path: text}; the caller removes it."""
    proc = tempfile.mkdtemp(prefix="igorlm-bench-shared-proc-")
    for rel, text in texts.items():
        os.makedirs(os.path.dirname(os.path.join(proc, rel)), exist_ok=True)
        with open(os.path.join(proc, rel), "w") as f:
            f.write(text)
    return proc


def t_rt_h2_the_instance_row_helper_is_named_for_what_it_returns():
    """RT-H2 (bug_cli_help_keeper_tick_lows L4, FR-14): the helper returns an instance's
    [Leaving] row, the leaving chat's or X's own: it is _bench_instance_rows, and the old name
    is gone. Its behaviour is the old one."""
    assert hasattr(server, "_bench_instance_rows") and not hasattr(server, "_bench_leaving")
    got = server._bench_instance_rows([row(CHAT), row(EMBED, kind="embedding")], CHAT)
    assert got == [bs.Leaving(CHAT, f"pub/{CHAT}.gguf", None)], got
    assert server._bench_instance_rows([row(EMBED)], CHAT) == []
    assert server._bench_instance_rows(None, CHAT) == []


def t_rt_h4_the_engine_mib_is_pure_over_one_engine_mapping():
    """RT-H4 (L7, FR-16): _bench_engine_mib takes the engine_processes mapping (read once per
    begin by _bench_host_facts), not a /proc root; over it the largest engine on the instance's
    file counts (gate M1-1), and an instance not listed counts 0. With chat == identifier the
    one mapping gives freed == loaded."""
    import inspect
    params = inspect.signature(server._bench_engine_mib).parameters
    assert list(params) == ["ps", "identifier", "engines"], list(params)
    engines = {10: (f"/home/u/.lmstudio/models/pub/{CHAT}.gguf", 6000),
               11: (f"/home/u/.lmstudio/models/pub/{CHAT}.gguf", 1000),
               12: ("/m/other.gguf", 9000), 13: (None, 7000)}
    assert server._bench_engine_mib([row(CHAT)], CHAT, engines) == 6000
    assert server._bench_engine_mib([], CHAT, engines) == 0, "not loaded here"
    assert server._bench_engine_mib([row(CHAT)], CHAT, {}) == 0, "no engine read"
    proc = _proc_tree({
        os.path.join("4186707", "cmdline"):
            f"/x/llama-server\0--model\0/home/u/.lmstudio/models/pub/{CHAT}.gguf\0",
        os.path.join("4186707", "status"): "VmRSS:\t6144000 kB\n",
        "meminfo": "MemTotal: 63928320 kB\nMemAvailable: 16896000 kB\n"})
    try:
        both = server._bench_host_facts(catalog.entry(ENTRY), [row(CHAT)], CHAT, True,
                                        proc=proc, identifier=CHAT)
    finally:
        shutil.rmtree(proc, ignore_errors=True)
    assert both["freed_mib"] == both["loaded_mib"] == 6000, both


def t_rt_h3_the_credited_no_swap_path_end_to_end():
    """RT-H3 (L5, FR-15): X already loaded at its pins on a swapless host, its engine holding
    RssAnon 6000 MiB in a fixture /proc: _bench_host_facts -> bench_session.Facts ->
    bench_session.refusal credits the 6000 MiB (NO_SWAP) when the room left is exactly the
    reserve, and 1 MiB tighter refuses with the "already held by the loaded model" clause. The
    `lms ps` rows are data; only the fixture tree and the run store are read."""
    entry = catalog.entry(ENTRY)
    pins = entry["load"]
    x_row = row(X, ctx=pins["context_length"])
    x_row["parallel"] = pins["parallel"]
    total, held, reserve = 62430, 6000, bh.reserve_mib(62430)
    proc_texts = {
        os.path.join("4186707", "cmdline"):
            f"/x/llama-server\0--model\0/home/u/.lmstudio/models/pub/{X}.gguf\0",
        os.path.join("4186707", "status"):
            f"VmRSS:\t{9000 * 1024} kB\nRssAnon:\t{held * 1024} kB\nRssShmem:\t0 kB\n",
        os.path.join("pressure", "memory"): "some avg10=0.00 avg60=0.00 total=1\n"}

    def verdict(available):
        texts = dict(proc_texts, meminfo=(f"MemTotal: {total * 1024} kB\n"
                                          f"MemAvailable: {available * 1024} kB\n"))
        proc = _proc_tree(texts)
        try:
            host = server._bench_host_facts(entry, [x_row], "", True, proc=proc,
                                            identifier=X)
        finally:
            shutil.rmtree(proc, ignore_errors=True)
        facts = bs.Facts(entry=entry, identifier=X, ps_rows=[x_row], chat="",
                         chat_load=(None, None), vision_ids=(), hold=None, files_why="",
                         vram=(catalog.FITS, ""), entry_id=ENTRY, **host)
        return host, bs.refusal(facts)

    need = bh.estimate_need(entry).mib
    host, fits = verdict(need + reserve - held)
    assert host["loaded_mib"] == held and host["freed_mib"] == 0, host
    assert host["host_need"].mib == need, "no stored run: the estimate"
    assert fits.kind == bs.NO_SWAP, f"left == reserve fits, crediting {held} MiB: {fits}"
    _host, tight = verdict(need + reserve - held - 1)
    assert tight.kind == bs.REFUSE, tight
    assert (f"+ {held} MiB already held by the loaded model - {need} MiB leaves "
            f"{reserve - 1} MiB, under the {reserve} MiB reserve") in tight.reason, tight.reason


def t_k28_the_others_port_reads_the_role_and_jit():
    with ot.host(ot.SYSTEM_OWNER) as (inst, _pid):
        assert server._bench_others() == {"chat": CHAT, "jit": None}, server._bench_others()
        path = os.path.join(inst["cwd"], lmstudio_settings.SERVER_CONFIG)
        with open(path, "w") as f:
            f.write('{"justInTimeModelLoading": false}\n')
        assert server._bench_others() == {"chat": CHAT, "jit": False}


def t_l1_the_job_runner_gate_is_the_strict_gate():
    with ot.host(ot.SYSTEM_OWNER) as _h:
        with stubbed(_url_ok=lambda url, timeout=3: False):
            assert server._lmstudio_job_ports().lms_gate() == server.LMS_SHARED_GATE_MSG
        with stubbed(_url_ok=lambda url, timeout=3: True):
            assert server._lmstudio_job_ports().lms_gate() is None
    with ot.host(None) as _h, stubbed(_url_ok=lambda url, timeout=3: False,
                                      _detected_owner=lambda: None):
        assert server._lmstudio_job_ports().lms_gate() is None, "own role: as before"


def t_the_suite_never_uses_the_real_home():
    """Gate H1: the session ports' files (state dir, K/V pin backups) are under this suite's
    throwaway home, whatever HOME the runner had."""
    from igorlm import briefing_log
    assert briefing_log.state_dir().startswith(_HOME + os.sep), briefing_log.state_dir()
    files, writes = server._bench_files(catalog.entry(ENTRY), X)
    real = [p for p in [*files.values(), *writes]
            if p.startswith(_RUNNER_HOME + os.sep) and not p.startswith(_HOME + os.sep)]
    assert not real, f"paths under the runner's own home: {real}"


TESTS = [t_the_suite_never_uses_the_real_home,
         tm_k8_a_shared_session_swaps_only_its_own_instances,
         rt_k5_an_own_host_session_restores_as_before,
         tm_k11_an_active_conflicting_unit_refuses_begin,
         tm_k11_a_deferring_partner_lets_begin_through_but_protection_still_refuses,
         t_k26_engine_models_read_a_real_process_cmdline,
         t_shared_begin_facts_carry_the_role,
         t_room_the_shared_facts_carry_the_measured_need,
         t_host_facts_read_only_proc_and_the_run_store,
         t_rt_h2_the_instance_row_helper_is_named_for_what_it_returns,
         t_rt_h4_the_engine_mib_is_pure_over_one_engine_mapping,
         t_rt_h3_the_credited_no_swap_path_end_to_end,
         t_k28_the_others_port_reads_the_role_and_jit,
         t_l1_the_job_runner_gate_is_the_strict_gate]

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
    shutil.rmtree(_HOME, ignore_errors=True)
    sys.exit(1 if failed else 0)
