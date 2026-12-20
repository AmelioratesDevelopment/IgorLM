#!/usr/bin/env python3
"""Tests for igorlm/bench_session.py, the daemon bench session's pure half and its gate
(feature_igorlm_bench, Model comparison track, Phase C2: T-C7, T-C8, T-C9's scan, T-C10,
T-C11; EC-C6, EC-C7, EC-C15, EC-C16).

  T-C7   snapshot() over real temp files and `lms ps` row data, diff_live() and to_unload()
  T-C8   refusal() for each FR-C14 case, an unpinned candidate, and X already loaded (no swap)
  T-C9   the source scan: no `load`/`unload` argv outside the daemon's one loader (NFR-C4,
         NFR-C5); the server's session load goes through _catalog_load_spec
  T-C10  active() over real hold files in a temp state dir, the gate text and the doctor line
  T-C11  in a subprocess with a throwaway HOME, XDG dirs, a dead session bus, an empty PATH and
         a closed balancer port, a bench hold makes server.locate() answer FR-C15's error, write
         no ok ledger row and never try the closed port
  save_files()/put_back() over real temp files (FR-C12 step 2)

feature_shared_lmstudio_keeper Phase 4 (bench sessions on a shared LM Studio, M5):
  T-K24  refusal() in the shared role leaves a foreign (embed) instance alone: SWAP; the own
         role still refuses it (EC-C16, RT-K5)
  T-K25  snapshot(owned=) marks the foreign instances; diff_live() ignores them and
         contention() names a changed foreign set ("contended"), never a failed restore;
         to_unload(owned=) never names a foreign instance
  T-K26  vram_room() measured (the leaving chat engine matched by its --model path) and
         estimated (no attribution: only the chat's file size counted as freed), the refusal
         naming the numbers; EC-K6's card, embed and desktop
  T-K27  the conflicting-unit refusal row (lmstudio_owner.first_active's answer as a fact)
  T-K28  the other-callers notice (lmstudio_jobs.others_text), each JIT state
  RT-K5  the own role without the new facts decides, snapshots and unloads as before
  T-K41  (feature_shared_lmstudio_keeper FR-K32) a protected identifier needs a maintenance
         window covering [now, now + max_s]; pure facts, no double (begin's size reaches the
         rule through a plain precheck returning the real refusal() verdict, a port)
  RT-03  (bug_free_until_needed_unloads_shared_chat, OD-2) the shared role refuses a swap that
         would unload the chat model (loaded at begin, or X is its identifier); X already
         loaded at its pins is still no swap; the own role is unchanged

User decision 2026-11-26 (room check, feature_shared_lmstudio_keeper):
  T-R1   measured_need(): the newest run of the entry at its approved settings (never a
         "custom" or profile-less one) with a measured, unresumed footprint peak sizes X; a
         run of the entry's own file (sha256) wins over an unhashed one; a run of another
         file or entry, resumed, unmeasured or with a damaged sha256 is never used; else the
         declared requires.min_vram_mib; the runs are read lazily (stops at the first own-file run)
  T-R2   room_problem() and room_note() name the number used and its source (the bench run
         id, or "declared minimum"); the motivating host (room 14,964 MiB, 172K entry
         declared 16,000, measured 14,806)
  T-R3   refusal() in the shared role sizes X by Facts.need; a SWAP carries the room note;
         begin_notice()/begin_text() put the note before the other-callers notice; the own
         role: no note

bug_bench_host_ram_and_dead_session Phase 2 (begin's host-memory row, FR-8, FR-10):
  RT-10  this incident's host (MemAvailable 16,500 MiB, SwapFree 0, need 14,700) refuses begin
         in both roles, naming the numbers
  RT-11  the own role counts the chat engine it frees (6,000 MiB); the shared role with
         nothing leaving refuses
  RT-12  PSI some avg60 25.00 refuses
  EC-8   an entry already loaded (no swap) is still checked, credited its own resident
         memory (the user's M1 decision)
  OD-6   host_check False skips the row and the note says so; the session spec carries it
  RT-14  host_need(): the newest valid measured run (engine RSS + vision + allowance), else
         the estimate
  (RTM-02, the begin through TM-C1's Runner, is in tests/test_lmstudio_jobs.py beside TM-C1's
  helpers.)

MOCKING: none. Rows and facts are plain data; files are real temp files; the T-C11 server is
the real one in a child process with nothing live reachable. T-R3's Service gets a plain
precheck function returning the real refusal() verdict (a port, not a double) and no runner
(a refused begin never reaches it).

Run: .venv/bin/python tests/test_bench_session.py (from the repo root)
"""
import ast
import copy
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench_fixture as fx  # noqa: E402
from igorlm.hostos import files as hostfiles  # noqa: E402
from igorlm import bench_host as bh  # noqa: E402
from igorlm import catalog  # noqa: E402
from igorlm import lmstudio_jobs as lj  # noqa: E402
try:
    from igorlm import bench_session as bs  # noqa: E402
except ImportError as _exc:                    # the red phase: every test fails on its own
    print(f"bench_session not importable: {_exc}")
    bs = None

CHAT_ID = "qwen3.6-35b-a3b-ud-iq3xxs-172k"
CHAT = "box-qwen3.6-35b-a3b"
VISION = "qwen3-vl-4b-instruct"
X = "box-other-model"
PEER = "a1b2c3d4e5f60718293a4b5c6d7e8f90"


def row(identifier, ctx=172032, par=1, key="qwen3.6-35b-a3b", device=None, status="idle"):
    """A RAW `lms ps --json` row (the fields a real one carries that matter here)."""
    return {"type": "llm", "identifier": identifier, "modelKey": key, "path": f"x/{key}.gguf",
            "deviceIdentifier": device, "contextLength": ctx, "parallel": par,
            "status": status, "lastUsedTime": time.time(), "queued": 0}


def snap(rows=(row(CHAT), row(VISION, ctx=8192, key=VISION)), files=None, vision="cpu"):
    """A snapshot document, built the way snapshot() builds it (no file reads)."""
    files = {"backends.toml": "a" * 64, "models.json": None} if files is None else files
    return {"files": dict(files), "instances": bs.instances(list(rows)), "vision": vision}


# ---- T-C7: snapshot, diff_live, to_unload ------------------------------------------------------
def tc7_snapshot_hashes_real_files_and_reduces_local_rows():
    with tempfile.TemporaryDirectory() as d:
        present = os.path.join(d, "backends.toml")
        with open(present, "wb") as f:
            f.write(b"[engine.local]\n")
        absent = os.path.join(d, "models.json")
        rows = [row(VISION, ctx=8192, key=VISION), row(CHAT, status="generating"),
                row("peer-model", device=PEER)]
        got = bs.snapshot({"backends.toml": present, "models.json": absent}, rows, "cpu")
    assert got["files"] == {"backends.toml": hashlib.sha256(b"[engine.local]\n").hexdigest(),
                            "models.json": None}, got["files"]
    ids = [r["identifier"] for r in got["instances"]]
    assert ids == [CHAT, VISION], f"local rows only, sorted: {ids}"
    assert set(got["instances"][0]) == set(bs.ROW_FIELDS), "volatile fields are left out"
    assert got["vision"] == "cpu"
    assert bs.snapshot({}, None, "cpu")["instances"] is None, "an unread ps is unknown"


def tc7_diff_live_names_each_difference():
    before = snap()
    assert bs.diff_live(before, copy.deepcopy(before)) == []
    extra = snap(rows=(row(CHAT), row(VISION, ctx=8192, key=VISION), row(X, key="other")))
    assert any(X in d and "not loaded before" in d for d in bs.diff_live(before, extra))
    gone = snap(rows=(row(VISION, ctx=8192, key=VISION),))
    assert any(CHAT in d and "no longer loaded" in d for d in bs.diff_live(before, gone))
    smaller = snap(rows=(row(CHAT, ctx=65536), row(VISION, ctx=8192, key=VISION)))
    d = bs.diff_live(before, smaller)
    assert len(d) == 1 and "contextLength" in d[0] and "172032" in d[0] and "65536" in d[0], d
    changed = snap(files={"backends.toml": "b" * 64, "models.json": None})
    assert bs.diff_live(before, changed) == ["backends.toml changed"]
    appeared = snap(files={"backends.toml": "a" * 64, "models.json": "c" * 64})
    assert bs.diff_live(before, appeared) == ["models.json appeared"]
    gone_file = snap(files={"backends.toml": None, "models.json": None})
    assert bs.diff_live(before, gone_file) == ["backends.toml disappeared"]
    moved = snap(vision="gpu")
    assert bs.diff_live(before, moved) == ["vision placement cpu -> gpu"]
    unknown = dict(before, instances=None)
    assert any("lms ps" in d for d in bs.diff_live(before, unknown)), "unknown is a difference"


def tc7_to_unload_names_new_and_changed_local_instances():
    before = snap()
    now = [row(CHAT, ctx=65536), row(VISION, ctx=8192, key=VISION), row(X, key="other"),
           row("peer-model", device=PEER)]
    assert bs.to_unload(before, now) == sorted([CHAT, X]), bs.to_unload(before, now)
    assert bs.to_unload(before, [row(CHAT), row(VISION, ctx=8192, key=VISION)]) == []


# ---- save_files / put_back (FR-C12 step 2) ------------------------------------------------------
def t_put_back_restores_bytes_and_absence():
    with tempfile.TemporaryDirectory() as d:
        kept = os.path.join(d, "lms", "model.gguf.json")
        os.makedirs(os.path.dirname(kept))
        with open(kept, "wb") as f:
            f.write(b'{"load": {"fields": []}}\n')
        os.chmod(kept, 0o640)
        new = os.path.join(d, "state", "lmstudio-config-backup", "model.gguf.json")
        saved = bs.save_files([kept, new], os.path.join(d, "session"))
        with open(kept, "wb") as f:
            f.write(b'{"load": {"fields": [{"key": "k"}]}}\n')
        os.makedirs(os.path.dirname(new))
        with open(new, "w") as f:
            f.write("{}")
        assert bs.put_back(saved) == []
        with open(kept, "rb") as f:
            assert f.read() == b'{"load": {"fields": []}}\n', "the bytes are put back"
        if hostfiles.MODES_ENFORCED:            # where a mode is what keeps a file private
            assert oct(os.stat(kept).st_mode & 0o777) == oct(0o640), "and the mode"
        assert not os.path.exists(new), "a file the session created is removed"
        assert bs.put_back(saved) == [], "putting back twice is harmless"


def t_put_back_names_a_copy_that_is_gone():
    with tempfile.TemporaryDirectory() as d:
        kept = os.path.join(d, "a.json")
        with open(kept, "w") as f:
            f.write("{}")
        saved = bs.save_files([kept], os.path.join(d, "session"))
        os.unlink(saved[0]["copy"])
        problems = bs.put_back(saved)
        assert len(problems) == 1 and kept in problems[0], problems


def t_put_back_once_is_repeatable_and_finished_folders_are_removed():
    """M2: a restore that runs twice (a resume, the failure path) puts back once; a folder
    whose files are back is removed by the next session's prepare, the others are kept."""
    with tempfile.TemporaryDirectory() as d:
        kept = os.path.join(d, "a.json")
        with open(kept, "w") as f:
            f.write("before")
        root = os.path.join(d, "sessions")
        folder = os.path.join(root, "job1")
        session = {"saved": bs.save_files([kept], folder), "folder": folder}
        with open(kept, "w") as f:
            f.write("during")
        assert bs.put_back_once(session) == []
        with open(kept, "w") as f:
            f.write("during a retry")
        assert bs.put_back_once(session) == [], "no mark yet: a retry puts back again"
        with open(kept) as f:
            assert f.read() == "before"
        bs.mark_put_back(session)                     # the whole restore succeeded
        with open(kept, "w") as f:
            f.write("after the restore")              # a later, legitimate change
        assert bs.put_back_once(session) == [], "the repeat puts nothing back"
        with open(kept) as f:
            assert f.read() == "after the restore"
        other = os.path.join(root, "job2")
        bs.save_files([kept], other)                  # not put back yet: kept
        bs.remove_finished(root)
        assert not os.path.exists(folder) and os.path.exists(other), os.listdir(root)
        bs.remove_finished(os.path.join(d, "none"))   # an absent root is no error


# ---- T-C8: refusal() ----------------------------------------------------------------------------
def entry(**load):
    doc = copy.deepcopy(catalog.entry(CHAT_ID))
    doc["load"].update(load)
    return doc


def facts(**changes):
    base = bs.Facts(entry=entry(context_length=65536), identifier=X,
                    ps_rows=[row(CHAT), row(VISION, ctx=8192, key=VISION)], chat=CHAT,
                    chat_load=(172032, 1), vision_ids=(VISION,), hold=None, files_why="",
                    vram=(catalog.FITS, ""))
    return base._replace(**changes)


def tc8_a_ready_swap():
    assert bs.refusal(facts()) == bs.Verdict(bs.SWAP, ""), bs.refusal(facts())
    peer = facts(ps_rows=[row(CHAT), row("peer-model", device=PEER)])
    assert bs.refusal(peer).kind == bs.SWAP, "an LM Link peer's instance is not ours to restore"
    nothing = facts(ps_rows=[])
    assert bs.refusal(nothing).kind == bs.SWAP, "nothing loaded: nothing to restore but files"


def tc8_each_refusal_names_its_reason():
    vision = entry(context_length=65536)
    vision["role"] = "vision"
    cases = [
        (facts(entry=None), "not a chat entry"),
        (facts(entry=vision), "not a chat entry"),
        (facts(files_why="the file is not verified"), "Verify now"),
        (facts(vram=(catalog.TOO_LITTLE_VRAM, "this machine has 8192 MiB")), "8192 MiB"),
        (facts(hold={"reason": "updating LM Studio", "until": 1.0, "job": "j"}),
         "updating LM Studio"),
        (facts(ps_rows=None), "lms ps"),
        (facts(ps_rows=[row(CHAT), row("hand-loaded", key="hand")]), "hand-loaded"),  # EC-C16
        (facts(ps_rows=[row(CHAT, ctx=8192)]), "8192"),
        (facts(ps_rows=[row(CHAT, par=4)]), "parallel 4"),
    ]
    for f, word in cases:
        got = bs.refusal(f)
        assert got.kind == bs.REFUSE and word in got.reason, (word, got)


def tc8_ec15_an_unpinned_candidate_is_refused_naming_the_fields():
    doc = entry(parallel=None, flash_attention=None)
    doc["status"] = "candidate"
    got = bs.refusal(facts(entry=doc))
    assert got.kind == bs.REFUSE and "parallel" in got.reason \
        and "flash_attention" in got.reason, got
    assert bs.unpinned(doc) == ["parallel", "flash_attention"], bs.unpinned(doc)
    assert bs.unpinned(entry()) == []


def tc8_ec7_x_already_loaded_at_its_pins_is_no_swap():
    x = entry()                                    # the autoload entry itself, at 172032
    got = bs.refusal(facts(entry=x, identifier=CHAT))
    assert got.kind == bs.NO_SWAP and CHAT in got.reason, got
    # The same identifier at another context (a second entry for the same file, OD-C4 (a)) is
    # not "already loaded": the chat instance is swapped out for X.
    smaller = entry(context_length=65536)
    assert bs.refusal(facts(entry=smaller, identifier=CHAT)).kind == bs.SWAP


# ---- T-C10: active(), the gate text, the doctor line ---------------------------------------------
def tc10_active_reads_only_a_live_bench_hold():
    with tempfile.TemporaryDirectory() as d:
        now = time.time()
        assert bs.active(d, now) is None
        ends = now + 3600
        lj.write_hold(d, "benchmarking x", "job1", now + 600,
                      extra={"kind": bs.HOLD_KIND, "entry": CHAT_ID, "ends_by": ends})
        got = bs.active(d, now)
        assert got["entry"] == CHAT_ID and got["ends_by"] == ends, got
        assert bs.active(d, now + 601) is None, "an expired lease is no session"
        hhmm = time.strftime("%H:%M", time.localtime(ends))
        assert bs.gate_text(got) == (f"IgorLM is benchmarking {CHAT_ID} on this machine "
                                     f"until about {hhmm}"), bs.gate_text(got)
        line = lj.hold_doctor_lines(d, now)
        assert line == [f"lm studio  : benchmark session: {CHAT_ID}, ends by {hhmm}: every "
                        "IgorLM tool call fails loud until it ends"], line
        lj.write_hold(d, "updating LM Studio", "job2", now + 600)
        assert bs.active(d, now) is None, "a management hold is not a bench session"


# ---- T-C9: the source scan (NFR-C4, NFR-C5) ------------------------------------------------------
SCANNED = ("bench_session.py", "lmstudio_jobs.py", "bench_cli.py", "bench_run.py",
           "bench_stage.py", "bench_session_client.py")
VERBS = frozenset({"load", "unload"})


def _lookup(func):
    """A mapping lookup (`doc.get("load")`), not a command."""
    return isinstance(func, ast.Attribute) and func.attr in ("get", "pop", "setdefault")


def _verb_argvs(tree):
    """Each list/tuple literal or call whose first element is the string "load"/"unload"."""
    out = []
    for node in ast.walk(tree):
        first = None
        if isinstance(node, (ast.List, ast.Tuple)) and node.elts:
            first = node.elts[0]
        elif isinstance(node, ast.Call) and node.args and not _lookup(node.func):
            first = node.args[0]
        if isinstance(first, ast.Constant) and first.value in VERBS:
            out.append(node.lineno)
    return out


def tc9_no_load_argv_outside_the_daemon():
    for name in SCANNED:
        with open(os.path.join(ROOT, "igorlm", name), encoding="utf-8") as f:
            tree = ast.parse(f.read())
        hits = _verb_argvs(tree)
        assert hits == [], f"{name} builds an lms load/unload argv at lines {hits}"


def tc9_the_session_load_is_the_catalog_load_spec():
    with open(os.path.join(ROOT, "igorlm", "server.py"), encoding="utf-8") as f:
        tree = ast.parse(f.read())
    fns = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
    assert "_catalog_load_spec" in fns and "_bench_load" in fns, "both exist"
    called = {n.func.id for n in ast.walk(fns["_bench_load"])
              if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)}
    assert "_catalog_load_spec" in called, called
    assert _verb_argvs(fns["_bench_load"]) == [], "no argv of its own"
    healer = {n.func.id for n in ast.walk(fns["_load_spec"])
              if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)}
    assert "_catalog_load_spec" in healer, "the healer shares the one catalog branch"


# ---- T-C11: the gate in the real server, in a hermetic child -------------------------------------
CHILD = r"""
import json, os, sys, time
sys.path.insert(0, sys.argv[1]); sys.path.insert(0, os.path.join(sys.argv[1], "tests"))
import balancer_stage as st
files = st.stage("igorlm-benchsess-gate-")
if "USERPROFILE" in os.environ:        # Windows: `~` reads this; stage() moved HOME
    os.environ["USERPROFILE"] = os.environ["HOME"]
closed = st.closed_url()
files.write_toml(st.toml_engine("local", closed, "box-test-local", budget=65536))
nowhere = os.path.join(files.root if hasattr(files, "root") else os.environ["HOME"], "nowhere")
os.environ.update({"IGORLM_LMS": os.path.join(nowhere, "lms"),
                   "IGORLM_NVIDIA_SMI": os.path.join(nowhere, "nvidia-smi"),
                   "IGORLM_LMSTUDIO": closed + "/v1", "IGORLM_BALANCER": closed + "/v1",
                   "IGORLM_VISION_PORT": closed.rsplit(":", 1)[1],
                   "IGORLM_DAEMON_PORT": closed.rsplit(":", 1)[1],
                   "IGORLM_BALANCER_UNIT": "igorlm-test-no-such-unit.service",
                   "IGORLM_AUTORESOLVE": "0"})
from igorlm import lmstudio_jobs, server
assert server.LEDGER_DIR.startswith(os.environ["HOME"]), server.LEDGER_DIR
now = time.time()
lmstudio_jobs.write_hold(server.LEDGER_DIR, "benchmarking x", "job1", now + 600,
                         extra={"kind": "bench", "entry": "entry-x", "ends_by": now + 3600})
target = os.path.join(os.environ["HOME"], "f.py")
with open(target, "w") as f:
    f.write("x = 1\n")
out = server.locate([target], "where is x")
rows = []
if os.path.exists(server.LEDGER):
    with open(server.LEDGER) as f:
        rows = [json.loads(l) for l in f if l.strip()]
print(json.dumps({"out": out, "rows": rows, "ledger_dir": server.LEDGER_DIR}))
"""


def _hermetic_env(home):
    """A child environment that cannot reach anything live: a throwaway HOME and XDG dirs, a
    dead session bus, an empty 0700 runtime dir and an empty PATH (no lms, no systemctl)."""
    runtime = os.path.join(home, "run")
    empty_bin = os.path.join(home, "bin")
    os.makedirs(runtime, mode=0o700)
    os.makedirs(empty_bin)
    keep = {k: v for k, v in os.environ.items() if k in ("LANG", "LC_ALL", "TZ")}
    keep.update(fx.system_env(home, temp=home))      # what a Windows process needs to start
    return dict(keep, HOME=home, PATH=empty_bin, XDG_RUNTIME_DIR=runtime, TMPDIR=home,
                XDG_CONFIG_HOME=os.path.join(home, ".config"),
                XDG_STATE_HOME=os.path.join(home, ".local", "state"),
                XDG_DATA_HOME=os.path.join(home, ".local", "share"),
                XDG_CACHE_HOME=os.path.join(home, ".cache"),
                DBUS_SESSION_BUS_ADDRESS="unix:path=" + os.path.join(home, "no-bus"),
                IGORLM_MODELS_FILE=os.path.join(home, "no-models.json"),
                PYTHONDONTWRITEBYTECODE="1")


def tc11_a_bench_session_fails_every_tool_call_loud_before_any_work():
    with tempfile.TemporaryDirectory(prefix="igorlm-benchsess-") as home:
        p = subprocess.run([sys.executable, "-c", CHILD, ROOT], env=_hermetic_env(home),
                           capture_output=True, text=True, timeout=120)
        assert p.returncode == 0, p.stderr[-2000:]
        doc = json.loads(p.stdout.strip().splitlines()[-1])
    out = doc["out"]
    assert doc["ledger_dir"].startswith(home), doc["ledger_dir"]
    assert out.startswith("IGORLM ERROR: IgorLM is benchmarking entry-x on this machine "
                          "until about "), out
    assert "do the work yourself instead" in out, out
    for word in ("refused", "urlerror", "urlopen", "connection", "stack"):
        assert word not in out.lower(), (word, out)
    assert not any(r.get("ok", True) for r in doc["rows"]), f"no ok row: {doc['rows']}"


# ---- feature_shared_lmstudio_keeper Phase 4: the shared role (M5) --------------------------------
EMBED = "srv-other-embed"


def embed_row(ctx=2048):
    return dict(row(EMBED, ctx=ctx, key="other-embed"), type="embedding")


def t_k24_the_shared_role_swaps_beside_a_foreign_instance():
    # The shared rows carry no chat instance: a shared session begins only with the chat
    # model not loaded (RT-03, bug_free_until_needed_unloads_shared_chat OD-2).
    rows = [row(VISION, ctx=8192, key=VISION), embed_row()]
    shared = bs.refusal(facts(ps_rows=rows, shared=True))
    assert shared == bs.Verdict(bs.SWAP, ""), shared
    own = bs.refusal(facts(ps_rows=[row(CHAT), *rows]))
    assert own.kind == bs.REFUSE and EMBED in own.reason and "EC-C16" in own.reason, own
    drift = bs.refusal(facts(ps_rows=[row(CHAT, ctx=8192), embed_row()], shared=True))
    assert drift.kind == bs.REFUSE and CHAT in drift.reason, "a loaded chat is never swapped out"


def t_k25_snapshot_marks_foreign_and_diff_live_ignores_them():
    owned = {CHAT, VISION, X}
    before = bs.snapshot({}, [row(CHAT), row(VISION, ctx=8192, key=VISION), embed_row()], "cpu",
                         owned=owned)
    assert before["foreign"] == [EMBED], before
    same = bs.snapshot({}, [row(CHAT), row(VISION, ctx=8192, key=VISION), embed_row()], "cpu",
                       owned=owned)
    assert bs.diff_live(before, same) == [] and bs.contention(before, same) == []
    gone = bs.snapshot({}, [row(CHAT), row(VISION, ctx=8192, key=VISION)], "cpu", owned=owned)
    assert bs.diff_live(before, gone) == [], bs.diff_live(before, gone)
    assert bs.contention(before, gone) == [f"contended: instance {EMBED} is no longer loaded"], \
        bs.contention(before, gone)
    newcomer = bs.snapshot({}, [row(CHAT), row(VISION, ctx=8192, key=VISION), embed_row(),
                                row("someone-else", key="other")], "cpu", owned=owned)
    assert bs.diff_live(before, newcomer) == []
    assert bs.contention(before, newcomer) == [
        "contended: instance someone-else was not loaded before"], bs.contention(before, newcomer)
    reloaded = bs.snapshot({}, [row(CHAT), row(VISION, ctx=8192, key=VISION),
                                embed_row(ctx=4096)], "cpu", owned=owned)
    assert bs.contention(before, reloaded) == [
        f"contended: instance {EMBED}: contextLength 2048 -> 4096"], bs.contention(before, reloaded)
    x_left = bs.snapshot({}, [row(CHAT), row(VISION, ctx=8192, key=VISION), embed_row(),
                              row(X, key="other")], "cpu", owned=owned)
    assert bs.diff_live(before, x_left) == [f"instance {X} was not loaded before"], \
        "X is IgorLM's: left loaded is a failed restore"
    chat_gone = bs.snapshot({}, [row(VISION, ctx=8192, key=VISION), embed_row()], "cpu",
                            owned=owned)
    assert bs.diff_live(before, chat_gone) == [f"instance {CHAT} is no longer loaded"]
    unread = bs.snapshot({}, None, "cpu", owned=owned)
    assert unread["foreign"] is None and bs.contention(before, unread) == []
    assert bs.diff_live(before, unread), "an unread ps is still a difference"


def t_k25_to_unload_never_names_a_foreign_instance():
    owned = frozenset({CHAT, VISION, X})
    before = snap(rows=(row(CHAT), embed_row()))
    now = [row(X, key="other"), embed_row(ctx=4096), row("someone-else", key="other")]
    assert bs.to_unload(before, now) == [X, "someone-else", EMBED], "own role: as before"
    assert bs.to_unload(before, now, owned=owned) == [X], bs.to_unload(before, now, owned=owned)


GIB = 1024 ** 3


def apps(*procs):
    """A compute-apps reading: (pid, name, MiB) per process."""
    from igorlm import bench_probe
    return bench_probe.ComputeApps(tuple(bench_probe.GpuProcess(*p) for p in procs), 0)


ENGINE = "/home/u/.lmstudio/extensions/backends/llama.cpp-linux-x86_64-cuda12-2.31.2/llama-server"
NODE = "/home/u/.lmstudio/.internal/utils/node"
CHAT_PATH = "unsloth/Qwen3.6-35B-A3B-GGUF/Qwen3.6-35B-A3B-UD-IQ3_XXS.gguf"


def t_k26_vram_room_measured_by_engine_attribution():
    reading = apps((11, ENGINE, 14806), (12, NODE, 308), (13, "/usr/bin/game", 0))
    models = {11: "/home/u/.lmstudio/models/" + CHAT_PATH}
    leaving = [bs.Leaving(CHAT, CHAT_PATH, 13_211_155_424 // (1024 ** 2))]
    room = bs.vram_room(16311, 15414, reading, models, leaving, (EMBED,))
    assert room == bs.Room(total=16311, staying=308, other=300, names=(EMBED,)), room
    assert room.free == 16311 - 308 - 300 - 1024 == 14679, room.free
    assert bs.room_problem(room, bs.Need(14000), CHAT_ID) == "", "EC-K6's 14,000 MiB fits"
    why = bs.room_problem(room, bs.Need(14800), CHAT_ID)
    assert why == (f"{CHAT_ID} needs 14800 MiB of GPU memory (its declared minimum), but only "
                   f"14679 MiB is free beside "
                   f"what stays loaded: 16311 MiB total - 308 MiB of LM Studio instances that "
                   f"stay loaded ({EMBED}) - 300 MiB used by other programs - 1024 MiB desktop "
                   f"allowance"), why
    assert bs.model_arg(["llama-server", "--model", "/m/a.gguf", "--port", "9"]) == "/m/a.gguf"
    assert bs.model_arg(["llama-server", "-m", "/m/b.gguf"]) == "/m/b.gguf"
    assert bs.model_arg(["llama-server", "--model=/m/c.gguf"]) == "/m/c.gguf"
    assert bs.model_arg(["node", "-e", "x"]) is None and bs.model_arg(["x", "--model"]) is None
    nothing_leaves = bs.vram_room(16311, 600, apps((12, NODE, 308)), {}, [], (EMBED,))
    assert nothing_leaves == bs.Room(16311, 308, 292, (EMBED,)), nothing_leaves


def t_k26_vram_room_estimated_when_the_chat_engine_cannot_be_matched():
    leaving = [bs.Leaving(CHAT, CHAT_PATH, 12599)]
    cases = [
        (apps((11, ENGINE, 14806), (12, NODE, 308)), {11: "/elsewhere/other.gguf"},
         f"{CHAT}'s engine process could not be matched to it"),
        (apps((11, ENGINE, None), (12, NODE, 308)), {11: "/x/" + CHAT_PATH},
         "the GPU reports no per-process memory"),
        (None, {}, "nvidia-smi's process list could not be read"),
    ]
    for reading, models, word in cases:
        room = bs.vram_room(16311, 15114, reading, models, leaving, (EMBED,))
        assert room.other is None and room.staying == 15114 - 12599, room
        assert word in room.estimated and "file size" in room.estimated, room
        why = bs.room_problem(room, bs.Need(14000), CHAT_ID)
        assert "2515 MiB that stays in use" in why and "(estimated: " in why, why
        assert why.startswith(f"{CHAT_ID} needs 14000 MiB of GPU memory (its declared minimum), "
                              f"but only 12772 MiB"), why
    assert bs.vram_room(None, 15114, None, {}, leaving, ()) is None, "no total: no check"
    assert bs.vram_room(16311, None, None, {}, leaving, ()) is None, "no used: no check"


def t_k26_the_room_row_applies_in_the_shared_role_only():
    tight = bs.Room(16311, 15000, 0, (EMBED,))
    rows = [embed_row()]                          # shared: the chat not loaded (RT-03)
    shared = bs.refusal(facts(ps_rows=rows, shared=True, room=tight))
    assert shared.kind == bs.REFUSE and "needs" in shared.reason and EMBED in shared.reason, shared
    assert bs.refusal(facts(ps_rows=[row(CHAT)], room=tight)).kind == bs.SWAP, \
        "own role: the total-memory check alone, as in 0.9.7"
    assert bs.refusal(facts(ps_rows=rows, shared=True, room=None)).kind == bs.SWAP, \
        "no reading: no room refusal (catalog.vram_verdict's total check still applies)"
    cpu = entry(context_length=65536)
    cpu["requires"]["min_vram_mib"] = 0
    assert bs.refusal(facts(entry=cpu, ps_rows=rows, shared=True, room=tight)).kind == bs.SWAP


def t_k27_an_active_conflicting_unit_refuses_begin():
    for ref, name in (("user:lmstudio-model-pin.timer", "the user unit lmstudio-model-pin.timer"),
                      ("system:lmstudio-health.timer", "lmstudio-health.timer")):
        got = bs.refusal(facts(conflicting=ref))
        assert got.kind == bs.REFUSE, got
        assert got.reason == (f"{name} is active and would re-pin or reload the chat model "
                              f"during the session; stop it first"), got
    assert bs.refusal(facts(conflicting=None)).kind == bs.SWAP
    x = entry()                              # X already loaded: still refused (it would re-pin)
    assert bs.refusal(facts(entry=x, identifier=CHAT,
                            conflicting="user:lmstudio-model-pin.timer")).kind == bs.REFUSE


def t_k28_the_other_callers_notice():
    ends = time.mktime((2026, 11, 26, 21, 30, 0, 0, 0, -1))
    off = lj.others_text({"chat": "srv-qwen3.6-35b-a3b", "jit": False}, ends, CHAT_ID)
    assert off == ("srv-qwen3.6-35b-a3b is unloaded until about 21:30. Other callers of it "
                   "(containers, LM Link peers) get HTTP 400 'model not found' (JIT is off); "
                   f"IgorLM calls get 'IgorLM is benchmarking {CHAT_ID} on this machine "
                   "until about 21:30'."), off
    on = lj.others_text({"chat": "c", "jit": True}, ends, CHAT_ID)
    assert "(JIT is on)" in on and "load it again" in on, on
    unknown = lj.others_text({"chat": "c", "jit": None}, ends, CHAT_ID)
    assert "unless JIT loading is on" in unknown, unknown
    hold = {"entry": CHAT_ID, "ends_by": ends, "until": ends,
            "others": {"chat": "srv-qwen3.6-35b-a3b", "jit": False}}
    assert lj.others_line(hold) == off
    assert lj.others_line({"entry": CHAT_ID, "ends_by": ends, "until": ends}) is None
    assert bs.gate_text(hold) == (f"IgorLM is benchmarking {CHAT_ID} on this machine until "
                                  "about 21:30"), "one wording for the gate and the notice"


def rt03_the_shared_role_never_swaps_out_the_chat_model():
    """RT-03 (bug_free_until_needed_unloads_shared_chat, OD-2): on a shared host other callers
    use the chat model, so a swap that would unload it is refused: at begin (the chat is
    loaded) or at restore (X is the chat identifier). X already loaded at its pins is still
    NO_SWAP; the own role decides as before."""
    loaded = facts(shared=True)
    got = bs.refusal(loaded)
    assert got.kind == bs.REFUSE and CHAT in got.reason and "another system" in got.reason, got
    assert bs.refusal(loaded._replace(shared=False)) == bs.Verdict(bs.SWAP, "")
    x_is_chat = facts(identifier=CHAT, ps_rows=[row(VISION, ctx=8192, key=VISION)], shared=True)
    got = bs.refusal(x_is_chat)
    assert got.kind == bs.REFUSE and CHAT in got.reason and "another system" in got.reason, got
    assert bs.refusal(x_is_chat._replace(shared=False)).kind == bs.SWAP
    at_pins = facts(entry=entry(), identifier=CHAT, shared=True)
    assert bs.refusal(at_pins).kind == bs.NO_SWAP, bs.refusal(at_pins)
    assert bs.refusal(at_pins._replace(shared=False)).kind == bs.NO_SWAP
    gone = facts(ps_rows=[row(VISION, ctx=8192, key=VISION), embed_row()], shared=True)
    assert bs.refusal(gone) == bs.Verdict(bs.SWAP, ""), "the chat not loaded: X may swap in"


def t_k41_a_protected_identifier_needs_a_window_covering_the_session():
    """T-K41 (FR-K32; EC-K17): the protected row, 2509c9e's shared-host chat row made
    window-aware (one row, not two). A session that would unload a protected identifier (the
    chat model loaded at begin, or X itself at restore) is refused unless an open window
    covers [now, now + the session's maximum]; the text names the identifier and
    `igorlmctl lmstudio window`. Closing the window after begin is allowed (EC-K17): the
    rule is begin's, and restore unloads only X."""
    t0 = 1_800_000_000.0
    cmd = "igorlmctl lmstudio window"
    listed = facts(protected=frozenset({CHAT}), now=t0, max_s=3600.0)
    got = bs.refusal(listed)
    assert got.kind == bs.REFUSE and CHAT in got.reason and cmd in got.reason, got
    short = bs.refusal(listed._replace(window=(t0 - 60, t0 + 1800)))
    assert short.kind == bs.REFUSE and cmd in short.reason and CHAT in short.reason, short
    assert short.reason != got.reason, "a window that ends too early says so"
    # coordinator L-ii: the chat model at risk has no restore margin, and says only the session
    assert "before the session could end" in short.reason and "restore" not in short.reason, \
        short.reason
    # coordinator L-i: a time on another day carries its date (a window may open tomorrow)
    tomorrow = bs.refusal(listed._replace(window=(t0 + 26 * 3600, t0 + 28 * 3600)))
    day = time.strftime("%Y-%m-%d", time.localtime(t0 + 26 * 3600))
    assert tomorrow.kind == bs.REFUSE and f"opens only at {day} " in tomorrow.reason, \
        tomorrow.reason
    covering = listed._replace(window=(t0 - 60, t0 + 3600))
    assert bs.refusal(covering) == bs.Verdict(bs.SWAP, ""), bs.refusal(covering)
    coming = bs.refusal(listed._replace(window=(t0 + 60, t0 + 7200)))
    assert coming.kind == bs.REFUSE, "a window that has not begun covers nothing yet"
    gone = listed._replace(ps_rows=[row(VISION, ctx=8192, key=VISION)])
    assert bs.refusal(gone) == bs.Verdict(bs.SWAP, ""), "the chat not loaded: nothing at risk"
    x_listed = facts(protected=frozenset({X}), now=t0, max_s=3600.0)
    got = bs.refusal(x_listed)
    assert got.kind == bs.REFUSE and X in got.reason and cmd in got.reason, got
    # gate M1: the restore unloads a protected X after ends_by, so the window must outlast it
    at_end = bs.refusal(x_listed._replace(window=(t0, t0 + 3600)))
    assert at_end.kind == bs.REFUSE and "the session and its restore" in at_end.reason, at_end
    margin = t0 + 3600 + bs.RESTORE_MARGIN_S
    assert bs.refusal(x_listed._replace(window=(t0, margin))).kind == bs.SWAP
    shared = facts(shared=True, now=t0, max_s=3600.0)
    got = bs.refusal(shared)
    assert got.kind == bs.REFUSE and "another system" in got.reason and cmd in got.reason, got
    assert bs.refusal(shared._replace(window=(t0, t0 + 3600))).kind == bs.SWAP, \
        "the same window lifts the shared-host guard"
    assert bs.refusal(facts()) == bs.Verdict(bs.SWAP, ""), "nothing protected: as before"
    # gate M2: begin knows the size, so the REAL refusal() judges the whole session: the
    # refusal names the end of a full session (5 h + the restore margin), not 0 s from now
    short_window = x_listed._replace(window=(t0, t0 + 1800))
    svc = bs.Service(None, precheck=lambda _entry, **kw: (
        bs.refusal(short_window._replace(max_s=kw["max_s"])), X))
    code, body = svc.act({"action": "begin", "entry": "e", "size": "full"})
    end = lj.hhmm(t0 + bs.MAX_S["full"] + bs.RESTORE_MARGIN_S)
    assert code == 409 and f"about {end}" in body["error"], (code, body)


def rt_k5_the_own_role_is_unchanged():
    assert "foreign" not in bs.snapshot({}, [row(CHAT), embed_row()], "cpu"), "no owned: as 0.9.7"
    base = facts()
    assert (base.shared, base.room, base.conflicting, base.need) == (False, None, None, None), \
        base
    before = snap(rows=(row(CHAT),))
    after = snap(rows=(row(CHAT), embed_row()))
    assert bs.diff_live(before, after) == [f"instance {EMBED} was not loaded before"]
    assert bs.contention(before, after) == [], "the own role has no contention notes"


# ---- User decision 2026-11-26: the room check sizes X by its measured footprint ------------------
CHAT_SHA = catalog.entry(CHAT_ID)["files"][0]["sha256"]
RID = "20261125T101500Z-1a2b3c"


def run_doc(rid, entry_id=CHAT_ID, sha=CHAT_SHA, peak=14806, resumed=False, status="approved"):
    """A stored bench run's facts the room check reads (bench_run.new_run + settle_footprint)."""
    return {"run_id": rid, "model": {"entry_id": entry_id, "file": "m.gguf", "sha256": sha},
            "profile": {"id": f"{entry_id}/nvidia-16gb", "status": status},
            "sampler": {"footprint": {"footprint_peak_mib": peak, "resumed": resumed}}}


def t_r1_need_is_the_newest_measured_footprint_of_the_entry():
    e = entry()
    runs = [run_doc("20261126T090000Z-aaaaa1", peak=15500, resumed=True),
            run_doc("20261126T080000Z-aaaaa2", peak=None),
            run_doc("20261126T070000Z-aaaaa3", entry_id="other-entry", peak=9000),
            run_doc("20261126T060000Z-aaaaa4", sha=None, peak=14900),
            run_doc("20261126T050000Z-aaaaa5", sha="ab" * 32, peak=12000),
            run_doc("20261126T040000Z-aaaaa6", peak=14806),
            run_doc("20261126T030000Z-aaaaa7", peak=14000)]
    got = bs.measured_need(e, runs)
    assert got == bs.Need(14806, "20261126T040000Z-aaaaa6"), got
    got = bs.measured_need(e, runs[:5])
    assert got == bs.Need(14900, "20261126T060000Z-aaaaa4"), f"an unhashed run of it: {got}"
    got = bs.measured_need(e, runs[:3] + runs[4:5])
    assert got == bs.Need(16000, None), f"no usable run: the declared minimum, {got}"
    unresumed_unknown = run_doc("20261126T020000Z-aaaaa8")
    del unresumed_unknown["sampler"]["footprint"]["resumed"]
    junk = ["not a run", None, {"run_id": "20261126T010000Z-aaaaa9"},
            dict(run_doc("20261126T010000Z-aaaab0"), sampler=None),
            dict(run_doc("20261126T010000Z-aaaab1"), sampler={"footprint": "x"}),
            dict(run_doc("20261126T010000Z-aaaab2"), run_id=None),
            dict(run_doc("20261126T010000Z-aaaab3"), model=None),
            run_doc("20261126T010000Z-aaaab4", peak=True),
            run_doc("20261126T010000Z-aaaab5", peak=0),
            run_doc("20261126T010000Z-aaaab6", peak="14806"), unresumed_unknown]
    assert bs.measured_need(e, junk) == bs.Need(16000, None), bs.measured_need(e, junk)
    other_settings = [run_doc("20261126T100000Z-aaaac1", peak=9000, status="custom"),
                      run_doc("20261126T100000Z-aaaac2", peak=9000, status="no approved profile"),
                      dict(run_doc("20261126T100000Z-aaaac3", peak=9000), profile=None),
                      run_doc("20261126T100000Z-aaaac4", peak=9000, sha=["not", "a", "sha"])]
    got = bs.measured_need(e, other_settings + runs)
    assert got == bs.Need(14806, "20261126T040000Z-aaaaa6"), \
        f"a run at other (or unknown) settings never sizes X: {got}"
    got = bs.measured_need(e, other_settings)
    assert got == bs.Need(16000, None), f"a damaged sha256 is no unhashed fallback: {got}"
    no_min = entry()
    del no_min["requires"]["min_vram_mib"]
    assert bs.measured_need(no_min, []) == bs.Need(None, None)
    assert bs.measured_need(no_min, runs[5:]) == bs.Need(14806, "20261126T040000Z-aaaaa6")

    def lazily():
        yield run_doc("20261126T040000Z-aaaaa6")
        raise AssertionError("read past the newest run of the entry's own file")
    assert bs.measured_need(e, lazily()).mib == 14806


def rt06_the_room_check_is_never_sized_from_an_invalid_run():
    """RT-06 (FR-4, bug_bench_host_ram_and_dead_session): the newest approved-settings run of
    the entry peaked at 9,812 MiB but is invalid (its chat stack went down, or its session's
    restore is not known, as an old run without a validity block shows); the need is the
    older valid run's 9,700 MiB."""
    e = entry()
    stack_error = ("IGORLM ERROR: StackDown: local chat stack is down and self-healing "
                   "failed — do the work yourself instead.")
    dead = dict(run_doc("20261127T183727Z-a89c02", peak=9812),
                tasks=[{"id": f"t{i}", "tool": "locate", "error": True, "timeout": False,
                        "answer": stack_error} for i in range(3)])
    unknown_restore = dict(run_doc("20261127T183000Z-a89c01", peak=9900),
                           session={"id": "s1", "swapped": True, "restore": None})
    valid = run_doc("20261127T100000Z-aaaaa1", peak=9700)
    got = bs.measured_need(e, [dead, unknown_restore, valid])
    assert got == bs.Need(9700, "20261127T100000Z-aaaaa1"), got


def t_r2_the_refusal_and_the_note_name_the_number_used():
    room = bs.Room(16311, 308, 15, (EMBED,))
    assert room.free == 14964, "the motivating host's room"
    declared = bs.room_problem(room, bs.Need(16000), CHAT_ID)
    assert declared == (f"{CHAT_ID} needs 16000 MiB of GPU memory (its declared minimum), but only "
                        f"14964 MiB is free beside what stays loaded: 16311 MiB total - 308 MiB of "
                        f"LM Studio instances that stay loaded ({EMBED}) - 15 MiB used by other "
                        f"programs - 1024 MiB desktop allowance"), declared
    assert bs.room_problem(room, bs.Need(14806, RID), CHAT_ID) == "", "the measured 14,806 fits"
    tight = bs.room_problem(room._replace(other=300), bs.Need(14806, RID), CHAT_ID)
    assert tight.startswith(f"{CHAT_ID} needs 14806 MiB of GPU memory (its measured footprint in "
                            f"bench run {RID}), but only 14679 MiB is free"), tight
    note = bs.room_note(room, bs.Need(14806, RID), CHAT_ID)
    assert note == (f"{CHAT_ID} needs 14806 MiB of GPU memory (its measured footprint in bench run "
                    f"{RID}) and 14964 MiB is free beside what stays loaded."), note
    assert bs.room_note(room, bs.Need(16000), CHAT_ID) == "", "no fit: the refusal says it"
    assert bs.room_note(room, bs.Need(None), CHAT_ID) == "", "no GPU memory needed: nothing"
    assert bs.room_note(room, bs.Need(0), CHAT_ID) == ""


def t_r3_the_shared_refusal_sizes_x_by_facts_need():
    room = bs.Room(16311, 308, 15, (EMBED,))
    rows = [embed_row()]                          # shared: the chat not loaded (RT-03)
    declared = bs.refusal(facts(ps_rows=rows, shared=True, room=room))
    assert declared.kind == bs.REFUSE, declared
    assert "needs 16000 MiB of GPU memory (its declared minimum)" in declared.reason, declared
    measured = bs.refusal(facts(ps_rows=rows, shared=True, room=room, need=bs.Need(14806, RID)))
    want = (f"{CHAT_ID} needs 14806 MiB of GPU memory (its measured footprint in bench run {RID}) "
            f"and 14964 MiB is free beside what stays loaded.")
    assert measured == bs.Verdict(bs.SWAP, "", want), measured
    own = bs.refusal(facts(ps_rows=[row(CHAT)], room=room, need=bs.Need(14806, RID)))
    assert own == bs.Verdict(bs.SWAP, ""), f"own role: no room check, no note: {own}"
    assert bs.refusal(facts(ps_rows=rows, shared=True)) == bs.Verdict(bs.SWAP, ""), "no reading"
    assert bs.begin_notice(want, None) == want
    assert bs.begin_notice(want, "Others see this.") == f"{want} Others see this."
    assert bs.begin_notice("", "Others see this.") == "Others see this."
    assert bs.begin_notice("", None) is None
    ends = time.mktime((2026, 11, 26, 21, 30, 0, 0, 0, -1))
    others = {"chat": "srv-chat", "jit": False}
    said = lj.others_text(others, ends, CHAT_ID)
    assert bs.begin_text(measured, others, ends, CHAT_ID) == f"{want} {said}"
    assert bs.begin_text(measured, None, ends, CHAT_ID) == want, "no others port: the note"
    assert bs.begin_text(bs.Verdict(bs.SWAP, ""), others, ends, CHAT_ID) == said
    assert bs.begin_text(bs.Verdict(bs.SWAP, ""), None, ends, CHAT_ID) is None, "own role"
    refused = bs.Service(None, precheck=lambda _entry, **_kw: (declared, X))
    code, body = refused.act({"action": "begin", "entry": CHAT_ID, "size": "quick"})
    assert (code, body) == (409, {"error": declared.reason, "refused": True}), (code, body)


# ---- bug_bench_host_ram_and_dead_session Phase 2: begin's host-memory row (FR-8, FR-10) ---------


def meminfo(total, avail, swap_total=0, swap_free=0):
    """A /proc/meminfo text in MiB (the kernel writes kB)."""
    return (f"MemTotal:       {total * 1024} kB\nMemAvailable:   {avail * 1024} kB\n"
            f"SwapTotal:      {swap_total * 1024} kB\nSwapFree:       {swap_free * 1024} kB\n")


INCIDENT = meminfo(62430, 16500, swap_total=8192, swap_free=0)
SWAPLESS = meminfo(62430, 16500)
CALM_PSI = ("some avg10=0.00 avg60=0.00 avg300=0.00 total=1\n"
            "full avg10=0.00 avg60=0.00 avg300=0.00 total=1\n")
NEED = bh.HostNeed(14700, RID, ("14700 MiB measured",))


def rt10_begin_refuses_this_incidents_host():
    """RT-10 (FR-8): MemAvailable 16,500 MiB, SwapFree 0, need 14,700, freed 0: REFUSE naming
    all three numbers, in the own role and the shared one."""
    for shared in (False, True):
        ps = [row(VISION, ctx=8192, key=VISION)]  # shared: the chat not loaded (RT-03)
        got = bs.refusal(facts(meminfo=INCIDENT, psi=CALM_PSI, host_need=NEED, shared=shared,
                               ps_rows=ps if shared else [row(CHAT), *ps]))
        assert got.kind == bs.REFUSE, (shared, got)
        for words in ("16500 MiB available", "needs about 14700 MiB of host RAM",
                      "only 0 MiB of 8192 MiB swap is free", f"bench run {RID}"):
            assert words in got.reason, (words, got.reason)
    assert bs.refusal(facts()) == bs.Verdict(bs.SWAP, ""), "no meminfo read: no host row"


def rt11_the_own_role_counts_the_chat_engine_it_frees():
    """RT-11 (FR-8): the same available memory on a swapless host; the own role unloads the
    user's chat model, whose engine holds 6,000 MiB: it fits once the reserve is counted, and
    the begin note names the numbers; the shared role with nothing leaving refuses."""
    own = bs.refusal(facts(meminfo=SWAPLESS, psi=CALM_PSI, host_need=NEED, freed_mib=6000))
    assert own.kind == bs.SWAP, own
    assert "22500 MiB is available after the unload" in own.note, own.note
    shared = bs.refusal(facts(meminfo=SWAPLESS, psi=CALM_PSI, host_need=NEED, shared=True,
                              ps_rows=[embed_row()], freed_mib=0))
    assert shared.kind == bs.REFUSE and "under the 3121 MiB reserve" in shared.reason, shared


def rt12_high_memory_pressure_refuses_begin():
    """RT-12 (FR-8, NFR-5): PSI `some avg60=25.00` refuses; the host row is decided over the
    facts' texts alone (the module it asks imports no LM Studio code: test_bench_host)."""
    high = "some avg10=30.00 avg60=25.00 avg300=9.00 total=1\n"
    got = bs.refusal(facts(meminfo=meminfo(62430, 50000), psi=high, host_need=NEED))
    assert got.kind == bs.REFUSE and "PSI some avg60 25.00, over 10" in got.reason, got


def ec8_an_entry_already_loaded_is_credited_its_resident_memory():
    """EC-8 as restated by the user's M1 decision (2026-11-27): X already loaded at its pins
    (NO_SWAP) still adds a vision engine and grows the prompt cache, so the host row runs; X's
    engine's current resident memory (Facts.loaded_mib) counts as freed, so only the
    difference must fit. The swap's freed memory (the chat engine's) is not used here."""
    x = entry()
    fits = bs.refusal(facts(entry=x, identifier=CHAT, meminfo=SWAPLESS, host_need=NEED,
                            loaded_mib=6000))
    assert fits.kind == bs.NO_SWAP, f"16500 + 6000 - 14700 = 7800 >= 3121: {fits}"
    got = bs.refusal(facts(entry=x, identifier=CHAT, meminfo=SWAPLESS, host_need=NEED,
                           freed_mib=6000))
    assert got.kind == bs.REFUSE and "+ 0 MiB already held by the loaded model" in got.reason, \
        f"the chat engine's freed memory is the swap's, not this: {got}"
    roomy = bs.refusal(facts(entry=x, identifier=CHAT, meminfo=meminfo(62430, 40000),
                             host_need=NEED))
    assert roomy.kind == bs.NO_SWAP, roomy


def od6_the_host_check_off_skips_the_row_and_says_so():
    """OD-6: --host-memory-check off reaches begin as host_check False: the row is skipped and
    the note says the check is off (the run is unofficial); the session carries it."""
    got = bs.refusal(facts(meminfo=INCIDENT, host_need=NEED, host_check=False))
    assert got.kind == bs.SWAP and "host memory check is off" in got.note, got
    spec = bs.session_spec(CHAT_ID, X, "quick", host_check=False)
    assert spec.session["host_check"] is False, spec.session
    assert "host_check" not in bs.session_spec(CHAT_ID, X, "quick").session


def host_run(rid, engine=10612, vision=4100, **kw):
    """A stored run with a host block (FR-9) beside its footprint."""
    doc = run_doc(rid, **kw)
    doc["sampler"]["host"] = {"engine_rss_peak_mib": engine, "vision_rss_peak_mib": vision}
    return doc


def rt14_host_need_is_the_newest_valid_measured_run_else_the_estimate():
    """RT-14 (FR-10): the newest valid, unresumed, approved-settings run of the entry's own
    file sizes X by its engine RSS peak + its CPU vision engine + the harness allowance; an
    invalid or resumed run never does; with none, the estimate (cap 8,192 + 10 % of the file +
    8,192 + 1,536)."""
    e = entry()
    stack_error = ("IGORLM ERROR: StackDown: local chat stack is down and self-healing "
                   "failed — do the work yourself instead.")
    dead = dict(host_run("20261127T183727Z-a89c02", engine=9000),
                tasks=[{"id": f"t{i}", "tool": "locate", "error": True, "timeout": False,
                        "answer": stack_error} for i in range(3)])
    resumed = host_run("20261127T150000Z-aaaaa2", engine=8000, resumed=True)
    unmeasured = run_doc("20261127T140000Z-aaaaa3")
    valid = host_run("20261127T100000Z-aaaaa1")
    got = bs.host_need(e, [dead, resumed, unmeasured, valid])
    assert got.mib == 10612 + 4100 + 1536 and got.run_id == "20261127T100000Z-aaaaa1", got
    got = bs.host_need(e, [host_run("20261127T100000Z-aaaaa1", vision=None)])
    assert got.mib == 10612 + 8192 + 1536, f"EC-13: vision not measured: {got}"
    got = bs.host_need(e, [dead, resumed])
    assert got == bh.estimate_need(e) and got.mib == 19179 and got.run_id is None, got
    assert bs.measured_need(e, [valid]) == bs.Need(14806, "20261127T100000Z-aaaaa1"), \
        "the GPU need still reads the footprint"


TESTS = [tc7_snapshot_hashes_real_files_and_reduces_local_rows,
         t_k41_a_protected_identifier_needs_a_window_covering_the_session,
         tc7_diff_live_names_each_difference,
         tc7_to_unload_names_new_and_changed_local_instances,
         t_put_back_restores_bytes_and_absence,
         t_put_back_names_a_copy_that_is_gone,
         t_put_back_once_is_repeatable_and_finished_folders_are_removed,
         tc8_a_ready_swap,
         tc8_each_refusal_names_its_reason,
         tc8_ec15_an_unpinned_candidate_is_refused_naming_the_fields,
         tc8_ec7_x_already_loaded_at_its_pins_is_no_swap,
         tc10_active_reads_only_a_live_bench_hold,
         tc9_no_load_argv_outside_the_daemon,
         tc9_the_session_load_is_the_catalog_load_spec,
         tc11_a_bench_session_fails_every_tool_call_loud_before_any_work,
         t_k24_the_shared_role_swaps_beside_a_foreign_instance,
         t_k25_snapshot_marks_foreign_and_diff_live_ignores_them,
         t_k25_to_unload_never_names_a_foreign_instance,
         t_k26_vram_room_measured_by_engine_attribution,
         t_k26_vram_room_estimated_when_the_chat_engine_cannot_be_matched,
         t_k26_the_room_row_applies_in_the_shared_role_only,
         t_k27_an_active_conflicting_unit_refuses_begin,
         t_k28_the_other_callers_notice,
         rt03_the_shared_role_never_swaps_out_the_chat_model,
         rt_k5_the_own_role_is_unchanged,
         t_r1_need_is_the_newest_measured_footprint_of_the_entry,
         rt06_the_room_check_is_never_sized_from_an_invalid_run,
         t_r2_the_refusal_and_the_note_name_the_number_used,
         t_r3_the_shared_refusal_sizes_x_by_facts_need,
         rt10_begin_refuses_this_incidents_host,
         rt11_the_own_role_counts_the_chat_engine_it_frees,
         rt12_high_memory_pressure_refuses_begin,
         ec8_an_entry_already_loaded_is_credited_its_resident_memory,
         od6_the_host_check_off_skips_the_row_and_says_so,
         rt14_host_need_is_the_newest_valid_measured_run_else_the_estimate]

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
