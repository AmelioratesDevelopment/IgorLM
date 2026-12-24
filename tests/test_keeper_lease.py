#!/usr/bin/env python3
"""feature_shared_lmstudio_keeper Phase 7: the keeper lease writer (FR-K23..FR-K25, FR-K28's
lease part, NFR-K9..NFR-K11, NFR-K13).

Why this exists: on a shared host the owner's watchdog (another system) reloads the chat model
by itself. It may defer that to IgorLM's keeper only while a signal says the keeper is alive
and in charge. The keeper lease is that signal: a small JSON file the keeper thread rewrites at
its start, at the end of every tick, before a load and at stop, projected from the keeper's own
state record, with an expiry the watchdog can trust (contract v1, plan A.5). Phase 7 writes it;
Phase 8 (FR-K26, FR-K27, FR-K33, FR-K36) reads the watchdog's acknowledgement: a lease partner
stops standing the keeper down only while the handshake is live, a shared host's keeper reads
its verdict from REST (no `lms` on a stand-down tick), and the surfaces show the lease.

Pinned:
  * T-K32, NFR-K10: lease_doc() for every state, its expiry per publish point (A.4.3), never
    more than LEASE_MAX_S ahead; `in_charge` false only for `released`,
  * T-K33: publish(): 0644, atomic (no temp file left), replaced, the reason cut to 200, at
    most 4096 bytes,
  * T-K34, EC-K12, EC-K13, NFR-K13: lease_path() and the writer's directory rule (IgorLM
    makes `igorlm/`, never a missing parent); a failed write is one journal line per error
    change and a surfaced error,
  * T-K35 (lease part), FR-K28: lmstudio_owner.parse of `[lmstudio.lease]`,
  * T-K36, NFR-K12 (pure, ahead of Phase 8): read_ack() and handshake(),
  * T-K42: lease_state()'s table, the claim timeout and its retry,
  * T-K46: startup_release(),
  * T-K47: the lease copies the keeper record's fields verbatim and adds no second pid/start,
  * the bounds: ACTION_BOUND_S >= the named timeouts of one keeper load (server.py), and
    TICK_BOUND_S >= one tick's bounded reads,
  * RT-K7, NFR-K9: without `[lmstudio.lease]` no writer is wired and no lease is written,
  * TM-K12 (writer part): the Driver publishes `starting` at start(), once per tick after the
    record (`seq` + 1), `loading` before the load port runs, and `stopping` at stop().
Phase 8:
  * T-K48, EC-K21, A.11 Q5: rest_rows() over /api/v1/models grades as the equivalent `lms ps`
    rows; the kept model is matched by identifier only (an LM Link peer's same-key instance
    is absent, not ok); a missing `parallel` is not checked; a failed read is unknown,
  * T-K49: the reader choice (foreign_owned: REST; own: `lms ps`),
  * T-K36 (Writer part): Writer.handshake() over real ack files (FR-K26's four conditions),
  * T-K42 (Decision 2): a live handshake ends the claiming period; a lost one starts a new
    one, released after ack_ttl_s and retried with a new claim after CLAIM_RETRY_S;
    `claimed_at` only while claiming,
  * T-K44, FR-K33: lease_view()/lease_line()'s four wordings and the status lines' lease line;
    file_handshake() for a process without the Writer; Home's lease and window lines from
    the real files,
  * TM-K12 (handshake/REST part): beside an active partner nothing loads until a matching
    ack exists, and the stand-down ticks run no `lms`; a shared-role tick calls the REST
    reader and not ps_rows (healthy, conflicting, a failed read); an own host keeps `lms ps`;
    EC-K22 (REST absent, the action-time `lms ps` ok: Skip, no attempt); a hold's end reaches
    the lease's hold_until (Phase 7's M1),
  * RT-K7: without [lmstudio.lease] the conflicting text is unchanged and no lease line shows.
bug_keeper_lease_laptop_lows (L-K8b):
  * RT-B1, RT-B2: on the keeper's own check the handshake's reason describes the lease that
    check publishes (the retry check: "has not acknowledged"; the release check: "released"),
  * RT-B3: server._lease_handshake judges that on the check's clock (tick=), not time.time(),
  * RT-B4: bench and setup reads (record=False) and file_handshake are unchanged,
  * RTM-B1: IT-K8's laptop sequence through the Driver: the keeper detail and the lease agree
    on every check.

HERMETIC: the staging is test_lmstudio_owner.py's, through test_keeper.py's TM-K9 harness
(imported, so it runs first). Every lease path is under a temp directory; XDG_RUNTIME_DIR is
passed to lease_path() as an argument, never read from this process's environment. No real
`lms`, systemctl, LM Studio, runtime directory or service is touched.

MOCKING (RULE 5): TM-K12 is APPROVED by the user 2026-11-30 (OD-K20). Its writer part reuses
the approved TM-K9 doubles exactly as test_keeper.py's keeper_host() builds them: FakeLms (with
its existing `block` option, RTM-B1's, so the lease is read while `lms load` runs), the
server._url_ok stub, the fake clock, and TM-K1's launcher recorder answering "active". The lease
path is a real temp file. Everything else here uses no double: pure functions over plain data,
and real files in temp directories with `now`, `env` and `uid` passed in. The writer's log port
is a plain list's append (the journal lines, captured), and its window port is always the real
keeper_lease.window_until: over a real temp state dir, or over state_dir None for a read that
fails (gate C1: no stand-in). TM-K12's handshake/REST part (APPROVED 2026-11-30) uses the same
TM-K9 doubles and TM-K1's recorder through keeper_host(), plus the REST reader on the keeper's
Ports with fixture documents (test_keeper.RestReader); the ack and lease files are real temp
files, the claims are the Writer's own (read back from the lease file), and the server's
_KEEPER_LEASE is set to a real Writer for the block, as _start_keeper sets it. The retried-load
refresh (user decision 2026-11-30) forces the retry with FakeLms's own per-call `load` answers
(CUDA out of memory, then RTM-B1's `block`) and a local vision row in its `ps` answer, at
server._chat_load_with_recovery; the Driver's full action is not driven there, because
_load_chat would then start a vision resolution that only a new stand-in could hold off.
The closing gate's items (gate M1, L1-L4, N1) use the same doubles or none: the released-claim
and confirm-backoff Driver tests are keeper_host() ticks; the unwired-keeper test sets the
server's _KEEPER to a real Driver over those doubles (real wiring, as _KEEPER_LEASE above); the
unreadable-partner test is TM-K1's approved recorder answering `systemctl is-active` with
nothing; the crafted stamps are real files.
RTM-B1 of bug_keeper_lease_laptop_lows is APPROVED by the user 2026-12-01 for the Driver's
end-to-end laptop sequence only: it reuses keeper_host()'s approved doubles (FakeLms, the
_url_ok stub, the fake clock, the captured log, TM-K1's launcher recorder, TM-K12's
RestReader) and no other. RT-B1..RT-B4 use no double: the real Writer over temp files, and
for RT-B3 the server's _KEEPER_LEASE set to that real Writer, as _start_keeper sets it.

THE WINDOWS PORT. The suite runs on both systems; what a guarantee rests on differs, and each
test says which. Identities come from the host layer (ME: a uid on Linux, a SID on Windows).
The lease files' rules are staged with what each system has: a symbolic link (where this user
may make one), a FIFO on Linux and a named pipe on Windows (multiprocessing's own listener),
an identity of no account, a file of the operating system's own for "the administrator's
file", and a directory that refuses new files (mode 0555 on Linux; on Windows a deny rule
that the system's own icacls adds and removes). T-K34's Linux paths are asserted unchanged
on Linux and the Windows location beside them; modes are asserted where modes are what
protects a file, and on Windows the inherited access list is
(t_port_who_may_write_the_lease, t_port_whose_file_an_ack_may_be). Real paths in a TOML
table are written as literal strings. No double is added here; the staging's "this host has
units" stand-in is test_lmstudio_owner.py's, described there.

Run: .venv/bin/python tests/test_keeper_lease.py (from the repo root)
"""
import ast
import contextlib
import functools
import inspect
import json
import os
import re
import stat
import subprocess
import sys
import tempfile
import textwrap
import threading
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))
import test_keeper as tk  # noqa: E402  the TM-K9 harness (and, through it, the staging)
from igorlm import keeper as kp  # noqa: E402
from igorlm import lmstudio_jobs  # noqa: E402
from igorlm import lmstudio_owner as lo  # noqa: E402
from igorlm import server  # noqa: E402
from igorlm.hostos import WINDOWS  # noqa: E402
from igorlm.hostos import files as hostfiles  # noqa: E402
from igorlm.hostos import paths as hostpaths  # noqa: E402
from igorlm.hostos import procs as hostprocs  # noqa: E402
try:
    from igorlm import keeper_lease as kl  # noqa: E402
except ImportError:                  # red phase: the module does not exist yet
    kl = None

ot = tk.ot
ME = hostprocs.me()                  # this user's identity: a uid on Linux, a SID on Windows
NOW = tk.NOW
IDENT = "kept-chat"
TIMER = "system:lmstudio-health.timer"
OTHER = "user:lmstudio-model-pin.timer"
CLAIM = "9f2c4e7a1b3d5f60"
HEX16 = re.compile(r"[0-9a-f]{16}")
RECORD_COPIES = ("keeper_pid", "keeper_started", "keeper_start_ticks", "tick", "verdict", "rule",
                 "unit", "first_by", "error", "error_at")


def _text(who):
    """An identity in words, or "-" when there is none."""
    return "-" if who is None else hostpaths.owner_text(who)


def _resolved(path):
    """How `path` resolves, in few characters: "same", or the front of the resolved path up
    to where it meets the one given again, then "..." (a short name or a junction changes
    the front: `D:\\TEMPOR~1\\x\\y` -> `D:\\temporary\\...`)."""
    real = os.path.realpath(path)
    if os.path.normcase(real) == os.path.normcase(path):
        return "same"
    given, got = path.split(os.sep), real.split(os.sep)
    while len(given) > 1 and len(got) > 1 and \
            os.path.normcase(given[-1]) == os.path.normcase(got[-1]):
        given.pop()
        got.pop()
    return os.sep.join(got + ["..."]) if len(got) < len(real.split(os.sep)) else real


def _owner_facts(path, asked=None):
    """The facts keeper_lease's ownership rule decides on for `path`, as ONE compact line
    (about 160 characters): the owner in words, whether it is the administrator, this user,
    who else asked, and the path as given and as resolved."""
    owner = hostpaths.owner(path)
    other = "" if asked is None or asked == ME else " asked=another"
    return (f"facts: owner={_text(owner)} admin={hostpaths.administrator(owner)} "
            f"me={_text(ME)}{other} path={path} real={_resolved(path)}")


def check(ok, message, facts):
    """Assert `ok`. A failure's message ENDS with one line of the facts the rule decided on
    (`facts`, or what it returns when it is callable): the hosted runs show only the first
    and the last line of a failing case."""
    if not ok:
        raise AssertionError(f"{message}\n{facts() if callable(facts) else facts}")


def lease_cfg(**kw):
    base = dict(ack_file="/run/test-keeper-ack.json", partners=(TIMER,))
    base.update(kw)
    return lo.LeaseConfig(**base)


def record(**kw):
    """A keeper state record after a healthy tick (keeper.fresh_state() shape)."""
    rec = kp.fresh_state()
    rec.update(verdict=kp.HEALTHY, rule="ok", detail=f"{IDENT} is loaded (context 172032, "
                                                     "parallel 1)",
               tick=NOW, keeper_pid=4242, keeper_started=NOW - 600.0, keeper_start_ticks=98765,
               first_by=NOW - 540.0, loads=[NOW - 900.0])
    rec.update(kw)
    return rec


def target():
    return kp.Target(IDENT, 172032, 1, f"lms load key --identifier {IDENT}")


MODELS = [{"identifier": IDENT, "context": 172032, "parallel": 1}]


def claim(**kw):
    base = dict(id=CLAIM, seq=418)
    base.update(kw)
    return kl.Claim(**base)


def state_of(point=None, rec=None, cfg=None, c=None, now=NOW):
    return kl.lease_state(point or kp.LEASE_TICK, rec if rec is not None else record(),
                          cfg or lease_cfg(), c or claim(), now)


# ---- T-K32 / T-K47: the document -----------------------------------------------------------------
def t_k32_the_keeping_document_exactly():
    rec = record()
    ls = state_of()
    doc = kl.lease_doc(rec, ls, claim(), kl.Publish(kp.LEASE_TICK, NOW, MODELS))
    expected = {"schema": 1, "kind": "igorlm-keeper-lease", "claim": CLAIM, "seq": 418,
                "written_at": NOW, "expires_at": NOW + 246.0, "in_charge": True,
                "state": "keeping",
                "reason": f"keeper healthy: {IDENT} is loaded (context 172032, parallel 1)",
                "models": MODELS, "hold_until": None, "window_until": None,
                "claimed_at": None, **{k: rec[k] for k in RECORD_COPIES}}
    assert doc == expected, json.dumps(doc, indent=1)
    assert kl.TICK_BOUND_S == 120 and kl.LEASE_SLACK_S == 60 and kl.LEASE_MAX_S == 1800
    assert kl.RESTART_GRACE_S == 300 and kl.CLAIM_RETRY_S == 900


def t_k32_expiry_per_publish_point_and_the_cap():
    rec = record(first_by=NOW + 61.0)
    cases = {kp.LEASE_START: NOW + 61.0 + 180.0, kp.LEASE_TICK: NOW + 246.0,
             kp.LEASE_LOADING: NOW + min(kl.LOAD_ATTEMPT_BOUND_S + 180.0, kl.LEASE_MAX_S),
             kp.LEASE_STOP: NOW + 300.0}
    for point, want in cases.items():
        doc = kl.lease_doc(rec, state_of(point, rec), claim(), kl.Publish(point, NOW, MODELS))
        assert doc["expires_at"] == want, (point, doc["expires_at"] - NOW, want - NOW)
        assert 0 < doc["expires_at"] - doc["written_at"] <= kl.LEASE_MAX_S, point   # NFR-K10
    # stop never shortens a longer lease already published (a load in flight: Task 7.3)
    loading_exp = NOW + 1500.0
    doc = kl.lease_doc(rec, state_of(kp.LEASE_STOP, rec), claim(),
                       kl.Publish(kp.LEASE_STOP, NOW + 10, MODELS, prior_expires=loading_exp))
    assert doc["expires_at"] == loading_exp, doc["expires_at"]
    # a start record whose first check is far away, or missing, is still bounded
    for first_by in (NOW + 5000.0, 0.0):
        r = record(first_by=first_by)
        doc = kl.lease_doc(r, state_of(kp.LEASE_START, r), claim(),
                           kl.Publish(kp.LEASE_START, NOW, MODELS))
        assert NOW < doc["expires_at"] <= NOW + kl.LEASE_MAX_S, (first_by, doc["expires_at"])
    # a stop just after a long loading lease: capped too
    doc = kl.lease_doc(rec, state_of(kp.LEASE_STOP, rec), claim(),
                       kl.Publish(kp.LEASE_STOP, NOW, MODELS, prior_expires=NOW + 9999.0))
    assert doc["expires_at"] == NOW + kl.LEASE_MAX_S, doc["expires_at"]


def t_k32_every_state_and_in_charge():
    # `until` on a held record: lease_doc copies it as hold_until. The keeper's held Decision
    # does not carry the hold's end yet (gate M1, deferred to Phase 8), so production writes
    # null there today.
    held = record(verdict=kp.STAND_DOWN, rule="held", detail="a bench session holds LM Studio",
                  until=NOW + 1200.0)
    conflicting = record(verdict=kp.STAND_DOWN, rule="conflicting", unit=TIMER,
                         detail=f"{TIMER} is active", would="healthy")
    loading = kp.loading(record(), kp.Decision(kp.LOAD, "absent", "load"),
                         tk.facts(target=target()), NOW)
    cases = [(kp.LEASE_START, record(), "starting"), (kp.LEASE_TICK, record(), "keeping"),
             (kp.LEASE_TICK, conflicting, "claiming"), (kp.LEASE_LOADING, loading, "loading"),
             (kp.LEASE_TICK, held, "held"), (kp.LEASE_STOP, record(), "stopping"),
             (kp.LEASE_TICK, record(verdict=kp.FAULT, rule="cap", detail="3 loads"), "released")]
    for point, rec, want in cases:
        ls = state_of(point, rec)
        doc = kl.lease_doc(rec, ls, claim(), kl.Publish(point, NOW, MODELS))
        assert doc["state"] == want, (point, want, doc["state"], doc["reason"])
        assert doc["in_charge"] is (want != "released"), doc
        assert doc["reason"] and len(doc["reason"]) <= kl.REASON_MAX, doc["reason"]
    doc = kl.lease_doc(held, state_of(kp.LEASE_TICK, held), claim(),
                       kl.Publish(kp.LEASE_TICK, NOW, MODELS))
    assert doc["hold_until"] == NOW + 1200.0, doc
    doc = kl.lease_doc(loading, state_of(kp.LEASE_LOADING, loading), claim(),
                       kl.Publish(kp.LEASE_LOADING, NOW, MODELS))
    assert doc["reason"].startswith(f"loading {IDENT} (context 172032"), doc["reason"]
    assert doc["verdict"] == kp.LOADING, doc
    start = record(first_by=NOW + 61.0)              # a start record: the first check ahead
    doc = kl.lease_doc(start, state_of(kp.LEASE_START, start), claim(),
                       kl.Publish(kp.LEASE_START, NOW, MODELS))
    assert kp.hhmmss(NOW + 61.0) in doc["reason"], doc["reason"]


def t_k47_the_record_fields_are_copied_and_no_second_pid_or_start():
    rec = record(unit=TIMER, error="ValueError: x", error_at=NOW - 5.0)
    doc = kl.lease_doc(rec, state_of(), claim(), kl.Publish(kp.LEASE_TICK, NOW + 3, MODELS))
    for k in RECORD_COPIES:
        assert doc[k] == rec[k], (k, doc[k], rec[k])
    extra = [k for k in doc if ("pid" in k or "start" in k) and k not in RECORD_COPIES]
    assert extra == [], extra
    # a record without the lifecycle fields (an older file) copies as null, never invented
    doc = kl.lease_doc({}, state_of(kp.LEASE_TICK, {}), claim(),
                       kl.Publish(kp.LEASE_TICK, NOW, []))
    assert all(doc[k] is None for k in RECORD_COPIES), doc


def t_the_document_satisfies_the_contract_w1_types():
    """A.5 W1's required fields and their types, for every state."""
    for point, rec in ((kp.LEASE_START, record()), (kp.LEASE_TICK, record()),
                       (kp.LEASE_STOP, record()),
                       (kp.LEASE_TICK, record(rule="ineligible", verdict=kp.OFF))):
        doc = kl.lease_doc(rec, state_of(point, rec), claim(), kl.Publish(point, NOW, MODELS))
        types = {"schema": int, "kind": str, "claim": str, "seq": int, "written_at": float,
                 "expires_at": float, "in_charge": bool, "state": str, "models": list}
        for k, t in types.items():
            assert isinstance(doc[k], t) and not (t is int and isinstance(doc[k], bool)), (k, doc)
        assert all(isinstance(m, dict) and isinstance(m["identifier"], str)
                   for m in doc["models"]), doc
        assert doc["expires_at"] - doc["written_at"] <= 1800 and doc["written_at"] <= NOW + 60


# ---- T-K42: the state table ---------------------------------------------------------------------
def t_k42_lease_state_table():
    sd = dict(verdict=kp.STAND_DOWN)
    released = [record(verdict=kp.FAULT, rule="cap", detail="3 loads in the last hour"),
                record(verdict=kp.OFF, rule="ineligible", detail="keeper off"),
                record(verdict=kp.OFF, rule="no-target", detail="no chat model"),
                record(rule="conflicting", unit=OTHER, detail=f"{OTHER} is active", **sd)]
    for rec in released:
        ls = state_of(rec=rec)
        assert ls.state == kl.RELEASED and not ls.in_charge, (rec["rule"], ls)
    assert "fault" in state_of(rec=released[0]).reason, "OD-K16: a fault releases, and says so"
    assert OTHER in state_of(rec=released[3]).reason and "partner" in state_of(
        rec=released[3]).reason
    for rule in ("held", "freed"):
        ls = state_of(rec=record(rule=rule, detail="held", until=NOW + 60, **sd))
        assert ls.state == kl.HELD and ls.in_charge and ls.hold_until == NOW + 60, (rule, ls)
    assert state_of(rec=record(rule="held", detail="h", **sd)).hold_until is None, "unknown"
    for rule in ("api-down", "owner-busy", "gpu-busy", "resolving", "unknown", "recheck",
                 "protected-drift"):
        assert state_of(rec=record(rule=rule, detail="x", **sd)).state == kl.KEEPING, rule
    for verdict, rule in ((kp.LOAD, "load"), (kp.RELOAD, "reload"), (kp.BACKOFF, "backoff"),
                          (kp.HEALTHY, "ok")):
        assert state_of(rec=record(verdict=verdict, rule=rule)).state == kl.KEEPING, rule


def t_k42_claiming_times_out_and_is_retried():
    rec = record(rule="conflicting", unit=TIMER, detail=f"{TIMER} is active",
                 verdict=kp.STAND_DOWN)
    cfg = lease_cfg(ack_ttl_s=300)
    ls = state_of(rec=rec, cfg=cfg, c=claim(claiming_since=0.0))
    assert ls.state == kl.CLAIMING and ls.in_charge and ls.retry_at == 0.0, ls
    assert TIMER in ls.reason and "acknowledge" in ls.reason, ls.reason
    ls = state_of(rec=rec, cfg=cfg, c=claim(claiming_since=NOW - 300.0))
    assert ls.state == kl.CLAIMING, "exactly ack_ttl_s old: still claiming"
    ls = state_of(rec=rec, cfg=cfg, c=claim(claiming_since=NOW - 301.0))
    assert ls.state == kl.RELEASED and ls.retry_at == NOW + kl.CLAIM_RETRY_S, ls
    assert "has not acknowledged" in ls.reason and kp.hhmmss(NOW + 900)[:5] in ls.reason, ls
    ls = state_of(rec=rec, cfg=cfg, c=claim(retry_at=NOW + 10.0))
    assert ls.state == kl.RELEASED and ls.retry_at == NOW + 10.0, "waiting for the retry"
    ls = state_of(rec=rec, cfg=cfg, c=claim(retry_at=NOW - 1.0))
    assert ls.state == kl.CLAIMING, "the retry is due: claim again"
    ls = state_of(rec=rec, cfg=cfg, c=claim(claiming_since=NOW - 999.0, acked=True))
    assert ls.state == kl.RELEASED, "H1: a conflicting tick is not deferred, acked or not"


# ---- T-K34 / EC-K12 / EC-K13: where, and the directory rule --------------------------------------
def t_k34_lease_path():
    """Where the lease lives. The configured file wins and an absolute XDG_RUNTIME_DIR is
    used on both systems; without one the lease lies under the user's runtime directory as
    the system has it: /run/user/<uid> on Linux (the first block, unchanged), .local\\state
    under the user profile on Windows, which is IgorLM's state directory there."""
    assert kl.lease_path(lease_cfg(file="/srv/x/lease.json"), {"XDG_RUNTIME_DIR": "/r"},
                         1000) == "/srv/x/lease.json", "the configured file wins"
    if not WINDOWS:
        assert kl.lease_path(lease_cfg(), {"XDG_RUNTIME_DIR": "/run/user/77"}, 1000) == \
            "/run/user/77/igorlm/keeper-lease.json"
        assert kl.lease_path(lease_cfg(), {}, 1000) == "/run/user/1000/igorlm/keeper-lease.json"
        assert kl.lease_path(lease_cfg(), {"XDG_RUNTIME_DIR": ""}, 5) == \
            "/run/user/5/igorlm/keeper-lease.json", "empty: unset"
        assert kl.lease_path(lease_cfg(), {"XDG_RUNTIME_DIR": "rel/dir"}, 5) == \
            "/run/user/5/igorlm/keeper-lease.json", "relative: invalid, so unset"
    else:
        profile = {"USERPROFILE": "D:\\profiles\\someone"}
        default = "D:\\profiles\\someone\\.local\\state\\igorlm\\keeper-lease.json"
        assert kl.lease_path(lease_cfg(), {"XDG_RUNTIME_DIR": "D:\\rt", **profile}, ME) == \
            "D:\\rt\\igorlm\\keeper-lease.json"
        assert kl.lease_path(lease_cfg(), profile, ME) == default
        assert kl.lease_path(lease_cfg(), {"XDG_RUNTIME_DIR": "", **profile}, ME) == default, \
            "empty: unset"
        assert kl.lease_path(lease_cfg(), {"XDG_RUNTIME_DIR": "rel\\dir", **profile}, ME) == \
            default, "relative: invalid, so unset"
        # A path with no drive (or a drive and no root) depends on where the daemon stands:
        # never absolute, whatever this Python's own isabs says (3.11 and 3.12 call the
        # first two absolute, 3.13 does not): hostpaths.absolute is the one rule.
        for loose in ("/run/user/77", "\\rt", "D:rt"):
            got = kl.lease_path(lease_cfg(), {"XDG_RUNTIME_DIR": loose, **profile}, ME)
            check(got == default, f"{loose!r} is not an absolute path here",
                  f"facts: python={sys.version_info[0]}.{sys.version_info[1]} given={loose!r} "
                  f"absolute={hostpaths.absolute(loose)} isabs={os.path.isabs(loose)} "
                  f"got={got}")
        assert "S-1-" not in default, "the identity is no part of the path there"
    # the same rule on both: an absolute runtime directory of this system, then igorlm/
    with tempfile.TemporaryDirectory() as runtime:
        assert kl.lease_path(lease_cfg(), {"XDG_RUNTIME_DIR": runtime}, ME) == \
            os.path.join(runtime, "igorlm", "keeper-lease.json")
    # the server's own default (this process's environment) is under the staged home, in the
    # directory the keeper's state file is in on Windows, and never under the real profile
    here = kl.lease_path(lease_cfg(), {k: v for k, v in os.environ.items()
                                       if k != "XDG_RUNTIME_DIR"}, ME)
    assert here == os.path.join(hostpaths.runtime_dir(ME, os.environ), "igorlm",
                                "keeper-lease.json"), here
    if WINDOWS:
        assert os.path.dirname(here) == os.path.expanduser(os.path.join(
            "~", ".local", "state", "igorlm")), here


def t_k34_the_igorlm_dir_is_made_but_never_a_missing_parent():
    with tempfile.TemporaryDirectory() as tmp:
        runtime = os.path.join(tmp, "run-user")
        path = kl.lease_path(lease_cfg(), {"XDG_RUNTIME_DIR": runtime}, 1000)
        journal = []
        w = kl.Writer(lease_cfg(), path, journal.append)
        assert w.at(kp.LEASE_START, record(), target(), NOW) is False
        assert not os.path.exists(runtime), "EC-K12: the missing parent is never created"
        assert not w.wrote_ok and runtime in w.error, w.error
        assert len(journal) == 1 and "keeper lease not written" in journal[0], journal
        assert w.at(kp.LEASE_TICK, record(), target(), NOW + 60) is False
        assert len(journal) == 1, "one journal line per error change, not per tick"
        os.mkdir(runtime, 0o700)
        assert w.at(kp.LEASE_TICK, record(), target(), NOW + 120) is True
        mode = stat.S_IMODE(os.stat(os.path.join(runtime, "igorlm")).st_mode)
        # where mode bits are what protects a file (Linux); Windows has none: the directory
        # inherits the access list of the one above, which t_port_who_may_write_the_lease
        # pins there
        assert mode == 0o755 or not hostfiles.MODES_ENFORCED, oct(mode)
        assert w.wrote_ok and w.error == "", w.error
        assert len(journal) == 2 and "written again" in journal[1], journal
        # a configured file in a directory that does not exist: an error, nothing created
        cfg = lease_cfg(file=os.path.join(tmp, "absent", "lease.json"))
        w = kl.Writer(cfg, cfg.file, journal.append)
        assert w.at(kp.LEASE_START, record(), target(), NOW) is False
        assert not os.path.exists(os.path.join(tmp, "absent"))


@contextlib.contextmanager
def _no_new_files(d):
    """The directory `d` refuses new files for the block (fault injection through the real
    filesystem, no double). Linux: mode 0555. Windows has no mode bits: the system's own
    icacls adds an access rule that denies this user "add file" on `d`, and removes it."""
    if not WINDOWS:
        os.chmod(d, 0o555)
        try:
            yield
        finally:
            os.chmod(d, 0o755)
        return
    rule = [f"*{ME}:(WD)"]
    subprocess.run(["icacls", d, "/deny", *rule], check=True, capture_output=True)
    try:
        yield
    finally:
        subprocess.run(["icacls", d, "/remove:d", f"*{ME}"], check=True, capture_output=True)


def t_ec_k13_an_unwritable_directory_is_a_surfaced_error():
    with tempfile.TemporaryDirectory() as tmp:
        d = os.path.join(tmp, "igorlm")
        os.mkdir(d)
        with _no_new_files(d):
            journal = []
            w = kl.Writer(lease_cfg(), os.path.join(d, kl.FILE_NAME), journal.append)
            assert w.at(kp.LEASE_START, record(), target(), NOW) is False
            assert not w.wrote_ok and w.error, w.error
            assert len(journal) == 1 and "Permission denied" in journal[0], journal
            assert os.listdir(d) == [], "no fallback location, no temp file"


# ---- T-K33: publish() ----------------------------------------------------------------------------
def t_k33_publish_is_atomic_0644_bounded():
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "igorlm", kl.FILE_NAME)
        os.mkdir(os.path.dirname(path))
        rec = record(detail="x" * 5000)
        doc = kl.lease_doc(rec, state_of(rec=rec), claim(), kl.Publish(kp.LEASE_TICK, NOW, MODELS))
        assert len(doc["reason"]) == kl.REASON_MAX == 200, len(doc["reason"])
        kl.publish(path, doc)
        assert stat.S_IMODE(os.stat(path).st_mode) == 0o644 or not hostfiles.MODES_ENFORCED
        assert os.listdir(os.path.dirname(path)) == [kl.FILE_NAME], "no temp file left behind"
        assert os.path.getsize(path) <= kl.DOC_MAX == 4096
        with open(path) as f:
            assert json.load(f) == doc
        kl.publish(path, dict(doc, seq=419))
        with open(path) as f:
            assert json.load(f)["seq"] == 419, "the second publish replaces the first"
        assert os.listdir(os.path.dirname(path)) == [kl.FILE_NAME]
        big = dict(doc, models=[{"identifier": "m" * 5000}])
        try:
            kl.publish(path, big)
            raise AssertionError("a document over 4096 bytes was written")
        except kl.LeaseError as e:
            assert "4096" in str(e), e
        with open(path) as f:
            assert json.load(f)["seq"] == 419, "the oversized document left the file alone"
    # the reason is one printable line
    rec = record(detail="line one\nline\ttwo \x07bell")
    doc = kl.lease_doc(rec, state_of(rec=rec), claim(), kl.Publish(kp.LEASE_TICK, NOW, MODELS))
    assert doc["reason"].isprintable() and "line one line two bell" in doc["reason"], doc


# ---- the writer: claim and seq -------------------------------------------------------------------
def _read(path):
    with open(path) as f:
        return json.load(f)


def t_the_writer_claims_counts_and_renews_after_a_release():
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, kl.FILE_NAME)
        journal = []
        w = kl.Writer(lease_cfg(), path, journal.append)
        assert w.at(kp.LEASE_START, record(), target(), NOW)
        first = _read(path)
        assert HEX16.fullmatch(first["claim"]) and first["seq"] == 1, first
        assert first["state"] == "starting" and first["models"] == MODELS, first
        assert any(path in line for line in journal), "the first write names the path"
        w.at(kp.LEASE_TICK, record(), target(), NOW + 60)
        doc = _read(path)
        assert (doc["claim"], doc["seq"], doc["state"]) == (first["claim"], 2, "keeping"), doc
        off = record(verdict=kp.OFF, rule="ineligible", detail="keeper off")
        w.at(kp.LEASE_TICK, off, None, NOW + 120)
        doc = _read(path)
        assert (doc["state"], doc["in_charge"], doc["claim"], doc["seq"]) == \
            ("released", False, first["claim"], 3), doc
        w.at(kp.LEASE_TICK, record(), target(), NOW + 180)
        doc = _read(path)
        assert doc["in_charge"] and doc["claim"] != first["claim"] and doc["seq"] == 1, \
            "after a release, a new claim"
        second = doc["claim"]
        w.at(kp.LEASE_START, record(), target(), NOW + 240)
        doc = _read(path)
        assert doc["claim"] not in (first["claim"], second) and doc["seq"] == 1, \
            "every start makes a new claim"


def t_the_writer_times_a_claim_out_and_retries():
    conflicting = record(rule="conflicting", unit=TIMER, detail=f"{TIMER} is active",
                         verdict=kp.STAND_DOWN)
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, kl.FILE_NAME)
        w = kl.Writer(lease_cfg(ack_ttl_s=300), path, [].append)
        w.at(kp.LEASE_START, record(), target(), NOW)
        claim1 = _read(path)["claim"]
        t = NOW + 60
        w.at(kp.LEASE_TICK, conflicting, target(), t)
        assert _read(path)["state"] == "claiming"
        w.at(kp.LEASE_TICK, conflicting, target(), t + 300)
        assert _read(path)["state"] == "claiming", "300 s of claiming: not yet"
        w.at(kp.LEASE_TICK, conflicting, target(), t + 301)
        doc = _read(path)
        assert doc["state"] == "released" and doc["claim"] == claim1, doc
        w.at(kp.LEASE_TICK, conflicting, target(), t + 301 + 899)
        assert _read(path)["state"] == "released", "the retry waits CLAIM_RETRY_S"
        w.at(kp.LEASE_TICK, conflicting, target(), t + 301 + 900)
        doc = _read(path)
        assert doc["state"] == "claiming" and doc["claim"] != claim1 and doc["seq"] == 1, doc
        w.at(kp.LEASE_TICK, conflicting, target(), t + 301 + 900 + 300)
        assert _read(path)["state"] == "claiming", "the new claim's own ttl counts from now"


def t_stop_is_sticky_and_keeps_the_longer_expiry():
    loading = kp.loading(record(), kp.Decision(kp.LOAD, "absent", "load"),
                         tk.facts(target=target()), NOW)
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, kl.FILE_NAME)
        w = kl.Writer(lease_cfg(), path, [].append)
        w.at(kp.LEASE_START, record(), target(), NOW)
        w.at(kp.LEASE_LOADING, loading, target(), NOW)
        long_exp = _read(path)["expires_at"]
        assert w.at(kp.LEASE_STOP, record(), target(), NOW + 5)
        doc = _read(path)
        assert doc["state"] == "stopping" and doc["expires_at"] == long_exp, doc
        assert doc["in_charge"] is True, "a clean stop is not a release (A.4.2)"
        w.at(kp.LEASE_TICK, record(), target(), NOW + 30)       # the load returned after stop
        assert _read(path)["state"] == "stopping", "nothing replaces stopping but a new start"
        w.at(kp.LEASE_START, record(), target(), NOW + 40)
        assert _read(path)["state"] == "starting"


def t_stop_after_a_release_never_takes_control_back():
    """Gate H1: a keeper that released its lease (fault, ineligible, a non-partner unit, a
    claim timed out) and then stops writes no `stopping` lease and mints no claim: the
    watchdog keeps the control the release handed it."""
    releasing = [record(verdict=kp.FAULT, rule="cap", detail="3 loads"),
                 record(verdict=kp.OFF, rule="ineligible", detail="off"),
                 record(verdict=kp.STAND_DOWN, rule="conflicting", unit=OTHER, detail="x")]
    for rec in releasing:
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, kl.FILE_NAME)
            w = kl.Writer(lease_cfg(), path, [].append)
            w.at(kp.LEASE_START, record(), target(), NOW)
            w.at(kp.LEASE_TICK, rec, target(), NOW + 60)
            released = _read(path)
            assert released["in_charge"] is False, (rec["rule"], released)
            w.at(kp.LEASE_STOP, record(), target(), NOW + 70)
            assert _read(path) == released, (rec["rule"], _read(path))
            w.at(kp.LEASE_TICK, record(), target(), NOW + 80)
            assert _read(path) == released, "stopped: nothing but a start writes again"
            w.at(kp.LEASE_START, record(), target(), NOW + 90)
            assert _read(path)["state"] == "starting"


def t_k42_the_claim_timer_spans_the_whole_claim():
    """Gate M3: an in-charge tick between two claiming ticks (a hold, the API down) neither
    restarts the ack_ttl_s timer nor skips the CLAIM_RETRY_S wait (A.4.6's bounded stall)."""
    conflicting = record(rule="conflicting", unit=TIMER, detail=f"{TIMER} is active",
                         verdict=kp.STAND_DOWN)
    held = record(rule="held", verdict=kp.STAND_DOWN, detail="a hold")
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, kl.FILE_NAME)
        w = kl.Writer(lease_cfg(ack_ttl_s=300), path, [].append)
        w.at(kp.LEASE_START, record(), target(), NOW)
        w.at(kp.LEASE_TICK, conflicting, target(), NOW + 60)
        w.at(kp.LEASE_TICK, held, target(), NOW + 200)
        assert _read(path)["state"] == "held"
        w.at(kp.LEASE_TICK, conflicting, target(), NOW + 361)
        doc = _read(path)
        assert doc["state"] == "released", "301 s after claiming began, across the hold"
        w.at(kp.LEASE_TICK, held, target(), NOW + 400)
        w.at(kp.LEASE_TICK, conflicting, target(), NOW + 460)
        assert _read(path)["state"] == "released", "the retry still waits CLAIM_RETRY_S"
        w.at(kp.LEASE_TICK, conflicting, target(), NOW + 361 + 900)
        assert _read(path)["state"] == "claiming", "the retry is due"


def t_concurrent_publishes_never_interleave():
    """stop() publishes from another thread than the tick's: the writer's lock orders them,
    and each write is complete (seq strictly increasing, the file always valid JSON)."""
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, kl.FILE_NAME)
        w = kl.Writer(lease_cfg(), path, [].append)
        w.at(kp.LEASE_START, record(), target(), NOW)
        threads = [threading.Thread(target=lambda i=i: [w.at(kp.LEASE_TICK, record(), target(),
                                                              NOW + i) for _ in range(20)])
                   for i in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(30)
        assert _read(path)["seq"] == 81, _read(path)["seq"]


# ---- T-K46: the boot release ---------------------------------------------------------------------
def t_k46_startup_release():
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, kl.FILE_NAME)
        w = kl.Writer(lease_cfg(), path, [].append)
        assert kl.startup_release(w, wanted=True, why="x", now=NOW) is False
        assert not os.path.exists(path), "wanted: the Driver publishes, not this"
        assert kl.startup_release(w, wanted=False, why='keeper = "off" in [lmstudio]',
                                  now=NOW) is True
        doc = _read(path)
        assert doc["state"] == "released" and doc["in_charge"] is False, doc
        assert doc["reason"] == 'the keeper is not running here: keeper = "off" in [lmstudio]'
        assert HEX16.fullmatch(doc["claim"]) and doc["seq"] == 1 and doc["models"] == []
        assert 0 < doc["expires_at"] - doc["written_at"] <= kl.LEASE_MAX_S


# ---- T-K35 (lease part): the [lmstudio.lease] sub-table -----------------------------------------
def t_k35_the_lease_sub_table():
    base = {"owner": "system:lmstudio.service", "conflicting_units": [TIMER, OTHER]}
    # absolute paths of this system (ot.host_abs: the literal POSIX path on Linux)
    ack, srv = ot.host_abs("/run/lmstudio-keeper-ack.json"), ot.host_abs("/srv/lease.json")
    good = {"ack_file": ack, "partners": [TIMER]}
    c = lo.parse({**base, "lease": good})
    assert not c.problems and c.lease == lo.LeaseConfig(
        ack_file=ack, partners=(TIMER,), file="", ack_ttl_s=300), c
    c = lo.parse({**base, "lease": {**good, "file": srv, "ack_ttl_s": 60}})
    assert c.lease.file == srv and c.lease.ack_ttl_s == 60, c
    assert lo.parse({**base, "lease": {**good, "ack_ttl_s": 1800}}).lease.ack_ttl_s == 1800
    bad = {"partner not in conflicting_units": {**good, "partners": [OTHER, "user:x.timer"]},
           "relative ack_file": {**good, "ack_file": "ack.json"},
           "ack_ttl_s = 30": {**good, "ack_ttl_s": 30},
           "ack_ttl_s = 1801": {**good, "ack_ttl_s": 1801},
           "ack_ttl_s true": {**good, "ack_ttl_s": True},
           "ack_ttl_s float": {**good, "ack_ttl_s": 300.0},
           "no ack_file": {"partners": [TIMER]},
           "no partners": {"ack_file": ot.host_abs("/run/a.json")},
           "empty partners": {**good, "partners": []},
           "a partner that is no unit ref": {**good, "partners": ["lmstudio-health.timer"]},
           "relative file": {**good, "file": "lease.json"},
           "unknown key": {**good, "colour": "blue"},
           "not a table": "yes"}
    for why, lease in bad.items():
        c = lo.parse({**base, "lease": lease})
        assert c.problems and c.owner == lo.OWNER_EXTERNAL and c.lease is None, (why, c)
        assert "lease" in " ".join(c.problems), (why, c.problems)
    c = lo.parse({"owner": "system:lmstudio.service", "lease": good})
    assert c.problems and TIMER in " ".join(c.problems), "no conflicting_units at all"
    # RT-K7 / NFR-K9: without the key, exactly today's Config
    assert lo.parse(base) == lo.Config(owner=base["owner"],
                                       conflicting_units=tuple(base["conflicting_units"]),
                                       present=True)
    assert lo.parse(base).lease is None and lo.parse(None) == lo.Config()


def t_k35_protected_identifiers_and_the_lease_in_one_table():
    """Phase 6's protected_identifiers beside Phase 7's lease: both valid fill both fields;
    either one invalid takes the fail-safe with neither (gate M1 on 3028dbf..e9556ba)."""
    base = {"owner": "system:lmstudio.service", "conflicting_units": [TIMER]}
    lease = {"ack_file": ot.host_abs("/run/lmstudio-keeper-ack.json"), "partners": [TIMER]}
    c = lo.parse({**base, "protected_identifiers": ["kept-chat"], "lease": lease})
    assert not c.problems and c.protected_identifiers == ("kept-chat",), c
    assert c.lease == lo.LeaseConfig(ack_file=lease["ack_file"], partners=(TIMER,)), c
    for why, table in (("protected invalid", {**base, "protected_identifiers": ["has space"],
                                              "lease": lease}),
                       ("lease invalid", {**base, "protected_identifiers": ["kept-chat"],
                                          "lease": {**lease, "ack_ttl_s": 30}})):
        c = lo.parse(table)
        assert c.problems and c.owner == lo.OWNER_EXTERNAL, (why, c)
        assert c.lease is None and c.protected_identifiers == (), (why, c)


def t_k35_lease_problems_carry_one_table_prefix():
    """Gate L4: a lease problem reads "[lmstudio] lease: ...", never "[lmstudio]
    [lmstudio.lease] ..."."""
    base = {"owner": "system:lmstudio.service", "conflicting_units": [TIMER]}
    for lease in ({"partners": [TIMER]}, {"ack_file": ot.host_abs("/a"), "partners": [OTHER]},
                  "yes"):
        problems = lo.parse({**base, "lease": lease}).problems
        assert problems and all(p.startswith("[lmstudio] lease") for p in problems), problems
        assert not any("[lmstudio] [" in p for p in problems), problems


# ---- T-K36 (pure, ahead of Phase 8): the ack ----------------------------------------------------
ACK = {"schema": 1, "kind": "igorlm-keeper-lease-ack", "written_at": NOW - 40.0,
       "claim": CLAIM, "seq": 418, "deferring": True, "lease_status": "FRESH", "reason": "",
       "unit": "lmstudio-health.timer"}


def _write_ack(path, doc):
    with open(path, "w") as f:
        f.write(doc if isinstance(doc, str) else json.dumps(doc))


def _stranger(me):
    """An identity that is neither this user's nor the administrator's: the next uid on
    Linux, the SID of no account on Windows."""
    return me + 1 if isinstance(me, int) else "S-1-5-21-1-2-3-1001"


def _symlink(target, link):
    """Make the symbolic link `link` to `target`. False where this system does not let this
    user make one (Windows without developer mode: error 1314), so the caller can say that
    its link case did not run instead of failing for the machine's settings."""
    try:
        os.symlink(target, link)
    except OSError as e:
        if WINDOWS and getattr(e, "winerror", None) == 1314:
            return False
        raise
    return True


@contextlib.contextmanager
def _never_answers(tmp):
    """A path at which there is no regular file and a plain open-and-read would wait for
    ever: a FIFO nobody writes to on Linux; on Windows, which has no FIFO files, a named pipe
    whose server end never writes (multiprocessing's own listener makes it)."""
    if not WINDOWS:
        fifo = os.path.join(tmp, "fifo")
        os.mkfifo(fifo)
        yield fifo
        return
    from multiprocessing.connection import Listener
    name = rf"\\.\pipe\igorlm-test-{os.getpid()}-{os.urandom(4).hex()}"
    with Listener(name, family="AF_PIPE"):
        yield name


def t_k36_read_ack():
    uid = ME
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "ack.json")
        ack, why = kl.read_ack(path, uid, NOW)
        assert ack is None and "no acknowledgement" in why, why
        _write_ack(path, ACK)
        ack, why = kl.read_ack(path, uid, NOW)
        assert ack == ACK and why == "", (ack, why)
        link = os.path.join(tmp, "link.json")
        if _symlink(path, link):
            assert kl.read_ack(link, uid, NOW)[0] is None, "a symlink to a valid ack is no ack"
        else:
            print("NOTE t_k36_read_ack: this user may not make symbolic links on this "
                  "machine, so the link case did not run")
        # Someone else asks for the file this test wrote. Whose file that is depends on who
        # runs the test: this user's own, or the administrator's when the test runs as root
        # or in an elevated Windows session (there a new file belongs to the Administrators
        # group). The rule is judged on the owner the file really has; both of its halves are
        # pinned for every owner by t_port_the_ownership_rule_for_every_owner.
        stranger = _stranger(uid)
        ack, why = kl.read_ack(path, stranger, NOW)
        if hostpaths.administrator(hostpaths.owner(path)):
            check(ack == ACK, "the administrator's file passes whoever asks: " + why,
                  lambda: _owner_facts(path, stranger))
        else:
            check(ack is None and "owned by" in why,
                  "owned by neither root nor the user: " + why,
                  lambda: _owner_facts(path, stranger))
        with _never_answers(tmp) as fifo:
            t0 = time.monotonic()
            ack, why = kl.read_ack(fifo, uid, NOW)
            assert ack is None and time.monotonic() - t0 < 5, "a FIFO"
            assert "not a regular file" in why, why
        cases = {"5 KiB": json.dumps(dict(ACK, reason="r" * 5000)),
                 "wrong kind": dict(ACK, kind="igorlm-keeper-lease"),
                 "schema 2": dict(ACK, schema=2),
                 "120 s in the future": dict(ACK, written_at=NOW + 120.0),
                 "no deferring": {k: v for k, v in ACK.items() if k != "deferring"},
                 "deferring not bool": dict(ACK, deferring="yes"),
                 "not an object": "[1, 2]", "not JSON": "{"}
        for name, doc in cases.items():
            _write_ack(path, doc)
            ack, why = kl.read_ack(path, uid, NOW)
            assert ack is None and why and len(why) <= kl.REASON_MAX, (name, ack, why)
        _write_ack(path, dict(ACK, written_at=NOW + 59.0))
        assert kl.read_ack(path, uid, NOW)[0] is not None, "59 s ahead: a clock skew, allowed"


def t_k36_handshake():
    live = dict(ACK)
    assert kl.handshake(live, CLAIM, NOW, 300, True) == (True, "")
    cases = [((live, CLAIM, NOW, 300, False), "could not be written"),
             ((None, CLAIM, NOW, 300, True), "has not acknowledged the keeper lease"),
             ((dict(ACK, written_at=NOW - 301.0), CLAIM, NOW, 300, True),
              "acknowledgement 301 s old"),
             ((dict(ACK, claim="0" * 16), CLAIM, NOW, 300, True), "acknowledged another claim"),
             ((dict(ACK, deferring=False, reason="malformed: " + "m" * 500), CLAIM, NOW, 300,
               True), "says it is not deferring: malformed: ")]
    for args, want in cases:
        ok, why = kl.handshake(*args)
        assert ok is False and want in why and len(why) <= kl.REASON_MAX + 40, (want, why)


# ---- the bounds against server.py's named timeouts ----------------------------------------------
def _timeout_literals(fn):
    """The constant `timeout=` keywords in fn's source."""
    tree = ast.parse(textwrap.dedent(inspect.getsource(fn)))
    return [k.value.value for n in ast.walk(tree) if isinstance(n, ast.Call)
            for k in n.keywords if k.arg == "timeout" and isinstance(k.value, ast.Constant)]


def t_action_bound_covers_one_keeper_load_with_its_recovery():
    load, = _timeout_literals(server._chat_load_once)
    unload, = _timeout_literals(server._lms_unload_each)
    ps = inspect.signature(server._lms_json).parameters["timeout"].default
    lock, release = server.GPU_LOCK_WAIT_S, server.VRAM_RELEASE_S
    # _load_chat(unload_first=True): the lock, the chat unload and its release wait, then
    # _chat_load_with_recovery: a load and its `lms ps`, the recovery plan's `lms ps`, one
    # vision unload and its release wait, the retried load and its `lms ps`, the last `lms ps`
    total = lock + unload + release + (load + ps) + ps + unload + release + (load + ps) + ps
    assert kl.ACTION_BOUND_S >= total, (kl.ACTION_BOUND_S, total)
    assert sum(kl.ACTION_STEPS_S.values()) == kl.ACTION_BOUND_S


def t_the_loading_lease_covers_one_load_attempt():
    """The retried load refreshes the `loading` lease (user decision 2026-11-30), so each
    `loading` lease covers one load attempt, by server.py's named timeouts, plus the slack,
    under LEASE_MAX_S: never capped short of the load it announces."""
    load, = _timeout_literals(server._chat_load_once)
    unload, = _timeout_literals(server._lms_unload_each)
    ps = inspect.signature(server._lms_json).parameters["timeout"].default
    lock, release = server.GPU_LOCK_WAIT_S, server.VRAM_RELEASE_S
    # before the load: the lock, the confirm `lms ps`, the drifted chat's unload and its wait;
    # the load and its `lms ps`; the recovery plan's `lms ps`, the vision unload and its wait,
    # up to the refresh before the retry
    first = lock + ps + unload + release + (load + ps) + ps + unload + release
    retry = (load + ps) + ps          # the retried load and its `lms ps`, the last `lms ps`
    assert kl.LOAD_ATTEMPT_BOUND_S >= max(first, retry), (kl.LOAD_ATTEMPT_BOUND_S, first, retry)
    margin = kl.TICK_BOUND_S + kl.LEASE_SLACK_S
    assert kl.LOAD_ATTEMPT_BOUND_S + margin <= kl.LEASE_MAX_S, kl.LOAD_ATTEMPT_BOUND_S
    assert kl.expiry(kp.LEASE_LOADING, record(), NOW) == NOW + kl.LOAD_ATTEMPT_BOUND_S + margin
    assert kl.ACTION_BOUND_S > kl.LEASE_MAX_S, "the whole action still needs the refresh"
    # Not pinned here, inside the 180 s margin: the strict gate's _url_ok before each `lms`
    # call on a shared host (3 s each: about 5 calls, 15 s, before the retry), and
    # _evict_vision unloading several vision identifiers (60 s each past the first).
    url = inspect.signature(server._url_ok).parameters["timeout"].default
    assert 5 * url + 2 * unload <= margin, "those margins fit the slack (two extra instances)"


def t_a_retried_action_publishes_loading_twice():
    """Pure over a real lease file: `loading` before the load and again before its retry,
    each written with its own expiry, the second counted from the retry's start."""
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, kl.FILE_NAME)
        w = kl.Writer(lease_cfg(), path, [].append)
        w.at(kp.LEASE_START, record(first_by=NOW + 60), target(), NOW - 60)
        loading = kp.loading(record(), kp.Decision(kp.LOAD, "absent", "load"),
                             tk.facts(target=target()), NOW)
        margin = kl.TICK_BOUND_S + kl.LEASE_SLACK_S
        assert w.at(kp.LEASE_LOADING, loading, target(), NOW)
        first = _read(path)
        assert (first["state"], first["seq"]) == ("loading", 2), first
        assert first["expires_at"] == NOW + kl.LOAD_ATTEMPT_BOUND_S + margin, first
        assert w.at(kp.LEASE_LOADING, loading, target(), NOW + 1000)
        second = _read(path)
        assert (second["state"], second["seq"], second["claim"]) == \
            ("loading", 3, first["claim"]), second
        assert second["expires_at"] == NOW + 1000 + kl.LOAD_ATTEMPT_BOUND_S + margin, second
        assert second["expires_at"] > first["expires_at"], "the refresh never lapses mid-load"


def t_tick_bound_covers_one_ticks_bounded_reads():
    url = inspect.signature(server._url_ok).parameters["timeout"].default
    owner, = [a.value for n in ast.walk(ast.parse(textwrap.dedent(inspect.getsource(
        server._owner_state)))) if isinstance(n, ast.Call) and getattr(n.func, "id", "") ==
        "_launcher_cmd" for a in n.args if isinstance(a, ast.Constant)]
    conflicting, = [a.value for n in ast.walk(ast.parse(textwrap.dedent(inspect.getsource(
        server._conflicting_now)))) if isinstance(n, ast.Call) and getattr(n.func, "id", "")
        == "_launcher_cmd" for a in n.args if isinstance(a, ast.Constant)]
    ps = inspect.signature(server._lms_json).parameters["timeout"].default
    smi = 2 * server.lmstudio_power.VRAM_TIMEOUT_S
    rest = server.KEEPER_REST_TIMEOUT_S
    # api_up, the owner unit, one conflicting unit (with [lmstudio.lease] every configured
    # unit is asked for 5 s: the margin to 120 s covers about seven), the chat verdict's read
    # (lms ps behind its API gate, or on a shared host the REST GET: FR-K36), nvidia-smi x2
    total = url + owner + conflicting + max(url + ps, rest) + smi
    assert kl.TICK_BOUND_S >= total, (kl.TICK_BOUND_S, total)


# ---- RT-K7 / wiring ------------------------------------------------------------------------------
LEASE_TABLE = (f'{ot.SYSTEM_OWNER}\nconflicting_units = ["{TIMER}"]\n\n[lmstudio.lease]\n'
               f'ack_file = "{ot.host_abs("/run/test-keeper-ack.json")}"\n'
               f'partners = ["{TIMER}"]\n')


def rt_k7_without_the_sub_table_no_writer_and_no_file():
    with tempfile.TemporaryDirectory() as runtime, ot.env(XDG_RUNTIME_DIR=runtime):
        with ot.host(ot.SYSTEM_OWNER):
            assert server._keeper_lease_writer() is None
            assert server._keeper_ports().lease is None, "the Driver's port stays unset"
        with tk.keeper_host(ps=[[tk._row()]]) as (driver, fake, rec, journal, clock):
            try:
                driver.start()
                driver.tick()
            finally:
                driver.stop()
            assert driver.ports.lease is None
        assert os.listdir(runtime) == [], os.listdir(runtime)


# ---- FR-K31: window_until; FR-K30: protected-drift is in charge -----------------------------
def _window_file(state_dir):
    return os.path.join(state_dir, lmstudio_jobs.WINDOW_FILE)


def t_window_until_is_the_open_windows_end_or_null():
    """The lease's window_until (FR-K31) over a real window record: an open window gives
    its `until`; no window, a window still to come, an ended one and a corrupt file give
    null."""
    with tempfile.TemporaryDirectory() as state:
        assert kl.window_until(state, NOW) is None, "no window file"
        w = lmstudio_jobs.open_window(state, NOW, 7200, "maintainer OK for the reload")
        assert kl.window_until(state, NOW) == w.until == NOW + 7200
        assert kl.window_until(state, NOW + 7199) == NOW + 7200
        assert kl.window_until(state, NOW + 7200) is None, "until is exclusive"
        lmstudio_jobs.open_window(state, NOW, 3600, "later today", start=NOW + 1800)
        assert kl.window_until(state, NOW) is None, "a window still to come is not open"
        assert kl.window_until(state, NOW + 1800) == NOW + 5400, "open from its start"
        with open(_window_file(state), "w") as f:
            f.write("{")
        assert kl.window_until(state, NOW) is None, "a corrupt file is no window"


def t_the_writer_publishes_window_until_from_its_window_port():
    """The writer reads the window once per write through its `window` port and carries it
    in the lease; without the port, window_until is null (lease_doc stays pure)."""
    with tempfile.TemporaryDirectory() as state, tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, kl.FILE_NAME)
        w = kl.Writer(lease_cfg(), path, [].append,
                      window=lambda now: kl.window_until(state, now))
        w.at(kp.LEASE_START, record(), target(), NOW)
        assert _read(path)["window_until"] is None, "no window yet"
        lmstudio_jobs.open_window(state, NOW, 3600, "maintainer OK")
        w.at(kp.LEASE_TICK, record(), target(), NOW + 60)
        assert _read(path)["window_until"] == NOW + 3600, _read(path)
        w.at(kp.LEASE_STOP, record(), target(), NOW + 70)
        assert _read(path)["window_until"] == NOW + 3600, "every publish point carries it"
        bare = kl.Writer(lease_cfg(), path, [].append)
        bare.at(kp.LEASE_START, record(), target(), NOW + 80)
        assert _read(path)["window_until"] is None, "no window port: null"


def t_a_failing_window_port_is_journaled_once_and_no_window():
    """Gate M2: a window read that raises is null in the lease, the lease is still written,
    and two identical errors make one journal line. No stand-in (gate C1, the user's decision
    2026-11-30): the real keeper_lease.window_until over a bad input, state_dir None, whose
    real lmstudio_jobs.read_window raises TypeError (the L1 test's pattern: plain bad input)."""
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, kl.FILE_NAME)
        journal = []
        w = kl.Writer(lease_cfg(), path, journal.append,
                      window=functools.partial(kl.window_until, None))
        assert w.at(kp.LEASE_START, record(), target(), NOW) is True
        assert w.at(kp.LEASE_TICK, record(), target(), NOW + 60) is True
        assert _read(path)["window_until"] is None and _read(path)["seq"] == 2
        lines = [x for x in journal if "window not read" in x]
        assert len(lines) == 1 and "TypeError" in lines[0], journal
        assert w.wrote_ok and w.error == "", "a failed window read is not a failed write"


def t_an_unserializable_record_is_a_failed_write():
    """Gate L1: anything publish() raises (here json's TypeError over a record value that is
    not JSON) is a failed write: journaled, kept in error, wrote_ok false, the old lease kept."""
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, kl.FILE_NAME)
        journal = []
        w = kl.Writer(lease_cfg(), path, journal.append)
        assert w.at(kp.LEASE_START, record(), target(), NOW) is True
        before = _read(path)
        assert w.at(kp.LEASE_TICK, record(unit=object()), target(), NOW + 60) is False
        assert not w.wrote_ok and "TypeError" in w.error, w.error
        assert any("keeper lease not written" in x and "TypeError" in x for x in journal)
        assert _read(path) == before


def t_k30_protected_drift_keeps_the_lease_in_charge():
    """Phase 6's protected-drift stand-down (FR-K30) is in charge: `keeping`, its stand-down
    text as the reason, so the watchdog keeps deferring (A.11 Q4) and W6 alerts after 10 min."""
    f = tk.facts(target=target()._replace(protected=True), verdict=tk.drift())
    d = kp.decide(f)
    assert d.rule == "protected-drift", d
    rec, _line = kp.record(record(), d, NOW, "shared", "system:lmstudio.service", "")
    ls = state_of(rec=rec)
    assert (ls.state, ls.in_charge) == (kl.KEEPING, True), ls
    assert ls.reason == f"keeper {kp.STAND_DOWN}: {d.detail}", ls.reason


def t_the_server_builds_the_writer_from_the_config():
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "lease.json")
        with ot.host(LEASE_TABLE + f"file = '{path}'\n"):
            w = server._keeper_lease_writer()
            assert w is not None and w.path == path, w
            now = time.time()
            lmstudio_jobs.open_window(server.LEDGER_DIR, now, 600, "maintainer OK")
            w.at(kp.LEASE_START, record(), target(), now)
            assert _read(path)["window_until"] == now + 600, "the daemon's window record"
        with ot.host(LEASE_TABLE.replace(f'partners = ["{TIMER}"]', 'partners = ["user:x.t"]')):
            assert server._keeper_lease_writer() is None, "an invalid table: no lease"


def t_k46_wiring_the_boot_release_where_the_keeper_is_not_wanted():
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "lease.json")
        table = LEASE_TABLE.replace(ot.SYSTEM_OWNER, f'{ot.SYSTEM_OWNER}\nkeeper = "off"')
        with ot.host(table + f"file = '{path}'\n"):
            saved = server._KEEPER.ports
            try:
                assert server._start_keeper() is False
                assert server._KEEPER.ports.lease is None, "no keeper: no port wired"
            finally:
                server._KEEPER.ports = saved
        doc = _read(path)
        assert doc["state"] == "released" and "keeper = \"off\"" in doc["reason"], doc


# ---- TM-K12 (writer part; APPROVED 2026-11-30) ---------------------------------------------------
def _wired(driver, cfg, path, journal):
    w = kl.Writer(cfg, path, journal.append)
    return kp.Driver(driver.ports._replace(lease=w.at)), w


def tm_k12_start_tick_loading_and_stop_publish_in_order():
    """TM-K12's writer part, on the approved TM-K9 doubles (FakeLms with RTM-B1's blocking
    `load`, the _url_ok stub, the fake clock) and a real temp lease path."""
    with tempfile.TemporaryDirectory() as runtime, \
            tk.keeper_host(ps=[[], [], [tk._row()]], load_block=True,
                           rest=[tk.models_doc([]), tk.models_doc([tk._row()])]) as \
            (base, fake, rec, journal, clock):
        path = kl.lease_path(lease_cfg(), {"XDG_RUNTIME_DIR": runtime}, ME)
        driver, w = _wired(base, lease_cfg(), path, journal)
        state_path = os.path.join(server.LEDGER_DIR, kp.STATE_FILE)
        try:
            assert driver.start() is True
            started = _read(path)
            st = kp.read_state(state_path)
            assert (started["state"], started["seq"], started["in_charge"]) == \
                ("starting", 1, True), started
            assert started["keeper_pid"] == st["keeper_pid"] == os.getpid(), started
            assert started["expires_at"] == st["first_by"] + 180.0, started
            assert [m["identifier"] for m in started["models"]] == [tk.IDENT], started
            out = {}
            worker = threading.Thread(target=lambda: out.update(d=driver.tick()),
                                      name="test-keeper-tick", daemon=True)
            worker.start()
            try:
                assert fake.wait_load_started(), "the fake lms load never started"
                during = _read(path)
            finally:
                fake.release()
                worker.join(60)
            assert not worker.is_alive()
            assert (during["state"], during["seq"], during["verdict"]) == \
                ("loading", 2, kp.LOADING), during
            assert during["expires_at"] - during["written_at"] > 246, during
            after = _read(path)
            st = kp.read_state(state_path)
            assert out["d"].verdict == kp.LOAD and (after["state"], after["seq"]) == \
                ("keeping", 3), after
            assert (after["verdict"], after["rule"], after["tick"]) == \
                (st["verdict"], st["rule"], st["tick"]) == (kp.LOAD, "load", NOW), \
                "the lease is the record just saved (record first, then the lease)"
            assert after["expires_at"] == NOW + 246.0, after
            clock.t += 60
            assert driver.tick().verdict == kp.HEALTHY
            healthy = _read(path)
            assert (healthy["seq"], healthy["verdict"], healthy["claim"]) == \
                (4, kp.HEALTHY, started["claim"]), "one publish per tick, one claim"
        finally:
            clock.t += 5
            driver.stop()
        stopped = _read(path)
        assert (stopped["state"], stopped["seq"], stopped["in_charge"]) == \
            ("stopping", 5, True), stopped
        assert stopped["expires_at"] == clock.t + 300.0, stopped
        assert len(fake.loads()) == 1 and ot.forbidden(rec) == []
        assert w.wrote_ok and not any("lease not written" in x for x in journal), journal


def tm_k12_beside_an_active_partner_it_claims_and_nothing_loads():
    """The keeper's verdicts are unchanged (RT-K7): the active partner still stands it down,
    and the lease says `claiming`; a conflicting unit that is not a partner releases it."""
    for partners, want in (((TIMER,), "claiming"), ((OTHER,), "released")):
        with tempfile.TemporaryDirectory() as runtime, \
                tk.keeper_host(table=tk.CONFLICTING_TABLE, ps=[[]]) as (base, fake, rec,
                                                                         journal, clock):
            cfg = lease_cfg(partners=partners)
            driver, _w = _wired(base, cfg, os.path.join(runtime, kl.FILE_NAME), journal)
            clock.t += 60
            d = driver.tick()
            assert (d.rule, d.unit) == ("conflicting", TIMER), d
            doc = _read(os.path.join(runtime, kl.FILE_NAME))
            assert doc["state"] == want and doc["unit"] == TIMER, (partners, doc)
            assert fake.loads() == [] and ot.forbidden(rec) == []


def tm_k12_stop_while_a_load_runs_is_prompt_and_stays_stopping():
    """Gate M4 (Task 7.3's stop() note), on the same approved doubles (FakeLms with RTM-B1's
    blocking `load`): stop() returns at once while `lms load` holds the tick lock, the lease
    says `stopping` with the loading lease's longer expiry, and the load that returns after
    it never replaces `stopping`."""
    with tempfile.TemporaryDirectory() as runtime, \
            tk.keeper_host(ps=[[], [], [tk._row()]], load_block=True) as (base, fake, rec,
                                                                           journal, clock):
        path = os.path.join(runtime, kl.FILE_NAME)
        driver, _w = _wired(base, lease_cfg(), path, journal)
        worker = threading.Thread(target=driver.tick, name="test-keeper-tick", daemon=True)
        try:
            driver.start()
            worker.start()
            assert fake.wait_load_started(), "the fake lms load never started"
            loading_exp = _read(path)["expires_at"]
            clock.t += 5
            t0 = time.monotonic()
            driver.stop()
            assert time.monotonic() - t0 < 2, "stop() waited for the load"
            doc = _read(path)
            assert doc["state"] == "stopping" and doc["expires_at"] == loading_exp, doc
        finally:
            fake.release()
            worker.join(60)
        assert not worker.is_alive()
        assert _read(path)["state"] == "stopping", _read(path)


def tm_k12_stop_after_a_released_tick_writes_nothing():
    """Gate H1 at the Driver: a non-partner conflicting unit releases the lease; stop()
    leaves it released, with the same claim."""
    with tempfile.TemporaryDirectory() as runtime, \
            tk.keeper_host(table=tk.CONFLICTING_TABLE, ps=[[]]) as (base, fake, rec, journal,
                                                                     clock):
        path = os.path.join(runtime, kl.FILE_NAME)
        driver, _w = _wired(base, lease_cfg(partners=(OTHER,)), path, journal)
        try:
            driver.start()
            clock.t += 60
            driver.tick()
            released = _read(path)
            assert released["state"] == "released", released
        finally:
            clock.t += 5
            driver.stop()
        assert _read(path) == released, _read(path)


# ==== Phase 8: the handshake, REST reads, surfaces (FR-K26, FR-K27, FR-K33, FR-K36) ============
KEY = "kept-key"


def v1_doc(*instances, kind="llm"):
    """An /api/v1/models document (catalog.py's v1 shape): one model per (key, id, ctx, par)
    instance; `par` None leaves `parallel` out, as LM Studio does for an embedding row."""
    models = []
    for key, ident, ctx, par in instances:
        config = {"context_length": ctx, **({} if par is None else {"parallel": par})}
        models.append({"type": kind, "key": key,
                       "loaded_instances": [{"id": ident, "config": config}]})
    return {"models": models}


def ps_row(ident, key=KEY, ctx=172032, par=1, device=None):
    row = {"type": "llm", "identifier": ident, "modelKey": key, "deviceIdentifier": device,
           "status": "idle", "contextLength": ctx}
    return row if par is None else dict(row, parallel=par)


def _verdict(rows):
    return kp.lms_variants.chat_instance_verdict(rows, IDENT, 172032, 1).state


def t_k48_rest_rows_grade_as_the_lms_ps_rows_do():
    """T-K48, A.11 Q5, EC-K21: rest_rows() over /api/v1/models gives the verdict the
    equivalent `lms ps` rows give. The kept model is matched by identifier only: an LM Link
    peer's instance of the same key (another id, no remote marker in REST) is not ours."""
    lv = kp.lms_variants
    embed = ("nomic-embed", "casewright-embed", 2048, None)
    cases = [  # (REST document, the equivalent lms ps rows, the verdict)
        (v1_doc((KEY, IDENT, 172032, 1)), [ps_row(IDENT)], lv.CHAT_OK),
        (v1_doc((KEY, IDENT, 98304, 1)), [ps_row(IDENT, ctx=98304)], lv.CHAT_DRIFT),
        (v1_doc((KEY, IDENT, 172032, 4)), [ps_row(IDENT, par=4)], lv.CHAT_DRIFT),
        (v1_doc(), [], lv.CHAT_ABSENT),
        (v1_doc(embed), [ps_row("casewright-embed", "nomic-embed", 2048, None)],
         lv.CHAT_ABSENT),
        # the peer's same-key instance, the local one absent: absent, not ok (A.11 Q5)
        (v1_doc((KEY, KEY, 172032, 1), embed),
         [ps_row(KEY, device="peer-hash"), ps_row("casewright-embed", "nomic-embed", 2048,
                                                  None)], lv.CHAT_ABSENT),
        (v1_doc((KEY, IDENT, 172032, None)), [ps_row(IDENT, par=None)], lv.CHAT_OK),
    ]
    for doc, rows, want in cases:
        got = kp.rest_rows(doc)
        assert _verdict(got) == _verdict(rows) == want, (doc, got, want)
    peer = kp.rest_rows(v1_doc((KEY, KEY, 172032, 1)))
    assert [r["identifier"] for r in peer] == [KEY], peer
    embed_rows = kp.rest_rows(v1_doc(embed))
    assert "parallel" not in embed_rows[0], "a missing parallel stays missing: not checked"
    for failed in (None, [], "x", {"models": "x"}, {"other": []}):
        assert kp.rest_rows(failed) is None, failed            # EC-K21: read failed
        assert _verdict(kp.rest_rows(failed)) == lv.CHAT_UNKNOWN, failed
    odd = {"models": [{"key": KEY, "loaded_instances": [{"config": {}}, "x", {"id": 7}]},
                      "x", {"key": KEY}]}
    assert kp.rest_rows(odd) == [], "malformed instances are skipped, never guessed"
    not_lists = {"models": [{"key": KEY, "loaded_instances": 5},
                            {"key": KEY, "loaded_instances": {"id": IDENT}},
                            {"key": KEY, "loaded_instances": IDENT}]}
    assert kp.rest_rows(not_lists) == [], "gate L2: a non-list loaded_instances is skipped"


def t_k49_the_keepers_reader_choice():
    """T-K49 (FR-K36): foreign_owned reads REST, the own role keeps `lms ps`."""
    shared = lo.Role(lo.SHARED, "system:lmstudio.service", "configured")
    handoff = lo.Role(lo.VIEW_ONLY, "system:lmstudio.service", "configured")
    own = lo.Role(lo.OWN, lo.OWNER_IGORLM, "loopback")
    view = lo.Role(lo.VIEW_ONLY, lo.OWNER_IGORLM, "no engine URL")
    assert kp.chat_reader(shared) == kp.chat_reader(handoff) == kp.READ_REST
    assert kp.chat_reader(own) == kp.chat_reader(view) == kp.READ_PS


def _ack_at(path, claim_id, written_at, deferring=True, reason=""):
    _write_ack(path, dict(ACK, claim=claim_id, written_at=written_at, deferring=deferring,
                          reason=reason))


def t_k36_the_writer_handshake_over_real_files():
    """FR-K26's four conditions through Writer.handshake(): the last write succeeded, and the
    ack (read from the real file) is fresh, names the current claim and says deferring."""
    with tempfile.TemporaryDirectory() as tmp:
        ack = os.path.join(tmp, "ack.json")
        cfg = lease_cfg(ack_file=ack, ack_ttl_s=300)
        path = os.path.join(tmp, kl.FILE_NAME)
        w = kl.Writer(cfg, path, [].append)
        _ack_at(ack, "", NOW - 10)
        assert w.handshake(NOW) == (False, "the keeper lease could not be written"), \
            "nothing written yet"
        w.at(kp.LEASE_START, record(), target(), NOW)
        mine = _read(path)["claim"]
        _ack_at(ack, mine, NOW - 10)
        assert w.handshake(NOW) == (True, ""), w.handshake(NOW)
        _ack_at(ack, mine, NOW - 301)
        assert w.handshake(NOW) == (False, "acknowledgement 301 s old")
        _ack_at(ack, "0" * 16, NOW - 10)
        assert w.handshake(NOW) == (False, "acknowledged another claim")
        _ack_at(ack, mine, NOW - 10, deferring=False, reason="malformed: models")
        assert w.handshake(NOW) == (False, "says it is not deferring: malformed: models")
        os.unlink(ack)
        assert w.handshake(NOW) == (False, "has not acknowledged the keeper lease")
        with open(ack, "w") as f:
            f.write("{not json")
        assert w.handshake(NOW)[1] == "has not acknowledged the keeper lease", \
            "an invalid ack is no ack (FR-K27)"


def t_k42_a_live_handshake_ends_claiming_and_a_lost_one_claims_again():
    """T-K42 (Decision 2): a live handshake ends the claiming period (keeping, the claim
    acknowledged); losing it (a stale ack) starts a new claiming period, released after
    ack_ttl_s and retried with a new claim after CLAIM_RETRY_S."""
    conflicting = record(verdict=kp.STAND_DOWN, rule="conflicting", unit=TIMER,
                         detail=f"{TIMER} is active and has not acknowledged the keeper lease")
    with tempfile.TemporaryDirectory() as tmp:
        ack, path = os.path.join(tmp, "ack.json"), os.path.join(tmp, kl.FILE_NAME)
        w = kl.Writer(lease_cfg(ack_file=ack, ack_ttl_s=300), path, [].append)
        w.at(kp.LEASE_START, record(), target(), NOW)
        first = _read(path)["claim"]
        assert w.handshake(NOW + 60)[0] is False
        w.at(kp.LEASE_TICK, conflicting, target(), NOW + 60)
        doc = _read(path)
        assert (doc["state"], doc["claimed_at"]) == ("claiming", NOW + 60), doc
        _ack_at(ack, first, NOW + 100)
        assert w.handshake(NOW + 120) == (True, "")
        w.at(kp.LEASE_TICK, record(tick=NOW + 120), target(), NOW + 120)
        doc = _read(path)
        assert (doc["state"], doc["claim"], doc["claimed_at"]) == ("keeping", first, None), doc
        held = record(verdict=kp.STAND_DOWN, rule="held", detail="h", until=NOW + 900)
        w.at(kp.LEASE_TICK, held, target(), NOW + 180)
        assert _read(path)["claimed_at"] is None, "an acknowledged claim is not claiming"
        # the handshake is lost: the ack goes stale; the keeper stands down beside its partner
        assert w.handshake(NOW + 500) == (False, "acknowledgement 400 s old")
        w.at(kp.LEASE_TICK, conflicting, target(), NOW + 500)
        doc = _read(path)
        assert (doc["state"], doc["claimed_at"]) == ("claiming", NOW + 500), \
            "a new claiming period, from now"
        w.handshake(NOW + 801)
        w.at(kp.LEASE_TICK, conflicting, target(), NOW + 801)
        doc = _read(path)
        assert doc["state"] == "released" and not doc["in_charge"], doc
        assert kp.hhmmss(NOW + 801 + kl.CLAIM_RETRY_S)[:5] in doc["reason"], doc["reason"]
        w.at(kp.LEASE_TICK, conflicting, target(), NOW + 1200)
        assert _read(path)["state"] == "released", "waiting for the retry"
        w.at(kp.LEASE_TICK, conflicting, target(), NOW + 801 + kl.CLAIM_RETRY_S + 1)
        doc = _read(path)
        assert doc["state"] == "claiming" and HEX16.fullmatch(doc["claim"]), doc
        assert doc["claim"] != first, "a new claim after the release"


def t_k42_lease_doc_claimed_at_only_while_claiming():
    conflicting = record(verdict=kp.STAND_DOWN, rule="conflicting", unit=TIMER,
                         detail=f"{TIMER} is active")
    ls = state_of(rec=conflicting, c=claim(claiming_since=NOW - 30))
    doc = kl.lease_doc(conflicting, ls, claim(claiming_since=NOW - 30),
                       kl.Publish(kp.LEASE_TICK, NOW, MODELS))
    assert (doc["state"], doc["claimed_at"]) == ("claiming", NOW - 30), doc
    doc = kl.lease_doc(record(), state_of(), claim(claiming_since=NOW - 30),
                       kl.Publish(kp.LEASE_TICK, NOW, MODELS))
    assert doc["claimed_at"] is None, doc


def _lease_doc(state="keeping", in_charge=True, claim_id=CLAIM, written_at=NOW - 20,
               expires_at=NOW + 226, reason="keeper healthy: kept-chat is loaded", **kw):
    return {"schema": 1, "kind": kl.KIND, "claim": claim_id, "seq": 9, "written_at": written_at,
            "expires_at": expires_at, "in_charge": in_charge, "state": state, "reason": reason,
            "models": MODELS, "hold_until": None, "window_until": None, "claimed_at": None,
            "unit": "", **kw}


LEASE_FILE = "/run/user/1000/igorlm/keeper-lease.json"


def t_k44_the_lease_lines():
    """T-K44 (FR-K33): the one lease-line helper's four wordings, naming the lease path once."""
    cfg = lease_cfg(ack_ttl_s=300)
    live_ack = dict(ACK, written_at=NOW - 40.0)
    cases = [
        (kl.lease_view((_lease_doc(), ""), live_ack, cfg, NOW),
         kl.IN_CHARGE, f"in charge (claim 9f2c…, partner {TIMER} deferring, ack 40 s ago)"),
        (kl.lease_view((_lease_doc(state="claiming", unit=TIMER, claimed_at=NOW - 30), ""), None,
                       cfg, NOW),
         kl.WAITING, f"waiting for {TIMER} to acknowledge (claimed 30 s ago)"),
        (kl.lease_view((_lease_doc(state="released", in_charge=False,
                                  reason=f"{TIMER} has not acknowledged the keeper lease within "
                                         "300 s; the next claim at 10:15"), ""), None, cfg, NOW),
         kl.RELEASED, f"released: {TIMER} has not acknowledged the keeper lease within 300 s; "
                      "the next claim at 10:15"),
        (kl.lease_view((_lease_doc(), ""), live_ack, cfg, NOW,
                       error="[Errno 28] No space left on device"),
         kl.NOT_WRITTEN, "not written: [Errno 28] No space left on device"),
        (kl.lease_view((None, "no lease file"), None, cfg, NOW),
         kl.NOT_WRITTEN, "not written: no lease file"),
    ]
    for view, kind, text in cases:
        assert (view.kind, view.text) == (kind, text), (view, text)
    stale = kl.lease_view((_lease_doc(written_at=NOW - 900, expires_at=NOW - 654), ""), live_ack,
                          cfg, NOW)
    assert stale.kind == kl.NOT_WRITTEN and kp.hhmmss(NOW - 900) in stale.text, stale
    line = kl.lease_line(cases[0][0], LEASE_FILE)
    assert line == (f"{kl.LEASE_LABEL} in charge (claim 9f2c…, partner {TIMER} deferring, "
                    f"ack 40 s ago); lease file {LEASE_FILE}"), line
    assert kl.LEASE_LABEL == "lease      :" and len(kl.LEASE_LABEL) == len(kp.LABEL)
    # the problems S18 warns about, in words that do not change every tick
    old = kl.lease_view((_lease_doc(state="claiming", unit=TIMER, claimed_at=NOW - 30), ""),
                        dict(ACK, written_at=NOW - 400.0), cfg, NOW)
    assert old.problem == f"{TIMER}'s acknowledgement is older than 300 s", old
    no = kl.lease_view((_lease_doc(state="claiming", unit=TIMER, claimed_at=NOW - 30), ""),
                       dict(ACK, deferring=False, reason="lease stale since 10:00"), cfg, NOW)
    assert no.problem == f"{TIMER} says it is not deferring: lease stale since 10:00", no
    waiting = kl.lease_view((_lease_doc(state="claiming", unit=TIMER, claimed_at=NOW - 30), ""),
                            dict(ACK, claim="0" * 16), cfg, NOW)
    assert waiting.problem == "" and waiting.partner == TIMER, "another claim: waiting"
    # in charge with no partner deferring (the partner inactive): said, no problem invented
    idle = kl.lease_view((_lease_doc(), ""), None, cfg, NOW)
    assert idle.kind == kl.IN_CHARGE and "has not acknowledged" in idle.text, idle


def t_k44_status_lines_carry_the_lease_line():
    """The keeper's status lines (doctor, Home, the CLI) end their head with the lease line."""
    st = dict(kp.fresh_state(), verdict=kp.HEALTHY, rule="ok", detail="x", tick=NOW - 40,
              keeper_started=NOW - 600, keeper_pid=os.getpid())
    line = kl.lease_line(kl.lease_view((_lease_doc(), ""), dict(ACK, written_at=NOW - 40.0),
                                       lease_cfg(), NOW), LEASE_FILE)
    lines = kp.status_lines(st, role="shared", owner="system:lmstudio.service", eligible=True,
                            why="", now=NOW, load="lms load x", alive=True, lease=line)
    assert lines == ["keeper     : healthy (40 s ago; shared, owner system:lmstudio.service)",
                     "keeper load: lms load x", line], lines
    off = kp.status_lines(st, role="shared", owner="o", eligible=False, why="off", now=NOW,
                          load="", lease=line)
    assert off == ["keeper     : off — off", line], off
    assert kp.status_lines(st, role="shared", owner="system:lmstudio.service", eligible=True,
                           why="", now=NOW, load="", alive=True)[-1] != line, "no lease: none"


def t_file_handshake_for_a_process_without_the_writer():
    """The handshake from the files alone (doctor, setup or bench outside the keeper's
    process): the lease file's claim, fresh (not past expires_at), and the ack."""
    uid = ME
    with tempfile.TemporaryDirectory() as tmp:
        ack, path = os.path.join(tmp, "ack.json"), os.path.join(tmp, kl.FILE_NAME)
        cfg = lease_cfg(ack_file=ack, file=path)
        assert kl.file_handshake(cfg, path, uid, NOW) == (False, "no keeper lease is written")
        w = kl.Writer(cfg, path, [].append)
        w.at(kp.LEASE_START, record(first_by=NOW + 60), target(), NOW)
        mine = _read(path)["claim"]
        assert kl.file_handshake(cfg, path, uid, NOW + 5) == \
            (False, "has not acknowledged the keeper lease")
        _ack_at(ack, mine, NOW)
        assert kl.file_handshake(cfg, path, uid, NOW + 5) == (True, "")
        expired = _read(path)["expires_at"] + 1
        assert kl.file_handshake(cfg, path, uid, expired)[0] is False, "an expired lease"
        doc, why = kl.read_lease(path, uid)
        assert doc is not None and doc["claim"] == mine and why == "", why
        with open(path, "w") as f:
            f.write("[]")
        assert kl.read_lease(path, uid)[0] is None and kl.read_lease(path, uid)[1]
        for bad in ("Infinity", "-Infinity", "NaN"):     # gate L1: json parses them
            with open(path, "w") as f:
                f.write(json.dumps(dict(_lease_doc(), expires_at=0.0)).replace(
                    '"expires_at": 0.0', f'"expires_at": {bad}'))
            assert kl.read_lease(path, uid)[0] is None, bad
            assert kl.file_handshake(cfg, path, uid, NOW)[0] is False, bad
        huge = "1" + "0" * 400          # re-gate LOW: an integer no float can hold
        with open(path, "w") as f:
            f.write(json.dumps(dict(_lease_doc(), expires_at=0.0)).replace(
                '"expires_at": 0.0', f'"expires_at": {huge}'))
        assert kl.read_lease(path, uid)[0] is None, "too big for a float: invalid, no raise"
        _write_ack(ack, json.dumps(dict(ACK, written_at=0.0)).replace(
            '"written_at": 0.0', f'"written_at": {huge}'))
        assert kl.read_ack(ack, uid, NOW)[0] is None, "the same for the ack"


def t_the_keepers_rest_read_fails_to_none():
    """FR-K36/EC-K21, gate M4's reachable half: the real _keeper_rest_doc() against the
    hermetic staging's closed LM Studio port answers None (a failed read, never an exception);
    its URL is LM Studio's /api/v1/models on that API base."""
    assert server.KEEPER_REST_TIMEOUT_S == 5
    assert server._keeper_rest_doc() is None
    lines = inspect.getsource(server._keeper_rest_doc)
    assert '"/api/v1/models"' in lines and "catalog_jobs.api_base(LMSTUDIO)" in lines


def t_the_lease_unit_is_bounded_on_the_surfaces():
    """Gate L2 (NFR-K12): a lease file's unit is cut to REASON_MAX before a surface shows it."""
    doc = _lease_doc(state="claiming", unit="u" * 500, claimed_at=NOW - 30)
    view = kl.lease_view((doc, ""), None, lease_cfg(), NOW)
    assert view.partner == "u" * kl.REASON_MAX, view.partner


# ---- TM-K12, the handshake/REST part (APPROVED 2026-11-30): the TM-K9 doubles, real files ----
def _handshake_table(tmp, partners=(TIMER,)):
    """A shared host whose conflicting TIMER is a lease partner; the ack and the lease are
    real files under `tmp` (written as TOML literal strings: a Windows path's backslashes
    would be escapes in a basic one). (table, ack path, lease path)"""
    ack, lease = os.path.join(tmp, "ack.json"), os.path.join(tmp, kl.FILE_NAME)
    plist = ", ".join(f'"{p}"' for p in partners)
    table = (f'{ot.SYSTEM_OWNER}\nconflicting_units = ["{TIMER}"]\n\n[lmstudio.lease]\n'
             f"ack_file = '{ack}'\npartners = [{plist}]\nfile = '{lease}'\n")
    return table, ack, lease


def _server_writer(journal):
    """The keeper lease Writer for the staged [lmstudio.lease] (as _start_keeper wires it),
    journaling to the test's list."""
    cfg = server._owner.read_config().lease
    assert cfg is not None, "staging: the lease table parses"
    return kl.Writer(cfg, kl.lease_path(cfg, {}, ME), journal.append)


def tm_k12_beside_an_active_partner_nothing_loads_until_a_matching_ack():
    """TM-K12 (FR-K26, FR-K36): beside an active partner the keeper stands down, running no
    `lms` at all (its verdict is the REST reader's), until the ack names its claim; then it
    loads once, after the action-time `lms ps` confirms absent."""
    with tempfile.TemporaryDirectory() as tmp:
        table, ack, lease = _handshake_table(tmp)
        with tk.keeper_host(table=table, ps=[[], [], [tk._row()]],
                            rest=[v1_doc()]) as (base, fake, rec, journal, clock):
            w = _server_writer(journal)
            driver = kp.Driver(base.ports._replace(lease=w.at))
            reader = base.ports.rest_doc
            with ot.stubbed(_KEEPER_LEASE=w):
                try:
                    driver.start()
                    claim_id = _read(lease)["claim"]
                    clock.t += 60
                    d = driver.tick()
                    assert (d.rule, d.unit) == ("conflicting", TIMER), d
                    assert d.detail == f"{TIMER} is active and has not acknowledged the keeper " \
                                       "lease", d.detail
                    assert d.would == f"load {tk.IDENT}", d
                    assert _read(lease)["state"] == "claiming"
                    assert fake.argv() == [], "a stand-down tick on a shared host runs no lms"
                    assert reader.calls == 1, "the verdict came from the REST reader"
                    _ack_at(ack, "0" * 16, time.time())             # EC-K15: an old claim
                    clock.t += 60
                    d = driver.tick()
                    assert d.detail.endswith("acknowledged another claim"), d.detail
                    assert fake.argv() == [] and fake.loads() == []
                    _ack_at(ack, claim_id, time.time())
                    clock.t += 60
                    d = driver.tick()
                    assert d.verdict == kp.LOAD and "loaded" in d.detail, d
                    assert fake.argv()[0][:1] == ["ps"], "the action-time lms ps came first"
                    assert len(fake.loads()) == 1
                    after = _read(lease)
                    assert (after["state"], after["claim"], after["seq"]) == \
                        ("keeping", claim_id, 5), "claiming, claiming, loading, keeping"
                    assert reader.calls == 3, "one REST read per tick"
                finally:
                    driver.stop()
            assert ot.forbidden(rec) == []


def tm_k12_a_shared_tick_reads_rest_and_runs_no_lms():
    """TM-K12 (FR-K36, EC-K21, IT-K9's offline half): a shared-role tick reads the REST
    reader and not ps_rows: healthy, a conflicting stand-down (its "would:" from REST) and a
    failed REST read (unknown: a stand-down, no `lms` fallback) all run no `lms`."""
    for table, doc, rule, would in (
            (ot.SYSTEM_OWNER, v1_doc((tk.KEY, tk.IDENT, 8192, 1)), "ok", ""),
            (tk.CONFLICTING_TABLE, v1_doc((tk.KEY, tk.IDENT, 8192, 1)), "conflicting",
             "healthy"),
            (ot.SYSTEM_OWNER, None, "unknown", "")):
        with tk.keeper_host(table=table, ps=[[tk._row()]], rest=[doc]) as \
                (driver, fake, rec, journal, clock):
            d = driver.tick()
            assert (d.rule, d.would) == (rule, would), (table, d)
            assert fake.argv() == [], (rule, fake.argv())
            assert driver.ports.rest_doc.calls == 1, rule
            if rule == "unknown":           # gate M3: it names what was read, not `lms`
                assert d.detail == kp.REST_UNREAD and "lms" not in d.detail, d


def tm_k12_an_own_host_keeps_lms_ps():
    """T-K49's wiring: an own host that opted in reads `lms ps`, never the REST reader."""
    with tk.keeper_host(table='keeper = "on"', ps=[[tk._row()]], rest=[None]) as \
            (driver, fake, rec, journal, clock), ot.stubbed(_detected_owner=lambda: None):
        assert server._lmstudio_role().name == lo.OWN
        d = driver.tick()
        assert d.verdict == kp.HEALTHY, d
        assert driver.ports.rest_doc.calls == 0
        assert [a[:1] for a in fake.argv()] == [["ps"]], fake.argv()


def tm_k12_rest_absent_but_lms_ps_ok_skips_without_an_attempt():
    """EC-K22: REST says absent, the action-time `lms ps` (local rows) says it is loaded: a
    Skip under the GPU lock, no load, no attempt counted."""
    with tk.keeper_host(ps=[[tk._row()]], rest=[v1_doc()]) as (driver, fake, rec, journal,
                                                               clock):
        d = driver.tick()
        assert (d.verdict, d.rule) == (kp.STAND_DOWN, "recheck"), d
        assert "lms ps" in d.detail and "ok" in d.detail, d.detail
        assert fake.loads() == [] and [a[:1] for a in fake.argv()] == [["ps"]], fake.argv()
        st = kp.read_state(os.path.join(server.LEDGER_DIR, kp.STATE_FILE))
        assert st["loads"] == [] and st["failures"] == 0, st
    peer = [tk._row(), dict(tk._row(), identifier=tk.KEY, deviceIdentifier="peer-hash")]
    with tk.keeper_host(ps=[[peer[1]], [], [tk._row()]], rest=[v1_doc((tk.KEY, tk.KEY, 8192,
                                                                         1))]) as \
            (driver, fake, rec, journal, clock):
        d = driver.tick()
        assert d.verdict == kp.LOAD and len(fake.loads()) == 1, \
            "the peer's same-key instance is not ours: absent, confirmed, loaded"


def tm_k12_a_hold_carries_its_end_into_the_lease():
    """Phase 7's M1: a held Decision carries the hold's end, so the lease's hold_until is set
    in production (the user hold's real file, the TM-K9 doubles, a real lease file)."""
    with tempfile.TemporaryDirectory() as runtime, \
            tk.keeper_host(rest=[v1_doc()]) as (base, fake, rec, journal, clock):
        path = os.path.join(runtime, kl.FILE_NAME)
        driver, _w = _wired(base, lease_cfg(), path, journal)
        now = time.time()
        status, _body = kp.user_hold(server.LEDGER_DIR, now, 600, "gaming")
        assert status == 200
        until = lmstudio_jobs.active_user_hold(server.LEDGER_DIR, now)["until"]
        d = driver.tick()
        assert (d.rule, d.until) == ("held", until), d
        doc = _read(path)
        assert (doc["state"], doc["hold_until"]) == ("held", until), doc
        assert fake.argv() == []


OOM = ("error loading model: unable to allocate CUDA0 buffer\n"
       "ggml_backend_cuda_buffer_type_alloc_buffer: cudaMalloc failed: out of memory")


def tm_k12_the_retried_load_refreshes_the_loading_lease():
    """TM-K12 (lease part, user decision 2026-11-30), on the approved TM-K9 doubles only:
    FakeLms answers the first `lms load` with CUDA out of memory and blocks the second (its
    per-call `load` answers and RTM-B1's `block`), `lms ps` lists a local vision instance for
    the recovery plan. The keeper's retry port, handed to the load path, publishes `loading`
    again on this thread right before the retried load, with an expiry from the retry's start.
    The retry is driven at server._chat_load_with_recovery (the load path's retry): the full
    _load_chat would also start a vision resolution after the eviction, which only a new
    stand-in could keep off this machine, so that one call is not made here."""
    vision = dict(tk._row(), identifier=server.VISION_MODEL, modelKey=server.VISION_MODEL,
                  type="vlm")
    loads = [{"rc": 1, "out": OOM}, {"rc": 0, "out": "loaded", "block": True}]
    with tempfile.TemporaryDirectory() as runtime, \
            tk.keeper_host(ps=[[vision], [tk._row()]], loads=loads) as (base, fake, rec,
                                                                        journal, clock), \
            contextlib.ExitStack() as cleanup:
        path = os.path.join(runtime, kl.FILE_NAME)
        driver, _w = _wired(base, lease_cfg(), path, journal)
        driver.start()
        # The started thread checks by itself about a minute later. It is stopped when this
        # test ends, so that check never runs inside a later test and takes its `lms ps`
        # answers (it did on Windows, where the suite runs for minutes, not seconds).
        cleanup.callback(driver.stop)
        loading = kp.loading(kp.read_state(os.path.join(server.LEDGER_DIR, kp.STATE_FILE)),
                             kp.Decision(kp.LOAD, "absent", "load"),
                             tk.facts(target=target()), clock.t)
        driver._publish(kp.LEASE_LOADING, loading)
        before = _read(path)
        clock.t += 700                              # the first load ran this long
        ctx, par = server._chat_load_settings()
        out = {}
        worker = threading.Thread(target=lambda: out.update(r=server._chat_load_with_recovery(
            ctx, par, tk.IDENT, before_retry=driver.retry_publisher(loading))),
            name="test-keeper-retry", daemon=True)
        worker.start()
        try:
            assert fake.wait_load_started(), "the retried lms load never started"
            during = _read(path)
        finally:
            fake.release()
            worker.join(60)
        assert not worker.is_alive() and out["r"][0] is True, out
        assert len(fake.loads()) == 2, fake.loads()
        assert (during["state"], during["seq"]) == ("loading", before["seq"] + 1), during
        margin = kl.TICK_BOUND_S + kl.LEASE_SLACK_S
        assert during["written_at"] == clock.t, during
        assert during["expires_at"] == clock.t + kl.LOAD_ATTEMPT_BOUND_S + margin, during
        assert during["expires_at"] > before["expires_at"], (before, during)
        assert ot.forbidden(rec) == []


def tm_k12_the_retry_port_is_handed_only_with_a_lease():
    """RT-K7 at the Driver: without a keeper lease the load port gets no retry callback (the
    approved raising load port of TM-K9 keeps its two-argument shape); with one it gets the
    Driver's retry publisher. Pinned on the Driver's own helper, no stand-in."""
    with tk.keeper_host() as (base, fake, rec, journal, clock):
        assert base._retry_kwargs({}) == {}, "no lease port: nothing extra"
        driver, _w = _wired(base, lease_cfg(), os.path.join(server.LEDGER_DIR, "l.json"),
                            journal)
        assert set(driver._retry_kwargs({})) == {"before_retry"}


def t_m1_an_ack_never_revives_a_released_claim():
    """Gate M1 (FR-K26, decision 2): once the claim timed out and was released, a matching
    deferring ack during the retry wait is not a live handshake, from the Writer or from the
    files; the retry claims anew, and only an ack naming the new claim is live."""
    conflicting = record(verdict=kp.STAND_DOWN, rule="conflicting", unit=TIMER,
                         detail=f"{TIMER} is active and has not acknowledged the keeper lease")
    uid = ME
    with tempfile.TemporaryDirectory() as tmp:
        ack, path = os.path.join(tmp, "ack.json"), os.path.join(tmp, kl.FILE_NAME)
        cfg = lease_cfg(ack_file=ack, ack_ttl_s=300, file=path)
        w = kl.Writer(cfg, path, [].append)
        w.at(kp.LEASE_START, record(), target(), NOW)
        old = _read(path)["claim"]
        w.at(kp.LEASE_TICK, conflicting, target(), NOW + 60)
        w.at(kp.LEASE_TICK, conflicting, target(), NOW + 400)
        assert _read(path)["state"] == "released"
        _ack_at(ack, old, NOW + 401)
        assert w.handshake(NOW + 460) == (False, "the keeper lease is released")
        assert kl.file_handshake(cfg, path, uid, NOW + 460) == \
            (False, "the keeper lease is released")
        assert lo.undeferred([TIMER], lo.parse({
            "conflicting_units": [TIMER], "lease": {"ack_file": ack, "partners": [TIMER]}}),
            w.handshake(NOW + 460)) is not None, "the partner still conflicts"
        w.at(kp.LEASE_TICK, conflicting, target(), NOW + 400 + kl.CLAIM_RETRY_S + 1)
        new = _read(path)["claim"]
        assert _read(path)["state"] == "claiming" and new != old
        now = NOW + 400 + kl.CLAIM_RETRY_S + 30
        _ack_at(ack, old, now)                       # a fresh ack, still for the old claim
        assert w.handshake(now) == (False, "acknowledged another claim")
        _ack_at(ack, new, now)
        assert w.handshake(now) == (True, "") and kl.file_handshake(cfg, path, uid, now)[0]


def tm_k12_a_released_claim_loads_nothing_until_the_retry_is_acknowledged():
    """Gate M1 at the Driver (the TM-K9 doubles, real ack and lease files): the claim times
    out, a matching ack arrives during the retry wait, and nothing loads; the retry claims
    anew and the keeper loads only once an ack names the new claim."""
    with tempfile.TemporaryDirectory() as tmp:
        table, ack, lease = _handshake_table(tmp)
        with tk.keeper_host(table=table, ps=[[], [], [tk._row()]], rest=[v1_doc()]) as \
                (base, fake, rec, journal, clock):
            w = _server_writer(journal)
            driver = kp.Driver(base.ports._replace(lease=w.at))
            with ot.stubbed(_KEEPER_LEASE=w):
                try:
                    driver.start()
                    old = _read(lease)["claim"]
                    for step in (60, 360):              # claiming, then timed out
                        clock.t += step
                        driver.tick()
                    assert _read(lease)["state"] == "released", _read(lease)
                    _ack_at(ack, old, time.time())
                    clock.t += 60
                    d = driver.tick()
                    assert d.rule == "conflicting" and "released" in d.detail, d
                    assert fake.loads() == [] and _read(lease)["state"] == "released"
                    clock.t += kl.CLAIM_RETRY_S
                    driver.tick()
                    new = _read(lease)["claim"]
                    assert _read(lease)["state"] == "claiming" and new != old
                    assert fake.loads() == []
                    _ack_at(ack, new, time.time())
                    clock.t += 60
                    assert driver.tick().verdict == kp.LOAD and len(fake.loads()) == 1
                finally:
                    driver.stop()


def t_a_claim_unacknowledged_on_its_tick_times_out():
    """The docs pass's defect (43e2205): after a live handshake, ticks that read no handshake
    (an unreadable partner fails closed and skips the read) left `acked` True, so the lease
    stayed `claiming` for ever. A tick is acknowledged only by a live handshake the keeper
    read for that tick (record=True); so the claim is released after ack_ttl_s and retried
    with a new claim. A bench or setup read (record=False) never acknowledges a tick."""
    conflicting = record(verdict=kp.STAND_DOWN, rule="conflicting", unit=TIMER,
                         detail=f"{TIMER} is active and {lo.UNREADABLE}")
    with tempfile.TemporaryDirectory() as tmp:
        ack, path = os.path.join(tmp, "ack.json"), os.path.join(tmp, kl.FILE_NAME)
        w = kl.Writer(lease_cfg(ack_file=ack, ack_ttl_s=300), path, [].append)
        w.at(kp.LEASE_START, record(), target(), NOW)
        first = _read(path)["claim"]
        w.at(kp.LEASE_TICK, conflicting, target(), NOW + 60)
        _ack_at(ack, first, NOW + 100)
        assert w.handshake(NOW + 120) == (True, "")
        w.at(kp.LEASE_TICK, record(tick=NOW + 120), target(), NOW + 120)
        assert _read(path)["state"] == "keeping"
        seen, t = [], NOW + 120
        for _ in range(25):                    # no handshake read on any of these ticks
            t += 60
            w.handshake(t, record=False)      # a bench or setup read: never acknowledges
            w.at(kp.LEASE_TICK, conflicting, target(), t)
            doc = _read(path)
            seen.append((t - NOW, doc["state"], doc["claim"]))
        states = [s for _t, s, _c in seen]
        released_at = next(at for at, s, _c in seen if s == "released")
        assert released_at <= 180 + 300 + 60, seen   # claiming from +180, ttl 300, one tick
        assert states[-1] == "claiming" and seen[-1][2] != first, seen
        assert "released" in states and states.index("released") < len(states) - 1, seen


def tm_k12_an_unreadable_partner_after_a_live_handshake_releases_the_claim():
    """The same through the Driver (the TM-K9 doubles; TM-K1's approved recorder answering
    `systemctl is-active` with nothing once the handshake was live): the keeper stands down
    (fail closed), the lease is released after ack_ttl_s and claimed again after
    CLAIM_RETRY_S, and nothing loads."""
    with tempfile.TemporaryDirectory() as tmp:
        table, ack, lease = _handshake_table(tmp)
        with tk.keeper_host(table=table, ps=[[tk._row()]],
                            rest=[v1_doc((tk.KEY, tk.IDENT, 8192, 1))]) as \
                (base, fake, rec, journal, clock):
            w = _server_writer(journal)
            driver = kp.Driver(base.ports._replace(lease=w.at))
            with ot.stubbed(_KEEPER_LEASE=w):
                try:
                    driver.start()
                    first = _read(lease)["claim"]
                    clock.t += 60
                    driver.tick()
                    _ack_at(ack, first, time.time())
                    clock.t += 60
                    assert driver.tick().verdict == kp.HEALTHY
                    assert _read(lease)["state"] == "keeping"
                    rec.launcher_answer = lambda argv: (1, "") if "is-active" in argv \
                        else (0, "active\n")
                    states = []
                    for _ in range(25):
                        clock.t += 60
                        d = driver.tick()
                        assert d.rule == "conflicting" and lo.UNREADABLE in d.detail, d
                        doc = _read(lease)
                        states.append((doc["state"], doc["claim"]))
                    assert ("released", first) in states, states
                    assert states[-1][0] == "claiming" and states[-1][1] != first, states
                    assert fake.loads() == []
                finally:
                    driver.stop()


def _no_vision_auto_selection(tmp):
    """Real staged config: a saved selection (models.json, at IGORLM_MODELS_FILE) made from
    this backends.toml by backends.migrate_mode, its vision slot "off", so a chat load that
    evicts vision starts no vision resolution (_vision_auto false). Returns the env value."""
    from igorlm import backends
    doc = backends.migrate_mode(backends.load(), "local-first")
    doc["entries"] = [{k: v for k, v in e.items() if k != "engine"} for e in doc["entries"]]
    doc["vision"] = "off"
    path = os.path.join(tmp, "models.json")
    with open(path, "w") as f:
        json.dump(doc, f)
    return path


def tm_k12_one_tick_republishes_loading_before_the_retried_load():
    """The whole chain in one Driver.tick() (the TM-K9 doubles only): REST absent, the
    action-time `lms ps` confirms, the first `lms load` runs out of CUDA memory, vision is
    evicted, and the keeper's lease is published `loading` again before the retried load
    (which FakeLms's RTM-B1 `block` holds while the lease is read). A saved selection with the
    vision slot off (real config, no stand-in) keeps _load_chat from starting a vision
    resolution after the eviction."""
    vision = dict(tk._row(), identifier=server.VISION_MODEL, modelKey=server.VISION_MODEL,
                  type="vlm")
    loads = [{"rc": 1, "out": OOM}, {"rc": 0, "out": "loaded", "block": True}]
    with tempfile.TemporaryDirectory() as tmp, \
            tk.keeper_host(ps=[[vision], [vision], [vision], [tk._row()]], loads=loads,
                           rest=[v1_doc()]) as (base, fake, rec, journal, clock), \
            ot.env(IGORLM_MODELS_FILE=_no_vision_auto_selection(tmp)):
        server._autoload_last["stale"] = True
        assert server._vision_auto(server._vision_slot()) is False, "staging: vision off"
        assert server._autoload_engine()["model"] == tk.IDENT, "staging: the same chat model"
        path = os.path.join(tmp, kl.FILE_NAME)
        driver, _w = _wired(base, lease_cfg(), path, journal)
        vision_thread = server._vision_thread
        driver.start()
        out = {}
        worker = threading.Thread(target=lambda: out.update(d=driver.tick()),
                                  name="test-keeper-retry-tick", daemon=True)
        worker.start()
        try:
            assert fake.wait_load_started(), "the retried lms load never started"
            during = _read(path)
        finally:
            fake.release()
            worker.join(60)
        try:
            assert not worker.is_alive() and out["d"].verdict == kp.LOAD, out
            assert (during["state"], during["seq"]) == ("loading", 3), \
                "start 1, loading 2, loading again before the retry 3"
            assert len(fake.loads()) == 2 and ["unload", server.VISION_MODEL] in fake.argv()
            assert _read(path)["state"] == "keeping" and _read(path)["seq"] == 4
            assert server._vision_thread is vision_thread, "no vision resolution started"
            assert ot.forbidden(rec) == []
        finally:
            driver.stop()
            server._autoload_last["stale"] = True


def t_l1_crafted_lease_stamps_are_invalid_never_a_crash():
    """Gate L1: a lease file whose stamps are huge, not finite or outside any clock (claimed_at
    included) reads as invalid, so the lease line says "not written", and nothing raises."""
    uid = ME
    base_doc = json.dumps(_lease_doc(state="claiming", unit=TIMER, claimed_at=111.0))
    crafted = [base_doc.replace('"claimed_at": 111.0', '"claimed_at": ' + v)
               for v in ("1" + "0" * 400, "NaN", "Infinity", "1e300", "-1e300", "true")]
    crafted += [base_doc.replace(f'"written_at": {NOW - 20}', '"written_at": ' + v)
                for v in ("1e300", "-1e300", "-1")]
    crafted += [base_doc.replace(f'"expires_at": {NOW + 226}', '"expires_at": 1e300')]
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, kl.FILE_NAME)
        for text in crafted:
            assert text != base_doc, "the crafted value was substituted"
            with open(path, "w") as f:
                f.write(text)
            doc, why = kl.read_lease(path, uid)
            assert doc is None and why.startswith("lease invalid"), (text[:80], why)
            view = kl.lease_view((doc, why), None, lease_cfg(), NOW)
            assert view.kind == kl.NOT_WRITTEN, view
        with open(path, "w") as f:
            f.write(base_doc)
        assert kl.read_lease(path, uid)[0] is not None, "the plain document is valid"


def tm_k12_lms_ps_disagreeing_again_and_again_backs_off():
    """Gate L3 (EC-K22, the TM-K9 doubles): REST keeps saying absent while the action-time
    `lms ps` keeps saying loaded. Each Skip counts into the backoff, so the ticks in between
    stand down `backoff` with no `lms ps` and no `loading` record; no attempt is counted."""
    with tk.keeper_host(ps=[[tk._row()]], rest=[v1_doc()]) as (driver, fake, rec, journal,
                                                               clock):
        path = os.path.join(server.LEDGER_DIR, kp.STATE_FILE)
        assert driver.tick().rule == "recheck"
        st = kp.read_state(path)
        assert st["confirm_skips"] == 1 and st["backoff_until"] == clock.t + kp.BACKOFF_S[0], st
        ps_runs = len(fake.argv())
        clock.t += 30
        d = driver.tick()
        assert d.rule == "backoff" and "lms ps did not confirm" in d.detail, d
        assert len(fake.argv()) == ps_runs, "no lms ps while backing off"
        clock.t += 31
        assert driver.tick().rule == "recheck"
        st = kp.read_state(path)
        assert st["confirm_skips"] == 2 and st["backoff_until"] == clock.t + kp.BACKOFF_S[1], st
        assert st["loads"] == [] and st["failures"] == 0 and fake.loads() == []


def t_l3_confirm_skips_count_into_the_backoff():
    """Gate L3, pure: confirm_skipped() advances the backoff by the consecutive Skips, without
    an attempt; an attempt or a healthy record starts the count again."""
    st = kp.confirm_skipped(kp.fresh_state(), NOW)
    assert (st["confirm_skips"], st["backoff_until"]) == (1, NOW + kp.BACKOFF_S[0]), st
    st = kp.confirm_skipped(st, NOW + 100)
    assert (st["confirm_skips"], st["backoff_until"]) == (2, NOW + 100 + kp.BACKOFF_S[1]), st
    assert st["loads"] == [] and st["failures"] == 0
    assert kp.after_attempt(st, True, NOW + 500)["confirm_skips"] == 0
    healthy, _line = kp.record(st, kp.Decision(kp.HEALTHY, "x", "ok"), NOW + 600, "shared",
                               "o", "")
    assert healthy["confirm_skips"] == 0
    held, _line = kp.record(st, kp.Decision(kp.STAND_DOWN, "h", "held"), NOW + 600, "shared",
                            "o", "")
    assert held["confirm_skips"] == 2, "a stand-down keeps the count"
    f = tk.facts(verdict=tk.absent(), backoff_until=NOW + 60, backoff_why=kp.confirm_why(2))
    d = kp.decide(f)
    assert d.rule == "backoff" and d.detail.startswith("lms ps did not confirm"), d


def tm_k12_an_unwired_keeper_never_hands_shake():
    """Gate L4: the keeper thread runs in this process without a Writer (the lease table was
    added after the daemon started): the handshake is not live, whatever the files say, and
    the lease line says to restart IgorLM. The keeper is a real Driver over the TM-K9
    doubles, set as the server's _KEEPER for the block (real wiring, no stand-in)."""
    with tempfile.TemporaryDirectory() as tmp:
        table, ack, lease = _handshake_table(tmp)
        with tk.keeper_host(table=table) as (driver, fake, rec, journal, clock):
            other = kl.Writer(server._owner.read_config().lease, lease, [].append)
            other.at(kp.LEASE_START, record(first_by=time.time() + 60), target(), time.time())
            _ack_at(ack, _read(lease)["claim"], time.time())
            cfg = server._owner.read_config().lease
            assert server._lease_handshake(cfg)[0] is True, "no keeper here: the files"
            with ot.stubbed(_KEEPER=driver, _KEEPER_LEASE=None):
                try:
                    driver.start()
                    live, why = server._lease_handshake(cfg)
                    assert (live, why) == (False, kl.UNWIRED), (live, why)
                    lines = server._keeper_doctor_lines()
                    leased = [x for x in lines if x.startswith(kl.LEASE_LABEL)]
                    assert len(leased) == 1 and "restart IgorLM" in leased[0], lines
                finally:
                    driver.stop()


def tm_k12_an_unreadable_partner_stands_the_keeper_down():
    """Gate N1 wiring (TM-K1's approved recorder answering `systemctl is-active` with
    nothing): with [lmstudio.lease] the partner counts as active and not deferring; without
    the sub-table the unit is not active, as before (RT-K7)."""
    with tempfile.TemporaryDirectory() as tmp:
        table, ack, lease = _handshake_table(tmp)
        rec = ot.Recorder(lambda argv: (1, "") if "is-active" in argv else (0, "active\n"))
        with ot.host(table), ot.stubbed(_launcher_cmd=rec._launch):
            assert server._conflicting_now() == (TIMER, lo.UNREADABLE)
        with ot.host(tk.CONFLICTING_TABLE), ot.stubbed(_launcher_cmd=rec._launch):
            assert server._conflicting_now() is None, "RT-K7: unchanged without the lease"


def t_home_reads_the_lease_and_ack_files():
    """FR-K33's Home: the lease line from the real lease and ack files (no command, no HTTP),
    naming the lease path once, and the maintenance window line (Phase 6's text)."""
    with tempfile.TemporaryDirectory() as tmp:
        table, ack, lease = _handshake_table(tmp)
        with ot.host(table):
            w = kl.Writer(server._owner.read_config().lease, lease, [].append)
            now = time.time()
            rec = record(tick=now, keeper_started=now - 60, keeper_pid=os.getpid(),
                         keeper_start_ticks=kp.process_start_ticks(os.getpid()))
            kp.save_state(os.path.join(server.LEDGER_DIR, kp.STATE_FILE), rec)
            w.at(kp.LEASE_TICK, rec, target(), now)
            _ack_at(ack, _read(lease)["claim"], now - 40)
            lmstudio_jobs.open_window(server.LEDGER_DIR, now, 600, "maintainer OK")
            lines = server._keeper_home()["lines"]
            leased = [x for x in lines if x.startswith(kl.LEASE_LABEL)]
            assert len(leased) == 1 and f"partner {TIMER} deferring" in leased[0], lines
            assert leased[0].endswith(f"; lease file {lease}"), leased
            assert sum(lease in x for x in lines) == 1, "the path is named once"
            windows = [x for x in lines if x.startswith(kp.WINDOW_LABEL)]
            assert windows == [f"{kp.WINDOW_LABEL} "
                               f"{kp.window_status(server.LEDGER_DIR, time.time())}"], lines
            assert "maintenance window open until" in windows[0], windows
            doctor = server._keeper_doctor_lines()
            assert any(x.startswith(kl.LEASE_LABEL) for x in doctor) and \
                any(x.startswith(kp.WINDOW_LABEL) for x in doctor), doctor
            status = server._keeper_status()
            assert any(x.startswith(kl.LEASE_LABEL) for x in status["lines"]), status
            assert not any(x.startswith(kp.WINDOW_LABEL) for x in status["lines"]), \
                "the CLI prints the route's own window field"


def rt_k7_without_the_sub_table_no_ack_read_and_the_same_texts():
    """RT-K7 (NFR-K9): without [lmstudio.lease] the conflicting stand-down reads as before,
    no lease line is shown and no ack is read (the predicate needs no handshake)."""
    with tk.keeper_host(table=tk.CONFLICTING_TABLE, ps=[[tk._row()]]) as \
            (driver, fake, rec, journal, clock):
        assert server._conflicting_now() == (TIMER, "")
        d = driver.tick()
        assert (d.detail, d.unit) == (f"{TIMER} is active", TIMER), d
        lines = server._keeper_doctor_lines()
        assert not any(x.startswith(kl.LEASE_LABEL) for x in lines), lines


# ---- bug_keeper_lease_laptop_lows L-K8b: the keeper's reason and this check's lease agree ------
CONFLICTING = record(verdict=kp.STAND_DOWN, rule="conflicting", unit=TIMER,
                     detail=f"{TIMER} is active and {lo.NOT_ACKNOWLEDGED}")


def _timeline(tmp):
    """A real Writer over a temp lease path and a temp ack path that nothing writes,
    ack_ttl_s 300, started at NOW. (writer, cfg, lease path, ack path)"""
    ack, path = os.path.join(tmp, "ack.json"), os.path.join(tmp, kl.FILE_NAME)
    cfg = lease_cfg(ack_file=ack, ack_ttl_s=300, file=path)
    w = kl.Writer(cfg, path, [].append)
    w.at(kp.LEASE_START, record(), target(), NOW)
    return w, cfg, path, ack


def _check(w, path, at, rec=CONFLICTING):
    """One keeper check in the Driver's order: the handshake read for the tick (record=True),
    then the tick's publish. ((live, why), the lease document written)"""
    got = w.handshake(at, record=True)
    w.at(kp.LEASE_TICK, rec, target(), at)
    return got, _read(path)


def rt_b1_the_retry_check_reads_the_claim_it_makes():
    """RT-B1 (FR-1): on the check that re-claims after the retry wait, the keeper's reason is
    "has not acknowledged the keeper lease" (the claim this check makes), not "released";
    during the wait it is "released". Also after a keeper-off release (no retry time), and
    with an ack for the OLD claim present (EC-B2: gate M1, never live). Catches: the keeper's
    reason naming a released lease on the check that claims again (the laptop's 09:47:26)."""
    with tempfile.TemporaryDirectory() as tmp:
        w, _cfg, path, ack = _timeline(tmp)
        old = _read(path)["claim"]
        assert _check(w, path, NOW + 60)[1]["state"] == "claiming"
        assert _check(w, path, NOW + 420)[1]["state"] == "released"
        got, doc = _check(w, path, NOW + 480)
        assert got == (False, kl.RELEASED_WHY) and doc["state"] == "released", (got, doc)
        _ack_at(ack, old, NOW + 1300)                    # EC-B2: an ack for the old claim
        got, doc = _check(w, path, NOW + 1320)
        assert got == (False, lo.NOT_ACKNOWLEDGED), got
        assert (doc["state"], doc["seq"]) == ("claiming", 1) and doc["claim"] != old, doc
    with tempfile.TemporaryDirectory() as tmp:
        w, _cfg, path, _ack = _timeline(tmp)
        w.at(kp.LEASE_TICK, record(verdict=kp.OFF, rule="ineligible", detail="x"), target(),
             NOW + 60)
        assert _read(path)["state"] == "released", "keeper off: released, no retry time"
        got, doc = _check(w, path, NOW + 120)
        assert got == (False, lo.NOT_ACKNOWLEDGED) and doc["state"] == "claiming", (got, doc)


def rt_b2_the_release_check_reads_the_release_it_makes():
    """RT-B2 (FR-2, EC-B3): on the check whose publish releases a claim that waited over
    ack_ttl_s, the keeper's reason is "the keeper lease is released"; one check earlier (not
    over 300 s) it is still the handshake's own reason. The lease documents are unchanged
    (NFR-1). Catches: a reason that still says "not acknowledged" on the release check."""
    with tempfile.TemporaryDirectory() as tmp:
        w, _cfg, path, _ack = _timeline(tmp)
        _check(w, path, NOW + 60)
        got, doc = _check(w, path, NOW + 360)
        assert got == (False, lo.NOT_ACKNOWLEDGED) and doc["state"] == "claiming", (got, doc)
        assert doc["reason"] == f"waiting for {TIMER} to acknowledge the keeper lease " \
                                "(claimed 300 s ago)", doc["reason"]
        got, doc = _check(w, path, NOW + 420)
        assert got == (False, kl.RELEASED_WHY), got
        assert doc["state"] == "released" and doc["reason"].startswith(
            f"{TIMER} has not acknowledged the keeper lease within 300 s; the next claim at "), doc
    with tempfile.TemporaryDirectory() as tmp:          # EC-B3: an ack that does not defer
        w, _cfg, path, ack = _timeline(tmp)
        _check(w, path, NOW + 60)
        _ack_at(ack, _read(path)["claim"], NOW + 350, deferring=False, reason="busy")
        assert _check(w, path, NOW + 360)[0] == (False, "says it is not deferring: busy")
        got, doc = _check(w, path, NOW + 420)
        assert got == (False, kl.RELEASED_WHY) and doc["state"] == "released", (got, doc)


def rt_b3_the_server_judges_the_outlook_on_the_checks_clock():
    """RT-B3 (FR-4): server._lease_handshake hands the check's own time to the Writer
    (tick=), so the outlook does not depend on the wall clock (NOW is in 2027). The Writer is
    real and set as the server's _KEEPER_LEASE, as _start_keeper sets it. Catches: the
    outlook judged on time.time() instead of the check's clock."""
    with tempfile.TemporaryDirectory() as tmp:
        w, cfg, path, _ack = _timeline(tmp)
        for at in (NOW + 60, NOW + 420):
            w.at(kp.LEASE_TICK, CONFLICTING, target(), at)
        assert _read(path)["state"] == "released"
        with ot.stubbed(_KEEPER_LEASE=w):
            assert server._lease_handshake(cfg, record=True, tick=NOW + 1320) == \
                (False, lo.NOT_ACKNOWLEDGED)
            assert server._lease_handshake(cfg, record=True, tick=NOW + 480) == \
                (False, kl.RELEASED_WHY)


def rt_b4_bench_and_setup_reads_are_unchanged():
    """RT-B4 (FR-5, a guard): a read that is not the keeper's own check (record=False: bench
    begin, setup S18) and file_handshake answer the lease as it stands, as before."""
    uid = ME
    with tempfile.TemporaryDirectory() as tmp:
        w, cfg, path, _ack = _timeline(tmp)
        for at in (NOW + 60, NOW + 360):
            w.at(kp.LEASE_TICK, CONFLICTING, target(), at)
        assert w.handshake(NOW + 420, record=False) == (False, lo.NOT_ACKNOWLEDGED)
        assert kl.file_handshake(cfg, path, uid, NOW + 420) == (False, lo.NOT_ACKNOWLEDGED)
        w.at(kp.LEASE_TICK, CONFLICTING, target(), NOW + 420)
        assert w.handshake(NOW + 1320, record=False) == (False, kl.RELEASED_WHY)
        assert kl.file_handshake(cfg, path, uid, NOW + 1320) == (False, kl.RELEASED_WHY)


def rtm_b1_the_keeper_line_and_the_lease_agree_on_every_check():
    """RTM-B1 (APPROVED by the user 2026-12-01): IT-K8's laptop sequence through the real
    Driver -> port -> server._conflicting_now -> Writer path, on the approved TM-K9 doubles
    (FakeLms, the _url_ok stub, the fake clock, the captured log), TM-K1's launcher recorder
    answering "active" (the partner timer stays active) and TM-K12's RestReader, all through
    keeper_host(); the ack and lease files are real temp files nothing acknowledges. After
    every check the saved keeper detail and the lease agree: claiming <-> "has not
    acknowledged", released <-> "released", on the release (+420) and retry (+1320) checks
    too. Nothing loads. Catches: the stale reason, with the check's fake clock against the
    real time the ack is read on."""
    with tempfile.TemporaryDirectory() as tmp:
        table, _ack, lease = _handshake_table(tmp)
        with tk.keeper_host(table=table + "ack_ttl_s = 300\n", rest=[v1_doc()]) as \
                (base, fake, rec, journal, clock):
            w = _server_writer(journal)
            driver = kp.Driver(base.ports._replace(lease=w.at))
            state = os.path.join(server.LEDGER_DIR, kp.STATE_FILE)
            with ot.stubbed(_KEEPER_LEASE=w):
                try:
                    driver.start()
                    old = _read(lease)["claim"]
                    for step, expected in ((60, "claiming"), (360, "released"),
                                           (60, "released"), (840, "claiming"),
                                           (60, "claiming")):
                        clock.t += step
                        d = driver.tick()
                        doc = _read(lease)
                        why = lo.NOT_ACKNOWLEDGED if expected == "claiming" else \
                            kl.RELEASED_WHY
                        at = clock.t - NOW
                        assert (d.rule, doc["state"]) == ("conflicting", expected), (at, d, doc)
                        assert d.detail == f"{TIMER} is active and {why}", (at, d.detail)
                        assert kp.read_state(state)["detail"] == d.detail, at
                        if at == 1320:
                            assert doc["seq"] == 1 and doc["claim"] != old, doc
                    assert fake.loads() == [], "nothing loads beside the partner"
                finally:
                    driver.stop()
            assert ot.forbidden(rec) == []


def t_port_the_server_reads_the_lease_files_without_raising_on_any_system():
    """The Windows port. The server's two readers of the lease files (_lease_handshake in a
    process without the keeper's Writer, and _keeper_lease_now) take this user's identity
    from the host layer (os.getuid does not exist on Windows) and read the files through it
    (keeper_lease._read_capped over igorlm.hostos.paths.open_nofollow), so they answer on
    both systems in keeper_lease's own words: a lease that was never written is a handshake
    that is not live and a lease "not written: no lease file". Real paths in a temp dir; no
    double."""
    with tempfile.TemporaryDirectory() as tmp:
        cfg = lease_cfg(ack_file=os.path.join(tmp, "ack.json"),
                        file=os.path.join(tmp, "lease.json"))
        live, why = server._lease_handshake(cfg)
        view, path = server._keeper_lease_now(cfg, time.time())
    assert (live, why) == (False, "no keeper lease is written"), (live, why)
    assert path == cfg.file and view.kind == kl.NOT_WRITTEN, (path, view)
    assert view.text == "not written: no lease file", view
    assert not hasattr(server, "LEASE_UNREADABLE"), "the stopgap of the first port is gone"


# ---- who may write the lease (Windows: the access list; Linux: the modes) -------------------
# Trustees of an access entry that are never "someone else": the Administrators group, SYSTEM,
# and the two names the system uses for "whoever owns this" (OWNER RIGHTS, CREATOR OWNER), as
# the system's own text form of an access list (SDDL) writes them: by alias, or by number.
_OWN_TRUSTEES = frozenset({"BA", "SY", "OW", "CO", "S-1-3-4", "S-1-3-0"})


def _allowed(sddl):
    """The trustees of the allow entries in an access list's text form (SDDL), in order:
    "D:P(A;OICI;FA;;;SY)(A;OICIID;FA;;;S-1-5-21-...)" -> ["SY", "S-1-5-21-..."]. Deny entries
    admit nobody and are left out. Pure."""
    return [who for kind, who in re.findall(r"\(([A-Z]+);[^;()]*;[^;()]*;[^;()]*;[^;()]*;"
                                            r"([^;()]+)\)", sddl) if kind == "A"]


def _admitted_beyond(made, above, me):
    """THE RULE for what IgorLM creates on Windows, over plain texts: the trustees that the
    access list `made` (SDDL) admits although the list of the directory `above` does not, and
    who are neither this user (`me`, a SID), nor an administrator identity, nor the owner's
    own names. Empty when IgorLM widened nothing. Whether an entry is marked as inherited is
    deliberately not asked: a system may mark the entries it takes from the directory above,
    or copy them unmarked (GitHub's hosted Windows machines do), and a directory made with
    mode 0700 carries the three entries Python itself writes (SYSTEM, Administrators, the
    owner). What matters is whom the list lets in. Pure."""
    known = set(_allowed(above)) | _OWN_TRUSTEES | {me}
    return [who for who in _allowed(made)
            if who not in known and not hostpaths.administrator(who)]


def _sddl(path):
    """Windows: the access list of `path` in the system's own text form, from the system's
    own icacls (`/save`: no account names, so no language and no name lookup in it)."""
    with tempfile.TemporaryDirectory() as out:
        saved = os.path.join(out, "acl.txt")
        subprocess.run(["icacls", path, "/save", saved], check=True, capture_output=True)
        with open(saved, encoding="utf-16-le") as f:
            lines = [line.strip() for line in f.read().lstrip("\ufeff").splitlines()]
    return [line for line in lines if line][-1]


def _who(sddl):
    """An access list's allow trustees in few characters: each once, this user as "me", any
    other account by the last part of its number ("..-1002")."""
    short = []
    for who in _allowed(sddl):
        name = "me" if who == ME else (".." + who[who.rindex("-"):] if "-" in who else who)
        if name not in short:
            short.append(name)
    return ",".join(short)


def _write_facts(made, above):
    """One compact line (about 160 characters) of what the write rule decided on for `made`:
    its owner, whether that is the administrator, this user, whom its access list admits and
    whom the list of the directory above admits."""
    owner = hostpaths.owner(made)
    return (f"facts: {os.path.basename(made)} owner={_text(owner)} "
            f"admin={hostpaths.administrator(owner)} me={_text(ME)} "
            f"admits={_who(_sddl(made))} above={_who(_sddl(above))}")


def t_port_the_write_rule_over_plain_access_lists():
    """_admitted_beyond(), the rule t_port_who_may_write_the_lease applies to the real
    directory, over access lists written out here, so every case is judged on every machine
    (this test cannot become an administrator): the two lists GitHub's hosted Windows
    machines showed for `igorlm/` (entries copied from the directory above without the
    inherited mark: under Python 3.13 the three of a 0700 directory, under 3.11 SYSTEM,
    Administrators and the account), an elevated creator under a CREATOR OWNER entry, the
    ordinary marked case, and three lists that DO let someone else in. Pure: SIDs and SDDL
    are plain text, so it runs on Linux too."""
    me, other = "S-1-5-21-1-2-3-1001", "S-1-5-21-1-2-3-1002"
    py313 = "D:P(A;OICI;FA;;;SY)(A;OICI;FA;;;BA)(A;OICI;FA;;;OW)"
    account = f"(A;OICI;FA;;;SY)(A;OICI;FA;;;BA)(A;OICI;FA;;;{me})"
    marked = f"D:AI(A;OICIID;FA;;;SY)(A;OICIID;FA;;;BA)(A;OICIID;FA;;;{me})"
    quiet = [("hosted, 3.13: unmarked copies of a 0700 directory's entries",
              "D:(A;OICI;FA;;;SY)(A;OICI;FA;;;BA)(A;OICI;FA;;;OW)", py313, other),
             ("hosted, 3.11: unmarked copies, the account's own entry", "D:" + account,
              "D:AI" + account, me),
             ("the same list for another user: the directory above admits that account",
              "D:" + account, "D:AI" + account, other),
             ("marked as inherited (a standard account)", marked, marked, me),
             ("the lease file: no inheritance flags",
              f"D:AI(A;ID;FA;;;SY)(A;ID;FA;;;BA)(A;ID;FA;;;{me})", marked, me),
             ("an elevated creator under CREATOR OWNER: the owner is Administrators",
              "D:AI(A;ID;FA;;;BA)(A;OICIIOID;GA;;;CO)(A;OICIID;FA;;;SY)",
              "D:AI(A;OICIIO;GA;;;CO)(A;OICI;FA;;;SY)", me),
             ("this user's own entry, not in the list above", f"D:(A;;FA;;;{me})",
              "D:(A;OICI;FA;;;SY)", me),
             ("a deny entry admits nobody", "D:(D;;FA;;;WD)(A;;FA;;;SY)", "D:(A;;FA;;;SY)", me)]
    for name, made, above, who in quiet:
        assert _admitted_beyond(made, above, who) == [], (name, _admitted_beyond(made, above,
                                                                                 who))
    loud = [("everyone", "D:(A;;FA;;;WD)(A;;FA;;;SY)", "D:(A;OICI;FA;;;SY)", ["WD"]),
            ("the users group", f"{py313}(A;OICI;0x1301bf;;;BU)", py313, ["BU"]),
            ("another account", f"D:(A;;FA;;;{other})(A;;FA;;;{me})", f"D:(A;;FA;;;{me})",
             [other])]
    for name, made, above, want in loud:
        assert _admitted_beyond(made, above, me) == want, (name, _admitted_beyond(made, above,
                                                                                 me))
    assert _allowed("O:BAG:SYD:PAI(A;OICI;FA;;;SY)(D;;FA;;;WD)(A;ID;0x1200a9;;;S-1-5-32-545)") \
        == ["SY", "S-1-5-32-545"]


def t_port_the_write_rule_on_real_access_lists():
    """The same rule over real directories whose access lists this test changes with the
    system's own icacls, as a standard account may on what it owns (Windows; on Linux the
    modes are the guarantee and t_port_who_may_write_the_lease pins them):

      * a directory whose entries are COPIES of the ones above, not marked as inherited
        (`/inheritance:d` makes exactly the list GitHub's hosted machines showed for
        `igorlm/`): nobody is admitted beyond the directory above;
      * the same directory once it also admits everyone: the rule names them;
      * a lease published into the copied-entries directory admits nobody beyond it, and
        IgorLM reads it back."""
    if hostfiles.MODES_ENFORCED:
        return
    with tempfile.TemporaryDirectory() as tmp:
        folder = os.path.join(tmp, kl.DIR_NAME)
        os.mkdir(folder)
        subprocess.run(["icacls", folder, "/inheritance:d"], check=True, capture_output=True)
        made, above = _sddl(folder), _sddl(tmp)
        marks = re.findall(r"\(A;([A-Z]*);", made)
        check(marks and not any("ID" in flags for flags in marks),
              "staging: the entries are copies, none marked as inherited: " + made,
              lambda: _write_facts(folder, tmp))
        check(_admitted_beyond(made, above, ME) == [],
              f"copied entries read as someone new: {_admitted_beyond(made, above, ME)}",
              lambda: _write_facts(folder, tmp))
        path = os.path.join(folder, kl.FILE_NAME)
        w = kl.Writer(lease_cfg(), path, [].append)
        assert w.at(kp.LEASE_START, record(), target(), NOW) is True, w.error
        check(_admitted_beyond(_sddl(path), made, ME) == [], "the lease admits someone new",
              lambda: _write_facts(path, folder))
        check(kl.read_lease(path, ME)[0] is not None, "the lease is not read back",
              lambda: _owner_facts(path))
        subprocess.run(["icacls", folder, "/grant", "*S-1-1-0:(RX)"], check=True,
                       capture_output=True)
        try:
            check(_admitted_beyond(_sddl(folder), above, ME) == ["WD"],
                  "everyone was admitted and the rule did not say so",
                  lambda: _write_facts(folder, tmp))
        finally:
            subprocess.run(["icacls", folder, "/remove:g", "*S-1-1-0"], check=True,
                           capture_output=True)


def t_port_who_may_write_the_lease():
    """Who may write the lease is decided by its directory, by each system's own means.
    Linux: IgorLM makes `igorlm/` 0755 and the lease 0644 whatever the umask (the unchanged
    guarantee, here under a umask of 077). Windows has no mode bits, and IgorLM sets no
    access rule: the directory it makes and the lease in it admit nobody beyond whom the
    directory above admits, this user and the administrator (_admitted_beyond over the
    system's own text of the three access lists), and their owner is whom the system makes
    the creator: this user, or the Administrators group when the suite runs elevated. Both
    owners read the lease back. Real files, the system's own icacls. A failure ends with the
    facts the rule decided on."""
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, kl.DIR_NAME, kl.FILE_NAME)
        saved = os.umask(0o077)
        try:
            w = kl.Writer(lease_cfg(), path, [].append)
            assert w.at(kp.LEASE_START, record(), target(), NOW) is True, w.error
        finally:
            os.umask(saved)
        folder = os.path.dirname(path)
        if hostfiles.MODES_ENFORCED:
            assert stat.S_IMODE(os.stat(folder).st_mode) == 0o755, oct(os.stat(folder).st_mode)
            assert stat.S_IMODE(os.stat(path).st_mode) == 0o644, oct(os.stat(path).st_mode)
        else:
            for made, above in ((folder, tmp), (path, folder)):
                beyond = _admitted_beyond(_sddl(made), _sddl(above), ME)
                check(not beyond, f"{made} admits someone the directory above does not: "
                                  f"{beyond}", lambda: _write_facts(made, above))
        for made, above in ((folder, tmp), (path, folder)):
            owner = hostpaths.owner(made)
            check(kl.owner_problem(owner, ME) == "", f"{made} is not this user's to read back",
                  (lambda: _write_facts(made, above)) if WINDOWS
                  else (lambda: _owner_facts(made)))
        # and IgorLM reads its own lease back through the same door as an ack
        doc, why = kl.read_lease(path, ME)
        check(doc is not None and why == "" and doc["state"] == "starting",
              f"the lease IgorLM wrote is not read back: {why}", lambda: _owner_facts(path))


def t_port_the_ownership_rule_for_every_owner():
    """keeper_lease.owner_problem(), the one ownership rule of FR-K27, with the identities as
    arguments, so the administrator's half is judged on a machine where this test is no
    administrator (and the plain user's half where it is one: GitHub's hosted Windows
    account is an elevated administrator, whose new files belong to the Administrators
    group). A file may be read when its owner is the asking user or an administrator
    identity of this system; a person's own file passes for that person under either owner.
    Pure; then the same rule on a real file this test wrote, whoever its owner is here."""
    stranger = _stranger(ME)
    admins = (("S-1-5-32-544", "S-1-5-18",
               "S-1-5-80-956008885-3418522649-1831038044-1853292631-2271478464")
              if WINDOWS else (0,))
    for admin in admins:
        for asked in (ME, stranger):
            assert kl.owner_problem(admin, asked) == "", (admin, asked)
    assert kl.owner_problem(ME, ME) == "" and kl.owner_problem(stranger, stranger) == ""
    for owner, asked in ((stranger, ME), (ME, stranger)):
        if hostpaths.administrator(owner):          # this suite runs as root: uid 0 is ME
            continue
        why = kl.owner_problem(owner, asked)
        assert why == (f"owned by {hostpaths.owner_text(owner)}, not by "
                       f"{hostpaths.owner_text(asked)} or the system's administrator"), why
    assert kl.owner_problem(None, ME) == "its owner could not be read"
    if WINDOWS:
        # membership is not ownership: an account is never itself "the administrator", and
        # the users' group and everyone are not either
        for owner in ("S-1-5-32-545", "S-1-1-0", "S-1-5-21-1-2-3-500", "S-1-5-32-5440"):
            assert kl.owner_problem(owner, ME).startswith("owned by "), owner
    else:
        assert kl.owner_problem(False, 1000).startswith("owned by "), "False is not uid 0"
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "ack.json")
        _write_ack(path, ACK)
        owner = hostpaths.owner(path)
        check(kl.owner_problem(owner, ME) == "", "this test's own file is refused to itself",
              lambda: _owner_facts(path))
        ack, why = kl.read_ack(path, ME, NOW)
        check(ack == ACK, "this test's own ack is not read: " + why,
              lambda: _owner_facts(path))
        refused = kl.owner_problem(owner, stranger)
        ack, why = kl.read_ack(path, stranger, NOW)
        check((ack is None) == bool(refused) and refused in why,
              "the reader and the rule disagree: " + why, lambda: _owner_facts(path, stranger))


# A file of the operating system's own: owned by its administrator, readable by everyone.
SYSTEM_FILE = (os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "System32",
                            "kernel32.dll") if WINDOWS else "/etc/passwd")


def t_port_whose_file_an_ack_may_be():
    """The ownership rule of FR-K27 on both systems, on the file that was opened: a file the
    system's administrator owns passes it (root on Linux; Administrators, SYSTEM or
    TrustedInstaller on Windows: a watchdog that runs as a service writes such a file), a
    file this user wrote passes it, and for any other identity both are refused with the
    owner named. The administrator's file here is one of the operating system's own, so its
    content is no ack: it is refused for its size or content, never for its owner."""
    ack, why = kl.read_ack(SYSTEM_FILE, ME, NOW)
    assert ack is None and "owned by" not in why, why
    assert "larger than" in why or "not JSON" in why or "invalid" in why, why
    stranger = _stranger(ME)
    ack, why = kl.read_ack(SYSTEM_FILE, stranger, NOW)
    assert ack is None and "owned by" not in why, "the administrator's file, whoever asks: " + why
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "ack.json")
        _write_ack(path, ACK)
        assert kl.read_ack(path, ME, NOW) == (ACK, "")
        ack, why = kl.read_ack(path, stranger, NOW)
        mine = hostpaths.owner(path)
        if hostpaths.administrator(mine):
            # root, or an elevated Windows session whose files belong to the administrators
            assert ack == ACK, "this user is the administrator: its files pass for everyone"
        else:
            assert ack is None and hostpaths.owner_text(mine) in why, why
            assert why.startswith("acknowledgement not read: owned by "), why
        lease = os.path.join(tmp, "lease.json")
        kl.publish(lease, kl.lease_doc(record(), state_of(), claim(),
                                       kl.Publish(kp.LEASE_TICK, NOW, MODELS)))
        assert kl.read_lease(lease, ME)[0] is not None
        link = os.path.join(tmp, "lease-link.json")
        if _symlink(lease, link):
            doc, why = kl.read_lease(link, ME)
            assert doc is None and why.startswith("lease not read: "), (doc, why)
            assert kl.file_handshake(lease_cfg(ack_file=path), link, ME, NOW) == \
                (False, "no keeper lease is written"), "a link is no lease"
        else:
            print("NOTE t_port_whose_file_an_ack_may_be: this user may not make symbolic "
                  "links on this machine, so the link case did not run")


TESTS = [t_k32_the_keeping_document_exactly,
         t_k32_expiry_per_publish_point_and_the_cap,
         t_k32_every_state_and_in_charge,
         t_k47_the_record_fields_are_copied_and_no_second_pid_or_start,
         t_the_document_satisfies_the_contract_w1_types,
         t_k42_lease_state_table,
         t_k42_claiming_times_out_and_is_retried,
         t_k34_lease_path,
         t_k34_the_igorlm_dir_is_made_but_never_a_missing_parent,
         t_ec_k13_an_unwritable_directory_is_a_surfaced_error,
         t_k33_publish_is_atomic_0644_bounded,
         t_the_writer_claims_counts_and_renews_after_a_release,
         t_the_writer_times_a_claim_out_and_retries,
         t_stop_is_sticky_and_keeps_the_longer_expiry,
         t_stop_after_a_release_never_takes_control_back,
         t_k42_the_claim_timer_spans_the_whole_claim,
         t_concurrent_publishes_never_interleave,
         t_k46_startup_release,
         t_k35_the_lease_sub_table,
         t_k35_protected_identifiers_and_the_lease_in_one_table,
         t_k35_lease_problems_carry_one_table_prefix,
         t_k36_read_ack,
         t_k36_handshake,
         t_action_bound_covers_one_keeper_load_with_its_recovery,
         t_tick_bound_covers_one_ticks_bounded_reads,
         t_the_loading_lease_covers_one_load_attempt,
         t_a_retried_action_publishes_loading_twice,
         tm_k12_the_retried_load_refreshes_the_loading_lease,
         tm_k12_the_retry_port_is_handed_only_with_a_lease,
         rt_k7_without_the_sub_table_no_writer_and_no_file,
         t_the_server_builds_the_writer_from_the_config,
         t_k46_wiring_the_boot_release_where_the_keeper_is_not_wanted,
         t_window_until_is_the_open_windows_end_or_null,
         t_the_writer_publishes_window_until_from_its_window_port,
         t_a_failing_window_port_is_journaled_once_and_no_window,
         t_an_unserializable_record_is_a_failed_write,
         t_k30_protected_drift_keeps_the_lease_in_charge,
         tm_k12_start_tick_loading_and_stop_publish_in_order,
         tm_k12_beside_an_active_partner_it_claims_and_nothing_loads,
         tm_k12_stop_while_a_load_runs_is_prompt_and_stays_stopping,
         tm_k12_stop_after_a_released_tick_writes_nothing,
         t_k48_rest_rows_grade_as_the_lms_ps_rows_do,
         t_k49_the_keepers_reader_choice,
         t_k36_the_writer_handshake_over_real_files,
         t_k42_a_live_handshake_ends_claiming_and_a_lost_one_claims_again,
         t_k42_lease_doc_claimed_at_only_while_claiming,
         t_k44_the_lease_lines,
         t_k44_status_lines_carry_the_lease_line,
         t_file_handshake_for_a_process_without_the_writer,
         t_the_keepers_rest_read_fails_to_none,
         t_the_lease_unit_is_bounded_on_the_surfaces,
         tm_k12_beside_an_active_partner_nothing_loads_until_a_matching_ack,
         tm_k12_a_shared_tick_reads_rest_and_runs_no_lms,
         tm_k12_an_own_host_keeps_lms_ps,
         tm_k12_rest_absent_but_lms_ps_ok_skips_without_an_attempt,
         tm_k12_a_hold_carries_its_end_into_the_lease,
         t_m1_an_ack_never_revives_a_released_claim,
         tm_k12_a_released_claim_loads_nothing_until_the_retry_is_acknowledged,
         t_a_claim_unacknowledged_on_its_tick_times_out,
         tm_k12_an_unreadable_partner_after_a_live_handshake_releases_the_claim,
         tm_k12_one_tick_republishes_loading_before_the_retried_load,
         t_l1_crafted_lease_stamps_are_invalid_never_a_crash,
         tm_k12_lms_ps_disagreeing_again_and_again_backs_off,
         t_l3_confirm_skips_count_into_the_backoff,
         tm_k12_an_unwired_keeper_never_hands_shake,
         tm_k12_an_unreadable_partner_stands_the_keeper_down,
         t_home_reads_the_lease_and_ack_files,
         rt_k7_without_the_sub_table_no_ack_read_and_the_same_texts,
         rt_b1_the_retry_check_reads_the_claim_it_makes,
         rt_b2_the_release_check_reads_the_release_it_makes,
         rt_b3_the_server_judges_the_outlook_on_the_checks_clock,
         rt_b4_bench_and_setup_reads_are_unchanged,
         rtm_b1_the_keeper_line_and_the_lease_agree_on_every_check,
         t_port_the_server_reads_the_lease_files_without_raising_on_any_system,
         t_port_the_write_rule_over_plain_access_lists,
         t_port_the_write_rule_on_real_access_lists,
         t_port_who_may_write_the_lease,
         t_port_the_ownership_rule_for_every_owner,
         t_port_whose_file_an_ack_may_be]

if __name__ == "__main__":
    ot.write_cfg()
    failed = 0
    for t in TESTS:
        t0 = time.monotonic()
        try:
            if kl is None:
                raise ImportError("igorlm/keeper_lease.py does not exist yet")
            t()
            print(f"PASS {t.__name__} ({time.monotonic() - t0:.1f}s)")
        except Exception as e:                           # report every failure, keep going
            failed += 1
            print(f"FAIL {t.__name__}: {type(e).__name__}: {e}")
    print(f"{len(TESTS) - failed}/{len(TESTS)} passed")
    sys.exit(1 if failed else 0)
