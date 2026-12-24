"""
The LM Studio setup checklist: is LM Studio installed, and can IgorLM use it
(feature_lmstudio_setup_assistant Phases 1-3).

`evaluate(facts, system)` judges the ordered checks S0-S18 over one facts dict and returns

  {"system",
   "checks": [{"id", "title", "blocking", "status", "detail", "held_back", "fix"}],
   "counts": {status: n}, "ready": bool, "fingerprint": str}

plus "note" on a view-only host only (see below). S6 and S7 also carry "engines": one
{"label", "url", "status", "detail"} line per enabled engine, in rank order. S9 also carries
"link_engines": the labels of the enabled engines IgorLM reaches over LM Link, in rank order
(setup_actions refuses to turn LM Link off while it is not empty).

"ready" (is_ready(), the one place it is decided): setup covers this OS (S0 ok) and every
blocking check is ok, n/a or a warning. A warning stays a warning everywhere (its glyph, the
short summary, exit code 2) but never blocks: S12's "Custom configuration: not approved" for a
runtime newer than the tested one is the one blocking check that can warn (the user's decision
D-1 of 2026-11-23, bug_setup_runtime_and_link_rules). A blocking fail, unknown or wait still
blocks.

A status is ok | warn | fail | waiting | unknown | n/a. `waiting` means a check this one needs
is not ok yet (`held_back` is then True), or that IgorLM itself will finish the step;
`unknown` means the fact could not be read, and nothing is ever guessed. A fix
is None, or {"kind": guide | act | link, "text", ...} from setup_fixes.FIXES for `system`: a
guide may carry "url", a link carries "href" (a Settings tab), and an act carries "action"
plus what setup_actions.offer() adds: "label", "will_run", "undo", "fingerprint" (what a
confirmation must match), "enabled", "reason" (the first reason it cannot run: no engine
configured, a view-only host, the target check already ok, or the action's own blocker) and
"runs". Judging stays pure: setup_actions only reads the facts here, and runs nothing until
its run() is called with a confirmation. The act that starts LM Studio is not shown at all
where LM Studio is not installed: there is nothing to start, and S2's fix comes first. S14's
Verify now (setup_actions.VERIFY_CHAT) is offered only when every file of the approved chat
entry is on disk at its pinned size and only the verify record is missing; setup never starts
it on its own (bug_release_install_fresh_findings D3, OD-1: button only).

Every enabled engine gates "ready", on every host (FR-S11; the plan's D-S10, answered A). S6
and S7 judge facts["setup"]["engines"]: one row per engine IgorLM would send work to, with
whether the LM Studio at its address answers (setup_facts.engine_rows()). S6 fails when any
engine does not answer, or when no engine is enabled; S7 fails when any engine answers only
with its OpenAI-compatible API. Both name each failing engine by label and address, and the
fix follows the first failing engine in rank order: this machine's own LM Studio keeps the
start action, and an engine that is not on this machine's loopback address gets
setup_fixes.OFF_LOOPBACK's text, which names it and says how to stop it counting.
gates_ready() is the one place that rule lives. The catalog's discovery address
(facts["lmstudio"]["api"]) no longer decides either check; it is judged only where no engine
is configured at all (S1a not ok), as before. With exactly one engine the two details read as
they did when one address was asked.

A view-only host is one with an engine configured and none on this machine's loopback address
(catalog.view_only_reason()), so IgorLM does not manage the LM Studio behind it. What decides
"ready" there is whether every enabled engine answers: S0, S1a, S6 and S7. The rows about this
machine's own LM Studio (LOCAL_INSTALL: S2 and every check that needs it, S8, S10 and S11) are
for information only: never blocking, shown ok when they are, and otherwise n/a with the fact
and no fix, so nothing advises installing, starting or reconfiguring an LM Studio here. S9
stays as it is: setup_facts never reads LM Link on such a host, so it is unknown there, and
A3 (turn LM Link on again) is never offered there. S6's
and S7's fixes are never an action there, and the result carries "note" (view_only_note()),
which names every engine that was asked and which the terminal and the summary file repeat;
the doctor line gives its short form. No text says where an engine is (FR-S12): one that is
not on loopback may be on another computer or behind a bridge address on this one.

S9 and the engines (D-2 of 2026-11-23): each engine row carries its "location", decided by
model_select's one location rule in Panel.facts() (engine_locations()); this module only reads
it. LM Link on while an enabled engine's location is `link:<device>` is expected: S9 is ok and
names those engines, with no offer to turn LM Link off. An engine whose location is not known
never counts (no guess).

A shared LM Studio (feature_shared_lmstudio_keeper Phase 5: FR-K16, FR-K21), one that another
system owns on this machine: S17 "LM Studio's owner" and S18 "Model keeper" judge
facts["setup"]["owner"] (keeper.setup_fact()). Both are never blocking, and n/a where IgorLM
owns LM Studio and no [lmstudio] table is written, so an own host's "N of M checks ok",
readiness and exit code are what they were before the two rows existed; only the checklist's
fingerprint changed once, when the rows were added. S8 is ok when "Serve on Local Network" is
on but every listen address is loopback or a bridge no physical device sits under
(facts["setup"]["interfaces"], net_interfaces.read_interfaces(); _bind_scope()), so a server
bound to the docker bridge serves this machine and its containers; any other address warns as
before. S10 warns about JIT loading in the shared role only: there a request would load a model
at LM Studio's default context and race the keeper.

This module is pure over the facts dict and derives nothing itself. The facts are
Panel.facts()'s (catalog_panel), which reuses catalog.lmstudio_facts(), discovery and the
gate, plus setup_facts.extra()'s new ones under "setup" and the catalog's approved chat
entry under "approved_chat". The verdicts on the runtime and on the model's files are
catalog.runtime_verdict()'s (the one fit() uses) and catalog.state_of()'s, never a second
comparison. There is no OS branch
here: `system` only selects a row of the per-OS fix table.

Every evaluation a surface shows is also written to <state>/setup-summary.json (the time, the
counts, the failing ids), which `igorlmctl doctor` and, later, the plugin read without
running anything.

CLI (`igorlmctl setup`): python -m igorlm.setup_check [--summary | --json | --fix ID]
[--no-write]. Exit 0: ready, nothing to look at. 1: a blocking check fails (or setup does not
cover this OS). 2: no blocking failure, but a warning (setup may still be ready), a blocking
unknown or a blocking check that waits on IgorLM itself remains. `--fix ID` is
setup_actions.fix_from_terminal(): it needs a terminal and asks y/N; there is no --yes (D-S9).
Stdlib only.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import ipaddress
import json
import os
from collections.abc import Callable, Iterator, Mapping
from typing import NamedTuple

from igorlm import briefing_log
from igorlm import catalog
from igorlm import catalog_jobs
from igorlm import clew_state
from igorlm import keeper
from igorlm import keeper_lease
from igorlm import lmstudio_jobs
from igorlm import lmstudio_owner
from igorlm import model_profiles
from igorlm import setup_actions
from igorlm import setup_facts
from igorlm import setup_fixes
from igorlm import statefile
from igorlm.hostos import files as hostfiles

OK, WARN, FAIL, WAITING, UNKNOWN, NA = "ok", "warn", "fail", "waiting", "unknown", "n/a"
STATUSES = (OK, WARN, FAIL, WAITING, UNKNOWN, NA)
SUMMARY_FILE, SUMMARY_SCHEMA, SUMMARY_MODE = "setup-summary.json", 1, 0o600
NOT_CHECKED = "This is not checked yet: see the LM Studio Developer tab"
NO_CHAT = "Not known: the catalog has no approved chat model to check against"
INFO_ONLY = "For information only (IgorLM does not manage LM Studio on this host)"
NO_ENGINE_ENABLED = "No engine is enabled in your list"
UP, OLD, DOWN = "up", "old", "down"                # what an engine's address answered
SUMMARY_MISSING = "setup summary not written"
ON_DISK_UNVERIFIED = "on disk, not verified yet"   # S14 when only the verify record is missing
OWNER_NOT_READ = "Who owns LM Studio was not read in this process"          # S17 without the fact
KEEPER_NOT_READ = "Whether the model keeper runs was not read in this process"  # S18 likewise
# S8's bind scope of one listen address (FR-K21): loopback, a bridge only this machine's
# containers or virtual machines sit on, the LAN (any other address), or every address.
LOOPBACK, BRIDGE, LAN, ALL = "loopback", "bridge", "lan", "all"
# The keeper's stand-downs that are someone's choice, not a problem: S18 is ok for them.
CALM_STAND_DOWNS = frozenset({"held", "freed", "resolving"})
_MIB = 1024 ** 2
_GLYPHS = {OK: "✓", WARN: "!", FAIL: "✗", WAITING: "…", UNKNOWN: "?", NA: "–"}
_FIX_LABELS = {setup_fixes.GUIDE: "Fix (you do this):",
               setup_fixes.ACT: "Fix (IgorLM runs this once you confirm):",
               setup_fixes.LINK: "Fix (in Settings):"}


class Verdict(NamedTuple):
    """One judge's answer.

    Attributes:
        status: one of STATUSES.
        detail: why.
        fix: whether the check's fix applies to this verdict.
        variant: the setup_fixes.ENGINE_FIXES variant the fix comes from, or None for the
            check's own FIXES row.
        engine: the first failing engine's row, which the fix text names, or None.
    """
    status: str
    detail: str
    fix: bool = True
    variant: str | None = None
    engine: Mapping | None = None


class _FixContext(NamedTuple):
    """What choosing a fix needs besides the verdict, the same for every check of one
    evaluation.

    Attributes:
        system: the key of setup_fixes.FIXES.
        fields: what a fix text may name (_fix_fields()).
        gate: why no act can run on this host (_act_gate()), or None.
        installed: True when LM Studio was found on this machine.
    """
    system: str
    fields: Mapping[str, str]
    gate: str | None
    installed: bool


class Check(NamedTuple):
    """One row of the checklist.

    Attributes:
        id: S0, S1a, S1b, S2 ... S18.
        title: the fact, in plain words.
        blocking: True when IgorLM cannot serve chat until this is ok, n/a or a warning
            (is_ready(); S12 is the one blocking check that can warn).
        needs: earlier checks that must be ok before this one is judged.
        judge: facts -> Verdict.
    """
    id: str
    title: str
    blocking: bool
    needs: tuple[str, ...]
    judge: Callable[[Mapping], Verdict]


# ---- reading the facts dict ---------------------------------------------------------------
def _lm(facts: Mapping) -> Mapping:
    return facts.get("lmstudio") or {}


def _extra(facts: Mapping) -> Mapping:
    return facts.get("setup") or {}


def _gb(n_bytes: float) -> str:
    return setup_fixes.gb_text(n_bytes)


def _chat_state(facts: Mapping) -> str | None:
    """catalog.state_of()'s state of the approved chat entry here, or None without one."""
    entry = facts.get("approved_chat")
    return catalog.state_of(entry, facts)["state"] if entry else None


# ---- the judges: each reads the facts dict only -------------------------------------------
def _s0(facts: Mapping) -> Verdict:
    lm = _lm(facts)
    if lm.get("supported") is False:
        return Verdict(NA, f"Setup does not cover this OS yet. {lm.get('reason') or ''}".strip())
    return Verdict(OK, "This OS is supported by setup")


def _s1a(facts: Mapping) -> Verdict:
    engines = facts.get("engines") or {}
    count = engines.get("count") or 0
    if count:
        return Verdict(OK, f"{count} engine{'' if count == 1 else 's'} configured")
    return Verdict(FAIL, engines.get("problem") or "No engine is configured")


def _view_only(facts: Mapping) -> str | None:
    """Why this host is view-only (the catalog gate's text), or None: where IgorLM manages
    LM Studio, and where no engine is configured, which is S1a's failure and not this."""
    if _s1a(facts).status != OK:
        return None
    return catalog.view_only_reason(bool(facts.get("applies")))


def _s1b(facts: Mapping) -> Verdict:
    if _s1a(facts).status != OK:
        return Verdict(NA, "No engine is configured yet, so nothing says whose LM Studio "
                           "IgorLM uses", fix=False)
    view_only = _view_only(facts)
    if view_only:
        return Verdict(NA, view_only)
    return Verdict(OK, "IgorLM manages the LM Studio on this machine")


def _s2(facts: Mapping) -> Verdict:
    lm = _lm(facts)
    if not lm.get("found"):
        return Verdict(FAIL, "LM Studio was not found on this machine")
    kind = lm.get("kind") or "its command line tool only"
    return Verdict(OK, f"LM Studio is installed ({kind}): {lm.get('app') or lm.get('lms')}")


def _s3(facts: Mapping) -> Verdict:
    lms = _lm(facts).get("lms")
    if not lms:
        return Verdict(FAIL, "LM Studio is installed, but its lms command does not exist yet: "
                             "LM Studio has not been opened")
    return Verdict(OK, f"lms is at {lms}")


def _s4(facts: Mapping) -> Verdict:
    on_path = _extra(facts).get("cli_on_path")
    if on_path:
        return Verdict(OK, f"lms is on your PATH: {on_path}")
    return Verdict(WARN, "lms is not on your PATH. IgorLM does not need it there: it uses "
                         f"{_lm(facts).get('lms')}")


def _s5(facts: Mapping) -> Verdict:
    if _lm(facts).get("running"):
        return Verdict(OK, "LM Studio is running")
    return Verdict(WARN, "LM Studio is not running now")


# ---- S6 and S7: every enabled engine (FR-S11) ----------------------------------------------
def _engine_rows(facts: Mapping) -> list[Mapping]:
    """setup_facts.engine_rows()'s rows, one per enabled engine in rank order; none where no
    engine is configured (S1a not ok)."""
    if _s1a(facts).status != OK:
        return []
    return list(_extra(facts).get("engines") or ())


def _discovery_row(facts: Mapping) -> dict:
    """The catalog's discovery address as one row, for a host with no engine configured: the
    only place S6 and S7 still judge that address. It counts as this machine's own."""
    lm = _lm(facts)
    return {"label": "", "url": lm.get("api"), "loopback": True,
            "api_up": bool(lm.get("api_up")),
            "compat_api_up": _extra(facts).get("compat_api_up")}


def _judged_rows(facts: Mapping) -> list[Mapping]:
    """What S6 and S7 judge: every enabled engine, or the discovery address alone where no
    engine is configured (S1a not ok)."""
    if _s1a(facts).status != OK:
        return [_discovery_row(facts)]
    return _engine_rows(facts)


def _engine_state(row: Mapping) -> str:
    """UP: REST v1 answers at the engine's address. OLD: only the OpenAI-compatible API does
    (an LM Studio older than 0.4). DOWN: neither."""
    if row.get("api_up"):
        return UP
    return OLD if row.get("compat_api_up") else DOWN


def gates_ready(row: Mapping, view_only: bool) -> bool:
    """Whether the engine `row` must answer for the checklist to read ready. The one place
    the plan's D-S10 lives. The user answered A: every enabled engine gates, on a view-only
    host and on a managed one, whether or not it is on this machine's loopback address. An
    engine that should not count is disabled in the Models tab.

    Args:
        row: one engine row.
        view_only: True on a view-only host.
    """
    del row, view_only                              # A: the same answer for every engine
    return True


def _s6_status(row: Mapping, view_only: bool) -> str:
    """One engine's S6 status: ok when its address answers; otherwise fail when it gates
    "ready" (gates_ready()), else warn."""
    if _engine_state(row) != DOWN:
        return OK
    return FAIL if gates_ready(row, view_only) else WARN


def _fix_variant(row: Mapping, view_only: bool) -> str | None:
    """The one selector of a failing engine's fix: setup_fixes.OFF_LOOPBACK for an engine
    IgorLM does not manage (not on this machine's loopback address, or any engine of a
    view-only host), else None, the check's own row."""
    return setup_fixes.OFF_LOOPBACK if view_only or not row.get("loopback") else None


def _named(rows: list[Mapping]) -> str:
    return ", ".join(f"{r['label']} at {r['url']}" for r in rows)


def _failing(rows: list[Mapping], failing: list[Mapping], wording: tuple[str, str, str],
             view_only: bool, status: str = FAIL) -> Verdict:
    """The verdict naming the `failing` engines of `rows`, with the first one's fix.

    Args:
        rows: every judged row.
        failing: the rows that fail, in rank order; at least one.
        wording: (the whole sentence when `rows` is one engine, what one failing engine of
            several does, what several do).
        view_only: True on a view-only host.
        status: fail, or warn where no failing engine gates "ready".
    """
    one, singular, plural = wording
    detail = one if len(rows) == 1 else (
        f"{len(failing)} of {len(rows)} enabled engines "
        f"{singular if len(failing) == 1 else plural}: {_named(failing)}")
    return Verdict(status, detail, variant=_fix_variant(failing[0], view_only),
                   engine=failing[0])


def _s6(facts: Mapping) -> Verdict:
    rows = _judged_rows(facts)
    if not rows:
        return Verdict(FAIL, NO_ENGINE_ENABLED, variant=setup_fixes.NONE_ENABLED)
    view_only = _view_only(facts) is not None
    statuses = [_s6_status(r, view_only) for r in rows]
    down = [r for r, status in zip(rows, statuses) if status != OK]
    if down:
        wording = (f"LM Studio's server does not answer at {rows[0]['url']}",
                   "does not answer", "do not answer")
        return _failing(rows, down, wording, view_only, FAIL if FAIL in statuses else WARN)
    if len(rows) > 1:
        return Verdict(OK, f"All {len(rows)} enabled engines answer")
    only = " (its OpenAI-compatible API only)" if _engine_state(rows[0]) == OLD else ""
    return Verdict(OK, f"LM Studio's server answers at {rows[0]['url']}{only}")


_OLDER_WHY = "the OpenAI-compatible API answers there but the REST v1 API does not"


def _s7(facts: Mapping) -> Verdict:
    rows = _judged_rows(facts)
    old = [r for r in rows if _engine_state(r) != UP]
    if old:
        wording = (f"LM Studio is older than 0.4: at {rows[0]['url']} its OpenAI-compatible "
                   f"API answers but its REST v1 API does not",
                   f"is older than 0.4 ({_OLDER_WHY})", f"are older than 0.4 ({_OLDER_WHY})")
        return _failing(rows, old, wording, _view_only(facts) is not None)
    if len(rows) > 1:
        return Verdict(OK, f"All {len(rows)} enabled engines are 0.4 or later: their REST v1 "
                           f"API answers")
    return Verdict(OK, "LM Studio is 0.4 or later: its REST v1 API answers")


_S6_LINES = {UP: "answers", OLD: "answers (its OpenAI-compatible API only)",
             DOWN: f"does not answer (waited up to {setup_facts.API_TIMEOUT_S:g} s)"}
_S7_LINES = {UP: (OK, "0.4 or later"), OLD: (FAIL, "older than 0.4"),
             DOWN: (WAITING, "does not answer")}
ENGINE_CHECKS = ("S6", "S7")                       # the checks that carry "engines" lines
LINK_CHECK = "S9"                                  # the check that carries "link_engines"


def _engine_lines(check_id: str, facts: Mapping) -> list[dict]:
    """A check's per-engine lines, one per enabled engine in rank order: what S6 or S7 found
    at that engine. They judge nothing new: the statuses are _s6_status()'s and
    _engine_state()'s."""
    view_only = _view_only(facts) is not None
    lines = []
    for row in _engine_rows(facts):
        state = _engine_state(row)
        if check_id == "S6":
            status, detail = _s6_status(row, view_only), _S6_LINES[state]
        else:
            status, detail = _S7_LINES[state]
        lines.append({"label": row["label"], "url": row["url"], "status": status,
                      "detail": detail})
    return lines


def _where(server: Mapping) -> str:
    """Where LM Studio's server listens, as S8 says it."""
    listen = server.get("listen") or []
    return ", ".join(listen) if listen else "per its server settings"


def _listen_host(addr: str) -> str:
    """The host part of a listen address: "[::1]:1234" -> "::1", "127.0.0.1:1234" ->
    "127.0.0.1"; an address without a port as it is."""
    if addr.startswith("["):
        return addr[1:].split("]", 1)[0]
    return addr.split(":", 1)[0] if addr.count(":") == 1 else addr


def _networks(interfaces: Mapping[str, Mapping]) -> Iterator[
        tuple[ipaddress.IPv4Network | ipaddress.IPv6Network, str]]:
    """(network, interface name) for every parseable network in the interface facts."""
    for name, iface in interfaces.items():
        for text in iface.get("networks") or ():
            try:
                yield ipaddress.ip_network(text, strict=False), name
            except ValueError:
                continue


def _interfaces_of(ip: ipaddress.IPv4Address | ipaddress.IPv6Address,
                   interfaces: Mapping[str, Mapping]) -> list[str]:
    """The interfaces whose network holds `ip` with the longest prefix (more than one is a tie,
    as every IPv6 interface's fe80::/64 is)."""
    held = [(net.prefixlen, name) for net, name in _networks(interfaces)
            if net.version == ip.version and ip in net]
    longest = max((n for n, _name in held), default=-1)
    return sorted({name for n, name in held if n == longest})


def _host_only_bridge(name: str | None, interfaces: Mapping[str, Mapping]) -> bool:
    """True when `name` is a bridge no physical device sits under."""
    iface = (interfaces.get(name) or {}) if name else {}
    return bool(iface.get("bridge")) and not iface.get("external")


def _scope_of(addr: str, interfaces: Mapping[str, Mapping] | None) -> tuple[str, str | None]:
    """(_bind_scope's answer, the bridge's name when it is BRIDGE). Every doubt falls to LAN
    (the warning): a link-local address without its scope (%iface), or an address two
    interfaces' networks claim alike."""
    try:
        ip = ipaddress.ip_address(_listen_host(addr))
    except ValueError:
        return LAN, None
    ip = getattr(ip, "ipv4_mapped", None) or ip
    if ip.is_unspecified:
        return ALL, None
    if ip.is_loopback:
        return LOOPBACK, None
    known = interfaces or {}
    if ip.is_link_local:
        names = [getattr(ip, "scope_id", None) or ""]
    else:
        names = _interfaces_of(ip, known)
    if len(names) == 1 and _host_only_bridge(names[0], known):
        return BRIDGE, names[0]
    return LAN, None


def _bind_scope(addr: str, interfaces: Mapping[str, Mapping] | None) -> str:
    """S8's scope of one listen address (FR-K21, Task 5.1): LOOPBACK, BRIDGE (an address of a
    bridge no physical device sits under: only this machine's containers or virtual machines
    reach it), ALL (0.0.0.0, ::) or LAN (anything else, and every non-loopback address when
    `interfaces`, net_interfaces.read_interfaces()'s facts, is None). Pure."""
    return _scope_of(addr, interfaces)[0]


def _bridge_text(server: Mapping, interfaces: Mapping[str, Mapping] | None) -> str | None:
    """S8's ok detail when every address LM Studio listens on is loopback or a bridge and at
    least one is a bridge; None otherwise (S8 then warns as before)."""
    scopes = [_scope_of(str(a), interfaces) for a in server.get("listen") or ()]
    kinds = {scope for scope, _name in scopes}
    if BRIDGE not in kinds or not kinds <= {LOOPBACK, BRIDGE}:
        return None
    bridges = sorted({name for scope, name in scopes if scope == BRIDGE})
    named = ("the bridge " if len(bridges) == 1 else "the bridges ") + ", ".join(bridges)
    where = f"this machine and {named}" if LOOPBACK in kinds else named
    return (f"LM Studio's server listens on {where} only ({_where(server)}): only this machine "
            "and its containers or virtual machines can reach it")


def _s8(facts: Mapping) -> Verdict:
    """"Serve on Local Network" from facts["server_settings"] (lmstudio_settings, FR-19): ok
    off, warn on (privacy, as S9), unknown otherwise; no such fact reads as before (EC-4).
    On, but listening on loopback and bridge addresses only (facts["setup"]["interfaces"],
    FR-K21), is ok: a server bound to the docker bridge serves this machine's containers."""
    server = facts.get("server_settings")
    if server is None:
        return Verdict(UNKNOWN, NOT_CHECKED)
    lan = server.get("local_network")
    if lan is False:
        return Verdict(OK, f"LM Studio's server listens on this machine only ({_where(server)})")
    if lan is True:
        bridge = _bridge_text(server, _extra(facts).get("interfaces"))
        if bridge:
            return Verdict(OK, bridge)
        return Verdict(WARN, f"\"Serve on Local Network\" is on: LM Studio's server listens on "
                             f"{_where(server)}, so other devices on your network can reach it")
    return Verdict(UNKNOWN, server.get("problem") or NOT_CHECKED)


def _ttl_text(server: Mapping) -> str:
    ttl = server.get("jit_ttl_s")
    return f" (a model it loads unloads after {ttl} s idle)" if isinstance(ttl, int) else ""


def _owner_fact(facts: Mapping) -> Mapping | None:
    """S17's and S18's fact (keeper.setup_fact()), or None where it was not read."""
    return _extra(facts).get("owner")


def _shared(facts: Mapping) -> bool:
    """True on a host whose LM Studio another system owns (the shared role)."""
    return (_owner_fact(facts) or {}).get("role") == lmstudio_owner.SHARED


def _s10(facts: Mapping) -> Verdict:
    """JIT model loading, for information (FR-19): ok on or off with the TTL, unknown when not
    known; no such fact reads as before (EC-4). In the shared role JIT on warns (FR-K21): a
    caller's request would load a model at LM Studio's default context, racing the keeper."""
    server = facts.get("server_settings")
    if server is None:
        return Verdict(UNKNOWN, NOT_CHECKED)
    jit, ttl = server.get("jit"), _ttl_text(server)
    if jit is True and _shared(facts):
        return Verdict(WARN, f"JIT model loading is on: on this shared LM Studio a request for a "
                             f"model that is not loaded loads it at LM Studio's default "
                             f"context{ttl}, and IgorLM's model keeper would race those loads. "
                             "Turn it off in LM Studio's server settings")
    if jit is True:
        return Verdict(OK, f"JIT model loading is on: a request for a model that is not loaded "
                           f"loads it{ttl}")
    if jit is False:
        return Verdict(OK, "JIT model loading is off: LM Studio answers only for loaded models")
    why = server.get("problem") or NOT_CHECKED
    return Verdict(UNKNOWN, f"Whether JIT model loading is on is not known: {why}{ttl}")


def link_engines(facts: Mapping) -> list[str]:
    """The labels of the enabled engines IgorLM reaches over LM Link, in rank order: the
    engine rows whose location (model_select's rule, carried by setup_facts.engine_rows()) is
    `link:<device>`. A location that is not known never counts (the user's answer to Q-3,
    2026-11-23: never a guess); no engine configured (S1a not ok) means none."""
    return [str(r.get("label")) for r in _engine_rows(facts)
            if str(r.get("location") or "").startswith(setup_facts.LINK_PREFIX)]


def _s9_known(state: str, reason: str, users_text: str) -> Verdict:
    """S9 for a state that was read (on, or off once spike S-13 parses it). `users_text` is
    the LM Link engines' labels joined with ", " ("" for none): LM Link on is then expected
    (ok, nothing offered), and LM Link off would leave them unreachable (a warning, and A2 is
    never offered)."""
    if state == setup_facts.ON:
        if users_text:
            return Verdict(OK, f"LM Link is on: IgorLM uses it for {users_text}")
        return Verdict(WARN, f"LM Link is on ({reason}): this machine's models can be served "
                             f"to your other devices, and theirs used from this one")
    if users_text:
        return Verdict(WARN, f"LM Link is off, but IgorLM uses it for {users_text}",
                       fix=False)
    return Verdict(OK, "LM Link is off")


def _s9(facts: Mapping) -> Verdict:
    """LM Link's state (setup_facts.link_fact()) judged against the enabled engines that use
    it (link_engines(), D-2 of 2026-11-23). While the state is not read, S9 stays unknown and
    adds which engines use LM Link; A3 is offered only once IgorLM itself turned it off."""
    link = _extra(facts).get("link") or {}
    state, reason = link.get("state"), link.get("reason") or "it was not read"
    users = ", ".join(link_engines(facts))
    if state in (setup_facts.ON, setup_facts.OFF):
        return _s9_known(state, reason, users)
    tail = f"; IgorLM uses LM Link for {users}" if users else ""
    last = _extra(facts).get("link_last") or {}
    if facts.get("applies") and last.get("action") == setup_fixes.LINK_OFF:
        # A3: nothing shows LM Link on, and IgorLM turned it off. Whether it is off now is
        # not read: `lms link status` waits for spike step S-13.
        when = last.get("t") or "time not known"
        return Verdict(UNKNOWN, f"IgorLM turned LM Link off ({when}), and no model another "
                                "device serves is listed now; whether it is still off is not "
                                f"read yet (spike step S-13){tail}", variant=setup_fixes.LINK_ON)
    return Verdict(UNKNOWN, f"LM Link's state is not known: {reason}{tail}", fix=False)


def _s11_gpu(entry: Mapping, acc: Mapping, need: str) -> Verdict:
    """S11 for a GPU of the kind the approved model needs: OK, or WARN when it has less memory
    than the entry's requires.min_vram_mib (catalog.vram_verdict). The setup gives a card
    smaller than every approved entry the smallest one (feature_vram_tiers, user decision
    2026-11-25 (2)), and this says it does not fit."""
    fits, why = catalog.vram_verdict(entry, acc)
    if fits == catalog.TOO_LITTLE_VRAM:
        return Verdict(WARN, f"{acc.get('gpu') or need}: {why}, so the approved model will "
                             f"not fit in this GPU's memory", fix=False)
    vram = acc.get("vram_mib")
    memory = f", {vram} MiB of GPU memory" if vram else ""
    return Verdict(OK, f"{acc.get('gpu') or need}{memory}")


def _s11(facts: Mapping) -> Verdict:
    entry = facts.get("approved_chat")
    if not entry:
        return Verdict(UNKNOWN, NO_CHAT, fix=False)
    need = entry["requires"]["accelerator"]
    acc = (facts.get("machine") or {}).get("accelerator") or {}
    kind = acc.get("kind")
    if need in (None, "none"):
        return Verdict(NA, "The approved model needs no GPU", fix=False)
    if kind == need:
        return _s11_gpu(entry, acc, need)
    if kind in (None, "unknown"):
        return Verdict(UNKNOWN, "This machine's GPU is not known: no GPU query answered")
    return Verdict(FAIL, f"This machine has no supported GPU for the approved model: it needs "
                         f"{need}, and {kind} was found")


_TIER_STATUS = {catalog.TIER_TOO_OLD: FAIL, catalog.TIER_NOT_APPROVED: WARN,
                catalog.TIER_APPROVED: OK, catalog.TIER_UNKNOWN: UNKNOWN,
                model_profiles.TIER_NOT_INSTALLED: FAIL}


def _s12(facts: Mapping) -> Verdict:
    """model_profiles.runtime_judgement() (feature_lmstudio_management FR-7, D-M5): the
    approved profile's pass records for this OS and GPU, else the entry's own where no approved
    profile applies, the same rule resolve() uses, so S16 warns whenever S12 does (IT-4, user
    decision 2026-11-23). A selected runtime whose directory is gone (EC-2, facts["runtimes"]
    from lmstudio_runtimes) fails first, and S16 then warns too."""
    entry = facts.get("approved_chat")
    if not entry:
        return Verdict(UNKNOWN, NO_CHAT, fix=False)
    mach = facts.get("machine") or {}
    inv = facts.get("runtimes") or {}
    host = dict(mach, selected_installed=inv.get("selected_installed"),
                installed_runtimes=inv.get("installed"))
    judged = model_profiles.runtime_judgement(entry, host)   # a chat entry: never None here
    return Verdict(_TIER_STATUS[judged["tier"]], judged["reason"])


def _s13(facts: Mapping) -> Verdict:
    """The install job's own disk rule (catalog.disk_need_bytes(), catalog Phase 3 Task 3.7),
    so S13 and Install agree to the byte: nothing is needed once every file is on disk."""
    entry = facts.get("approved_chat")
    if not entry:
        return Verdict(UNKNOWN, NO_CHAT, fix=False)
    if _chat_state(facts) in catalog.VERIFIED_STATES:
        return Verdict(OK, "The approved model is already downloaded")
    folder = facts.get("models_dir")
    need = catalog.disk_need_bytes(entry, folder)
    if need == 0:
        return Verdict(OK, "The approved model's files are already in the models folder: "
                           "nothing is left to download")
    free = _extra(facts).get("disk_free_mib")
    if not isinstance(free, int):
        return Verdict(UNKNOWN, f"The free space in the models folder ({folder}) is not known",
                       fix=False)
    text = (f"{_gb(free * _MIB)} free in {folder}; the approved model needs {_gb(need)} (what "
            f"is still to download plus a {_gb(catalog.DISK_MARGIN_BYTES)} margin, and at least "
            f"its catalog minimum){catalog.disk_note(entry)}")
    return Verdict(FAIL if free * _MIB < need else OK, text)


def _job_progress(job: Mapping) -> str:
    """A running install job's progress, as S14's detail says it."""
    state, total = job.get("state"), job.get("bytes_total") or 0
    if state == catalog_jobs.DOWNLOADING:
        done = job.get("bytes_done") or 0
        return f"downloading, {_gb(done)} of {_gb(total)}"
    if state == catalog_jobs.VERIFYING:
        return f"verifying, {_gb(job.get('bytes_hashed') or 0)} of {_gb(total)} checked"
    return "checking the file"


def _on_disk_unverified(entry: Mapping, state: str, facts: Mapping) -> bool:
    """True when the only thing S14 lacks is the verify record (D3): state_of() says
    "downloaded, not verified" and every pinned file is at its pinned size with no LM Studio
    .part beside it (catalog.disk_need_bytes() is 0, the install job's own `files_ready`
    rule), so the job would verify without a download."""
    folder = facts.get("models_dir")
    return state == catalog.UNVERIFIED and bool(folder) and \
        catalog.disk_need_bytes(entry, folder) == 0


def _on_disk_verdict(entry: Mapping, lead: str) -> Verdict:
    """S14's "on disk, not verified yet" fail, after `lead` (the name, and an old job's
    reason), with the ON_DISK variant whose fix is Verify now."""
    total = sum(f["size"] for f in entry["files"])
    return Verdict(FAIL, f"{lead}{ON_DISK_UNVERIFIED} (Verify reads {_gb(total)}; nothing is "
                         f"downloaded)", variant=setup_fixes.ON_DISK)


def _s14(facts: Mapping) -> Verdict:
    """ok exactly when state_of() verifies the files (the hash cache the install job writes);
    while that job runs for the approved entry, waiting with its progress; after it failed or
    was interrupted, fail with its reason. When every file is on disk at its pinned size and
    only the record is missing (after such a job too, keeping its reason), fail with "on disk,
    not verified yet" and the ON_DISK variant, whose fix is the confirmed Verify now
    (setup_actions.VERIFY_CHAT; D3). Verified with an undeclared projector beside the GGUF
    (catalog.PROJECTOR_BESIDE, bug_mmproj_beside_chat_entry OD-3): warn with the reason the
    one catalog load refuses with, and no fix (IgorLM never moves files in LM Studio's
    folder). Judging never starts anything (OD-1: button only)."""
    entry = facts.get("approved_chat")
    if not entry:
        return Verdict(UNKNOWN, NO_CHAT)
    state = catalog.state_of(entry, facts)
    name = entry["display_name"]
    if state["state"] == catalog.PROJECTOR_BESIDE:      # bug_mmproj_beside_chat_entry OD-3
        return Verdict(WARN, f"{name}: {catalog.PROJECTOR_BESIDE}: {state['projector_reason']}",
                       fix=False)
    if state["state"] in catalog.VERIFIED_STATES:
        return Verdict(OK, f"{name}: every file is verified")
    job = facts.get("job") or {}
    if job.get("entry") == entry["id"]:
        if job.get("state") in catalog_jobs.NON_TERMINAL:
            return Verdict(WAITING, f"{name}: {_job_progress(job)}",
                           variant=setup_fixes.JOB_RUNNING)
        if job.get("state") in (catalog_jobs.FAILED, catalog_jobs.INTERRUPTED) and \
                job.get("error"):
            if _on_disk_unverified(entry, state["state"], facts):
                return _on_disk_verdict(entry, f"{name}: {job['error']}; ")
            return Verdict(FAIL, f"{name}: {job['error']}")
    if state["state"] == catalog.WRONG_SIZE:
        f = next(f for f in state["files"] if f["status"] == "wrong_size")
        return Verdict(FAIL, f"{name}: {catalog.WRONG_SIZE}: {f['path']} is {f['size']} of "
                             f"{f['pinned']} bytes; LM Studio reports it as downloaded, so "
                             f"remove it in LM Studio (My Models), then press Install")
    if _on_disk_unverified(entry, state["state"], facts):
        return _on_disk_verdict(entry, f"{name}: ")
    return Verdict(FAIL, f"{name}: {state['state']}")


def _diff_text(diff: Mapping) -> str:
    """state_of()'s diff as one line: "file: pinned X, loaded Y; parallel: pinned 1, loaded 2"."""
    return "; ".join(f"{k}: pinned {v.get('pinned')}, loaded {v.get('loaded')}"
                     if isinstance(v, Mapping) else f"{k}: {v}" for k, v in diff.items())


def _s15(facts: Mapping) -> Verdict:
    """state_of()'s verdict on the approved entry (catalog Phase 3, Task 3.7). ok: the catalog
    identifier is in your list and loaded as pinned, or (D-C22, 2026-11-20) ANY instance on this
    machine is loaded from the verified file, whatever its identifier, EXCEPT while the catalog
    identifier is itself the listed autoload model and not loaded (after Add, with a bare-key
    copy resident, the healer refuses every load: whole-phase review HIGH-1). fail: the catalog
    identifier loaded differently; listed and the healer failed (its text: EC-16, EC-24,
    D-C19); another file loaded under another identifier; not listed. waiting: listed and
    not loaded yet (the healer loads it). unknown: lms ps failed, or /api/v1/models failed
    while the catalog identifier is loaded (its settings are not known)."""
    entry = facts.get("approved_chat")
    if not entry:
        return Verdict(UNKNOWN, NO_CHAT, fix=False)
    st = catalog.state_of(entry, facts)
    ident, listed = st["identifier"], set(facts.get("listed") or ())
    if st["state"] == catalog.IN_LIST:
        return Verdict(OK, f"{ident} is in your list and loaded as pinned")
    if st["state"] == catalog.LOADED_DIFFERENTLY:
        return Verdict(FAIL, f"{ident} is loaded differently: {_diff_text(st['diff'])}")
    if st["residency"] == catalog.UNKNOWN_RESIDENCY:
        return Verdict(UNKNOWN, "Whether the approved model is loaded is unknown: lms ps failed",
                       fix=False)
    if st["config_unknown"]:
        return Verdict(UNKNOWN, f"{ident} is loaded, but LM Studio's /api/v1/models did not "
                                f"answer, so its settings are not known", fix=False)
    if st["listed"] and facts.get("autoload") == ident and st["residency"] != "local":
        # The model IgorLM loads is the catalog identifier: another instance of the file
        # (the bare key before Add) does not make it ok (whole-phase review HIGH-1).
        return _s15_not_loaded(entry, st, listed, facts)
    if st["file_instances"]:
        names = ", ".join(st["file_instances"])
        note = "" if listed & set(st["file_instances"]) else " (not in your list)"
        return Verdict(OK, f"{names} is loaded on this machine from the verified file "
                           f"{entry['files'][0]['path']}{note}")
    return _s15_not_loaded(entry, st, listed, facts)


def _s15_not_loaded(entry: Mapping, st: Mapping, listed: set, facts: Mapping) -> Verdict:
    """S15 when no instance of the verified file counts: nothing of it is loaded here, or the
    catalog identifier is the listed autoload model and is not loaded."""
    ident = st["identifier"]
    if st["listed"] or any(catalog.is_entry_variant(entry, m) for m in listed):
        stack = facts.get("stack")
        healer_failed = bool(stack) and stack.get("state") == "failed"
        if st["listed"] and facts.get("autoload") == ident and healer_failed:
            return Verdict(FAIL, f"{ident} is in your list but not loaded: "
                                 f"{stack.get('detail') or 'the healer failed'}")
        if st["listed"] and st["projector"]:
            return Verdict(FAIL, st["projector_reason"])
        if st["listed"] and facts.get("autoload") != ident:
            return Verdict(FAIL, catalog.not_autoload_text(ident))
        unseen = "" if stack else (" (the daemon's repair state is not visible from here: "
                                   "the Model catalog card shows it)")
        return Verdict(WAITING, "The approved model is in your list but not loaded yet: the "
                                "healer loads it when IgorLM next needs it (or press Load "
                                "now in the Model catalog)" + unseen)
    other = st["other_instance"]
    if other:
        return Verdict(FAIL, f"loaded as {other['identifier']}, not as {ident}: Model catalog "
                             f"→ Add to my list, after unloading {other['identifier']} in LM "
                             f"Studio")
    return Verdict(FAIL, "The approved model is not in your list")


def _diffs_text(row: Mapping) -> str:
    return ", ".join(f"{d['label']} {d['approved_display']} -> {d['effective_display']}"
                     for d in row.get("diffs") or ())


def _s16(facts: Mapping) -> Verdict:
    """feature_model_profiles Task 4.4: is each catalog model the approved combination of
    model, settings, runtime and GPU class (user decision 2026-11-23)? Judged from
    model_profiles.resolve()'s rows under facts["profiles"] (Panel builds them with the
    machine's facts, its runtime included); a row with no approved profile here is not judged
    (n/a). Never blocking."""
    rows = [r for r in facts.get("profiles") or () if r.get("status") != model_profiles.NONE]
    if not rows:
        return Verdict(NA, "No approved profile applies to the models on this machine",
                       fix=False)
    custom = [r for r in rows if r.get("status") == model_profiles.CUSTOM]
    if custom:
        return Verdict(WARN, f"{model_profiles.CUSTOM_TEXT}: " + "; ".join(
            f"{r['entry']}: {_diffs_text(r)}" for r in custom))
    return Verdict(OK, "Every catalog model here runs its approved profile (" + ", ".join(
        str(r.get("profile_id")) for r in rows) + ")")


def _owner_lead(cfg_owner: str, detected: str | None) -> str:
    """S17's first words for a configured owner, with what the cgroup says when it agrees."""
    if cfg_owner == lmstudio_owner.OWNER_EXTERNAL:
        ran = f"; LM Studio runs in {detected}" if detected else ""
        return f'LM Studio is owned by another program ([lmstudio] owner = "external"{ran})'
    seen = "configured; LM Studio runs in it" if detected == cfg_owner else "configured"
    return f"LM Studio is owned by {lmstudio_owner.owner_text(cfg_owner)} ({seen})"


def _owner_unit_verdict(lead: str, cfg_owner: str, state: str | None, tail: str) -> Verdict:
    """S17 for a unit owner, by its ActiveState (read only)."""
    who = lmstudio_owner.owner_text(cfg_owner)
    if state is None:
        return Verdict(UNKNOWN, f"{lead}, but whether {who} is active is not known: systemctl "
                                f"did not answer.{tail}", fix=False)
    if state == "active":
        return Verdict(OK, f"{lead}, which is active. IgorLM never starts or stops it.{tail}")
    if state in keeper.OWNER_BUSY:
        return Verdict(WARN, f"{lead}, which is {state}: IgorLM runs no lms until it "
                             f"settles.{tail}")
    starts = ("starts it only once no LM Studio process is left"
              if (lmstudio_owner.unit_ref(cfg_owner) or ("",))[0] == "user"
              else "does not start it")
    return Verdict(WARN, f"{lead}, which is {state}: LM Studio may be down, and IgorLM "
                         f"{starts}.{tail}")


def _no_owner_configured(role: str | None, detected: str | None) -> Verdict:
    """S17 where no owner is configured and IgorLM does not own LM Studio: the shared role
    by detection alone warns (write the owner down); a view-only host, which only calls LM
    Studio, is n/a and names what the cgroup shows."""
    if role == lmstudio_owner.SHARED and detected:
        return Verdict(WARN, f"LM Studio runs in {detected}, but no owner is configured: add "
                             f'[lmstudio] owner = "{detected}" to backends.toml (IgorLM '
                             "already treats LM Studio as that program's)")
    seen = (f"; LM Studio here runs in {detected}: name it with [lmstudio] owner if that "
            "program owns it" if detected else "")
    return Verdict(NA, "IgorLM only calls LM Studio here (view-only: no engine URL names this "
                       f"machine's LM Studio), and no owner is configured{seen}", fix=False)


def _owner_settled(o: Mapping, cfg_owner: str) -> Verdict | None:
    """S17's answer before the owner itself is judged: an invalid table, an own host, no owner
    configured (detected or view-only), or a configured unit the cgroup contradicts; None when
    a configured owner remains to be judged."""
    detected = o.get("detected")
    if o.get("problems"):
        return Verdict(WARN, "The [lmstudio] table in backends.toml is invalid, so IgorLM treats "
                             "LM Studio as owned by another program and never starts or stops "
                             "it: " + "; ".join(map(str, o["problems"])))
    if o.get("role") == lmstudio_owner.OWN:
        if not o.get("configured"):
            return Verdict(NA, "IgorLM starts and stops LM Studio here: no other owner is "
                               "configured or detected", fix=False)
        return Verdict(OK, "IgorLM starts and stops LM Studio here: the [lmstudio] table "
                           "names no other owner")
    if cfg_owner == lmstudio_owner.OWNER_IGORLM:
        return _no_owner_configured(o.get("role"), detected)
    if detected and detected != cfg_owner and cfg_owner != lmstudio_owner.OWNER_EXTERNAL:
        return Verdict(WARN, f"[lmstudio] owner is {cfg_owner}, but LM Studio runs in "
                             f"{detected}: check which program owns LM Studio here")
    return None


def _s17(facts: Mapping) -> Verdict:
    """FR-K16, "LM Studio's owner": who owns this machine's LM Studio, the configured owner
    beside the one the cgroup names, and whether the owner unit is active. n/a where IgorLM
    owns it and no [lmstudio] table is written (an own host: as before), and on a view-only
    host with no owner configured. Never blocking."""
    o = _owner_fact(facts)
    if o is None:
        return Verdict(NA, OWNER_NOT_READ, fix=False)
    cfg_owner = o.get("configured_owner") or lmstudio_owner.OWNER_IGORLM
    settled = _owner_settled(o, cfg_owner)
    if settled is not None:
        return settled
    lead = _owner_lead(cfg_owner, o.get("detected"))
    tail = (" This host is view-only until an engine URL names this machine's LM Studio."
            if o.get("role") == lmstudio_owner.VIEW_ONLY else "")
    if cfg_owner == lmstudio_owner.OWNER_EXTERNAL:
        return Verdict(OK, f"{lead}. IgorLM never starts or stops it.{tail}")
    return _owner_unit_verdict(lead, cfg_owner, o.get("owner_state"), tail)


def _keeper_load_said(k: Mapping) -> tuple[str, str]:
    """(status, words) for a keeper load: running (no age, so the fingerprint changes only when
    it starts and ends), finished, or a finished attempt that failed (it carries `until`)."""
    verdict, detail = k.get("verdict"), k.get("detail") or ""
    reload = (k.get("rule") if verdict == keeper.LOADING else verdict) == keeper.RELOAD
    if verdict == keeper.LOADING:
        head = "Reloading the chat model now" if reload else "Loading the chat model now"
        return OK, f"{head}: {detail} since {keeper.hhmmss(float(k.get('started') or 0.0))}"
    if float(k.get("until") or 0.0) > 0:
        return WARN, f"The last {'reload' if reload else 'load'} failed: {detail}"
    return OK, f"{'Reloaded' if reload else 'Loaded'} the chat model: {detail}"


def _keeper_said(k: Mapping) -> tuple[str, str]:
    """(status, words) for the keeper's last recorded verdict, before the streak rule."""
    verdict, detail = k.get("verdict"), k.get("detail") or ""
    would = f"; would: {k['would']}" if k.get("would") else ""
    said = {keeper.HEALTHY: (OK, "Healthy"), keeper.BACKOFF: (WARN, "Backing off"),
            keeper.FAULT: (WARN, "Paused at the cap")}
    if verdict in (keeper.LOADING, keeper.LOAD, keeper.RELOAD):
        return _keeper_load_said(k)
    if verdict == keeper.STAND_DOWN:
        calm = k.get("rule") in CALM_STAND_DOWNS
        return (OK if calm else WARN), f"Standing down: {detail}{would}"
    status, head = said.get(verdict, (UNKNOWN, f"The keeper said {verdict}"))
    return status, f"{head}: {detail}{would}"


def _conflicting_verdict(k: Mapping, conflicting: str) -> Verdict:
    """S18's WARN for an active conflicting unit (a live read), with "would:" and when the
    keeper recorded the same stand-down: its rule and unit agree. The time is when that
    stand-down began (`since`), so the detail does not change every tick."""
    agrees = k.get("rule") == "conflicting"
    would = f" (would: {k['would']})" if agrees and k.get("would") else ""
    since = float(k.get("since") or 0.0)
    recorded = (f" (recorded at {lmstudio_jobs.hhmm(since)})"
                if agrees and k.get("unit") == conflicting and since else "")
    return Verdict(WARN, f"{lmstudio_owner.owner_text(conflicting)} is active: it also keeps "
                         f"models loaded, so IgorLM's keeper stands down{would}{recorded}. "
                         "Stop it once IgorLM should keep the chat model")


def _lease_verdict(o: Mapping) -> Verdict | None:
    """S18 over the keeper lease (FR-K33; keeper_lease.view_fact), or None to judge on: a
    lease not written, or released, warns with why; an ack that is stale or says it is not
    deferring warns with the reason while the keeper waits for its partner (or the partner
    is active); waiting for the partner's first acknowledgement is OK "waiting". A
    non-partner active is left to the conflicting WARN. The words carry no age."""
    lease = o.get("lease")
    if not lease:
        return None
    partners, active = lease.get("partners") or (), o.get("conflicting_active")
    if active and active not in partners:
        return None
    kind = lease.get("kind")
    if kind in (keeper_lease.NOT_WRITTEN, keeper_lease.RELEASED):
        return Verdict(WARN, f"The keeper lease is {lease.get('text')}")
    if lease.get("problem") and (kind == keeper_lease.WAITING or active):
        return Verdict(WARN, f"The keeper lease: {lease['problem']}, so IgorLM's keeper "
                             "stands down beside it")
    if kind == keeper_lease.WAITING:
        return Verdict(OK, f"Waiting for {lease.get('partner')} to acknowledge the keeper "
                           "lease; the keeper stands down until it does (its next run)",
                       fix=False)
    return None


def _lease_note(o: Mapping) -> str:
    """The partner deferring, said after a last-tick verdict ("" when none defers)."""
    lease = o.get("lease") or {}
    if lease.get("kind") == keeper_lease.IN_CHARGE and lease.get("partner") and \
            not lease.get("why"):
        return f" (the keeper lease: partner {lease['partner']} deferring)"
    return ""


def _keeper_not_running(o: Mapping, k: Mapping) -> Verdict | None:
    """S18 when the keeper does not keep the model now: off here, its lease not in charge or
    waiting (_lease_verdict), another keeper active, its last check failed, or none of its
    checks recorded yet (what is verified: no keeper runs, or when it started and its first
    check is due: keeper.pending()); None when its last tick is to be judged."""
    if not k.get("eligible"):
        tail = (". IgorLM loads the chat model when a call needs it"
                if o.get("role") == lmstudio_owner.OWN else "")
        return Verdict(NA, f"The keeper is off: {k.get('why')}{tail}", fix=False)
    leased = _lease_verdict(o)
    if leased is not None:
        return leased
    conflicting = o.get("conflicting_active")
    if conflicting:
        return _conflicting_verdict(k, conflicting)
    words = keeper.pending(k, k.get("alive"))
    if words == keeper.NO_KEEPER:       # before a recorded failure: its keeper is gone
        return Verdict(UNKNOWN, f"The keeper is on ({k.get('why')}) but {words}", fix=False)
    if k.get("error"):
        return Verdict(WARN, f"The keeper's last check failed: {k['error']}")
    if words:
        return Verdict(UNKNOWN, f"The keeper is on ({k.get('why')}) and has not checked yet: "
                                f"{words}", fix=False)
    return None


def _keeper_last_tick(o: Mapping, k: Mapping) -> Verdict:
    """S18 over the keeper's last recorded tick: off, stale, its verdict, a long streak."""
    verdict, tick = k.get("verdict"), float(k.get("tick") or 0.0)
    if verdict == keeper.OFF:
        return Verdict(NA, f"The keeper is off: {k.get('detail') or k.get('why')}", fix=False)
    if float(o.get("now") or 0.0) - tick > keeper.STALE_TICKS * keeper.KEEP_TICK_S:
        if verdict == keeper.LOADING:           # EC-7k: the daemon died during the load
            return Verdict(WARN, f"The keeper started loading the chat model at "
                                 f"{lmstudio_jobs.hhmm(tick)}, but the load has not finished and "
                                 "the keeper has not checked since: is the IgorLM daemon "
                                 "running?")
        return Verdict(WARN, f"The keeper has not checked since {lmstudio_jobs.hhmm(tick)} (it "
                             f"said {verdict}): is the IgorLM daemon running?")
    status, words = _keeper_said(k)
    streak = int(k.get("streak") or 0)
    # a running load keeps the streak of the stand-downs before it (keeper.loading); the load
    # itself is what ends them, so it is not the streak WARN (as in keeper.status_lines)
    if streak >= keeper.STREAK_WARN and verdict != keeper.LOADING:
        return Verdict(WARN, f"{words}. It has stood down {keeper.STREAK_WARN} or more ticks "
                             "in a row and loads nothing until that clears")
    return Verdict(status, words, fix=status != UNKNOWN)


def _s18(facts: Mapping) -> Verdict:
    """FR-K16, "Model keeper": whether the keeper runs here, its last verdict (its state file),
    and another keeper (an active conflicting_units unit). n/a where the keeper is off (an own
    host without the opt-in: as before). A last check older than STALE_TICKS ticks warns: the
    daemon that runs the keeper is not ticking. The detail never carries the tick's age, so a
    healthy keeper does not change the checklist's fingerprint every minute. Never blocking."""
    o = _owner_fact(facts)
    if o is None:
        return Verdict(NA, KEEPER_NOT_READ, fix=False)
    k = o.get("keeper") or {}
    verdict = _keeper_not_running(o, k)
    if verdict is not None:
        return verdict
    verdict = _keeper_last_tick(o, k)
    return verdict._replace(detail=verdict.detail + _lease_note(o))


CHECKS: tuple[Check, ...] = (
    Check("S0", "This OS is supported by setup", True, (), _s0),
    Check("S1a", "IgorLM has an engine configured", True, ("S0",), _s1a),
    Check("S1b", "This machine's LM Studio is the one IgorLM uses", False, ("S0",), _s1b),
    Check("S2", "LM Studio is installed", True, ("S0",), _s2),
    Check("S3", "LM Studio has been opened once (its lms command exists)", True,
          ("S0", "S2"), _s3),
    Check("S4", "lms is on your PATH", False, ("S0", "S3"), _s4),
    Check("S5", "LM Studio is running", False, ("S0", "S2"), _s5),
    Check("S6", "LM Studio's server answers", True, ("S0",), _s6),
    Check("S7", "LM Studio is 0.4 or later", True, ("S0", "S6"), _s7),
    Check("S8", "LM Studio's server listens on this machine only", False, ("S0",), _s8),
    Check("S9", "LM Link is off, or on only for IgorLM's own engines", False, ("S0",), _s9),
    Check("S10", "JIT model loading", False, ("S0",), _s10),
    Check("S11", "The NVIDIA GPU and driver are visible", True, ("S0",), _s11),
    Check("S12", "LM Studio's runtime is the right one and new enough", True, ("S0", "S2"),
          _s12),
    Check("S13", "There is room in the models folder for the approved model", True,
          ("S0", "S2"), _s13),
    Check("S14", "The approved chat model is downloaded and verified", True, ("S0", "S2"),
          _s14),
    Check("S15", "The approved model is in your list and loaded", True, ("S0", "S6", "S14"),
          _s15),
    Check("S16", "The model, its settings and the runtime are the approved profile", False,
          ("S0",), _s16),
    Check("S17", "LM Studio's owner", False, ("S0",), _s17),
    Check("S18", "Model keeper", False, ("S0",), _s18),
)
_BY_ID = {c.id: c for c in CHECKS}


def _needing(root: str) -> frozenset[str]:
    """`root` and every check that needs it, directly or through another (CHECKS is in
    dependency order, so one pass finds them all)."""
    ids = {root}
    for check in CHECKS:
        if ids.intersection(check.needs):
            ids.add(check.id)
    return frozenset(ids)


# The rows about this machine's own LM Studio, its server settings and its GPU: for information
# only on a view-only host.
LOCAL_INSTALL = _needing("S2") | {"S8", "S10", "S11"}


# ---- the evaluation ------------------------------------------------------------------------
def _held_back(check: Check, done: Mapping[str, dict]) -> Verdict | None:
    """The verdict a prerequisite forces, or None when every needed check is ok: n/a under an
    n/a one, unknown under an unknown one (with its reason), otherwise waiting."""
    for need in check.needs:
        before = done[need]
        if before["status"] == OK:
            continue
        what = f"{need} ({before['title']})"
        if before["status"] == NA:
            return Verdict(NA, f"Not checked: {what} does not apply here", fix=False)
        if before["status"] == UNKNOWN:
            return Verdict(UNKNOWN, f"Not known until {what} is: {before['detail']}", fix=False)
        return Verdict(WAITING, f"Waiting for {what}", fix=False)
    return None


def _act_gate(facts: Mapping) -> str | None:
    """Why no act can run on this host: no engine configured (S1a's reason), or a view-only
    host (the catalog gate's reason); None where actions may be offered."""
    configured = _s1a(facts)
    if configured.status != OK:
        return configured.detail
    return _view_only(facts)


def view_only_note(facts: Mapping) -> str:
    """A view-only host's note: IgorLM does not manage LM Studio here, every engine that
    "ready" was judged from (by label and address, whether or not it answered), and that the
    rows about what is installed here are for information only."""
    asked = _named(_engine_rows(facts)) or "no engine is enabled"
    return (f"{catalog.MANAGED_ELSEWHERE}: ready here means every enabled engine answers with "
            f"LM Studio's REST v1 API (asked: {asked}), and the rows about what is installed "
            f"on this machine (LM Studio, GPU, models) are for information only")


def _for_information(verdict: Verdict) -> Verdict:
    """A LOCAL_INSTALL row's verdict on a view-only host: an ok or n/a one as it is, any other
    as n/a with the fact it found and no fix."""
    if verdict.status in (OK, NA):
        return verdict
    return Verdict(NA, f"{INFO_ONLY}: {verdict.detail}", fix=False)


def _fix_fields(facts: Mapping, system: str) -> dict[str, str]:
    """What a fix text may name (see setup_fixes): all from facts already in hand."""
    guidance = catalog.install_guidance(system)
    entry = facts.get("approved_chat")
    return {"guidance": guidance.get("text", ""), "bootstrap": guidance.get("bootstrap", ""),
            "lms": _lm(facts).get("lms") or "lms",
            "engine": entry["runtime"]["engine"] if entry else "the runtime it names",
            "need_gb": (_gb(catalog.disk_need_bytes(entry, facts.get("models_dir")))
                        if entry else "enough space"),
            "models_dir": str(facts.get("models_dir") or "LM Studio's models folder")}


def _fix(check_id: str, verdict: Verdict, ctx: _FixContext) -> dict | None:
    """The fix dict to show beside a verdict, or None: an ok check needs none, nor does a
    waiting one unless its verdict names a variant (S14 while the install job runs), a
    judge may say its fix does not apply, an unverified per-OS row is never shown, and
    starting LM Studio is not offered where it is not installed. The row is the verdict's
    variant's (the first failing engine's), and its text may name that engine: the label is a
    value there, never a template."""
    row = setup_fixes.fix_for(ctx.system, check_id, verdict.variant)
    # A waiting check shows only a variant's row (S14's link to a running install job).
    waiting_quiet = verdict.status == WAITING and verdict.variant is None
    if row is None or not verdict.fix or verdict.status == OK or waiting_quiet:
        return None
    if row.action_id == setup_fixes.START_SERVER and not ctx.installed:
        return None
    fields = dict(ctx.fields)
    if verdict.engine is not None:
        fields.update(engine_label=str(verdict.engine["label"]),
                      engine_url=str(verdict.engine["url"]))
    fix: dict = {"kind": row.kind, "text": row.text.format_map(fields)}
    if row.url:
        fix["url"] = row.url
    if row.kind == setup_fixes.LINK:
        fix["href"] = row.href
    if row.kind == setup_fixes.ACT:
        fix["action"] = row.action_id
    return fix


def _offer_actions(checks: list[dict], facts: Mapping, gate: str | None) -> None:
    """Complete every act fix with setup_actions.offer(), once every check is judged: an
    action's fingerprint and its "already ok" refusal read its target check, which may come
    after the row that shows it (S5 shows A1, whose target is S6)."""
    by_id = {c["id"]: c for c in checks}
    for check in checks:
        fix = check["fix"]
        if fix and fix["kind"] == setup_fixes.ACT:
            fix.update(setup_actions.offer(fix["action"], facts, by_id, gate))


def fingerprint(checks: list[dict]) -> str:
    """A stable hash of what the whole checklist says (ids, statuses, details): equal for
    equal facts. It marks when the checklist changed (the summary file carries it). It is
    not what a confirmation compares: each act fix carries its own,
    setup_actions.fingerprint(), over its action and target check only, so a change in an
    unrelated check never makes a confirmation stale (the Phase 2 evaluator's L4)."""
    text = json.dumps([[c["id"], c["status"], c["detail"]] for c in checks])
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


READY_STATUSES = frozenset({OK, NA, WARN})       # what a blocking check may show when ready


def is_ready(checks: list[dict]) -> bool:
    """True when setup covers this OS and every blocking check is ok, does not apply, or
    warns: the one readiness rule (D-1 of 2026-11-23). A warning is shown and counted as one
    (exit code 2) but never blocks; a blocking fail, unknown or wait does. `checks` are
    evaluate()'s rows, whose "blocking" is already False for a row that is for information
    only on a view-only host."""
    return checks[0]["status"] == OK and all(
        c["status"] in READY_STATUSES for c in checks if c["blocking"])


def evaluate(facts: Mapping, system: str) -> dict:
    """The ordered checklist for `facts` (see the module docstring) on `system`
    (platform.system()'s spelling, which only selects the fix texts).

    Args:
        facts: Panel.facts()'s dict plus "approved_chat" (the catalog entry, or None).
        system: the key of setup_fixes.FIXES.

    Returns:
        {"system", "checks", "counts", "ready", "fingerprint", "summary"} (summary()), plain
        JSON data, and "note"
        (view_only_note()) on a view-only host only. S6's and S7's rows also carry "engines"
        (_engine_lines()), S9's carries "link_engines" (link_engines()), and every act fix
        carries setup_actions.offer()'s fields.
    """
    view_only = _view_only(facts) is not None
    ctx = _FixContext(system, _fix_fields(facts, system), _act_gate(facts),
                      bool(_lm(facts).get("found")))
    done: dict[str, dict] = {}
    for check in CHECKS:
        informational = view_only and check.id in LOCAL_INSTALL
        held = _held_back(check, done)
        verdict = held or check.judge(facts)
        if informational:
            verdict = _for_information(verdict)
        done[check.id] = {"id": check.id, "title": check.title,
                          "blocking": check.blocking and not informational,
                          "status": verdict.status, "detail": verdict.detail,
                          "held_back": held is not None,
                          "fix": _fix(check.id, verdict, ctx)}
        if check.id in ENGINE_CHECKS:
            done[check.id]["engines"] = ([] if verdict.status == NA
                                         else _engine_lines(check.id, facts))
        if check.id == LINK_CHECK:
            done[check.id]["link_engines"] = link_engines(facts)
    checks = list(done.values())
    _offer_actions(checks, facts, ctx.gate)
    counts = {s: sum(1 for c in checks if c["status"] == s) for s in STATUSES}
    result = {"system": system, "checks": checks, "counts": counts,
              "ready": is_ready(checks), "fingerprint": fingerprint(checks)}
    if view_only:
        result["note"] = view_only_note(facts)
    result["summary"] = summary(result)
    return result


def summary(result: Mapping) -> dict:
    """The ONE setup sentence's numbers (feature_dashboard Task 1.4), which the LM Studio tab
    and the Home tab read instead of counting for themselves.

    Args:
        result: evaluate()'s result (its "checks", "counts", "ready" and, on a view-only host,
            "note").

    Returns:
        {"ok", "applicable", "ready", "note", "text"}: the ok checks, every check but the
        `n/a` ones (the count the LM Studio tab made in JS), `ready`, the view-only note (None
        elsewhere) and the sentence "<ok> of <applicable> checks ok". The doctor line and
        `igorlmctl setup`'s headline count the same way, from the summary file and the
        counts.
    """
    counts = result["counts"]
    ok = counts.get(OK, 0)
    applicable = len(result["checks"]) - counts.get(NA, 0)
    return {"ok": ok, "applicable": applicable, "ready": bool(result["ready"]),
            "note": result.get("note"), "text": f"{ok} of {applicable} checks ok"}


def exit_code(result: Mapping) -> int:
    """`igorlmctl setup`'s exit code: 1 when setup does not cover this OS or a blocking
    check fails; else 2 when a warning, a blocking unknown or a blocking wait remains (a wait
    without a failure is one IgorLM resolves itself, as S15's "the healer loads it"); else
    0. A check held back by a failing one never decides: the failing one already did."""
    checks = result["checks"]
    blocking = [c["status"] for c in checks if c["blocking"]]
    if checks[0]["status"] != OK or FAIL in blocking:
        return 1
    if UNKNOWN in blocking or WAITING in blocking or any(c["status"] == WARN for c in checks):
        return 2
    return 0


# ---- the summary file (FR-S8) and the doctor line ------------------------------------------
def summary_document(result: Mapping, now: datetime.datetime | None = None) -> dict:
    """<state>/setup-summary.json's content: the time, the counts and the failing ids, and
    the result's "note" where it has one (a view-only host)."""
    now = now or datetime.datetime.now(datetime.timezone.utc)
    doc = {"schema": SUMMARY_SCHEMA, "time": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
           "ready": result["ready"], "counts": result["counts"],
           "failing": [c["id"] for c in result["checks"] if c["status"] == FAIL],
           "fingerprint": result["fingerprint"]}
    if result.get("note"):
        doc["note"] = result["note"]
    return doc


def write_summary(result: Mapping, state_dir: str | None = None) -> bool:
    """Write the summary atomically (statefile). False when it cannot be written: showing the
    checklist never depends on this file."""
    path = os.path.join(state_dir or briefing_log.state_dir(), SUMMARY_FILE)
    try:
        statefile.save_text(path, json.dumps(summary_document(result)), SUMMARY_MODE)
    except OSError:
        return False
    return True


def read_summary(state_dir: str | None = None) -> dict | None:
    """The last written summary, or None when it is absent, unreadable or not this schema."""
    path = os.path.join(state_dir or briefing_log.state_dir(), SUMMARY_FILE)
    try:
        doc = json.loads(hostfiles.read_replaced(path).decode("utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(doc, dict) or doc.get("schema") != SUMMARY_SCHEMA:
        return None
    counts, failing = doc.get("counts"), doc.get("failing")
    if not isinstance(counts, dict) or not isinstance(failing, list) \
            or not all(isinstance(n, int) for n in counts.values()):
        return None
    return doc


def summary_of_file(doc: Mapping) -> dict:
    """summary()'s numbers and sentence from a read_summary() document instead of a checklist,
    marked as the last check's: {"ok", "applicable", "ready", "note", "text", "cached": True,
    "time"}. The dashboard's Home shows it until its process builds a checklist itself
    (feature_dashboard Phase 2 M1), so a Home poll never runs the checklist."""
    counts = doc["counts"]
    ok = counts.get(OK, 0)
    applicable = sum(n for s, n in counts.items() if s != NA)
    note = doc.get("note") if isinstance(doc.get("note"), str) and doc.get("note") else None
    return {"ok": ok, "applicable": applicable, "ready": doc.get("ready") is True, "note": note,
            "text": f"{ok} of {applicable} checks ok", "cached": True, "time": doc.get("time")}


def doctor_line(state_dir: str | None = None) -> str:
    """`igorlmctl doctor`'s setup line, from the summary file alone: nothing is probed.
    A summary with a note (a view-only host) adds its short form,
    catalog.MANAGED_ELSEWHERE."""
    doc = read_summary(state_dir)
    if doc is None:
        return f"setup      : {SUMMARY_MISSING} — run igorlmctl setup"
    numbers = summary_of_file(doc)
    tail = f"; failing: {', '.join(map(str, doc['failing']))}" if doc["failing"] else ""
    state = "ready" if numbers["ready"] else "not ready yet"
    if numbers["note"]:
        tail += f"; note: {catalog.MANAGED_ELSEWHERE}"
    return (f"setup      : {numbers['ok']} of {numbers['applicable']} checks ok, {state}{tail} "
            f"— igorlmctl setup (as of {doc.get('time')})")


# ---- the terminal renderers ----------------------------------------------------------------
def _headline(result: Mapping) -> str:
    counts = result["counts"]
    total = sum(counts.values()) - counts[NA]
    state = "ready" if result["ready"] else "not ready yet"
    return f"LM Studio setup: {counts[OK]} of {total} checks ok, {state}"


def _wants_attention(check: Mapping) -> bool:
    """A row the short summary shows: every fail and warn, a blocking check that is unknown or
    waits on IgorLM itself, and S0 when setup does not cover this OS. A row held back by an
    earlier check is left out: the check it waits for is already listed."""
    status = check["status"]
    if status in (FAIL, WARN) or (check["id"] == CHECKS[0].id and status != OK):
        return True
    return check["blocking"] and status in (UNKNOWN, WAITING) and not check["held_back"]


def _fix_lines(check_id: str, fix: Mapping) -> list[str]:
    lines = [f"       {_FIX_LABELS[fix['kind']]}"]
    lines += [f"         {line}" for line in fix["text"].splitlines()]
    if fix["kind"] == setup_fixes.LINK:
        lines.append(f"         igorlmctl settings {fix['href'].lstrip('#')}")
    if fix["kind"] == setup_fixes.ACT and fix.get("enabled"):
        where = (f"{setup_actions.SETTINGS_LMSTUDIO}, then press {fix['label']}"
                 if fix["action"] in setup_actions.IN_DAEMON_ONLY
                 else f"igorlmctl setup --fix {check_id}")
        lines += [f"         IgorLM will run: {fix['will_run']}",
                  f"         To undo: {fix['undo']}",
                  f"         To do it now: {where}"]
    elif fix["kind"] == setup_fixes.ACT:
        lines.append(f"         ({fix['reason']})")
    return lines


def _engine_text(check: Mapping) -> list[str]:
    """A check's per-engine lines for a terminal: shown when there is more than one engine or
    when one is not ok. A single engine that is ok is what the check's own line says."""
    engines = check.get("engines") or []
    if len(engines) < 2 and all(e["status"] == OK for e in engines):
        return []
    return [f"         {_GLYPHS[e['status']]} {e['label']} ({e['url']}): {e['detail']}"
            for e in engines]


def render_text(result: Mapping, brief: bool = False) -> str:
    """The checklist for a terminal. `brief` (install.sh's summary) lists only the rows that
    want attention, one line each, and points at the full list."""
    lines = [_headline(result)]
    if result.get("note"):
        lines.append(f"  Note: {result['note']}")
    for c in result["checks"]:
        head = f"  {_GLYPHS[c['status']]} {c['id']:<4} {c['title']}"
        if brief:
            if _wants_attention(c):
                lines.append(f"{head}: {c['detail']}")
            continue
        lines += [head, f"       {c['detail']}"] + _engine_text(c)
        if c["fix"]:
            lines += _fix_lines(c["id"], c["fix"])
    if brief:
        lines.append("  The fixes: igorlmctl setup, or Settings, LM Studio "
                     "(igorlmctl settings lmstudio)")
    else:
        lines.append("  ✓ ok   ! warning   ✗ needs a fix   … waiting (on an earlier check, or "
                     "on IgorLM itself)   ? not known   – does not apply")
    return "\n".join(lines)


def clew_upgrade_line(env: Mapping[str, str] | None = None) -> str:
    """The one line `igorlmctl setup` prints after the checklist when the installed
    clew-trace is older than clew_state.CLEW_TESTED, with the upgrade command; '' for a tested
    clew and for no clew (bug_bench_unverified_citations). clew is optional and not part of
    the LM Studio checklist: no row, count, "ready" or exit code depends on it. Unlike the
    judges it reads the filesystem (the clew install `env` points at; None: this process's)."""
    note = clew_state.upgrade_note(clew_state.find_clew_mcp(env))
    return f"  {_GLYPHS[WARN]} {note}" if note else ""


def main(argv: list[str] | None = None) -> int:
    """`igorlmctl setup [--summary | --json | --fix ID] [--no-write]`: print the checklist,
    read-only, or run one confirmed fix.

    Returns:
        exit_code()'s value, or 1 when the checklist cannot be built at all; with --fix,
        setup_actions.fix_from_terminal()'s.
    """
    ap = argparse.ArgumentParser(
        prog="igorlmctl setup",
        description="Check, read-only, that LM Studio is installed and IgorLM can use it; "
                    "or run one fix after you confirm it.")
    shape = ap.add_mutually_exclusive_group()
    shape.add_argument("--summary", action="store_true",
                       help="only the checks that want attention, one line each")
    shape.add_argument("--json", action="store_true", help="the checklist as JSON")
    shape.add_argument("--fix", metavar="ID",
                       help="run one fix IgorLM offers (a check id such as S6 or S9, or an "
                            "action id A1-A3): it shows what will run and how to undo it, "
                            "then asks y/N; it needs a terminal")
    ap.add_argument("--no-write", action="store_true",
                    help="do not write the summary file (install.sh --check)")
    args = ap.parse_args(argv)
    if args.fix:
        return setup_actions.fix_from_terminal(args.fix, write=not args.no_write)
    try:
        result = setup_facts.local_checklist(write=not args.no_write)
    except ImportError as exc:
        print(f"LM Studio setup: not checked. IgorLM's Python environment is incomplete "
              f"({exc}); run ./install.sh first.")
        return 1
    except (OSError, ValueError) as exc:
        print(f"LM Studio setup: not checked. {type(exc).__name__}: {exc}")
        return 1
    print(json.dumps(result, indent=2) if args.json else render_text(result, args.summary))
    clew_line = "" if args.json else clew_upgrade_line()
    if clew_line:
        print(clew_line)
    return exit_code(result)


if __name__ == "__main__":
    from igorlm.hostos import terminal as hostterminal
    hostterminal.utf8_streams()
    raise SystemExit(main())
