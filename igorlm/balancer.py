#!/usr/bin/env python3
"""
balancer.py — load balancer in front of one or more configured LM Studio engines, with
selectable routing policy.

WHY
    LM Studio has no load balancing. `lms link set-preferred-device` only SWITCHES which
    device resolves a model id; it does not distribute. Verified against the app bundle:
    no loadbalance/roundrobin/leastbusy/scheduler symbols exist.

    Role-based pinning (agent X always runs remote) was tried first and under-uses the
    second GPU badly: in a real session it produced 185 local requests vs 10 remote,
    because most work flows through the main `code` agent and the pinned agents rarely
    fire. Capacity should follow demand, not job title.

WHAT IT DOES
    Presents ONE OpenAI-compatible endpoint. A client points at it with a single model id
    and never needs to know how many engines are configured behind it.

      request -> pick a backend per the POLICY named by the requested model id
              -> if every backend is at capacity, WAIT in a FIFO queue
              -> stream the response straight through

    The model id IS the routing-policy switch — selectable from a client's model picker
    with no restart. Which ids exist is DERIVED from backends.toml (backends.py,
    backends.policies_for()): a local-only config offers four; adding [engine.remote]
    unlocks six more:
      balanced                least-busy, ties -> local (fastest path; remote takes
                              overflow only)
      balanced-remote        least-busy, ties -> remote (mirror of `balanced`; remote is
                              preferred, local takes overflow only) [needs engine.remote]
      balanced-rr            round-robin (both engines visibly busy; pays a mesh/network
                              penalty on roughly half the requests) [needs engine.remote]
      balanced-fast           least-busy + reasoning SUPPRESSED (reasoning_effort=none).
                              This model class spends 87-99% of every response on
                              reasoning; measured, one prompt used 1,410 tokens to emit 3
                              tokens of answer, versus 157 tokens of pure answer with
                              reasoning off. Use for mechanical work.
      local / remote          PINNED (see POLICIES below) — unconditional, no
                              least-busy logic. `remote` needs engine.remote.
      *-fast                  every routing offers a reasoning-SUPPRESSED twin, but ONLY
                              for engines with a fast method (A1.3: suppresses_reasoning
                              = true, or suppression = "assistant-prefill") —
                              backends.policies_for() derives exactly which ids exist.

    Each backend has a concurrency limit (its configured `parallel` value). Work is
    admitted only up to that limit, so no engine is oversubscribed and nothing is dropped.

WHAT IT DELIBERATELY DOES NOT DO
    - No retry/failover mid-request. If a backend dies mid-stream the client sees the error.
      Silently retrying a partially-streamed completion would duplicate output.
    - No health-check thread. A backend that fails its check is skipped for `cooldown`
      seconds, discovered lazily on a failed connect. Simpler and self-healing. What the
      budget probe (below) already sees is reported, not acted on: each /status row's
      `reachable` says whether its URL answered that probe (bug_dashboard_followups C-1);
      admission and cooldowns never read it.
    - No refusal to start. With no engine reachable (LM Studio quit, or not up yet at login)
      it still binds and serves: the first call's 502 lets the daemon's healer start LM
      Studio, as any failed connect does (bug_dashboard_followups A-1).
    - No request rewriting beyond three edits (upstream_payload): `model` is remapped to
      whatever id that backend actually serves; a fast policy sets reasoning_effort; and a
      fast request routed to an assistant-prefill backend gets that engine's prefill
      appended as its last message.

CONFIGURATION
    Engine identity — url, model id, context window, concurrency — lives entirely in
    ~/.config/igorlm/backends.toml (or $IGORLM_BACKENDS), owned by igorlm/backends.py.
    Nothing in this file names a machine: BACKENDS and POLICIES below are both DERIVED at
    import time from whichever engines the config declares. A single-engine install is
    just a config that omits [engine.remote] — no env var, no code change.

REMOTE ENGINES
    A configured [engine.remote] is normally reached through LM Studio's own LM Link
    mesh — the remote machine's loaded model then shows up as a distinct id right on the
    LOCAL engine's own API, so `url` stays 127.0.0.1 and nothing extra has to keep
    running (docs/remote-engine.md, Path 1). Reaching the engine's OWN HTTP API instead
    — e.g. through an SSH tunnel (docs/remote-engine.md, Path 2) — additionally unlocks
    fast-on-remote; see CONSEQUENCE below for why.

    MEASURED (A1.1), true regardless of which path is chosen: LM Studio's LM Link mesh
    strips the non-standard `reasoning_effort` field in transit — an identical request
    measured reasoning_tokens=0 sent directly to the engine, but full reasoning through
    the mesh. A mesh-reached engine's config must therefore set suppresses_reasoning =
    false: its runtime, as reached, does not honour reasoning_effort.

    ASSISTANT PREFILL (feature_fast_overflow_remote, measured 2026-10-14): one request
    switch DOES survive the mesh. A trailing assistant message holding Qwen3's own empty
    think block ("<think>\\n\\n</think>\\n\\n") gave 0 reasoning tokens through LM Link — at
    2.4K and at 96.6K prompt tokens (IT-01, finish stop, no <think> in the content), and
    with tools offered, where tool calls still parse (IT-02). An engine that declares
        suppression = "assistant-prefill"
        suppression_prefill = "<think>\\n\\n</think>\\n\\n"
    is fast-capable: acquire() admits it to fast work whenever backends.can_suppress()
    says the request can take the prefill, and upstream_payload() appends it AFTER
    routing (only the balancer knows the engine, and only once admitted). Local requests
    are never touched. A request that already ends with an assistant message is never
    sent to a prefill engine: a second assistant turn would rewrite the client's own
    continuation.

    CONSEQUENCE: without a prefill, suppresses_reasoning = false leaves the engine with no
    fast method — backends.policies_for() cannot construct a pinned `remote-fast`,
    routing_mode's `remote-only` shows unavailable, and the remote serves SMART TRAFFIC
    ONLY (fast calls wait for local even while it idles). With the prefill the remote is
    a full peer: all ten ids exist, every mode is available, and a fast request that
    finds local at its limit is admitted to an idle remote at once — the same least-busy
    rule that already overflowed smart work.

    Nothing fails silently either way: an unsatisfiable fast id is simply never emitted
    by policies_for(), and a pinned fast request that does reach the balancer anyway
    (e.g. a stale client-side model id, or a continuation pinned to a prefill engine) is
    refused loud and immediate — acquire()'s need_suppression filter returns
    UNSATISFIABLE, never a queued timeout and never a silently full-reasoning answer
    under a no-reasoning id.

    SERVED HEADERS: every response of an admitted request carries X-Balancer-Backend and
    X-Balancer-Suppression ("reasoning-effort" | "assistant-prefill" | "none" for smart),
    on success and on a relayed error alike; IgorLM records them in its ledger.

    UNAVAILABLE MODEL: an upstream "model_not_found" (an LM Link peer gone offline drops
    its id), or an LM Link connection error state (the mesh link to the peer timed out),
    cools that backend down (cause `model`) and answers 502 when the request's policy can
    use another engine (more than one engine in its scope), so the client's retry lands
    there (model_unavailable(), FR-11). A pinned or one-engine scope gets the engine's own
    400.

ORDERED SELECTION (feature_lmstudio_multi_engine, Phase 2)
    Until the user saves a list in IgorLM Settings (models.json), everything above is
    exactly as it was: the legacy policy ids, routing, live budget probe and answers. After
    a save, `ordered`/`ordered-fast` (and the unpinned legacy ids, as aliases) walk the
    enabled entries in rank order by the saved spread (fill-first | least-busy |
    round-robin); X-Balancer-Rank names the served entry's place; /status publishes
    `input_budget` per kind (backends.input_budget, the one rule). The writer posts
    /admin/reload after each save and this process rebinds its tables live (no restart);
    a request from the daemon (X-IgorLM-Refit: 1) that no available entry can hold gets
    llama.cpp's overflow-shaped 400, which the daemon refits once.

USAGE
    igorlm/balancer.py                     # foreground, :1235
    igorlm/balancer.py --port 1235
    igorlm/balancer.py --status            # probe backends, print, exit

    Then point an OpenAI-compatible client at http://127.0.0.1:1235/v1 and choose a
    model id from the policy table above (e.g. "balanced").

Created: 2026-08-05 — ported into IgorLM as a config-driven balancer.
"""

import argparse
import collections
import errno
import http.client
import json
import os
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from igorlm import backends
from igorlm.hostos import net as hostnet        # the bounded loopback probe (loopback_down)
from igorlm.upstream_errors import model_unavailable

# ONE opener for everything this module sends (Task 2.3): the upstream completion, the
# /api/v0/models budget probes and the startup /v1/models check. Proxy-free, like
# server.py's: urllib.request.urlopen honours http_proxy, and every engine URL is a direct
# LAN or loopback address that must never be sent through a proxy. On a host without
# proxy variables this is exactly urlopen.
_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
_PROBE_ERRORS = (OSError, ValueError, http.client.HTTPException)   # URLError is an OSError

# --- backends -------------------------------------------------------------------
# Engine identity lives ENTIRELY in backends.toml (igorlm/backends.py) and, once the user
# saves one, the ordered selection in models.json (backends.effective(), the one resolver)
# — nothing here names a machine. `backends.load()` raises ConfigError (never a bare
# traceback) for a missing file, invalid TOML, an unknown engine name, or a bad field; see
# the startup handling below (_BOOT).
#
# `limit` is that engine's configured `parallel` value.
#
# `context_budget` is the ctx-size, and because these engines run with a unified KV cache
# that value is a SINGLE SHARED buffer across all parallel slots — not a per-slot
# allowance. With ctx-size 98,304 and parallel 4, one request may use ~98K but four
# concurrent requests get ~24K each.
#
# MEASURED against an idle engine, one request at a time: a lone request may use nearly
# the whole context window and succeed. MEASURED again with two concurrent large requests
# to the SAME engine: BOTH FAIL with {"code":500,"message":"Context size has been
# exceeded.","type":"server_error"} — there is no per-request cap, there is a SHARED
# budget, and admission must reflect that (A1.5).
#
# Admission therefore tracks in-flight TOKENS, not just a request count. A count-based
# limit admits two large requests and kills both.

# --- policy table -----------------------------------------------------------------
# POLICIES is DERIVED (backends.policies_for(), igorlm/backends.py) from which engines
# backends.toml declares (and, after a save, from the selection: `ordered`/`ordered-fast`)
# — nothing here names a machine. Public model ids double as the routing-policy switch: a
# client's model picker becomes the switch, choose `balanced` or `balanced-rr` per session,
# no restart needed.
#
#   balanced     least-busy, ties -> LOCAL. Sequential work stays on the local engine,
#                which is FASTER (measured ~5.7% mesh/network penalty on the remote
#                path). The remote takes overflow only. Best throughput; the remote
#                often idles.
#
#   balanced-rr  round-robin: alternate every request across both engines regardless of
#                idleness. Both stay visibly busy and load is shared, but roughly half of
#                all requests pay the mesh penalty for NO throughput gain on sequential
#                work — one generation cannot be split. Only offered with [engine.remote].
#
# Pick `balanced` for speed, `balanced-rr` to actually exercise both engines.
#   balanced-fast  least-busy, but INJECTS reasoning_effort="none".
#
#                MEASURED 2026-08-06 on an identical plan-splitting prompt:
#                    default            1,410 tok, 99% reasoning ->    3 tok of answer, 16s
#                    reasoning_effort=low 1,231 tok, 97% reasoning ->   26 tok of answer, 13s
#                    reasoning_effort=none  157 tok,  0% reasoning ->  157 tok of answer,  2s
#                The default spent 1,410 tokens to emit THREE tokens of answer. This model
#                puts ~87-99% of every response into reasoning, a client can replay that
#                reasoning back into context forever, and a hard problem can burn the
#                ENTIRE output budget thinking and return nothing ("The model hit its
#                output limit while reasoning and produced no actionable output"). That
#                same failure hits a COMPACTION worker, producing "Compaction worker
#                returned an empty response" and killing the session outright.
#
#                Use for mechanical work where thinking adds little: writing a file from a
#                spec, re-cutting a plan, documentation, refactors, status summaries. Keep
#                plain `balanced` for genuine debugging and design.
#
#                Note: `chat_template_kwargs: {enable_thinking: false}` was ALSO tested and
#                does NOT work on this model (100% reasoning still). Only reasoning_effort
#                suppresses it.
#   remote / remote-fast   PINNED to the remote engine, when [engine.remote] is
#                    configured. Same admission control, safety margin and queueing as
#                    every other policy — unlike talking to the engine directly, which
#                    bypasses all of it. Use to keep the local engine free for
#                    interactive work, or to A/B one engine against the other.
#                    `remote-fast` exists only while that engine has a fast method
#                    (A1.3: suppresses_reasoning = true, or an assistant prefill): if it
#                    loses it, a pinned fast policy returns 400 UNSATISFIABLE immediately
#                    rather than hanging until queue timeout.
#
#   local / local-fast   PINNED to the local engine. Useful when the remote is flaky or
#                    unconfigured, or for the largest requests if local has the bigger
#                    window.
#   balanced-remote  the mirror of `balanced`: least-busy, ties -> REMOTE. Prefers the
#                remote engine when both are idle; overflows to local the moment remote
#                is occupied. Same admission control, safety margin and queueing as every
#                other non-pinned policy — just the tie-break direction flipped. Only
#                offered with [engine.remote].
#
#                Every routing offers a fast twin whenever an engine it may use has a fast
#                method (backends.policies_for() derives exactly which ids exist; see
#                A1.3). IgorLM's routing modes select a (smart, fast) pair per mode
#                (igorlm/routing_mode.py). An engine that cannot suppress a request —
#                no method, or a prefill engine given a request it cannot append to —
#                is excluded from `fits` by need_suppression, so an un-pinned fast twin
#                degrades to the other engine instead of silently serving a
#                full-reasoning response under a no-reasoning id.
DEFAULT_POLICY_MODEL = "balanced"
COOLDOWN = 30.0          # seconds a failing backend is skipped
QUEUE_TIMEOUT = 900.0    # max seconds to wait for a slot before 503

# BACKENDS, POLICIES and the selection facts below are built by _load_tables() from
# backends.effective() and rebound ONLY by _install(), at import and on a reload (Task 2.4),
# always under _lock. Admission reads them through these module globals on every pass, so
# a suite that rebinds bal.BACKENDS keeps working, and a queued request re-resolves its
# policy id against whatever is current (H2-2).
BACKENDS = []
POLICIES = {}
_SELECTION = None              # the saved selection admitted from; None in the migrated view
_SOURCE = "migrated"           # "migrated" | "saved" (backends.selection_source)
_VERSION = None                # models.json's version (null in the migrated view)
_NOTE = None                   # effective()'s note (a fail-closed file, a missing reference)
_DISABLED = []                 # names the user disabled: a pin to one gets a 400 naming Settings
_LOCATION = {}                 # name -> last known location (display only, never admission)
_DEGRADED = None               # the backends.toml ConfigError a partial reload kept tables over
_GENERATION = 0                # +1 per reload; the acknowledgement and /status carry it
_BUILT_KEY = None              # models.json's stat key the tables were built from

_lock = threading.Condition()
_reload_mutex = threading.Lock()   # reloads run one at a time; admission never takes it
# Every timer here (a cooldown's end, a reading's age, the probe window, a queue deadline)
# is read on a clock that cannot be stepped: the wall clock's value when this process
# started, plus the monotonic clock since. On the wall clock itself, a step backwards kept
# an engine "cooling" for the size of the step: measured 2026-12-20 on Windows 11, where the
# system time was corrected by five hours after a restart, a 30 s cooldown that had long
# expired refused every call ("all backends busy or unhealthy") until the balancer was
# restarted. Values stay comparable to 0.0 ("never") and to a wall time read at start.
_CLOCK_BASE = time.time() - time.monotonic()


def _clock():
    """Now, in seconds, for this module's timers: starts at the wall clock, never steps."""
    return _CLOCK_BASE + time.monotonic()


_rr_cursor = 0                 # round-robin position, guarded by _lock
_waiting = 0                   # admit() calls blocked for a slot right now, guarded by _lock
# Per-engine state, keyed by NAME (names are unique and immutable, FR-1/FR-15). A reload only
# ADDS keys, so release() always finds the name it admitted, even one a save removed.
_inflight = {}
_inflight_tokens = {}
_down_until = {}
_down_cause = {}               # name -> "connection" | "model", written with _down_until (D6)
_model_mark = {}               # name -> the (url, model) a model-cause cooldown marked (F1)
_IDENTITY = {}                 # name -> the (url, model) it last had, to see one change (EC-21)


# --- live context verification -------------------------------------------------------
# `context_budget` above is what we EXPECT; the engine's loaded context is what is TRUE,
# and they drift: 2026-08-26 the local model had been reloaded at 98,304 while the config
# said 172,032, so admission waved 85K- and 107K-token requests through to an engine that
# 400'd them ("exceeds the available context size"). IgorLM derives ITS budget
# from /status precisely to avoid stale numbers — this was the last static link.
# Verify against LM Studio's model-info API and admit against the SMALLER of configured
# vs live (A1.6). Lazy and rate-limited, in keeping with "no health-check thread" above.
_CONFIGURED_BUDGET = {}
_live_ctx = {}                 # (url, model) -> its last live loaded context (None: not loaded)
_budget_checked_at = 0.0
_probe_running = False         # the saved view's probe thread is out, guarded by _lock
BUDGET_REFRESH_S = 2.0      # ~2 ms localhost GET; a 60 s cache left a blind window after reloads (measured 2026-08-26)
MIGRATED_PROBE_TIMEOUT = 3     # d665c05's single BACKENDS[0] probe, on the request path
SAVED_PROBE_TIMEOUT = 1        # each URL of the saved view's off-path probe, and a reload's
# Reachability, as the budget probe saw it (bug_dashboard_followups C-1): display only, never
# admission. url -> (True: it answered HTTP / False: refused or unreachable / None: unknown,
# e.g. a timeout, when it was read). A reading older than REACH_MAX_AGE_S reads as unknown.
_reach = {}
REACH_MAX_AGE_S = 30.0
_UNREACHABLE_ERRNOS = frozenset({errno.ECONNREFUSED, errno.EHOSTUNREACH, errno.ENETUNREACH})


def _ident(b):
    """An engine's identity: (url, model). Names are stable; identities can change (EC-21)."""
    return (b["url"], b["model"])


def _models_stat_key():
    """models.json's (mtime_ns, size, inode), or None when there is none: what the refusal
    path compares with _BUILT_KEY to notice a write the balancer was not told about."""
    path = backends.models_path()
    if path is None:
        return None
    try:
        st = os.stat(path)
    except OSError:
        return None
    return (st.st_mtime_ns, st.st_size, st.st_ino)


_Tables = collections.namedtuple(
    "_Tables", "engines policies selection source version note disabled location")


def _load_tables():
    """The tables effective() describes now (Task 2.4). Raises backends.ConfigError for a
    broken backends.toml. The mode file is never read: the migrated table does not depend on
    the mode (H2-3), so effective() is given the default one."""
    eff = backends.effective(mode=backends.MIGRATION_DEFAULT_MODE)
    selection = eff.routing_selection
    return _Tables(engines=eff.engines,
                   policies=backends.policies_for(eff.engines, selection),
                   selection=selection, source=eff.source,
                   version=selection["version"] if selection else None, note=eff.note,
                   disabled=backends.disabled_names(selection),
                   location={e["name"]: e["location"] for e in eff.selection["entries"]})


def _install(tables, key, degraded=None, configured=None):
    """Rebind every table global from `tables`. Caller holds _lock. Counters only gain keys;
    a name whose (url, model) changed loses its cooldown, cause and mark (EC-21), and keeps
    its in-flight count (conservative). `configured`: name -> configured budget of the new
    engines (None keeps today's map: a partial reload keeps the engines it had)."""
    global BACKENDS, POLICIES, _SELECTION, _SOURCE, _VERSION, _NOTE, _DISABLED, _LOCATION
    global _DEGRADED, _BUILT_KEY, _CONFIGURED_BUDGET
    for b in tables.engines:
        name = b["name"]
        if _IDENTITY.get(name, _ident(b)) != _ident(b):
            _down_until[name] = 0.0
            _down_cause.pop(name, None)
            _model_mark.pop(name, None)
        _IDENTITY[name] = _ident(b)
        for counters, zero in ((_inflight, 0), (_inflight_tokens, 0), (_down_until, 0.0)):
            counters.setdefault(name, zero)
    _CONFIGURED_BUDGET = {**_CONFIGURED_BUDGET, **(configured or {})}
    BACKENDS, POLICIES, _SELECTION = tables.engines, tables.policies, tables.selection
    _SOURCE, _VERSION, _NOTE = tables.source, tables.version, tables.note
    _DISABLED, _LOCATION, _DEGRADED, _BUILT_KEY = (
        tables.disabled, tables.location, degraded, key)


def _set_budgets(engines):
    """Set each new engine's context_budget to admission's min(configured, live) from the
    readings held now; its configured budgets by name. Caller holds _lock."""
    configured = {}
    for b in engines:
        configured[b["name"]] = b["context_budget"]
        b["context_budget"] = backends.effective_budget(b["context_budget"],
                                                         _live_ctx.get(_ident(b)))
    return configured


try:
    _BOOT = _load_tables()
except backends.ConfigError as exc:
    # NFR-4 / this module runs as a systemd unit: a bare traceback here would land in the
    # journal and put the unit into a restart loop. Fail loud, once, and exit — never
    # silently, and never with a traceback. (A reload, by contrast, keeps its last good
    # tables: _reload_partial.)
    sys.stderr.write(f"IGORLM ERROR: {exc}\n")
    sys.exit(1)
with _lock:
    _install(_BOOT, _models_stat_key(), configured=_set_budgets(_BOOT.engines))


# --- hot reload of the selection (Task 2.4, D5) ---------------------------------------------
def reload():
    """Rebuild the tables from disk and make them live; the acknowledgement.

    The writer (model_select's commit step, and `igorlmctl reload` for hand edits) calls
    this through POST /admin/reload; the balancer watches no file. One reload at a time.
    Built and probed outside _lock; rebound under it, then every waiter is woken, so once
    this returns no request, new or queued, is admitted against the old tables. A broken
    backends.toml keeps the last good tables minus every entry models.json does not enable
    (disable wins) and acknowledges `degraded`. An unusable models.json is not a failure:
    effective() gives the fail-closed selection, which is adopted (H2-5)."""
    with _reload_mutex:
        key = _models_stat_key()
        try:
            tables = _load_tables()
        except backends.ConfigError as exc:
            return _reload_partial(exc, key)
        readings = _probe_new_identities(tables) if tables.source == "saved" else {}
        with _lock:
            _apply_readings(readings, tables.engines)
            _install(tables, key, configured=_set_budgets(tables.engines))
            return _rebound()


def _probe_new_identities(tables):
    """Live readings for the saved tables' identities that have none yet, probed per URL
    concurrently (SAVED_PROBE_TIMEOUT each). A failed probe gives no reading, so the entry
    starts at its configured budget, today's unreachable fallback (EC-22)."""
    with _lock:
        known = set(_live_ctx)
    urls = sorted({b["url"] for b in tables.engines if _ident(b) not in known})
    return _fetch_all(urls, SAVED_PROBE_TIMEOUT) if urls else {}


def _reload_partial(exc, key):
    """reload() over a backends.toml ConfigError: keep the live tables minus every entry the
    current models.json does not enable (FR-16: a reload can always remove an entry), and
    say so. An entry the file newly enables is NOT live until backends.toml is fixed."""
    stored, note = backends.stored_selection()
    sys.stderr.write(f"RELOAD degraded, keeping the last good tables: {exc}\n")
    with _lock:
        enabled = None if stored is None else {
            e["name"] for e in stored["entries"] if e["enabled"]}
        tables = _subtract(enabled, stored, note)
        _install(tables, key, degraded=str(exc))
        return _rebound()


def _subtract(enabled, stored, note):
    """The live tables with every name outside `enabled` removed (None keeps them all): out
    of BACKENDS and out of the policies (_subtract_policies). Caller holds _lock. Only a
    saved view takes the file's version: from the migrated tables nothing `ordered` exists
    to admit to, so the published source stays `migrated` (evaluator M1)."""
    keep = (lambda n: True) if enabled is None else (lambda n: n in enabled)
    saved = stored is not None and _SELECTION is not None
    removed = [b["name"] for b in BACKENDS if not keep(b["name"])]
    return _Tables(engines=[b for b in BACKENDS if keep(b["name"])],
                   policies=_subtract_policies(keep), selection=_subtract_selection(keep),
                   source="saved" if saved else _SOURCE,
                   version=stored["version"] if saved else _VERSION, note=note or _NOTE,
                   disabled=_DISABLED + [n for n in removed if n not in _DISABLED],
                   location=_LOCATION)


def _subtract_policies(keep):
    """POLICIES without the pins of removed names, and with them out of every ordered spec's
    order and scope. A spec whose scope ends up empty stays, and is answered "EMPTY"."""
    policies = {}
    for pid, spec in POLICIES.items():
        if spec.get("pin") is not None and not keep(spec["pin"]):
            continue
        if "scope" in spec:
            spec = dict(spec, order=[n for n in spec["order"] if keep(n)],
                        scope=[n for n in spec["scope"] if keep(n)])
        policies[pid] = spec
    return policies


def _subtract_selection(keep):
    """_SELECTION with every removed name disabled (None in the migrated view)."""
    if _SELECTION is None:
        return None
    return dict(_SELECTION, entries=[dict(e, enabled=e["enabled"] and keep(e["name"]))
                                     for e in _SELECTION["entries"]])


def _rebound():
    """After _install, under _lock: bump the generation, let the next request probe today's
    way, wake every waiter, and build the acknowledgement."""
    global _GENERATION, _budget_checked_at
    _GENERATION += 1
    _budget_checked_at = 0.0
    _lock.notify_all()
    ack = {"generation": _GENERATION, "selection_version": _VERSION,
           "selection_source": _SOURCE}
    if _DEGRADED:
        ack["degraded"] = _DEGRADED
    sys.stderr.write(f"RELOAD generation={_GENERATION} source={_SOURCE} "
                     f"version={_VERSION} engines={[b['name'] for b in BACKENDS]}\n")
    return ack


# --- live budgets (Task 2.3) ------------------------------------------------------------------
def _live_from_payload(doc):
    """{model id: loaded_context_length} for the loaded rows of an /api/v0/models answer, or
    None when the answer is malformed (keep the last known budgets, as d665c05's catch-all
    did): nothing in an engine's answer may escape onto a request or a reload. Inside a
    well-formed list, rows that are not dicts or have no string id are skipped."""
    rows = doc.get("data") if isinstance(doc, dict) else None
    if not isinstance(rows, list):
        return None
    return {m["id"]: m.get("loaded_context_length") for m in rows
            if isinstance(m, dict) and isinstance(m.get("id"), str)
            and m.get("state") == "loaded"}


def _reach_of(exc):
    """What a failed probe says about the engine: True when it answered (an HTTP error status,
    or a body that is not the JSON expected), False when the connection was refused or the
    host or network is unreachable, None for anything else (a timeout, a reset, a malformed
    URL that never connected)."""
    if isinstance(exc, (urllib.error.HTTPError, json.JSONDecodeError, UnicodeDecodeError)):
        return True
    reason = exc.reason if isinstance(exc, urllib.error.URLError) else exc
    if isinstance(reason, ConnectionRefusedError):
        return False
    if isinstance(reason, OSError) and reason.errno in _UNREACHABLE_ERRNOS:
        return False
    return None


def _note_reach(url, reachable):
    """Record what this probe of `url` said about reachability, with its time."""
    with _lock:
        _reach[url] = (reachable, _clock())


def _refuse_if_down(url):
    """Raise the URLError of a refused connection when `url` is a loopback port that accepts
    none (hostnet.loopback_down, the host layer's one answer to "is this local service
    down": about a millisecond on both systems). Windows spends two seconds refusing a
    closed loopback port, longer than SAVED_PROBE_TIMEOUT, so without this a stopped LM
    Studio read there as a timeout (`reachable: null`), never as refused, the start waited
    two seconds per probe, and so did every request sent to it. Any other address is left
    to the request."""
    if hostnet.loopback_down(url):
        raise urllib.error.URLError(hostnet.refusal())


def _fetch_live(url, timeout):
    """`url`'s live readings, or None when it cannot be read (keep the last known). Every
    probe also records the URL's reachability (_note_reach)."""
    try:
        _refuse_if_down(url)
        with _OPENER.open(f"{url}/api/v0/models", timeout=timeout) as r:
            doc = json.load(r)
    except _PROBE_ERRORS as exc:
        _note_reach(url, _reach_of(exc))
        return None
    _note_reach(url, True)
    return _live_from_payload(doc)


def _fetch_all(urls, timeout):
    """{url: readings or None} for every URL, probed concurrently."""
    with ThreadPoolExecutor(max_workers=len(urls)) as pool:
        return dict(zip(urls, pool.map(lambda u: _fetch_live(u, timeout), urls)))


def _apply_readings(results, engines):
    """Record `results` ({url: readings or None}) for `engines` by identity. Caller holds _lock."""
    for b in engines:
        readings = results.get(b["url"])
        if readings is not None:
            _live_ctx[_ident(b)] = readings.get(b["model"])


def _apply_live(results):
    """Apply probe `results` to the CURRENT BACKENDS dict whose (url, model) matches, so a
    reload between probe and apply is harmless (T-15): today's in-place
    context_budget = min(configured, live)."""
    with _lock:
        _apply_readings(results, BACKENDS)
        for b in BACKENDS:
            if results.get(b["url"]) is None:
                continue
            ctx = _live_ctx.get(_ident(b))
            configured = _CONFIGURED_BUDGET.get(b["name"], b["context_budget"])
            want = backends.effective_budget(configured, ctx)
            if want != b["context_budget"]:
                sys.stderr.write(f"BUDGET {b['name']}: engine loaded_context_length="
                                 f"{ctx or 'not loaded'} vs configured {configured:,} "
                                 f"-> admitting against {want:,}\n")
                b["context_budget"] = want


def _refresh_budgets(force=False):
    """Probe the live loaded-context length and admit against min(configured, live).

    Migrated view (d665c05's rule, unchanged, H2-7): queries only BACKENDS[0], on the
    caller's path (backends.load() orders local first): LM Studio's LM Link mesh surfaces
    EVERY connected engine's loaded-model info through the LOCAL engine's own
    /api/v0/models — true whether a remote engine's own completion traffic goes through
    that same mesh (Path 1) or reaches the engine directly via its own API instead (Path 2,
    e.g. an SSH tunnel, for fast-on-remote; A1.1). Where no mesh view exists at all, a
    remote engine's live context simply is not found here and it falls back to its
    CONFIGURED budget — the same safe fallback used for an engine that is not loaded.

    Saved view: every distinct engine URL is probed, concurrently, in one short-lived
    thread (never two at once); neither /status nor a request waits for it."""
    if _SOURCE == "saved":
        return _start_saved_probe(force)
    global _budget_checked_at
    now = _clock()
    if not BACKENDS or (not force and now - _budget_checked_at < BUDGET_REFRESH_S):
        return None
    _budget_checked_at = now
    live = _fetch_live(BACKENDS[0]["url"], MIGRATED_PROBE_TIMEOUT)
    if live is not None:                          # engine unreachable: keep last known
        _apply_live({b["url"]: live for b in BACKENDS})
    return None


def _start_saved_probe(force):
    """Start the saved view's per-URL probe thread when the window has passed."""
    global _budget_checked_at, _probe_running
    now = _clock()
    with _lock:
        if _probe_running or (not force and now - _budget_checked_at < BUDGET_REFRESH_S):
            return
        _budget_checked_at, _probe_running = now, True
        urls = sorted({b["url"] for b in BACKENDS})
    try:
        threading.Thread(target=_probe_saved, args=(urls,), name="budget-probe",
                         daemon=True).start()
    except RuntimeError:                          # cannot start a thread: try next window
        with _lock:
            _probe_running = False


def _probe_saved(urls):
    global _probe_running
    try:
        if urls:
            _apply_live(_fetch_all(urls, SAVED_PROBE_TIMEOUT))
    finally:
        with _lock:
            _probe_running = False


# --- /status ------------------------------------------------------------------------------------
def _marked(b):
    """The model-unavailable mark, for this identity only."""
    return _model_mark.get(b["name"]) == _ident(b)


def _budget_source(b):
    """Where the admitted context_budget comes from: "configured" (no live reading), "live"
    (the engine's loaded context is below the configured budget, so admission uses it), or
    "min" (a live reading at or above the configured budget: min() keeps the configured)."""
    live = _live_ctx.get(_ident(b))
    if not live:
        return "configured"
    return "live" if int(live) < _CONFIGURED_BUDGET.get(b["name"], live) else "min"


def _reachability(url, now):
    """A /status row's {"reachable", "reach_age_s"}: the last probe's reading of `url` and its
    age in seconds; reachable is None (unknown) with no reading or one over REACH_MAX_AGE_S.
    Caller holds _lock."""
    reachable, at = _reach.get(url, (None, None))
    if at is None:
        return {"reachable": None, "reach_age_s": None}
    age = round(max(now - at, 0.0), 1)
    return {"reachable": reachable if age <= REACH_MAX_AGE_S else None, "reach_age_s": age}


def _rows(now):
    """The /status `backends` rows: the enabled snapshot entries in rank order, with
    d665c05's fields first. `healthy` is the cooldown view admission uses; `reachable` and
    `reach_age_s` are the budget probe's (_reachability). Caller holds _lock."""
    return [{
        "name": b["name"], "model": b["model"], "limit": b["limit"],
        "context_budget": b["context_budget"],
        "configured_context_budget": _CONFIGURED_BUDGET[b["name"]],
        "inflight_tokens": _inflight_tokens[b["name"]],
        "inflight": _inflight[b["name"]],
        "healthy": _down_until[b["name"]] <= now,
        "suppresses_reasoning": bool(b.get("suppresses_reasoning")),
        "fast_method": backends.fast_method(b),
        "rank": rank, "location": _LOCATION.get(b["name"], "unknown"),
        "budget_source": _budget_source(b), "model_unavailable": _marked(b),
        **_reachability(b["url"], now),
    } for rank, b in enumerate(BACKENDS)]


def _input_budgets(rows):
    """The published per-kind input budget (raw tokens): backends.input_budget, the ONE rule
    (FR-18, D6), over the balancer's own selection and rows. Migrated view: today's minimum."""
    return {kind: backends.input_budget(_SELECTION, kind, rows) for kind in ("smart", "fast")}


def _disabled_rows():
    """The `disabled` key: entries the user disabled, for display (never rows, H2-9)."""
    models = {e["name"]: (e.get("engine") or {}).get("model")
              for e in (_SELECTION or {}).get("entries", ())}
    for name, (_url, model) in _IDENTITY.items():   # an engine a partial reload removed
        models[name] = models.get(name) or model
    return [{"name": n, "model": models.get(n), "location": _LOCATION.get(n, "unknown")}
            for n in _DISABLED]


def _status_payload():
    """/status body, built whole under _lock so a reload's rebinds are never seen half done
    (round 3 F5). Each backend's fast method (backends.fast_method: "reasoning-effort",
    "assistant-prefill" or null) is surfaced, with the raw suppresses_reasoning (A1.3), so
    clients (IgorLM's doctor()) can explain why fast work avoids — or is refused by — a
    backend that has no way to suppress reasoning. `waiting` (feature_offset_gaps_phase5) is the
    number of requests blocked for a slot right now, so a client can say whether the queue is
    empty; the daemon's capacity footer reads it with each backend's `inflight` and `limit`.
    `input_budget` is what the daemon and the view gate pre-size from (Task 3.4)."""
    with _lock:
        rows = _rows(_clock())
        return {"policies": POLICIES, "rr_cursor": _rr_cursor, "waiting": _waiting,
                "backends": rows, "input_budget": _input_budgets(rows),
                "selection_source": _SOURCE, "selection_version": _VERSION,
                "generation": _GENERATION, "disabled": _disabled_rows(),
                "degraded": _DEGRADED}


# Fraction of nominal ctx-size we allow ourselves to admit against. The engine needs the
# rest for its own overhead (recurrent-state buffers, compute buffers, slot bookkeeping),
# and our own token estimate has error in it. Admitting against 100% produced a live
# `update_slots: decode() failed: Context size has been exceeded` at only 59% of Kilo's
# window — the prompts fit, the GENERATION did not. (A1.5: budget = prompt + generation,
# counted against this safety margin.)
BUDGET_SAFETY = 0.85


def estimate_tokens(payload):
    """Rough prompt size in tokens, biased slightly HIGH so borderline requests go to the
    roomier backend rather than 500ing on the small one.

    Divisor calibrated against a real measurement: 287,976 chars of English prose tokenised
    to 64,019 tokens = 4.5 chars/token. Code and JSON run denser, ~3.6-4.0.

    4.2 sits between them. Earlier attempts were too pessimistic and BROKE VALID TRAFFIC:
    3.2 scored a 70K prompt as 98K, and 3.8 scored an 85K prompt as 102K, 413-ing a request
    that fits comfortably. That mattered because Kilo itself guarantees prompt + max_tokens
    <= its declared 91,000, which already fits 98,304 — so any SINGLE request is safe by
    construction, and this estimate exists only to stop two large requests overlapping.
    Erring high therefore costs real throughput while buying nothing."""
    n = 0
    for m in payload.get("messages", []):
        c = m.get("content")
        n += len(c) if isinstance(c, str) else len(json.dumps(c))
    n += len(json.dumps(payload.get("tools", [])))
    return int(n / 4.2)


# NOTE: callers add the request's max_tokens to this figure before admission — the engine's
# KV budget has to hold the generated tokens too, not just the prompt.


# --- admission (Tasks 2.1, 2.6) ---------------------------------------------------------------
# An admission result is a backend dict, or one of: "TOO_LARGE" (413), "UNSATISFIABLE" (400),
# "GONE" (the policy id vanished in a reload: 400), "EMPTY" (the spec's scope has no live
# entry, only after a partial reload: 400), None (503), or a Refusal (Task 2.6's refittable
# overflow 400).
Refusal = collections.namedtuple("Refusal", "n_prompt n_ctx")
_Ask = collections.namedtuple("_Ask", "need request refit_ok now")   # one admission pass
_WAIT = object()


def _is_fast(spec):
    """The spec promises no reasoning (a `-fast` id)."""
    return spec["reasoning"] is not None


def _scope(spec):
    """The ONE "may this policy use this backend" rule (Task 2.1): the BACKENDS dicts `spec`
    may admit to, in rank order. An ordered spec (`order`/`scope` keys): its scope, ranked by
    its order; a pinned legacy spec: the pin; an unpinned legacy spec: all of BACKENDS (in
    the migrated view exactly d665c05's `pin is None or b["name"] == pin`)."""
    if "scope" in spec:
        by = {b["name"]: b for b in BACKENDS}
        allowed = set(spec["scope"])
        return [by[n] for n in spec.get("order", spec["scope"]) if n in allowed and n in by]
    pin = spec.get("pin")
    return [b for b in BACKENDS if pin is None or b["name"] == pin]


def _sized(b, need):
    return b["context_budget"] * BUDGET_SAFETY >= need


def _holds(b, need, fast, request):
    """`b` could serve this request at all: big enough, and able to suppress reasoning for
    fast work (backends.can_suppress, the ONE fast-capability rule, A1.3)."""
    return _sized(b, need) and (not fast or backends.can_suppress(b, request))


def _has_slot(b, need):
    """A free slot, and room for this request alongside what is ALREADY running there: two
    60K requests both fit a count-based limit of 2 and then both die with "Context size has
    been exceeded" — the KV budget is shared (A1.5)."""
    return (_inflight[b["name"]] < b["limit"]
            and _inflight_tokens[b["name"]] + need <= b["context_budget"] * BUDGET_SAFETY)


def _never_fits(scope, need, fast, request):
    """Unsatisfiable vs. momentarily unavailable — judged against the CONFIGURED scope, not
    the live pool. A request no backend in scope could EVER serve (too big, or needs
    suppression nowhere offered) is a true 413/400. A backend that merely sits in its 30 s
    cooldown must make the request WAIT (worst case 503), never die with a phantom "prompt
    too large" — observed live 2026-08-20: an LM Studio outage (all-cooldown pool), then a
    balanced-fast retry with only non-suppressing remote available, both surfaced as 413 and
    blocked IgorLM's automatic recovery. Size is one problem, suppression another: when some
    backend could HOLD the prompt but none the policy may use honours reasoning_effort,
    "prompt too large" would be a lie. None when some backend in scope could serve it."""
    if any(_holds(b, need, fast, request) for b in scope):
        return None
    sized = any(_sized(b, need) for b in scope)
    return "UNSATISFIABLE" if (fast and sized) else "TOO_LARGE"


def _take(spec, scope, candidates, need):
    """Choose among `candidates` (in rank order) by the spec's route and reserve the slot.
    fill-first: the first by rank. round-robin: walk the scope from the cursor, so
    consecutive requests alternate even when everything is idle. Otherwise least in-flight
    wins; ties break toward `prefer` if given, else rank (BACKENDS order for a legacy spec:
    local first, d665c05's tie-break). Caller holds _lock."""
    global _rr_cursor
    rank = {b["name"]: i for i, b in enumerate(scope)}
    route = spec["route"]
    if route == "fill-first":
        b = candidates[0]
    elif route == "round-robin":
        free = {c["name"] for c in candidates}
        walk = [scope[(_rr_cursor + i) % len(scope)] for i in range(len(scope))]
        b = next(x for x in walk if x["name"] in free)
        _rr_cursor = (rank[b["name"]] + 1) % len(scope)
    else:
        prefer = spec.get("prefer")
        b = min(candidates, key=lambda x: (_inflight[x["name"]],
                                           0 if prefer and x["name"] == prefer else 1,
                                           rank[x["name"]]))
    _inflight[b["name"]] += 1
    _inflight_tokens[b["name"]] += need
    return b


def _refit_refusal(spec, scope, ask):
    """Task 2.6 (D6): the refittable overflow, or None for today's answer. Only in the saved
    view, only for a request that opted in (X-IgorLM-Refit: 1), only when no in-scope
    entry that could hold it is healthy or cooling for a `connection` cause (all of them
    cool for `model`, or there are none), and only when admission's own `need` exceeds the
    published input budget x BUDGET_SAFETY (round 3 F10). n_prompt is the prompt estimate
    WITHOUT max_tokens: the daemon's refit reserves the answer budget itself. Caller holds
    _lock. The mark is never read here (round 3 F1)."""
    if not ask.refit_ok or _SOURCE != "saved":
        return None
    fast = _is_fast(spec)
    for b in scope:
        if _holds(b, ask.need, fast, ask.request) and (
                _down_until[b["name"]] <= ask.now or _down_cause.get(b["name"]) != "model"):
            return None
    budget = _input_budgets(_rows(ask.now))["fast" if fast else "smart"]
    if budget is None or ask.need <= budget * BUDGET_SAFETY:
        return None
    n_prompt = estimate_tokens(ask.request) if ask.request else ask.need
    return Refusal(max(1, n_prompt), max(1, int(budget * BUDGET_SAFETY)))


def _no_fit_verdict(spec, scope, ask):
    """With no live backend able to take the request: a final answer when nothing in scope
    could EVER serve it (UNSATISFIABLE, or TOO_LARGE unless Task 2.6 refuses refittably),
    else None (keep going: wait, or 503 when everything capable cools)."""
    verdict = _never_fits(scope, ask.need, _is_fast(spec), ask.request)
    if verdict == "TOO_LARGE":
        return _refit_refusal(spec, scope, ask) or verdict
    return verdict


def _admission_pass(spec, ask):
    """One admission decision for `spec`: a result, or _WAIT. Caller holds _lock."""
    scope = _scope(spec)
    if not scope and spec.get("pin") is None:
        return "EMPTY"                  # never a max() over nothing (round 3 F7)
    live = [b for b in scope if _down_until[b["name"]] <= ask.now]
    # Exclude backends that physically cannot hold this prompt. Without this the router
    # hands oversized prompts to the smaller engine, which 500s mid-stream. A policy that
    # promises no-reasoning must only use backends that can actually suppress THIS request.
    fits = [b for b in live if _holds(b, ask.need, _is_fast(spec), ask.request)]
    verdict = None if fits else _no_fit_verdict(spec, scope, ask)
    if verdict:
        return verdict
    candidates = [b for b in fits if _has_slot(b, ask.need)]
    if candidates:
        return _take(spec, scope, candidates, ask.need)
    refusal = _refit_refusal(spec, scope, ask)
    if refusal:
        return refusal
    if not [b for b in live if _sized(b, ask.need)]:
        return None                     # everything capable is in cooldown
    return _WAIT


def _rank(spec, backend, request):
    """X-Balancer-Rank (FR-17): the served entry's index among the spec's scope entries that
    can serve the request's reasoning mode. Caller holds _lock."""
    fast = _is_fast(spec)
    able = [b["name"] for b in _scope(spec) if not fast or backends.can_suppress(b, request)]
    return able.index(backend["name"]) if backend["name"] in able else 0


def _admission(resolve, need_tokens, request, refit_ok, timeout):
    """The admission core: (result, spec used, rank). `resolve()` gives the spec on EVERY
    pass, under _lock, so a request queued across a reload is decided against the reloaded
    tables (H2-2); None means the policy vanished ("GONE"). Waiters block on the Condition;
    every release and reload wakes them all, and whichever re-checks first takes the slot."""
    global _waiting
    deadline = _clock() + timeout
    with _lock:
        while True:
            spec = resolve()
            if spec is None:
                return "GONE", None, None
            now = _clock()
            result = _admission_pass(spec, _Ask(need_tokens, request, refit_ok, now))
            if isinstance(result, dict):
                return result, spec, _rank(spec, result, request)
            if result is not _WAIT:
                return result, spec, None
            remaining = deadline - now
            if remaining <= 0:
                return None, spec, None          # queued too long
            _waiting += 1                        # /status `waiting`: counted while blocked
            try:
                _lock.wait(timeout=min(remaining, 1.0))
            finally:
                _waiting -= 1


def admit(policy_id, need_tokens, request, refit_ok=False, timeout=QUEUE_TIMEOUT):
    """Admit a request for `policy_id`, resolved against the current POLICIES on every pass:
    (result, spec used). `refit_ok` is the X-IgorLM-Refit opt-in (Task 2.6)."""
    result, spec, _rank_unused = _admission(lambda: POLICIES.get(policy_id), need_tokens,
                                            request, refit_ok, timeout)
    return result, spec


def acquire(policy="least-busy", timeout=QUEUE_TIMEOUT, need_tokens=0, need_suppression=False,
            pin=None, prefer=None, request=None, order=None, scope=None):
    """Reserve a slot per the chosen policy, else wait on the Condition. A thin wrapper
    over the admission core with a constant spec and no refit opt-in (H2-2); its signature
    and results are d665c05's, plus `order`/`scope` for an ordered spec (Task 2.1).

    Every route respects each backend's concurrency limit — the route only changes WHICH
    backend is preferred, never how many requests are admitted.

    `prefer` only matters on a LEAST-BUSY tie (both candidates equally idle): the
    named backend wins the tie instead of the fixed BACKENDS order. It does NOT
    override least-busy when one backend is genuinely busier — "balanced-remote"
    still overflows to local the moment remote is occupied, exactly like
    "balanced" overflows to remote the moment local is occupied. Unset falls
    back to BACKENDS order (local first), preserving old behavior exactly.

    `request` is the client's body: with need_suppression, a backend is usable only
    when backends.can_suppress(backend, request) — the ONE fast-capability rule, read
    for the live pool (`fits`) and the configured set (`ever`) alike, so they cannot
    disagree (the 2026-08-20 phantom-413 shape). None asks the engine-level question.
    """
    spec = {"route": policy, "reasoning": "none" if need_suppression else None,
            "pin": pin, "prefer": prefer}
    if order is not None or scope is not None:
        spec["order"] = list(order if order is not None else scope)
        spec["scope"] = list(scope if scope is not None else order)
    return _admission(lambda: spec, need_tokens, request, False, timeout)[0]


def _cool(name, cause, identity):
    """Write a cooldown and its cause together (round 3 F6). `connection` is sticky until it
    expires: a `model` failure on an entry cooling for `connection` extends the cooldown and
    keeps `connection` (an outage never turns into refusals); `connection` overrides
    `model`. A `model` cause also marks the identity (round 3 F1). Caller holds _lock."""
    now = _clock()
    sticky = _down_until.get(name, 0.0) > now and _down_cause.get(name) == "connection"
    if not sticky:
        _down_cause[name] = cause
    _down_until[name] = now + COOLDOWN
    if cause == "model":
        _model_mark[name] = identity


def release(b, failed=False, need_tokens=0, cause=None, model_found=False):
    """Give back `b`'s slot; with `failed`, cool it down for `cause` ("connection" when not
    given, today's callers; or "model"). `model_found`: the engine answered with its model,
    which clears the model-unavailable mark. The counters always drop by name; a cooldown,
    cause or mark is written only while the name still has the released dict's (url,
    model): a request admitted before an identity-changing reload never cools the new
    identity (round 3 F4)."""
    with _lock:
        name = b["name"]
        _inflight[name] -= 1
        _inflight_tokens[name] = max(0, _inflight_tokens[name] - need_tokens)
        if any(x["name"] == name and _ident(x) == _ident(b) for x in BACKENDS):
            if failed:
                _cool(name, cause or "connection", _ident(b))
            elif model_found:
                _model_mark.pop(name, None)
        # Waiters hold different specs now: wake them all, so the one that can use the
        # freed engine is not left to its 1 s re-check (one notify() could pick another).
        _lock.notify_all()


def _cooling_cause(name, now=None):
    """`name`'s cooldown cause while it cools, else None (the cause expires with it)."""
    with _lock:
        now = _clock() if now is None else now
        return _down_cause.get(name) if _down_until.get(name, 0.0) > now else None


def probe(b, timeout=4):
    try:
        _refuse_if_down(b["url"])
        with _OPENER.open(f"{b['url']}/v1/models", timeout=timeout) as r:
            ids = [m.get("id") for m in json.load(r).get("data", [])]
            return b["model"] in ids
    except Exception:
        return False


def upstream_payload(payload, spec, backend):
    """The body forwarded to `backend` for the client's `payload` under policy `spec`, as a
    NEW dict (the client's is not changed). Three edits, nothing else (FR-3):
      - a fast spec sets reasoning_effort, OVERRIDING whatever the client sent;
      - `model` is remapped to the id that backend serves;
      - a fast spec on an assistant-prefill backend gets its prefill appended as the last
        message (backends.suppressed_payload), AFTER routing, because only now is the
        engine known. A reasoning-effort backend's body is byte-identical to the one
        forwarded before the prefill existed (RT-04): same keys, same order."""
    out = dict(payload)
    fast = _is_fast(spec)
    if fast:
        out["reasoning_effort"] = spec["reasoning"]
    out["model"] = backend["model"]                 # remap to this machine's id
    return backends.suppressed_payload(out, backend) if fast else out


def served_headers(backend, spec, rank=None):
    """The response headers naming who served a request and how its reasoning was
    suppressed: "assistant-prefill" | "reasoning-effort" for a fast spec, "none" for a
    smart one, and, given its `rank`, X-Balancer-Rank (FR-17). Sent on every response of an
    ADMITTED request — streamed success, relayed upstream error and the connection-failure
    502 — and never when nothing was admitted. The server records them in the call's ledger
    row (FR-6) and its FR-9 retry reads the method."""
    method = backends.fast_method(backend) if _is_fast(spec) else "none"
    headers = {"X-Balancer-Backend": backend["name"], "X-Balancer-Suppression": method or "none"}
    if rank is not None:
        headers["X-Balancer-Rank"] = str(rank)
    return headers


# model_unavailable(): the one "the routed model cannot be reached" rule lives in
# igorlm/upstream_errors.py (the daemon's healer reads it too; catalog Phase 3).


def _model_cooldown(spec, body):
    """Task 2.2: an unavailable model cools its entry down only when the request's scope,
    unfiltered by fast capability, holds more than one engine; for every legacy id in the
    migrated view that is d665c05's `pin is None and len(BACKENDS) > 1`."""
    return len(_scope(spec)) > 1 and model_unavailable(body)


def unsatisfiable_message(requested, request, spec):
    """The 400 for a fast request no backend the policy may use can suppress, naming each
    in-scope backend's reason (FR-4) — never a queued timeout, never a thinking answer."""
    reasons = {b["name"]: backends.suppress_refusal(b, request) for b in _scope(spec)}
    why = "; ".join(f"{name}: {reason}" for name, reason in reasons.items() if reason)
    return (f"policy '{requested}' requires reasoning suppression, and no backend it may use "
            f"can suppress this request ({why}) — use its reasoning twin, or give the backend "
            f"a fast method (suppresses_reasoning = true for a runtime that honours "
            f'reasoning_effort=none, or suppression = "assistant-prefill")')


def _largest(spec):
    """The 413 text's "largest": in the saved view, the largest budget in the scope of the
    spec actually used (Task 2.1); in the migrated view d665c05's, over every backend."""
    pool = _scope(spec) if _SOURCE == "saved" else BACKENDS
    return max((b["context_budget"] for b in pool), default=0)


def _disabled_pin(requested):
    """The engine name a pinned id refers to when the user disabled that entry, else None."""
    if not isinstance(requested, str):
        return None
    base = requested[:-len("-fast")] if requested.endswith("-fast") else requested
    name = base[len("engine-"):] if base.startswith("engine-") else base
    if name in _DISABLED and (base.startswith("engine-") or name in backends.VALID_NAMES):
        return name
    return None


def _toml_failure():
    return (f"backends.toml failed to load ({_DEGRADED}); fix it and run igorlmctl reload"
            if _DEGRADED else "")


def _unknown_message(requested):
    """The 400 for a model id the tables do not offer (FR-5): a disabled pin names Settings;
    a saved selection with nothing enabled names the file; anything else is d665c05's text,
    plus the backends.toml failure when a partial reload is live."""
    pinned = _disabled_pin(requested)
    if pinned:
        return (f"engine {pinned} is disabled in IgorLM Settings: enable it there (or "
                f"`igorlmctl models enable {pinned}`), or use another model id")
    if not POLICIES and _SOURCE == "saved":
        return (f"no model is enabled in IgorLM Settings ({_NOTE or 'models.json enables none'})"
                "; enable one in Settings or with `igorlmctl models enable <id>`")
    message = f"unknown model '{requested}'; expected one of {sorted(POLICIES)}"
    return f"{message}; {_toml_failure()}" if _DEGRADED else message


def _refusal_answer(result, requested, payload, spec, need):
    """(HTTP code, body) for an admission that admitted nothing."""
    if result == "GONE":
        return 400, {"error": {"message": f"policy removed by a Settings change: '{requested}' "
                                          f"is no longer offered; expected one of "
                                          f"{sorted(POLICIES)}"}}
    if result == "EMPTY":
        why = _toml_failure() or "check IgorLM Settings"
        return 400, {"error": {"message": f"no enabled engine in policy '{requested}' is live: "
                                          f"{why}"}}
    if result == "UNSATISFIABLE":
        return 400, {"error": {"message": unsatisfiable_message(requested, payload, spec)}}
    if result == "TOO_LARGE":
        return 413, {"error": {"message":
                               f"prompt ~{need:,} tokens exceeds every backend's capacity "
                               f"(largest is {_largest(spec):,}); reduce context or compact"}}
    if isinstance(result, Refusal):
        return 400, {"error": {
            "code": 400, "type": "exceed_context_size_error",
            "message": f"request ({result.n_prompt} tokens) exceeds the available context size "
                       f"({result.n_ctx} tokens), try increasing it — IgorLM balancer: no "
                       f"model in this policy that could hold it is available; refit and resend",
            "n_prompt_tokens": result.n_prompt, "n_ctx": result.n_ctx}}
    return 503, {"error": {"message": "all backends busy or unhealthy; queue timeout exceeded"}}


def _self_check_reload(requested):
    """The refusal-path self-check (Task 2.4, fail-safe, never a trigger before admission):
    when models.json changed since the tables were built, reload once; True when
    `requested` is offered afterwards. Covers the rename-to-ack window (H2-3)."""
    if _models_stat_key() == _BUILT_KEY:
        return False
    reload()
    return requested in POLICIES


# What a write to a client that closed its connection raises. Linux reports a broken pipe or
# a reset; Windows also reports "connection aborted" (WinError 10053, measured 2026-12-20 on
# Windows 11: without it here, every call that ran past its time budget cooled a healthy
# engine for COOLDOWN seconds and the calls behind it were refused).
CLIENT_GONE = (BrokenPipeError, ConnectionResetError, ConnectionAbortedError)

_LOOPBACK = ("127.0.0.1", "localhost", "::1")


def _loopback_host(host):
    """True when the Host header's hostname is a loopback name, with any port (FR-12's rule)."""
    host = (host or "").strip().lower()
    if host.startswith("["):
        name = host[1:host.find("]")] if "]" in host else ""
    else:
        name = host.rsplit(":", 1)[0] if ":" in host else host
    return name in _LOOPBACK


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *a):        # quieter default logging
        sys.stderr.write("%s %s\n" % (self.address_string(), fmt % a))

    def _json(self, code, obj, headers=None):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        for k, v in (headers or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def _relay_upstream_error(self, e, backend, served, spec):
        """Relay an engine's own HTTP error to the client, with the served headers:
        (cooled down, model found).

        The routed model can be gone: an LM Link peer offline or rebooting drops its id,
        and LM Studio answers model_not_found; or the peer's LM Link connection drops, and
        it answers an "LM Link connection entered error state" 400. An upstream 4xx never
        cooled a backend down, so about 1 in 4 overflowed calls would fail until someone
        noticed. That answer is
        a 502 with a cooldown instead (cause `model`): the server heals and retries once,
        landing on another engine. Only when the request's scope CAN land on another engine
        (_model_cooldown: more than one engine in the unfiltered scope). A pinned request,
        or a one-engine scope (NFR-1), gets the precise 400 relayed as before: a cooldown
        would only turn it into a 502, start the server's local stack healer, and refuse
        every call pinned there for 30 s. Any other answer means the engine found its
        model, which clears the model-unavailable mark."""
        raw = e.read().decode(errors="replace")
        code, message = e.code, raw[:500]
        failed = _model_cooldown(spec, raw)
        if failed:
            code, message = 502, (f"backend {backend['name']} cannot serve its model "
                                  f"({backend['model']}); cooling it down {COOLDOWN:.0f}s: "
                                  f"{message}")
            sys.stderr.write(f"COOLDOWN {backend['name']} {COOLDOWN:.0f}s: model "
                             f"{backend['model']} unavailable upstream\n")
        try:
            self._json(code, {"error": {"message": message, "backend": backend["name"]}},
                       served)
        except Exception:
            pass
        return failed, not model_unavailable(raw)

    def do_GET(self):
        if self.path.rstrip("/").endswith("/v1/models"):
            self._json(200, {"object": "list", "data": [
                {"id": mid, "object": "model", "owned_by": "igorlm-balancer"}
                for mid in POLICIES]})
        elif self.path.rstrip("/") == "/status":
            _refresh_budgets()
            self._json(200, _status_payload())
        else:
            self._json(404, {"error": "not found"})

    def _admin_reload(self):
        """POST /admin/reload (D5): no body; loopback Host only; answers the acknowledgement
        once the new tables are live."""
        length = int(self.headers.get("Content-Length") or 0)
        if length < 0:
            self.close_connection = True
            return self._json(400, {"error": {"message": "invalid Content-Length"}})
        if length > 65536:
            self.close_connection = True
            return self._json(413, {"error": {"message": "reload takes no body"}})
        self.rfile.read(length)
        if not _loopback_host(self.headers.get("Host")):
            return self._json(403, {"error": {
                "message": "reload is accepted only with a loopback Host header"}})
        return self._json(200, reload())

    def do_POST(self):
        if self.path.rstrip("/") == "/admin/reload":
            return self._admin_reload()
        _refresh_budgets()
        length = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(length)
        try:
            payload = json.loads(raw)
        except Exception:
            return self._json(400, {"error": {"message": "invalid JSON body"}})

        requested = payload.get("model", DEFAULT_POLICY_MODEL)
        if requested not in POLICIES and not _self_check_reload(requested):
            return self._json(400, {"error": {"message": _unknown_message(requested)}})

        # Suppress reasoning when the chosen policy asks for it — OVERRIDING whatever the
        # client sent (upstream_payload, once the backend is known: reasoning_effort for a
        # runtime that honours it, plus the assistant prefill for one that does not).
        #
        # This deliberately does NOT defer to the client. The first version did
        # ("if 'reasoning_effort' not in payload"), on the reasoning that an explicit client
        # value should win. That made the feature DEAD ON ARRIVAL: Kilo always sends
        # reasoning_effort from its UI effort selector (measured in LM Studio's log: 190
        # requests at "low", 82 at "medium"), so the injection never once fired. It appeared
        # to work only because it was tested with raw curl, which sends no reasoning_effort —
        # i.e. tested in a way the real client never calls it.
        #
        # Selecting the `balanced-fast` model id IS the deliberate request. Honour it.
        #
        # The KV budget covers PROMPT + GENERATED tokens, so reserve both (A1.5). A 96K
        # prompt with max_tokens=28,672 needs 124,672 of an engine that has 98,304 —
        # counting the prompt alone would admit it and it would die partway through
        # generation. (A prefill's handful of tokens is left out: the estimate errs high.)
        need = estimate_tokens(payload) + int(payload.get("max_tokens") or 0)
        refit_ok = self.headers.get("X-IgorLM-Refit", "").strip() == "1"
        backend, spec, rank = self._admit(requested, need, payload, refit_ok)
        if not isinstance(backend, dict):
            return self._json(*_refusal_answer(backend, requested, payload, spec, need))
        self._forward(backend, spec, rank, payload, need)

    @staticmethod
    def _admit(requested, need, payload, refit_ok):
        """admit() for do_POST, with its rank; a policy that vanished while the request
        waited ("GONE") gets the refusal-path self-check, then one more admission."""
        def resolve():                                     # re-read on every pass (H2-2)
            return POLICIES.get(requested)

        result = _admission(resolve, need, payload, refit_ok, QUEUE_TIMEOUT)
        if result[0] == "GONE" and _self_check_reload(requested):
            result = _admission(resolve, need, payload, refit_ok, QUEUE_TIMEOUT)
        return result

    def _forward(self, backend, spec, rank, payload, need):
        """Send the admitted request upstream and stream the answer back (spec_used for
        every header, the payload and the relay's scope test), then release the slot."""
        sys.stderr.write(
            f"ADMIT {backend['name']} est={need:,} inflight_after="
            f"{_inflight_tokens[backend['name']]:,}/{int(backend['context_budget']*BUDGET_SAFETY):,}\n")
        served = served_headers(backend, spec, rank)
        body = json.dumps(upstream_payload(payload, spec, backend)).encode()
        req = urllib.request.Request(
            f"{backend['url']}{self.path}", data=body, method="POST",
            headers={"Content-Type": "application/json"})

        failed, cause, found = False, None, False
        try:
            _refuse_if_down(backend["url"])        # a stopped local engine: refused at once
            with _OPENER.open(req, timeout=None) as up:
                found = True                       # the engine answered with its model
                self._stream(up, served, spec)
        except urllib.error.HTTPError as e:
            failed, found = self._relay_upstream_error(e, backend, served, spec)
            cause = "model" if failed else None
        except CLIENT_GONE:
            pass                                   # client vanished; the backend is fine
        except Exception as e:
            failed, cause = True, "connection"     # backend connection-level -> cooldown
            try:
                self._json(502, {"error": {
                    "message": f"backend {backend['name']} failed: {e}"}}, served)
            except Exception:
                pass
        finally:
            release(backend, failed=failed, need_tokens=need, cause=cause, model_found=found)

    def _stream(self, up, served, spec):
        """Stream an upstream answer through, preserving SSE chunk boundaries.

        CRITICAL: distinguish a CLIENT disconnect from a BACKEND failure. Writing to
        self.wfile raises one of CLIENT_GONE when the client goes away — e.g. the user hits
        Esc to cancel a request, or the daemon's call reached its time budget, which is
        routine. Previously that landed in the generic handler and set failed=True, putting
        a perfectly healthy GPU into a 30s cooldown for something that was not its fault."""
        self.send_response(up.status)
        for k, v in up.headers.items():
            if k.lower() in ("content-length", "transfer-encoding", "connection"):
                continue
            self.send_header(k, v)
        for k, v in served.items():
            self.send_header(k, v)
        self.send_header("X-Balancer-Policy", spec["route"])
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()
        while True:
            chunk = up.read(8192)                  # backend-side: real failure
            if not chunk:
                break
            try:
                self.wfile.write(b"%X\r\n%s\r\n" % (len(chunk), chunk))
                self.wfile.flush()
            except CLIENT_GONE:
                return                             # client-side: NOT the backend's fault
        self.wfile.write(b"0\r\n\r\n")
        self.wfile.flush()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=1235)
    ap.add_argument("--status", action="store_true")
    a = ap.parse_args()

    if a.status:
        print(f"policies: " + ", ".join(
            f"{k} ({v['route']}" + (f", reasoning={v['reasoning']}" if v['reasoning'] else "") + ")"
            for k, v in POLICIES.items()))
        print(f"{'backend':14} {'model':26} {'limit':>5}  reachable")
        for b in BACKENDS:
            print(f"{b['name']:14} {b['model']:26} {b['limit']:>5}  "
                  f"budget={b['context_budget']:>7,}  {probe(b)}")
        return

    up = [b["name"] for b in BACKENDS if probe(b)]
    print(f"backends reachable at start: {up or 'NONE'}", file=sys.stderr)
    _refresh_budgets(force=True)
    if not up:
        print("no reachable backend yet: serving; a failed call cools it as usual",
              file=sys.stderr)
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), Handler)
    srv.daemon_threads = True
    print(f"listening on http://127.0.0.1:{a.port}  models: {', '.join(POLICIES)}", file=sys.stderr)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
