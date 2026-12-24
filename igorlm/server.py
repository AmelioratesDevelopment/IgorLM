#!/usr/bin/env python3
"""IgorLM — an MCP server that offloads token-heavy work to the local LLM stack.

    Each call does one job on the local model and returns its answer.
    Nothing IgorLM reads ever enters Claude's context; only the answer comes back.

WHY (measured, 2026-08-12, across 1,912 sessions / 154K messages of transcripts):
    Replay-weighted context exposure:  images 21.9 GB, Read results 17.5 GB,
    Bash results 16.4 GB, everything else ~2.8 GB. Claude's per-turn context is
    re-billed every turn and drives compaction; the fix is to keep large source
    material OUT of context entirely — read it server-side, distill locally,
    return only the distilled answer.

DESIGN CONTRACT (violating any of these defeats the tool's purpose):
    1. PATHS, NOT PAYLOADS   — tools accept paths/globs/scripts; the server reads.
    2. DISK, NOT CONTEXT     — large outputs are written to files; summaries return.
    3. CITATIONS MANDATORY   — digests cite evidence so spot-checks are cheap
                               (file:line when line-numbered, verbatim quotes otherwise).
    4. LOUD TRUNCATION       — a partial read is announced, never silent (a silent
                               partial read is indistinguishable from a full one and
                               produces false "clean" results).
    5. FAIL LOUD             — on local-stack outage, return a clear IGORLM ERROR
                               so the caller falls back to doing the work itself.
                               Bookkeeping failure must never destroy a computed answer.

ROUTING (daemon-wide, read on every call, no restart). Until a model list is saved, the
    routing mode decides (the dashboard / `igorlmctl mode`, see routing_mode.py):
    fast   -> the mode's no-reasoning policy on :1235   (default balanced-fast)
    smart  -> the mode's reasoning policy on :1235      (default balanced)
    Modes: local-first (default) | remote-first | balanced | local-only | remote-only.
    Once models.json exists (Settings / `igorlmctl models`, see model_select.py and
    backends.effective), fast -> ordered-fast and smart -> ordered: the enabled models in
    rank order with the list's spread, and the ledger mode is ordered:<spread>.
    vision -> direct :1234 by default, or the list's vision slot (vision models are not
    balancer policy ids).
    All HTTP ignores http_proxy/https_proxy env — these requests carry full file
    contents and must never be routable off-box.

LEDGER: every call appends to ~/.local/state/igorlm/ledger.jsonl so savings are
    measured, not assumed. Values are SIGNED — a call that returned more than it
    read counts against the total. `savings_report` aggregates. Every tool runs inside
    _tracked: exactly one row per IgorLM call (early returns included; the doctor,
    savings and cost reports add no row unless they raise), carrying a call_id that the
    answer's last line `[ms:<call_id>]` repeats, so the effectiveness analyzer joins an
    answer in a Claude transcript to its row exactly. FastMCP's argument-validation
    errors happen before any tool code runs: no row, no footer.

Hardened 2026-08-12 after an adversarial review confirmed 26 defects (1 critical:
draft() wrote through dangling symlinks). See system-changes.log for the list.

Created: 2026-08-12
"""
import argparse
import atexit
import base64
import concurrent.futures
import contextlib
import contextvars
import errno
import functools
import glob as globmod
import hashlib
import http.client
import inspect
import json
import math
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from typing import NamedTuple

from mcp.server.mcpserver import MCPServer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from igorlm import answer_signals      # the answer format: [ms:<id>] footer, flags, cites
from igorlm import evidence as _evidence    # the cited lines, read by the server (stdlib)
from igorlm import search_hits as _search_hits   # search's grep-like hits block (stdlib)
from igorlm import backends
from igorlm import routing_mode        # daemon-wide routing mode: file > env > default
from igorlm import capacity            # the capacity footer's policy and A/B (stdlib)
from igorlm import cost as _cost
from igorlm import clew_state          # clew registry/status interpretation (stdlib)
from igorlm import context_fit         # the engine's overflow 400 and the refit (stdlib)
from igorlm import lmstudio as _lmstudio    # LM Studio detection + launch planning (stdlib)
from igorlm import lmstudio_owner as _owner  # who owns LM Studio here: the role (stdlib)
from igorlm import keeper as _keeper   # the model keeper: rules, state, driver (stdlib)
from igorlm import keeper_lease        # the keeper lease another system's watchdog reads
from igorlm import bench_probe         # nvidia-smi's compute-apps reader (the keeper's GPU fact)
from igorlm import lms_variants as _variants   # "is this lms row model X" (stdlib)
from igorlm import statefile           # flock + atomic JSON state (stdlib)
from igorlm import history_scan        # FR-9: the scan scheduler; start() runs it
from igorlm import shutdown            # the http daemon's bounded exit on SIGTERM
from igorlm import ledger_stats        # the ONE savings-window count (D-7, stdlib)
from igorlm import gate_journal        # cite/grant records the view gates read (stdlib)
from igorlm import locate as _locate   # locate's parse/verify/shape/render (stdlib)
from igorlm import loopback            # every locality rule: peer, bind, LAN probe (stdlib)
from igorlm import model_select as _model_select   # the daemon port's one definition
from igorlm import narrow as _narrow   # locate's keyword windows over a large input (stdlib)
from igorlm import view_policy         # the view gates' rule; locate's input cap (stdlib)
from igorlm import heartbeat           # every tool's async adapter: progress heartbeats
from igorlm import settings_page       # the Settings page and its API (FR-11, FR-12)
from igorlm import catalog_jobs        # the catalog's install job: download + verify (stdlib)
from igorlm import catalog             # the catalog: identity, load plan, refusals (stdlib)
from igorlm import lmstudio_locate     # H6 hostname(): the catalog identity's host (stdlib)
from igorlm import upstream_errors     # model_unavailable(): the balancer's rule, shared (stdlib)
from igorlm import dashboard_api       # the dashboard routes' ports (feature_dashboard)
from igorlm import dashboard_state     # the report path the dashboard's job builds
from igorlm import lmstudio_power      # the dashboard's Unload and Quit LM Studio (stdlib)
from igorlm import lmstudio_jobs       # the LM Studio management job and its hold (stdlib)
from igorlm import bench_session       # the bench session: snapshot, refusals, gate (stdlib)
from igorlm import lmstudio_settings   # LM Studio's own settings files (the bench snapshot)
from igorlm import service_control     # the one place that knows systemd (stdlib)
from igorlm import perf_job            # the dashboard's report job (a child process)
from igorlm import setup_check         # the setup checklist's summary line (stdlib)
from igorlm import setup_actions       # the setup checklist's confirmed actions (stdlib)
from igorlm import briefing_log        # the state dir the Settings panels read (stdlib)
from igorlm import integration         # Claude Code wiring: settings | plugin (stdlib)
from igorlm import catalog             # the approved catalog (stdlib)
from igorlm import catalog_panel       # FACTS_TTL_S: the profile facts refresh (stdlib)
from igorlm import model_profiles      # approved profiles + overrides: resolve() (stdlib)
from igorlm import vision_placement as _placement   # the one vision placement rule (stdlib)
from igorlm import vision_ram          # may the own CPU vision engine start: host RAM (stdlib)
from igorlm import profiles_api        # the model profiles' dashboard block (stdlib)
from igorlm.credit import CREDIT       # the author credit, doctor's last line (D-8)
from igorlm.hostos import files as hostfiles    # replacing a file a reader may hold open
from igorlm.hostos import paths as hostpaths    # a path as text: absolute, compared, printed
from igorlm.hostos import net as hostnet        # the bounded loopback probe (loopback_down)
from igorlm.hostos import procs as hostprocs    # process facts and stops (Linux | Windows)
from igorlm.hostos import session as hostsession    # is there a desktop to show a window in
from igorlm.hostos import tools as hosttools    # external programs: names, bash, libraries

BALANCER = os.environ.get("IGORLM_BALANCER", "http://127.0.0.1:1235/v1")
LMSTUDIO = os.environ.get("IGORLM_LMSTUDIO", "http://127.0.0.1:1234/v1")
VISION_MODEL = os.environ.get("IGORLM_VISION_MODEL", "qwen3-vl-4b-instruct")

# Input budget. The window rule (3.3 chars/token, the margin, the 20,000-token floor, the
# framing) lives in context_fit, its one site (feature_vram_tiers Task 1.3): the names below are
# that module's constants, never copies of their values.
#
# The budget is DERIVED FROM THE BALANCER at runtime (the input_budget its /status publishes
# per kind, feature_lmstudio_multi_engine D6, minus margin) rather than hardcoded — this week
# produced three separate stale-number incidents from constants exactly like this one.
# Falls back to a conservative constant if the balancer is unreachable. Cached 60 s until the
# first save of a model selection (d665c05's cache), BUDGET_REFRESH_S after it.
CHARS_PER_TOKEN = context_fit.CHARS_PER_TOKEN
BUDGET_MARGIN_TOKENS = context_fit.BUDGET_MARGIN_TOKENS   # answer + framing + concurrency slack
FALLBACK_INPUT_CHARS = int(110_000 * CHARS_PER_TOKEN)
MIGRATED_BUDGET_TTL_S = 60                     # d665c05's cache, kept until the first save
BUDGET_REFRESH_S = 2.0                         # the balancer's own refresh (balancer.py)
_budget_cache = {"t": 0.0,
                 "chars": {"smart": FALLBACK_INPUT_CHARS, "fast": FALLBACK_INPUT_CHARS}}
# The capacity footer reads the same /status, but fresher and faster (feature_offset_gaps_phase5
# D-5): at most every 2 s, never waiting more than 0.5 s, in a cache of its own.
CAPACITY_TIMEOUT_S = 0.5
CAPACITY_TTL_S = 2.0
# Only a process that SERVES (the __main__ block turns this on) reads the balancer for the
# footer. A library import, a test or the doctor CLI leaves the plain tag and the rows without
# footer_* fields (an arm `off`, NFR-4), and never touches whatever balancer is on this host.
_FOOTER_ENABLED = False
_capacity_cache = {"t": 0.0, "cap": None}
_capacity_lock = threading.Lock()


def _fetch_status(timeout):
    """The balancer's /status as a dict. Raises on any failure: the budget and the capacity
    footer each decide what a failed read means."""
    req = urllib.request.Request(BALANCER.rsplit("/v1", 1)[0] + "/status")
    with _OPENER.open(req, timeout=timeout) as r:
        return json.load(r)


def _capacity_now():
    """The balancer's Capacity, read at most every CAPACITY_TTL_S seconds with a
    CAPACITY_TIMEOUT_S timeout; None when it did not answer (also cached: an outage must not
    cost every call the timeout). One thread fetches while the others wait for its result."""
    with _capacity_lock:
        if time.monotonic() - _capacity_cache["t"] >= CAPACITY_TTL_S:
            try:
                cap = capacity.snapshot(_fetch_status(CAPACITY_TIMEOUT_S))
            except Exception:                      # any failure is "no reading", never an error
                cap = None
            _capacity_cache.update(t=time.monotonic(), cap=cap)
        return _capacity_cache["cap"]


def _max_input_chars(model_key):
    """The input window in chars for a call that will send `model_key` to _chat (D6: an
    advisory pre-size; the balancer's refittable refusal corrects a misfit). The env override
    wins; else the balancer's published input_budget for the key's kind (backends.work_kind),
    cached for _budget_ttl() seconds, with the last known value kept on any failure. Never
    reads the saved selection or the engine config (H2-6). `model_key` is required (H2-10):
    None raises."""
    if model_key is None:
        raise TypeError("_max_input_chars needs the call's model key (H2-10)")
    env = os.environ.get("IGORLM_MAX_INPUT_TOKENS")
    if env:
        return int(float(env) * CHARS_PER_TOKEN)
    kind = backends.work_kind(model_key)
    now = time.monotonic()
    if now - _budget_cache["t"] < _budget_ttl():
        return _budget_cache["chars"][kind]
    try:
        d = _fetch_status(3)
        for k in _budget_cache["chars"]:
            tokens = _budget_tokens(d, k)
            if tokens is not None:
                _budget_cache["chars"][k] = context_fit.input_chars(tokens)
    except Exception:
        pass                                    # keep last-known/fallback value
    _budget_cache["t"] = now
    return _budget_cache["chars"][kind]


def _budget_ttl():
    """Seconds a fetched budget is kept: d665c05's 60 until a selection is saved (one stat,
    no parse), the balancer's own BUDGET_REFRESH_S after it."""
    migrated = backends.selection_source() == "migrated"
    return MIGRATED_BUDGET_TTL_S if migrated else BUDGET_REFRESH_S


def _budget_tokens(status, kind):
    """The raw token budget for `kind` from a /status: its published input_budget, else
    (an older balancer, a stub) backends.input_budget's migrated branch over its rows, which
    is d665c05's minimum. None when it names none."""
    published = status.get("input_budget")
    if isinstance(published, dict):
        return published.get(kind)
    return backends.input_budget(None, kind, status.get("backends", []))
PROMPT_FRAMING = context_fit.PROMPT_FRAMING    # question + system + template slack


def _window_chars(model_key):
    """The chars a tool's content may take for a call sending `model_key`: the input window
    less PROMPT_FRAMING. The sizing helpers' default when no budget is given; a key of None
    (legal only with an explicit budget, H2-10) raises."""
    if model_key is None:
        raise TypeError("a sizing helper needs the call's model key or an explicit budget")
    return _max_input_chars(model_key) - PROMPT_FRAMING
TOTAL_DEADLINE = 900                           # hard wall-clock cap per local call
LEDGER_DIR = os.path.expanduser("~/.local/state/igorlm")
LEDGER = os.path.join(LEDGER_DIR, "ledger.jsonl")

class DeadlineExceeded(TimeoutError):
    """A local call ran past its wall-clock cap; its connection was closed at the cap."""

    def __init__(self, seconds):
        self.seconds = seconds
        super().__init__(f"local call exceeded the {seconds:g}s deadline")


class BenchSessionActive(RuntimeError):
    """FR-C15 (OD-C3): a bench session holds this machine's LM Studio; the message is
    bench_session.gate_text(), and the call fails loud before any work."""


def _bench_session_hold():
    """The live bench session's hold, or None: bench_session.active(), the ONE predicate the
    tool gate (_tracked) and the healer (_chat_load_applies) both ask (FR-C15)."""
    return bench_session.active(LEDGER_DIR, time.time())


def _bench_gate():
    """Raise BenchSessionActive while a bench session holds LM Studio (FR-C15).

    Raises:
        BenchSessionActive: with the session's entry and expected end.
    """
    hold = _bench_session_hold()
    if hold is not None:
        raise BenchSessionActive(bench_session.gate_text(hold))


def _shutdown_quiet(sock):
    try:
        sock.shutdown(socket.SHUT_RDWR)
    except OSError:
        pass                                    # already closed: nothing left to cut


class _SocketDeadline:
    """A wall-clock cap on one HTTP exchange, started on construction. At expiry the
    connection's socket is shut down: a read blocked in the calling thread wakes at once
    (urllib's own timeout restarts on every byte, so a trickling peer never trips it), and
    the engine sees its client leave, so no request outlives the cap."""

    def __init__(self, seconds):
        self.expired = False
        self._sock = None
        self._lock = threading.Lock()
        self._timer = threading.Timer(seconds, self._expire)
        self._timer.daemon = True
        self._timer.start()

    def arm(self, sock):
        """Called once connected: the socket to cut at expiry (cut now when already late)."""
        with self._lock:
            self._sock = sock
            late = self.expired
        if late:
            _shutdown_quiet(sock)

    def cancel(self):
        self._timer.cancel()

    def _expire(self):
        with self._lock:
            self.expired = True
            sock = self._sock
        if sock is not None:
            _shutdown_quiet(sock)


class _DeadlineConnection(http.client.HTTPConnection):
    """An HTTPConnection that hands its socket to a _SocketDeadline once connected."""

    def __init__(self, deadline, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._deadline = deadline

    def connect(self):
        super().connect()
        self._deadline.arm(self.sock)


class _DeadlineHTTPHandler(urllib.request.HTTPHandler):
    """urllib's HTTP handler, unchanged for every request except one carrying a `deadline`
    attribute (a _SocketDeadline), whose socket is handed to it, and one marked `local_probe`
    (_open_local: an "is it up" read of a local service), which is refused at once when its
    loopback port accepts no connection (_loopback_closed). Same bytes on the wire."""

    def http_open(self, req):
        if getattr(req, "local_probe", False) and _loopback_closed(req.full_url):
            raise urllib.error.URLError(ConnectionRefusedError(
                errno.ECONNREFUSED, "Connection refused (nothing listens on this local port)"))
        deadline = getattr(req, "deadline", None)
        if deadline is None:
            return super().http_open(req)
        return self.do_open(functools.partial(_DeadlineConnection, deadline), req)


# Never let proxy env vars route file contents off-box.
_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}), _DeadlineHTTPHandler())

server = MCPServer(
    name="igorlm",
    instructions=(
        "Offloads token-heavy reading/distilling/drafting to the local LLM stack. "
        "Source material never enters your context — only the distilled answer. "
        "Use digest/run_and_digest for anything you would otherwise read or run "
        "just to understand; use draft for boilerplate you would otherwise type."
    ),
)


# ---- plumbing --------------------------------------------------------------------
THINK_BUDGET = int(os.environ.get("IGORLM_THINK_BUDGET", "16000"))


class EmptyAnswer(Exception):
    """The local model returned no content even after the built-in retry."""


class ContextOverflow(Exception):
    """The engine rejected a request as bigger than its window, with its own counts (FR-1).

    llama.cpp answers 400 "request (N tokens) exceeds the available context size (M tokens)"
    before any prefill, and LM Studio and the balancer relay it; _engine_error makes it this
    type wherever an HTTPError is seen. _chat_fitted refits on it (the five tools that can cut
    their input) and fills in what it measured; every other path formats it through _err as
    FR-4's actionable error."""

    def __init__(self, n_prompt, n_ctx, body="", max_tokens=None):
        super().__init__(n_prompt, n_ctx)
        self.n_prompt, self.n_ctx, self.body, self.max_tokens = n_prompt, n_ctx, body, max_tokens
        self.prompt_chars = None        # chars sent, when _chat_fitted measured them
        self.refit = None               # (refit chars, tokens) of a retry rejected too
        self.why = ""                   # why no retry was sent

    def __str__(self):
        again = f"; refit to {self.refit[0]} chars: {self.refit[1]} tokens" if self.refit else ""
        return (f"context overflow: {self.n_prompt} tokens > {self.n_ctx}-token window"
                f"{again}")


class PolicyUnavailable(Exception):
    """The routing mode names a balancer policy id that backends.toml cannot derive.

    Reachable from a LEGAL config: suppresses_reasoning = false on the only engine
    (README invites it when a runtime ignores reasoning_effort) emits no "*-fast" id
    at all, while read_mode() still returns local-first and _chat would send
    'balanced-fast'. That reached the balancer as a raw 400 `unknown model` on every
    digest/search/draft/run_and_digest/commit_message/clew_digest call. Refusing is
    correct — falling back to a smart policy would turn "fast" into "slow" silently,
    which NFR-4 forbids — so what this fixes is the DIAGNOSIS, not the refusal.

    `fix` is the advice _err_text gives: backends.toml for the routing mode (d665c05's text),
    IgorLM Settings for a saved model selection (feature_lmstudio_multi_engine Task 3.1)."""

    def __init__(self, msg, fix="fix backends.toml"):
        super().__init__(msg)
        self.fix = fix


SETTINGS_FIX = "enable a model in IgorLM Settings (igorlmctl settings)"


def _note(usage):
    n = (usage or {}).get("igorlm_note")
    return n + "\n" if n else ""


def _resolve_policy(model_key, base=None, model_id=None):
    """(policy, fallback_fast, reasoning_on) for one completion — the ONE place a
    'fast'/'smart' key becomes a balancer policy id, and the one PolicyUnavailable
    diagnosis. Read per call: the mode can be switched live. Once a model
    selection is saved (one stat, no parse while it is not), the key maps through
    backends.work_kind to `ordered` / `ordered-fast` instead (Task 3.1); until then this is
    d665c05's body, unchanged."""
    if model_id is not None:
        return model_id, None, False              # vision path names its own engine
    if backends.selection_source() == "saved":
        resolved = _saved_policy(backends.work_kind(model_key), base)
        if resolved is not None:
            return resolved
    mode, _mnote = routing_mode.read_mode()
    _call_facts(mode=mode)                        # D-4: the row records the mode it ran in
    pol = routing_mode.policies(mode)
    policy = pol.get(model_key, pol["fast"])
    fallback_fast = pol["fast"]                   # empty-answer retry stays in the mode
    reasoning_on = base is None and policy == pol["smart"]
    # The balancer derives its POLICIES from the same backends.toml we can read, so
    # an id that is not derivable here will 400 `unknown model` there. Say which
    # config line is responsible instead of surfacing the raw 400. No config at all
    # is left alone: the stack healer's _CONFIG_ERROR path already names that.
    try:
        derivable = backends.policies_for(backends.load())
    except backends.ConfigError:
        derivable = None
    if derivable is not None:
        if policy not in derivable:
            _short, fix = routing_mode.unavailable_reason(mode)
            raise PolicyUnavailable(
                f"routing mode {mode!r} needs balancer policy {policy!r}, which "
                f"your backends.toml does not derive — {fix}")
        if fallback_fast not in derivable:
            fallback_fast = None                  # nothing to retry an empty answer on
    return policy, fallback_fast, reasoning_on


_last_saved = {"eff": None}                       # the daemon's last good saved view (T-47)


def _saved_effective():
    """backends.effective() while a selection is saved. A backends.toml that fails to load
    keeps the daemon's last good result (H2-6: each process keeps its own); with none yet,
    the ConfigError propagates. The mode argument only spares a mode-file read when the file
    vanished between the caller's stat and this read (effective() then answers migrated)."""
    try:
        eff = backends.effective(mode=backends.MIGRATION_DEFAULT_MODE)
    except (backends.ConfigError, OSError):
        if _last_saved["eff"] is None:
            raise
        return _last_saved["eff"]
    if eff.source == "saved":
        _last_saved["eff"] = eff
    return eff


def _saved_policy(kind, base):
    """_resolve_policy in the saved view: `ordered` for smart work, `ordered-fast` for fast
    work, the row's mode recorded as ordered:<spread>. None when the selection vanished
    since the stat (the migrated body then answers). A selection that cannot serve `kind`
    (no enabled entry; no fast-capable one for fast work) raises PolicyUnavailable naming
    the models file BEFORE anything is posted, so the healer is never kicked for it."""
    try:
        eff = _saved_effective()
    except (backends.ConfigError, OSError) as e:
        raise PolicyUnavailable(f"your model selection names engines in backends.toml, which "
                                f"failed to load ({e})", fix="fix backends.toml") from e
    if eff.source != "saved":
        return None
    _call_facts(mode=f"ordered:{eff.selection['spread']}")
    policy = "ordered-fast" if kind == "fast" else "ordered"
    derivable = backends.policies_for(eff.engines, eff.routing_selection)
    if policy not in derivable:
        raise PolicyUnavailable(_selection_refusal(eff, policy), fix=SETTINGS_FIX)
    fallback = "ordered-fast" if "ordered-fast" in derivable else None
    return policy, fallback, base is None and policy == "ordered"


def _selection_refusal(eff, policy):
    """Why a saved selection cannot serve `policy`, naming the models file and its note."""
    what = ("enabled model that can serve fast work (none suppresses reasoning)"
            if policy == "ordered-fast" and eff.engines else "enabled model")
    note = f" ({eff.note})" if eff.note else ""
    return f"your model selection ({backends.models_path()}) has no {what}{note}"


def _chat_body(policy, messages, n_tokens, extra=None, tools=None):
    """The request body. Key order and content are exactly what _chat always sent, so
    existing callers' bytes are unchanged; `tools` is added only when given."""
    body = {"model": policy, "messages": messages, "max_tokens": n_tokens,
            "temperature": 0.2}
    if extra:
        body.update(extra)
    if tools is not None:
        body["tools"] = tools
    return body


def _post_json(url, data, timeout, headers=None):
    """POST JSON bytes through _OPENER and parse the JSON reply, all within `timeout`
    seconds of WALL-CLOCK time; past it the connection is cut and DeadlineExceeded raised.

    The old cap ran the request in `with ThreadPoolExecutor(...)`, whose exit waits for the
    worker: a 0.5 s result() timeout surfaced only after the 3 s task ended (measured on
    Python 3.12.3, 2026-10-12), and the request itself ran on after the caller gave up.

    The ONE place that sees both the balancer's response headers and the reply's usage for
    every chat completion, so it records which engine served it (_note_served), on success
    and from an HTTPError's headers alike. A reply the balancer served carries those facts
    under the non-wire key "igorlm_served", for _chat's FR-9 retry. `headers` are added to
    the request's own."""
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json",
                                                          **(headers or {})},
                                 method="POST")
    req.deadline = watch = _SocketDeadline(timeout)
    try:
        with _OPENER.open(req, timeout=timeout) as r:
            reply = json.load(r)
            served = _served_facts(getattr(r, "headers", None), reply)
    except (OSError, ValueError, http.client.HTTPException) as e:
        if isinstance(e, urllib.error.HTTPError):
            _note_served(_served_facts(e.headers, None))     # a failure row names it too
        if watch.expired:
            raise DeadlineExceeded(timeout) from e
        typed = _engine_error(e)                 # the engine's overflow 400 (FR-1)
        if typed is not e:
            raise typed from e
        raise
    finally:
        watch.cancel()
    _note_served(served)
    if served and isinstance(reply, dict):
        reply["igorlm_served"] = served
    return reply


def _post_chat(body, base=None, timeout=None):
    """POST one body to {base or BALANCER}/chat/completions and return the parsed reply.
    `timeout` (default TOTAL_DEADLINE, read at call time) is a wall-clock cap per attempt
    (_post_json). Chat-stack self-healing, balancer path only (vision heals its own): heal
    once, retry once, else fail loud. A heal that failed for a reason worth reading (LM
    Studio could not be started, or the GPU is held) raises StackDown naming it (FR-A9),
    instead of the bare network error the call first hit.

    Every post to the balancer opts in to its refittable overflow refusal (REFIT_HEADER,
    feature_lmstudio_multi_engine D6): a saved-view request no available model can hold gets
    the engine's overflow shape, which _engine_error and _chat_fitted's refit already handle.
    A post to an explicit `base` (vision) never does."""
    if timeout is None:
        timeout = TOTAL_DEADLINE
    url = f"{base or BALANCER}/chat/completions"
    data = json.dumps(body).encode()
    headers = None if base is not None else REFIT_HEADER
    try:
        return _post_json(url, data, timeout, headers)
    except Exception as e:
        if base is not None or not _is_stack_failure(e):
            raise
        _kick_stack_resolution()
        if not _wait_stack(300):
            failure = _heal_failure()
            if failure is None:
                raise
            raise failure from e
        return _post_json(url, data, timeout, headers)


REFIT_HEADER = {"X-IgorLM-Refit": "1"}         # never forwarded upstream by the balancer


def _heal_failure():
    """What a call whose heal failed raises instead of its bare network error, or None to
    re-raise that error unchanged. A saved selection with no autoload entry names the
    selected models instead of "no local chat model" (FR-9)."""
    if _autoload_engine() is None and backends.selection_source() == "saved":
        return _selection_heal_failure()
    if not _chat_model():
        # The stack never had a model to load in the first place — name the real cause (an
        # absent/invalid backends.toml) instead of letting the low-level network exception
        # surface alone.
        return RuntimeError(f"no local chat model configured — "
                            f"{_CONFIG_ERROR or 'see backends.toml'}")
    if _stack_state.get("cause"):
        return StackDown(f"local chat stack is down and self-healing failed: "
                         f"{_stack_state['detail']}")
    return None


def _selection_heal_failure():
    """_heal_failure for a saved selection that loads no model: what failed, and which
    models the calls could have gone to."""
    try:
        models = [e["model"] for e in _saved_effective().engines]
    except (backends.ConfigError, OSError):
        models = []
    selected = ", ".join(models) or "none enabled"
    detail = _stack_state.get("detail") or "no detail"
    if _stack_state.get("cause"):
        return StackDown(f"local chat stack is down and self-healing failed: {detail}; "
                         f"selected models: {selected}")
    return RuntimeError(f"none of the selected models answered ({selected}), and IgorLM "
                        f"loads none of them (no enabled model has autoload in Settings): "
                        f"{detail}")


def _time_left(t0, timeout):
    """Seconds left of a `timeout` that started at monotonic time t0, or None when there is
    no cap (timeout is None). Raises DeadlineExceeded(timeout) once none are left."""
    if timeout is None:
        return None
    left = timeout - (time.monotonic() - t0)
    if left <= 0:
        raise DeadlineExceeded(timeout)
    return left


def _chat(model_key, messages, max_tokens, base=None, model_id=None, extra=None,
          timeout=None):
    """One completion against the local stack, with a TOTAL deadline (urllib's
    timeout is per-socket-op, so a trickling endpoint could otherwise hang a call
    indefinitely). `timeout`, when given, caps the whole call — the empty-answer retry
    included — instead of each request getting TOTAL_DEADLINE. Returns (text, usage, ms,
    finish_reason); usage may carry an 'igorlm_note' that callers surface via _note().

    EMPTY-ANSWER DEFENCE (measured 2026-08-20): a 5-part question on the reasoning
    policy came back content='' with finish_reason=length — completion_tokens=2000,
    ALL 2000 of them reasoning_tokens, 6,102 chars of reasoning_content. The model
    spent the entire answer budget thinking; the same question on the no-reasoning
    policy answered 5/5. So: reasoning policies get max_tokens = answer +
    THINK_BUDGET, an empty answer is retried ONCE with reasoning suppressed, and
    only then do we fail — loud, with diagnostics, never a bare 'empty'."""
    policy, fallback_fast, reasoning_on = _resolve_policy(model_key, base, model_id)
    t0 = time.monotonic()

    def _call(model, n_tokens):
        try:
            return _post_chat(_chat_body(model, messages, n_tokens, extra), base,
                              _time_left(t0, timeout))
        except ContextOverflow as e:
            e.max_tokens = n_tokens                 # the refit reserves what was sent (EC-05)
            raise

    d = _call(policy, max_tokens + THINK_BUDGET if reasoning_on else max_tokens)
    text, usage, finish, reasoning = _unpack_reply(d)
    if not text:
        diag = (f"finish={finish or '?'}, completion_tokens="
                f"{usage.get('completion_tokens', '?')}, reasoning_chars={reasoning}")
        model, n, note = _empty_retry_plan((policy, fallback_fast, reasoning_on), messages,
                                           max_tokens, (d.get("igorlm_served") or {},
                                                        reasoning, diag))
        text, usage, finish = _retry_once(_call, model, n, note)
        if not text:
            raise EmptyAnswer(f"{diag}; retry also empty")
    ms = int((time.monotonic() - t0) * 1000)
    _call_facts(finish_reason=finish, usage=usage)
    return text, usage, ms, finish


_THINK_RE = re.compile(r"\s*<think>.*?</think>", re.S)


def _strip_think(text):
    """Remove a LEADING <think>…</think> block; an unterminated leading <think> (the
    budget ran out mid-thought) leaves nothing, which the caller treats as an empty
    answer. A literal <think> later in an answer (e.g. one about this function) stays."""
    text = text or ""
    m = _THINK_RE.match(text)
    if m:
        text = text[m.end():]
    elif text.lstrip().startswith("<think>"):
        return ""
    return text.strip()


def _unpack_reply(d):
    """(text, usage, finish, reasoning_chars) from one _chat reply. Only `content` is the
    answer, with a leading think block stripped (FR-8: an engine whose reasoning was
    suppressed by a prefill must still never hand back a <think> block); `reasoning_content`
    is measured for the empty-answer diagnostic only, never returned."""
    choice = d["choices"][0]
    msg = choice["message"]
    text = _strip_think(msg.get("content") or "")
    reasoning = len(msg.get("reasoning_content") or msg.get("reasoning") or "")
    return text, (d.get("usage") or {}), choice.get("finish_reason", ""), reasoning


def _empty_retry_plan(resolved, messages, max_tokens, empty):
    """(model, max_tokens, note) of _chat's one empty-answer retry. `resolved` is
    _resolve_policy's (policy, fallback_fast, reasoning_on); `empty` is the empty reply's
    (served facts, reasoning chars, diagnosis)."""
    policy, fallback_fast, reasoning_on = resolved
    served, reasoning, diag = empty
    blocked = _fast_retry_refusal(messages) if reasoning_on and fallback_fast else ""
    if reasoning_on and fallback_fast and not blocked:
        # Budget burned thinking: answer without reasoning rather than not at all.
        return fallback_fast, max_tokens, (
            "⚠ answered WITHOUT reasoning — the reasoning model returned nothing "
            f"({diag}); retried on the no-reasoning policy")
    # Transient empties happen; retry once (FR-9: with room to think when needed). A smart
    # call too big for the fast models (T-44) takes this path too, and says why.
    n, note = _empty_retry(max_tokens, served, reasoning, diag)
    if blocked:
        note = f"{note}; {blocked}" if note else blocked
    return policy, n, note


def _fast_retry_refusal(messages):
    """Why the empty-answer retry of a smart call may not go to the fast policy, "" when it
    may (FR-18, T-44). Until a selection is saved this is d665c05's condition: always "", and
    nothing is sized. After a save, a smart call sized for a larger rank 0 that cannot
    suppress reasoning must not be re-sent to the fast scope, so that retry runs only when
    the prompt sent fits the published fast budget."""
    if backends.selection_source() != "saved":
        return ""
    sent, cap = _prompt_chars(messages), _max_input_chars("fast")
    if sent <= cap:
        return ""
    return (f"⚠ not retried without reasoning: the prompt ({sent:,} chars) is larger than the "
            f"fast models' window ({cap:,} chars), so the retry stayed on the same policy")


def _empty_retry(max_tokens, served, reasoning, diag):
    """(max_tokens, note) for the fast empty-answer retry (FR-9). `served` is the empty
    reply's served facts (_served_facts; {} without a balancer header), `reasoning` its
    reasoning chars. An engine that suppresses reasoning with an assistant prefill and
    reasoned anyway (the prefill stopped working, e.g. after a runtime update) gets
    max_tokens + THINK_BUDGET, so the retry can think and still answer, and the note that
    says so. Every other case, an older balancer's included, keeps today's retry: the same
    max_tokens, no note."""
    reasoned = reasoning or served.get("reasoning_tokens") or 0
    if served.get("suppression") != backends.PREFILL or reasoned <= 0:
        return max_tokens, ""
    return max_tokens + THINK_BUDGET, (
        f"⚠ engine {served.get('engine')} reasoned despite its assistant-prefill suppression "
        f"({diag}); retried with reasoning allowed")


def _retry_once(call, model, n_tokens, note):
    """_chat's one empty-answer retry: `call` is _chat's own _call, so the retry shares the
    call's deadline, and it sends `model` with `n_tokens`. Returns the retry's (text, usage,
    finish); `note` goes in usage["igorlm_note"] only when the retry answered and there is
    a note to give."""
    text, usage, finish, _ = _unpack_reply(call(model, n_tokens))
    if text and note:
        usage["igorlm_note"] = note
    return text, usage, finish


def _unpack_turn(d):
    """(turn, usage, finish) from a chat reply. turn = {content, tool_calls}: content
    with think stripped, tool_calls normalised to {id, name, arguments-string} with an
    id generated where the engine gave none. Reasoning is deliberately dropped — it
    must never be echoed back into the conversation."""
    choice = d["choices"][0]
    msg = choice.get("message") or {}
    calls = []
    for i, tc in enumerate(msg.get("tool_calls") or []):
        fn = tc.get("function") or {}
        args = fn.get("arguments")
        if not isinstance(args, str):
            args = json.dumps(args if args is not None else {})
        calls.append({"id": tc.get("id") or f"mx{os.urandom(6).hex()}{i}",
                      "name": fn.get("name") or "", "arguments": args})
    turn = {"content": _strip_think(msg.get("content") or ""), "tool_calls": calls}
    return turn, (d.get("usage") or {}), choice.get("finish_reason", "")


def _chat_turn(model_key, messages, max_tokens, tools=None, timeout=None):
    """ONE tool-aware completion: returns (turn, usage, ms, finish) with turn from
    _unpack_turn. Same policy resolution, body and transport as _chat (reasoning
    policies get THINK_BUDGET the same way), but NO empty-answer retry — in a tool loop
    an empty turn is the loop's decision. `timeout` caps the in-flight call."""
    policy, _fallback, reasoning_on = _resolve_policy(model_key)
    n = max_tokens + THINK_BUDGET if reasoning_on else max_tokens
    cap = TOTAL_DEADLINE if timeout is None else max(1, min(TOTAL_DEADLINE, int(timeout)))
    t0 = time.monotonic()
    d = _post_chat(_chat_body(policy, messages, n, None, tools), None, cap)
    turn, usage, finish = _unpack_turn(d)
    _call_facts(finish_reason=finish)
    return turn, usage, int((time.monotonic() - t0) * 1000), finish


# ---- fit: the engine's own count decides (bug_search_context_overflow) ------------------
# Each tool cuts its input to a char budget derived from CHARS_PER_TOKEN, and dense input
# overflows it: the engine then answers 400 with its counts before any prefill. Instead of a
# guessed ratio, the tools that can cut their input (search, digest, run_and_digest,
# clew_digest, draft) send through _chat_fitted, which on that 400 rebuilds the input ONCE at
# the budget the engine's own count implies (context_fit.refit_chars) and announces it. A call
# the engine accepts sends exactly the request it always sent. commit_message (a message
# from a cut diff would mislead), clew_explore (multi-turn history) and describe_image never
# refit: their overflow goes through _err as the same actionable error.
class _Attempt(NamedTuple):
    """One request _chat_fitted may send: its messages, how many of their chars the tool can
    cut (its fed window or gathered content), and the tool's own state for that window."""
    messages: list
    shrinkable: int
    state: object


def _prompt_chars(messages):
    """The chars of every message content sent: what the engine tokenized."""
    return sum(len(m["content"]) for m in messages if isinstance(m.get("content"), str))


def _chat_fitted(model, build, max_tokens, deadline=None):
    """_chat with ONE refit on the engine's overflow (FR-2). `build(budget)` returns the
    _Attempt for a shrinkable-input budget in chars; None asks for the tool's usual window, so
    the first request is byte-identical to the shipped one (NFR-2). Returns (reply, state,
    note): _chat's tuple, the accepted attempt's state, and the refit's header line ("" when
    the first attempt was accepted). The overflow's counts and the refit budget are noted
    for the row (FR-5). Raises the first ContextOverflow, filled in with what was measured,
    when no smaller request can fit or the refit was rejected too (FR-4). The refit shares
    the first attempt's TOTAL_DEADLINE (NFR-5, EC-13). `deadline` (seconds), when given, caps
    the whole call instead, queueing, refit and retry included (locate's budget,
    feature_igorlm_share_boost FR-4); None sends exactly the shipped request."""
    t0 = time.monotonic()
    first = build(None)
    capped = {} if deadline is None else {"timeout": deadline}
    try:
        return _chat(model, first.messages, max_tokens, **capped), first.state, ""
    except ContextOverflow as e:
        rejected = e
    sent = _prompt_chars(first.messages)
    rejected.prompt_chars = sent
    _call_facts(overflow_tokens=rejected.n_prompt, overflow_ctx=rejected.n_ctx)
    fit = (sent, sent - first.shrinkable, first.shrinkable, rejected.n_prompt, rejected.n_ctx,
           rejected.max_tokens or max_tokens, BUDGET_MARGIN_TOKENS)
    budget = context_fit.refit_chars(*fit)
    if budget is None:
        rejected.why = context_fit.no_refit_reason(*fit)
        raise rejected
    _call_facts(refit_chars=budget)
    second = build(budget)
    try:
        reply = _chat(model, second.messages, max_tokens,
                      timeout=_time_left(t0, deadline or TOTAL_DEADLINE))
    except ContextOverflow as again:
        rejected.refit = (budget, again.n_prompt)
        raise rejected from again
    note = context_fit.refit_note(rejected.n_prompt, rejected.n_ctx, sent, second.shrinkable,
                                  first.shrinkable)
    return reply, second.state, note


# ---- raw-output retention -----------------------------------------------------------
# run_and_digest, search and clew_digest each keep the FULL raw output on disk and return
# its path — deliberate audit trails, the only way to check a distilled answer against
# its source, so they must keep being written. Nothing ever removed them: measured on
# this machine's live install 2026-09-02, 463 files / 23 MB had accumulated in
# ~/.local/state/igorlm — the directory uninstall preserves on purpose and README
# describes to users as "the savings ledger and routing-mode state".
#
# Bounded retention instead: reap on every write, keeping the recent ones. Only the three
# temp prefixes are ever candidates, so ledger.jsonl, `mode`, the vision pidfile and the
# vision log can never be reaped by construction, not merely by intention.
RAW_PREFIXES = ("run-", "search-", "clew-")
RAW_KEEP_SECONDS = int(os.environ.get("IGORLM_RAW_KEEP_SECONDS", 7 * 86400))
RAW_KEEP_FILES = int(os.environ.get("IGORLM_RAW_KEEP_FILES", "200"))
# Bytes too (bug_search_context_overflow FR-9/FR-10): one search on 2026-10-14 wrote 617 MB in 4 s,
# and the count bound alone let 201 files hold 722 MB. search stops its engine at RAW_MAX_BYTES
# (by default the hits parse's own cap, search_hits.PARSE_BYTES; IGORLM_SEARCH_PARSE_BYTES
# tunes the parse alone), and retention keeps the newest raw files whose total fits
# RAW_KEEP_BYTES. The shared daemon runs calls side by side, so the byte rule never removes a
# file written in the last RAW_BYTES_GRACE_SECONDS: another call may still be writing it or
# refitting from it, and a whole call (the model's TOTAL_DEADLINE) fits inside that grace.
RAW_MAX_BYTES = int(os.environ.get("IGORLM_RAW_MAX_BYTES", _search_hits.PARSE_BYTES))
RAW_KEEP_BYTES = int(os.environ.get("IGORLM_RAW_KEEP_BYTES", 256 * 1024 * 1024))
RAW_BYTES_GRACE_SECONDS = int(os.environ.get("IGORLM_RAW_BYTES_GRACE_SECONDS",
                                             TOTAL_DEADLINE + 60))
VISION_LOG_MAX_BYTES = int(os.environ.get("IGORLM_VISION_LOG_MAX", 4 * 1024 * 1024))


def _unlink_quiet(path):
    try:
        os.unlink(path)
    except OSError:
        pass


def _kept_by_byte_budget(entries, now):
    """How many of `entries` ((mtime, size, path), newest first) the byte rule keeps: all of
    them before the first file that is both past RAW_KEEP_BYTES, counting every newer file
    (those in their grace too), and older than RAW_BYTES_GRACE_SECONDS. Newest first, the
    files in their grace come before all the others, so the byte rule only ever cuts the
    list at one point, as the count rule does."""
    grace = now - RAW_BYTES_GRACE_SECONDS
    kept_bytes, over = 0, False
    for i, (mtime, size, _path) in enumerate(entries):
        kept_bytes += size
        over = over or kept_bytes > RAW_KEEP_BYTES   # past the budget: every older file goes
        if over and mtime < grace:
            return i
    return len(entries)


def _reap_raw_outputs():
    """Keep the newest raw-output files: at most RAW_KEEP_FILES, none older than
    RAW_KEEP_SECONDS, and a total of at most RAW_KEEP_BYTES — once the newest files fill the
    byte budget, every older one goes. The byte rule spares a file written in the last
    RAW_BYTES_GRACE_SECONDS (a concurrent call may be using it) while still counting it, so
    the total can exceed the budget only by such recent files, until their grace ends.

    NEVER raises: this is housekeeping on the way to an answer, and the same rule the
    ledger follows applies — bookkeeping must not destroy a call. A path just handed to a
    caller stays readable for at least the grace; after that it stays while it is among the
    newest RAW_KEEP_FILES, within RAW_KEEP_SECONDS and inside the byte budget."""
    try:
        entries = []
        with os.scandir(LEDGER_DIR) as it:
            for e in it:
                if not e.name.startswith(RAW_PREFIXES):
                    continue
                try:
                    if not e.is_file(follow_symlinks=False):
                        continue
                    st = e.stat()
                    entries.append((st.st_mtime, st.st_size, e.path))
                except OSError:
                    continue
    except OSError:
        return
    now = time.time()
    cutoff = now - RAW_KEEP_SECONDS
    entries.sort(reverse=True)                       # newest first
    keep = min(RAW_KEEP_FILES, _kept_by_byte_budget(entries, now))
    for i, (mtime, _size, path) in enumerate(entries):
        if i < keep and mtime >= cutoff:
            continue
        _unlink_quiet(path)


def _new_raw_file(prefix, suffix):
    """(fd, path) for a raw-output file, reaping the old ones first."""
    os.makedirs(LEDGER_DIR, exist_ok=True)
    _reap_raw_outputs()
    return tempfile.mkstemp(prefix=prefix, suffix=suffix, dir=LEDGER_DIR)


def _ledger_entry(tool, source_bytes, usage, returned_chars, ms, note, avoided, ok, kind,
                  detail):
    """One ledger row's base fields (the schema every reader knows). `kind` is kept on a
    failure, and on a success only when given (an `early_return` row)."""
    entry = {
        "ts": time.time(),
        "tool": tool,
        "source_bytes": source_bytes,
        "prompt_tokens": usage.get("prompt_tokens", 0),
        "completion_tokens": usage.get("completion_tokens", 0),
        "returned_chars": returned_chars,
        # SIGNED: a call that returns more than it read counts against the total.
        "est_claude_tokens_avoided": (avoided if avoided is not None
                                      else source_bytes // 4 - returned_chars // 4),
        "ms": ms,
        "note": note,
        "ok": ok,
    }
    if not ok or kind:
        entry["kind"] = kind
    if not ok:
        entry["detail"] = detail[:300]
    return entry


def _append_row(entry):
    """Append one row to the ledger. NEVER raises — bookkeeping failure must not destroy
    an already-computed answer (confirmed failure mode in review)."""
    try:
        os.makedirs(LEDGER_DIR, exist_ok=True)
        with open(LEDGER, "a") as f:
            f.write(json.dumps(entry) + "\n")
    except OSError as e:
        print(f"igorlm: ledger write failed ({e}); answer preserved", file=sys.stderr)


def _ledger(tool, source_bytes, usage, returned_chars, ms, note="", avoided=None,
            ok=True, kind="", detail=""):
    """Record a ledger entry. NEVER raises — bookkeeping failure must not destroy
    an already-computed answer (confirmed failure mode in review).

    ok=False marks a FAILED call. Failure rows exist so "IgorLM keeps breaking"
    is answerable from the ledger; readers must exclude them from savings totals
    (see savings_report). Rows written before 2026-08-31 have no "ok" key and are
    treated as successes.

    Inside a tool call (_tracked) the row goes to that call, which writes it ONCE when
    the tool returns, with its call_id and request/outcome fields; a second row from the
    same call is dropped. Outside one (scripts, tests) it is written at once."""
    entry = _ledger_entry(tool, source_bytes, usage, returned_chars, ms, note, avoided, ok,
                          kind, detail)
    call = _current_call.get()
    if call is None:
        _append_row(entry)
    else:
        call.stage(entry)


def _ledger_fail(tool, kind, detail, ms=0, note=""):
    """Record a FAILED call. Savings fields are zeroed: a call that failed kept
    nothing out of context."""
    _ledger(tool, 0, {}, 0, ms, note, avoided=0, ok=False, kind=kind, detail=detail)


def _err(e, tool=None, ms=0, note=""):
    """Format a loud error for the caller, and — when the call site names its
    tool — record the failure in the ledger. Call sites that pass no tool record
    nothing, so wiring one up can never double-count. A raw HTTPError is classified first
    (an engine overflow becomes ContextOverflow, FR-1), and inside a tracked call a row
    given no `ms` records the call's elapsed time (FR-11)."""
    e = _engine_error(e)
    msg = _err_text(e)
    if tool:
        call = _current_call.get()
        if not ms and call is not None:
            ms = call.ms()
        if (isinstance(e, ContextOverflow) and call is not None
                and "overflow_tokens" not in call.facts):    # _chat_fitted noted the first
            _call_facts(overflow_tokens=e.n_prompt, overflow_ctx=e.n_ctx)
        _ledger_fail(tool, type(e).__name__, _err_detail(e, msg), ms, note)
    return msg


def _err_detail(e, msg):
    """A failure row's cause (FR-5): an HTTP error's own engine body, not urllib's
    `HTTP Error 400: Bad Request`, which cannot tell an overflow from any other 400."""
    if isinstance(e, ContextOverflow):
        return f"{e} | {e.body[:200]}"
    if isinstance(e, urllib.error.HTTPError):
        body = _http_detail(e)
        return f"HTTP {e.code}: {body[:200]}" if body else str(e)
    return str(e) or msg


def _http_detail(e):
    """An HTTPError's body, read ONCE and kept on the exception: classifying it
    (_engine_error), the vision load check and the answer text all read the same body, and
    a second read() of the response returns nothing."""
    body = getattr(e, "igorlm_body", None)
    if body is None:
        try:
            body = e.read().decode(errors="replace")
        except (OSError, ValueError, AttributeError, http.client.HTTPException):
            body = ""
        with contextlib.suppress(AttributeError):
            e.igorlm_body = body
    return body


def _engine_error(e):
    """`e` as the caller should see it: an HTTP 400 whose body carries the engine's
    context-overflow counts becomes a ContextOverflow (FR-1, read through the LM Studio
    wrapper and the balancer's relay); anything else, an overflow-shaped 400 without
    counts included (EC-01, never retried blindly), is returned unchanged."""
    if not isinstance(e, urllib.error.HTTPError) or e.code != 400:
        return e
    counts = context_fit.parse_overflow(_http_detail(e))
    return ContextOverflow(*counts, body=_http_detail(e)) if counts else e


def _err_text(e):
    if isinstance(e, PolicyUnavailable):
        return f"IGORLM ERROR: {e} — {e.fix}, or do the work yourself instead."
    if isinstance(e, EmptyAnswer):
        return (f"IGORLM ERROR: empty answer from local model ({e}) — do the work "
                "yourself instead.")
    if isinstance(e, ContextOverflow):
        return context_fit.overflow_error(
            e.n_prompt, e.n_ctx, context_fit.chars_per_token(e.prompt_chars, e.n_prompt),
            e.refit, e.why)
    if isinstance(e, urllib.error.HTTPError):
        detail = _http_detail(e)[:300]
        return f"IGORLM ERROR: local stack HTTP {e.code}: {detail} — do the work yourself instead."
    if isinstance(e, (DeadlineExceeded, BenchSessionActive)):   # their own sentence
        return f"IGORLM ERROR: {e} — do the work yourself instead."
    if isinstance(e, concurrent.futures.TimeoutError):
        return (f"IGORLM ERROR: local call exceeded the {TOTAL_DEADLINE}s deadline "
                "— do the work yourself instead.")
    return f"IGORLM ERROR: {type(e).__name__}: {e} — do the work yourself instead."


def _cap_list(items, n=8, unit="entries"):
    if len(items) <= n:
        return "; ".join(items)
    return "; ".join(items[:n]) + f"; +{len(items)-n} more {unit}"


# ---- one ledger row per call, and the [ms:<call_id>] footer --------------------------
# Until 2026-10-12 (feature_igorlm_effectiveness Phase 5) each of ~25 return paths
# decided for itself whether to write a ledger row: 108 early-return errors in the
# 2026-10-09 investigation wrote none, and calls were joined to rows by timestamp
# (94.4%). Now every tool runs inside _tracked, the ONE site of that invariant. It gives
# the call a call_id, keeps the row the body records through _ledger (or writes an
# `early_return` row when the body recorded none), adds the request and outcome fields
# (FR-20), and ends the answer with answer_signals.format_footer(call_id). The analyzer
# parses that footer back out of the Claude transcript and joins the row by call_id.
# The context variable keeps concurrent calls apart: each sync tool runs on its own worker
# thread (the SDK's pool, through heartbeat's adapter), and _tracked sets the variable inside
# it.
LEDGER_ROW_MAX_BYTES = 2048
ROW_PATHS = 10                  # paths kept per row; n_paths counts them all
ROW_PATH_CHARS = 160            # a longer path keeps its tail (answer_signals.clip_path)
ROW_MODEL_CHARS = 40
# D4's scope keys, and the question's stand-ins (draft: instruction; commit_message: hint).
_PATH_ARGS = ("paths", "context_paths", "path", "target", "repo_path")
_QUESTION_ARGS = ("question", "instruction", "hint")
_ANSWER_TOKEN_ARGS = ("max_answer_tokens", "max_tokens")
# Facts a body may note (_call_facts): the ones copied into the row as FR-20 fields, and
# `usage`, the local model's token counts, which an early_return row records (a draft that
# came back empty still spent them). The evidence facts (feature_evidence_pack) are the
# call's A/B arm, the chars the block added, its citation counts, and why it failed if it did.
# search's listing facts (feature_search_output) are its hit and file counts, the chars its
# hits block added, its verified and unverified citations, and `claim_cap`, the counterfactual
# chars per pattern its credit used: the analyzer dates the A4 series break from it.
_ROW_FACTS = ("raw_path", "nlines", "finish_reason", "files_matched", "unmatched",
              "evidence_arm", "evidence_chars", "ev_cited", "ev_ok", "ev_unverified",
              "ev_capped", "evidence_error", "hits_total", "hit_files", "block_chars",
              "hits_cited", "hits_unverified", "claim_cap",
              # bug_search_context_overflow: the engine's overflow counts, the refit budget
              # (FR-5), and a hit count the parse cap cut short (FR-8)
              "overflow_tokens", "overflow_ctx", "refit_chars", "hits_partial",
              # feature_fast_overflow_remote (FR-6): the balancer backend(s) that served the
              # call's completions, and the reasoning tokens they reported (_note_served)
              "engine", "reasoning_tokens",
              # feature_igorlm_share_boost (FR-21, D-8): how clew_digest resolved a name
              # it was not given exactly (search | qualified | per_word), and how many
              # names its co-dossier requests beside the subject carried (counted when the
              # request found something)
              "resolved_via", "co_dossiers",
              # feature_performance_report (D-4): the routing mode the call was resolved in
              # (_resolve_policy), so the report says "overflow" only where it is true
              "mode",
              # feature_offset_gaps_round2 (FR-1.6): how locate narrowed its input (off |
              # hit | none | retry), the narrowed and the whole-file feed's chars, the
              # windows fed, the chars its excerpt added and the lines it showed
              "narrow", "narrow_chars", "full_chars", "windows", "excerpt_chars", "excerpted",
              # feature_offset_gaps_round2 (FR-3.4): files a clew answer cites that only
              # Claude's own question named (answered with a note, not withheld)
              "ungrounded_in_question",
              # feature_offset_gaps_phase5 (FR-6): the capacity footer's A/B arm (on | holdout
              # | off), whether the note was shown, and the engine counts the balancer
              # reported (capacity.decide; _finish_call notes them before the row is built)
              "footer_arm", "footer_shown", "footer_idle", "footer_total", "footer_waiting",
              # feature_lmstudio_multi_engine (FR-17): the highest X-Balancer-Rank among the
              # call's completions (_note_served); absent from an older balancer
              "rank")
_CALL_FACTS = _ROW_FACTS + ("usage",)
# How _fit_row shrinks an oversized row, in order: (key, keep). "half" halves a list (of a
# pair of keys, the longer one, so neither empties while the other is whole), an int cuts a
# string to that many chars, None drops the value. Long free text goes first (draft's note
# is its unbounded out_path), the useful lists after it, the failure's cause last. Identity,
# counts (n_paths, n_cited), ok and call_id are never touched. The caller's token cap and
# the parsed hit count are bounded by _sane_int; every other int is a length or size the
# server measured, or the backend's token counts, so a fully trimmed row is about 1 KB.
_ROW_TRIMS = (("note", 80), ("detail", 80), (("cited", "paths"), "half"),
              ("raw_path", None), ("model", None), ("finish_reason", None), ("note", 0),
              ("detail", 0), ("kind", 40))
ROW_INT_MAX = 2 ** 31
_current_call = contextvars.ContextVar("igorlm_call", default=None)


class _Call:
    """One tracked tool invocation: its call_id, its arguments, the ledger row its body
    recorded (at most one) and the facts its body noted for that row."""

    def __init__(self, tool, params, early_row):
        self.call_id = os.urandom(6).hex()
        self.tool, self.params, self.early_row = tool, params, early_row
        self.t0 = time.monotonic()
        self.row, self.facts = None, {}

    def ms(self):
        return int((time.monotonic() - self.t0) * 1000)

    def stage(self, entry):
        """Keep the body's row for the wrapper to write; a second one is dropped, loudly."""
        if self.row is None:
            self.row = entry
        else:
            print(f"igorlm: {self.tool} call {self.call_id} recorded a second ledger row "
                  f"(kind={entry.get('kind')!r}); kept the first", file=sys.stderr)


def _call_facts(**facts):
    """Note facts only the tool body knows (_CALL_FACTS: raw_path, nlines, finish_reason,
    files_matched, unmatched, usage) for the current call's ledger row. Outside a tracked
    call: nothing. An unknown key raises, so a new fact cannot be dropped in silence."""
    unknown = set(facts) - set(_CALL_FACTS)
    if unknown:
        raise ValueError(f"unknown call fact(s) {sorted(unknown)}; known: {_CALL_FACTS}")
    call = _current_call.get()
    if call is not None:
        call.facts.update(facts)


ROW_ENGINE_CHARS = 20           # one served engine's name in the row
ROW_ENGINES = 4                 # distinct engines one row names (the balancer has two)


def _served_facts(headers, reply):
    """What the balancer says about one completion it served (feature_fast_overflow_remote):
    `engine` (X-Balancer-Backend), `suppression` (X-Balancer-Suppression: assistant-prefill,
    reasoning-effort or none; None from a balancer older than that header, EC-12) and
    `reasoning_tokens` (usage.completion_tokens_details.reasoning_tokens, where IT-03 found
    LM Studio reports it for local and LM Link engines alike; None for an error reply). {}
    without X-Balancer-Backend: the vision path talks to LM Studio directly (EC-11). `rank`
    (X-Balancer-Rank, FR-17: the served entry's place in its policy's order) is present only
    when the balancer sent a valid one."""
    engine = headers.get("X-Balancer-Backend") if headers is not None else None
    if not engine:
        return {}
    usage = reply.get("usage") if isinstance(reply, dict) else None
    details = usage.get("completion_tokens_details") if isinstance(usage, dict) else None
    tokens = _sane_int(details.get("reasoning_tokens")) if isinstance(details, dict) else None
    facts = {"engine": engine[:ROW_ENGINE_CHARS],
             "suppression": headers.get("X-Balancer-Suppression") or None,
             "reasoning_tokens": tokens}
    rank = str(headers.get("X-Balancer-Rank") or "").strip()
    if rank.isascii() and rank.isdigit() and _sane_int(int(rank)) is not None:
        facts["rank"] = int(rank)
    return facts


def _note_served(served):
    """Add one completion's served facts to the current call's row (FR-6). A call may make
    several completions (the empty-answer retry, a refit, clew_explore's turns), so unlike
    _call_facts these ACCUMULATE: `engine` names each backend once, in first-served order,
    joined by '+' ("local", "remote+local"); `reasoning_tokens` sums the counts reported.
    The row stays bounded: each name is clipped to ROW_ENGINE_CHARS and at most ROW_ENGINES
    are kept. `rank` keeps the highest one served (FR-17). Outside a tracked call, or given no
    facts: nothing."""
    call = _current_call.get()
    if call is None or not served:
        return
    call.facts["engine"] = _engines_with(call.facts.get("engine"), served["engine"])
    if served.get("rank") is not None:
        call.facts["rank"] = max(call.facts.get("rank", 0), served["rank"])
    if served.get("reasoning_tokens") is not None:
        call.facts["reasoning_tokens"] = (call.facts.get("reasoning_tokens") or 0) \
            + served["reasoning_tokens"]


def _engines_with(joined, engine):
    """`joined` (a row's '+'-joined engine names, or None) with `engine` added, as
    _note_served keeps them: each name once, in first-served order, clipped to
    ROW_ENGINE_CHARS, and at most ROW_ENGINES of them."""
    name = str(engine)[:ROW_ENGINE_CHARS]
    names = [n for n in (joined or "").split("+") if n]
    if name not in names and len(names) < ROW_ENGINES:
        names.append(name)
    return "+".join(names)


def _arg_paths(params):
    paths = []
    for key in _PATH_ARGS:
        value = params.get(key)
        if isinstance(value, str) and value:
            paths.append(value)
        elif isinstance(value, (list, tuple)):
            paths.extend(p for p in value if isinstance(p, str))
    return paths


def _first_arg(params, keys, kind):
    """The first of `keys` whose argument is a non-empty `kind`, else None."""
    return next((params[k] for k in keys
                 if isinstance(params.get(k), kind) and params[k] != ""), None)


def _sane_int(value):
    """`value` when it is an int in [0, ROW_INT_MAX), else None: no trim shortens an int."""
    return value if isinstance(value, int) and 0 <= value < ROW_INT_MAX else None


def _request_fields(params):
    """FR-20 request fields, from the call's own arguments."""
    paths = _arg_paths(params)
    question = _first_arg(params, _QUESTION_ARGS, str) or ""
    tokens = _first_arg(params, _ANSWER_TOKEN_ARGS, int)
    model = params.get("model")
    fields = {"paths": [answer_signals.clip_path(p, ROW_PATH_CHARS) for p in paths[:ROW_PATHS]],
              "n_paths": len(paths), "question_chars": len(question),
              "question_sha1": (hashlib.sha1(question.encode(errors="replace")).hexdigest()
                                if question else None),
              "model": model[:ROW_MODEL_CHARS] if isinstance(model, str) else None,
              "max_answer_tokens": _sane_int(tokens)}
    if isinstance(params.get("excerpt"), bool):     # locate's (feature_offset_gaps_round2)
        fields["excerpt"] = params["excerpt"]
    return fields


def _outcome_fields(text, facts, kind=None):
    """FR-20 outcome fields, read from the answer by answer_signals, the analyzer's own
    reader. A fact the body noted is used where the answer does not say it (a search that
    failed at the LLM still had its raw-hits file and line count). The answer is read
    without its fenced blocks (the evidence block, search's hits block): that is source the
    server quoted, not what the answer says. A pass-through (`kind` PASSTHROUGH_KIND) has no
    answer: its text is the command's own output, so nothing is read from it (no flags,
    citations, fence or line count, whatever the command printed); the call's facts remain."""
    text = "" if kind == PASSTHROUGH_KIND else answer_signals.answer_body(text)
    raw = facts.get("raw_path") or next(iter(answer_signals.raw_paths(text)), None)
    nlines = facts.get("nlines")
    cited = answer_signals.citations(text)
    out = {"flags": answer_signals.flags(text), "cited": cited, "n_cited": len(cited),
           "answer_has_code": "```" in text,
           "raw_path": answer_signals.clip_path(raw, ROW_PATH_CHARS) if raw else None,
           "nlines": _sane_int(nlines if nlines is not None else answer_signals.nlines(text)),
           "finish_reason": facts.get("finish_reason")}
    out.update((k, facts[k]) for k in _ROW_FACTS if k in facts and k not in out)
    return out


def _trim_once(row):
    """Apply the first _ROW_TRIMS step that still shrinks the row; False when none does."""
    for key, keep in _ROW_TRIMS:
        if isinstance(key, tuple):                      # the longer list of the pair
            key = max(key, key=lambda k: len(json.dumps(row.get(k) or [])))
        value = row.get(key)
        if not value:
            continue
        if keep == "half":
            row[key] = value[:len(value) // 2]
        elif keep is None:
            row[key] = None
        elif len(value) > keep:
            row[key] = value[:keep]
        else:
            continue
        return True
    return False


def _fit_row(row):
    """Trim a row's optional parts (_ROW_TRIMS) until its JSON, as written, is at most
    LEDGER_ROW_MAX_BYTES (FR-20); a trimmed row says so with `trimmed: true`."""
    while len(json.dumps(row)) > LEDGER_ROW_MAX_BYTES and _trim_once(row):
        row["trimmed"] = True
    return row


def _early_row(call, result):
    """The row of a call whose body recorded none (FR-19): an early return, ok unless it is
    an IGORLM ERROR. Nothing was read. A success's answer cost Claude its size (negative
    avoided); a failure saved nothing (0, as every _ledger_fail row). Local tokens the call
    spent before returning (`usage`, noted by _chat) are kept."""
    ok = not result.startswith(answer_signals.ERROR_MARK)
    return _ledger_entry(call.tool, 0, call.facts.get("usage") or {}, len(result), call.ms(),
                         "", None if ok else 0, ok, "early_return", "" if ok else result)


def _grant_targets(params):
    """What a failed call unblocks for the view gates (feature_igorlm_share_boost FR-7):
    its absolute `paths` (a glob's static directory), or the repo root of a clew `target`.
    A relative path names nothing this daemon can resolve, so it grants nothing."""
    paths = params.get("paths") if isinstance(params.get("paths"), list) else []
    out = [gate_journal.grant_root(p) for p in paths
           if isinstance(p, str) and hostpaths.absolute(os.path.expanduser(p))]
    target = params.get("target")
    if isinstance(target, str) and hostpaths.absolute(os.path.expanduser(target)):
        out.append(_repo_root(target))
    return out


def _grant_roots(call, result):
    """What a finished call unblocks for the gates: the targets of an IGORLM ERROR (FR-7),
    else the repo root of a clew answer flagged NOT_FOUND (B.3; feature_offset_gaps_round2
    FR-3.3b), so the Read or dossier the caller falls back to is not denied."""
    if result.startswith(answer_signals.ERROR_MARK):
        return _grant_targets(call.params)
    root = _clew_grant_root(call.tool, call.params, result)
    return [root] if root else []


def _journal_grants(roots):
    """A `grant` per root (best effort; nothing to write is no write)."""
    gate_journal.write_quietly([gate_journal.record(gate_journal.GRANT, p) for p in roots],
                               LEDGER_DIR)


def _journal_cites(spans):
    """A `cite` per verified (path, first, last), so the view gates let the cited Read
    through (best effort; written before the tool returns)."""
    gate_journal.write_quietly([gate_journal.record(gate_journal.CITE, p, a, b)
                                for p, a, b in spans], LEDGER_DIR)


def _footer_note():
    """(note or None, row fields): the capacity footer's decision for a call that writes a ledger
    row (capacity.decide: the mode, the balancer's counts, the A/B arm). NEVER raises: any
    failure is the plain tag and no fields; so is a process that does not serve
    (_FOOTER_ENABLED)."""
    if not _FOOTER_ENABLED:
        return None, {}
    try:
        mode = capacity.footer_mode(LEDGER_DIR)
        return capacity.decide(mode, None if mode == "off" else _capacity_now(), LEDGER_DIR)
    except Exception as e:
        print(f"igorlm: capacity footer failed ({type(e).__name__}: {e}); plain tag",
              file=sys.stderr)
        return None, {}


def _footer_line(call_id, note):
    """The answer's last line: the footer with the capacity note, or the plain one."""
    try:
        return answer_signals.format_footer(call_id, note)
    except ValueError:                           # a note the grammar refuses is no note
        return answer_signals.format_footer(call_id)


def _finish_call(call, result):
    """Write the call's one ledger row, then return the answer with the footer as its last
    line (the capacity note on it when capacity.decide says so; a report tool, which writes no
    row, has the plain tag); an IGORLM ERROR, or a clew answer flagged NOT_FOUND, also writes
    the call's journal grants (_grant_roots). NEVER raises: bookkeeping must not destroy a
    computed answer."""
    note = None
    try:
        row = call.row
        if row is None and call.early_row:
            row = _early_row(call, result)
        if row is not None:
            note, fields = _footer_note()
            call.facts.update(fields)
            row["call_id"] = call.call_id
            row.update(_request_fields(call.params))
            row.update(_outcome_fields(result, call.facts, row.get("kind")))
            _append_row(_fit_row(row))
        _journal_grants(_grant_roots(call, result))
    except Exception as e:                       # bookkeeping: the answer must survive
        print(f"igorlm: ledger row for {call.tool} failed ({type(e).__name__}: {e}); "
              "answer preserved", file=sys.stderr)
    return f"{result}\n{_footer_line(call.call_id, note)}"


def _bound_args(signature, args, kwargs):
    """The call's arguments by name, defaults included."""
    try:
        bound = signature.bind(*args, **kwargs)
    except TypeError:
        return dict(kwargs)
    bound.apply_defaults()
    return dict(bound.arguments)


def _tracked(fn=None, *, early_row=True):
    """Run a tool as ONE tracked call (FR-19). Goes UNDER @_tool(): functools.wraps keeps
    the name, docstring and signature the tool's schema is derived from (RT-04).

    An exception escaping the body becomes an IGORLM ERROR answer with a failure row (FAIL
    LOUD, contract 5); before, it reached the client as a bare MCP error and wrote no row.
    early_row=False is for the report tools (doctor, savings_report, cost_report), which are
    not IgorLM calls (D2): their answers carry the footer, but an answer alone adds no
    row, so the savings and cost figures never count the reports themselves.

    While a bench session holds this machine's LM Studio (feature_igorlm_bench FR-C15,
    OD-C3) every IgorLM call fails loud before its body runs, so nothing reaches the balancer;
    the report tools still answer (doctor names the session, FR-C16)."""
    if fn is None:
        return functools.partial(_tracked, early_row=early_row)
    if inspect.iscoroutinefunction(fn):
        raise TypeError(f"_tracked wraps sync tools only; {fn.__name__} is async")
    signature = inspect.signature(fn)

    @functools.wraps(fn)
    def tracked(*args, **kwargs):
        call = _Call(fn.__name__, _bound_args(signature, args, kwargs), early_row)
        token = _current_call.set(call)
        try:
            if early_row:
                _bench_gate()                    # FR-C15: before any work
            result = fn(*args, **kwargs)
        except Exception as e:                   # FAIL LOUD: an answer, and its row
            result = _err(e, tool=call.tool, ms=call.ms())
        finally:
            _current_call.reset(token)
        return _finish_call(call, result)

    tracked.__igorlm_tracked__ = True
    return tracked


def _heartbeat_horizon(kwargs):
    """Seconds a call may heartbeat (feature_igorlm_share_boost D-12): the chat deadline,
    plus run_and_digest's own script timeout. A call stuck past it stops heartbeating, so
    Claude Code's idle timeout can still end it."""
    extra = kwargs.get("timeout_s")
    ok = isinstance(extra, int) and not isinstance(extra, bool) and extra > 0
    return TOTAL_DEADLINE + (extra if ok else 0)


def _tool(srv=None, interval=None):
    """Register a sync tool through heartbeat's async adapter (FR-22), on `srv` (default: the
    daemon's server). The name and schemas are the function's own (RT-C1); the description is
    its docstring through inspect.cleandoc, so every Python from 3.11 up serves the same bytes
    (3.13+ strips docstring indentation at compile time, 3.11/3.12 do not; RT-S2). The
    function is returned unchanged, so server.digest(...) stays a plain sync call for the
    tests and the CLI (RT-C2). Goes ABOVE @_tracked. `interval` is for tests only."""
    def register(fn):
        (srv or server).add_tool(heartbeat.adapter(fn, interval=interval,
                                                   horizon=_heartbeat_horizon),
                                 name=fn.__name__, description=inspect.cleandoc(fn.__doc__ or ""))
        return fn
    return register


def _shown_lines(raw, whole, room):
    """(lines, total) of one file as the model saw it (feature_evidence_pack): the complete
    lines of its numbered text cut at `room` chars, and its line count when the model saw
    all of it, else None. A line cut by the read or by `room` was not shown."""
    lines = raw.split("\n")
    if lines[-1] == "" or not whole:
        lines.pop()                 # the newline ending the last line, or a line cut short
    used, shown = -1, 0
    for i, line in enumerate(lines):
        used += len(str(i + 1)) + 2 + len(line)      # "N<TAB>line" and the newline before it
        if used > room:
            break
        shown += 1
    return lines[:shown], (len(lines) if whole and shown == len(lines) else None)


# ---- the paths locate, digest and draft read (bug_locate_directory_paths) ------------------
# One expander for every path-reading tool and for locate's narrowing scan, so the two can
# never read different files. A directory reads every text file below it, recursively and
# sorted (bench_corpus.files_under's meaning); a glob keeps its own meaning, files only.
BINARY_SNIFF_BYTES = 8192               # a NUL in the first 8 KB marks a binary file
DIR_WALK_MAX_FILES = 5_000              # files one call examines below its directories
_SKIP_DIRS = frozenset({"__pycache__"})
_PLURALS = {"hidden entry": "hidden entries"}   # every other skip reason takes an "s"


class _Expansion(NamedTuple):
    """What `paths` name: the files to read (each once, in order), the given paths that
    matched nothing, the given directories with no readable text file below them as
    [(path, Counter of skip reasons)], every skip below the other directories (Counter),
    and the given directories whose walk stopped at the call's walk limit, as empty_dirs."""
    files: list
    unmatched: list
    empty_dirs: list
    skipped: Counter
    cut: list                           # [(path, Counter of skip reasons)]


class _WalkLimit:
    """What one call's directory walks may still examine: DIR_WALK_MAX_FILES files, and
    text files up to narrow.SCAN_CHARS bytes (past that neither the feed nor locate's scan
    reads more), so a directory like ~ costs a bounded walk, never minutes. `max_files`
    replaces DIR_WALK_MAX_FILES (tests)."""

    def __init__(self, max_files=None):
        self.files = DIR_WALK_MAX_FILES if max_files is None else max_files
        self.chars = _narrow.SCAN_CHARS

    def spent(self):
        """True once either allowance is used up."""
        return self.files <= 0 or self.chars <= 0

    def take(self, fp):
        """Charge one kept text file's bytes; the file that uses up what is left ends the
        walk after it. A file larger than the whole allowance is kept but not charged, so
        one huge file never stops a walk: the feed truncates it and the scan leaves it
        unscanned, both loudly, and the files after it are still listed."""
        try:
            size = os.path.getsize(fp)
        except OSError:
            return                      # gone since the sniff: _gather names it loudly
        if size <= _narrow.SCAN_CHARS:
            self.chars = max(0, self.chars - size)


def _is_binary(path):
    """True when the file's first BINARY_SNIFF_BYTES hold a NUL. Raises OSError."""
    with open(path, "rb") as f:
        return b"\0" in f.read(BINARY_SNIFF_BYTES)


def _dir_skip_reason(base, name):
    """Why the subdirectory `name` of `base` is not walked, or None."""
    if name.startswith("."):
        return "hidden entry"
    if name in _SKIP_DIRS:
        return "__pycache__ dir"
    if os.path.islink(os.path.join(base, name)):
        return "symlinked dir"
    return None


def _file_skip_reason(fp, name):
    """Why the file `fp` (base name `name`) is not read, or None for a readable text file."""
    if name.startswith("."):
        return "hidden entry"
    if not os.path.isfile(fp):
        return "special file"
    try:
        return "binary file" if _is_binary(fp) else None
    except OSError:
        return "unreadable file"


def _skip_and_count(skipped, reason):
    """True when `reason` says skip, after counting it in `skipped`."""
    if reason:
        skipped[reason] += 1
    return bool(reason)


def _walk_text_files(top, skipped, limit):
    """(files, stopped): every readable text file below the directory `top`, in os.walk's
    top-down order with names sorted (a directory's own files, then each subdirectory), and
    whether `limit` (_WalkLimit) stopped the walk early. Dot-entries, __pycache__, symlinked
    directories, binary, special and unreadable files and unreadable directories are not
    read; each one adds to `skipped` under its reason."""
    out = []

    def unreadable(_err):
        skipped["unreadable dir"] += 1

    for base, dirs, names in os.walk(top, onerror=unreadable):
        keep = []
        for d in sorted(dirs):
            if not _skip_and_count(skipped, _dir_skip_reason(base, d)):
                keep.append(d)
        dirs[:] = keep                  # os.walk descends only into these
        for name in sorted(names):
            if limit.spent():
                return out, True
            fp = os.path.join(base, name)
            limit.files -= 1
            if not _skip_and_count(skipped, _file_skip_reason(fp, name)):
                out.append(fp)
                limit.take(fp)
    return out, False


def _glob_files(pattern):
    """The regular files a (recursive) glob matches, sorted."""
    return [h for h in sorted(globmod.glob(pattern, recursive=True)) if os.path.isfile(h)]


def _expand_paths(paths, limit=None):
    """_Expansion of the paths a tool was given (after expanduser): a directory is every
    text file below it (_walk_text_files, all walks of the call sharing one _WalkLimit,
    `limit` or a fresh one), anything else a recursive glob whose regular-file hits are
    read. A file named twice, by two paths, is read once."""
    out = _Expansion([], [], [], Counter(), [])
    seen, limit = set(), _WalkLimit() if limit is None else limit
    for p in paths:
        exp = os.path.expanduser(p)
        if os.path.isdir(exp):
            hits = _expand_dir(p, exp, limit, out)
        else:
            hits = _glob_files(exp)
            if not hits:
                out.unmatched.append(p)   # nonexistent, or a glob that matched no file
        for fp in hits:
            key = os.path.normpath(fp)
            if key not in seen:
                seen.add(key)
                out.files.append(fp)
    return out


def _expand_dir(p, exp, limit, out):
    """The text files below the given directory `p` (expanded: `exp`); records in `out`
    (_Expansion) what was skipped, and `p` as cut or as empty when that is so."""
    mine = Counter()
    hits, stopped = _walk_text_files(os.path.normpath(exp), mine, limit)
    if stopped:
        out.cut.append((p, mine))
    elif not hits:
        out.empty_dirs.append((p, mine))
    if hits or stopped:
        out.skipped.update(mine)
    return hits


def _skip_counts(skipped):
    """'2 binary files, 1 hidden entry' (plural by count, largest first), or ''."""
    return ", ".join(f"{n} {reason if n == 1 else _PLURALS.get(reason, reason + 's')}"
                     for reason, n in sorted(skipped.items(), key=lambda kv: (-kv[1], kv[0])))


def _empty_dir_text(path, skipped):
    """One given directory with no readable text file below it, and why."""
    total = sum(skipped.values())
    why = f"{total} skipped: {_skip_counts(skipped)}" if total else "empty"
    return f"{path!r} is a directory with no readable text files ({why})"


def _cut_text(cut, read_something=True):
    """The loud line for directories whose walk stopped at the call's walk limit; when the
    call read nothing (its error), with what was skipped below them and no PARTIAL clause."""
    names = _cap_list([repr(p) for p, _ in cut], unit="directories")
    text = (f"⚠ INPUT TRUNCATED — the walk stopped at the {DIR_WALK_MAX_FILES:,}-file / "
            f"{_narrow.SCAN_CHARS // 2 ** 20} MB limit below {names}")
    if read_something:
        return text + ("; pass a narrower directory or a glob. Treat the answer as PARTIAL"
                       " coverage.")
    skipped = Counter()
    for _, why in cut:
        skipped.update(why)
    counts = f" ({_skip_counts(skipped)} skipped)" if skipped else ""
    return text + f"{counts} before any text file; pass a narrower directory or a glob."


def _expansion_notes(exp):
    """The notes an expansion adds to a feed that read something: given paths that matched
    nothing, given directories with nothing readable, what was skipped below the others,
    and a walk the limit stopped."""
    notes = []
    if exp.unmatched:
        notes.append("matched NO files: " + _cap_list([repr(p) for p in exp.unmatched],
                                                      unit="patterns"))
    notes += [_empty_dir_text(p, why) for p, why in exp.empty_dirs]
    if exp.skipped:
        notes.append("not read below the given directories: " + _skip_counts(exp.skipped))
    if exp.cut:
        notes.append(_cut_text(exp.cut))
    return notes


def _expansion_error(exp):
    """The IGORLM ERROR of an expansion with no file to read."""
    parts = [_empty_dir_text(p, why) for p, why in exp.empty_dirs]
    if exp.cut:
        parts.append(_cut_text(exp.cut, read_something=False))
    if exp.unmatched or not parts:
        parts.insert(0, "no files matched: " + ", ".join(repr(p) for p in exp.unmatched))
    return "IGORLM ERROR: " + "; ".join(parts)


def _gather(paths, line_numbers, budget=None, *, model_key, expansion=None):
    """Expand directories and globs (_expand_paths; `expansion`, when given, is the one the
    call already made), read files WITHIN budget (never whole-file into memory first),
    number lines. Returns (content, total_chars, note, fed). Every omission is loud.
    With line_numbers, fed = {path: _shown_lines(...)}, what the evidence pack may quote;
    else {}. `budget` is the chars content may take; None is the window's
    (_window_chars(model_key)), and a refit passes the engine-measured one. `model_key` is
    the key the call sends to _chat, required (H2-10); None only with a budget."""
    if budget is None and model_key is None:
        _window_chars(None)                       # raises: neither a key nor a budget
    exp = _expand_paths(paths) if expansion is None else expansion
    files = exp.files
    _call_facts(files_matched=len(files), unmatched=len(exp.unmatched) + len(exp.empty_dirs))
    if not files:
        return None, 0, _expansion_error(exp), {}
    notes, truncated, empties, parts, total, fed = _expansion_notes(exp), [], [], [], 0, {}
    if budget is None:
        budget = _window_chars(model_key)
    for fp in files:
        header = f"=== FILE: {fp} ===\n"
        room = budget - total - len(header) - 2
        if room <= 0:
            truncated.append(f"{fp} (skipped entirely)")
            continue
        try:
            size = os.path.getsize(fp)
            if size == 0:
                empties.append(fp)
            # line numbers add ~8-10% — budget the raw read for it
            take = int(room / 1.1) if line_numbers else room
            with open(fp, errors="replace") as f:
                raw = f.read(take + 1)
        except OSError as e:
            return None, 0, f"IGORLM ERROR: cannot read {fp}: {e}", {}
        cut = len(raw) > take
        if cut:
            raw = raw[:take]
            truncated.append(f"{fp} (first ~{max(1, take*100//max(size,1))}% only)")
        if line_numbers:
            fed[fp] = _shown_lines(raw, not cut, room)
            raw = "\n".join(f"{i+1}\t{l}" for i, l in enumerate(raw.split("\n")))[:room]
        parts.append(header + raw)
        total += len(header) + len(raw) + 2
    if empties:
        notes.append("⚠ EMPTY FILES (0 bytes — still being written?): "
                     + _cap_list(empties, unit="files"))
    if truncated:
        notes.append("⚠ INPUT TRUNCATED — " + _cap_list(truncated, unit="files")
                     + ". Treat the answer as PARTIAL coverage.")
    return "\n\n".join(parts), total, (" | ".join(notes) if notes else ""), fed


def _regather(paths, line_numbers, budget, expansion=None):
    """_gather at a refit budget, over the call's own `expansion` when given (the tree is
    not walked again). The files were read a moment ago; if they cannot be now, the call
    fails loudly instead of answering from less than its note says."""
    gathered = _gather(paths, line_numbers, budget, model_key=None, expansion=expansion)
    if gathered[0] is None:
        raise OSError(gathered[2].removeprefix("IGORLM ERROR: "))
    return gathered


# ---- paths a caller gives (bug_search_context_overflow Phase 2) ---------------------------
# Under --transport http one daemon serves every Claude session, and its cwd is wherever
# systemd started it ($HOME), never the caller's project. A relative path resolved there named
# the wrong tree: on 2026-10-14 `.claude` matched $HOME/.claude (3.1 GB of transcripts) and the
# other 8 of 9 paths did not exist and were dropped without a word. So under http the
# path-taking tools refuse a relative path before running anything (FR-7); under stdio the
# client spawned the server in its own project, and relative paths resolve as they always did.
_TRANSPORT = "stdio"                # the __main__ block sets the transport this process serves
_BIND_HOST = None                   # ... and, under http, the --host it binds (doctor's bind line)


def _relative_paths_refusal(paths):
    """FR-7: an IGORLM ERROR naming the relative paths and the daemon's cwd when this process
    serves --transport http and any of `paths` is relative after expanduser (`~/x` is
    absolute; a relative glob is relative), else None. Absolute is hostpaths.absolute: on
    Windows `C:\\x` and `C:/x`, while `\\x`, `/x` and `C:x` are relative to the drive or
    directory the daemon stands in, and are refused like any relative path."""
    if _TRANSPORT != "http":
        return None
    rel = [p for p in paths if not hostpaths.absolute(os.path.expanduser(p))]
    if not rel:
        return None
    try:
        cwd = os.getcwd()
    except OSError as e:
        cwd = f"unknown ({e})"
    return (f"IGORLM ERROR: relative path(s) {_cap_list([repr(p) for p in rel], unit='paths')}"
            f" would resolve against this shared IgorLM daemon's working directory ({cwd}),"
            " not your project — pass absolute paths.")


def _search_targets(paths):
    """(targets, missing): each given path expanded (a glob only when it has glob chars), the
    ones that exist kept, and the given paths that matched nothing, which search names on its
    NOT SEARCHED line (FR-6) instead of dropping them."""
    targets, missing = [], []
    for p in paths:
        exp = os.path.expanduser(p)
        hits = sorted(globmod.glob(exp, recursive=True)) if any(c in exp for c in "*?[") else [exp]
        found = [h for h in hits if os.path.exists(h)]
        targets.extend(found)
        if not found:
            missing.append(p)
    return targets, missing


def _not_searched_line(missing):
    """FR-6's header line for the given paths that do not exist; "" when none is missing."""
    if not missing:
        return ""
    names = _cap_list([repr(p) for p in missing], unit="paths")
    return f"⚠ NOT SEARCHED (no such path): {names} — coverage is PARTIAL.\n"


# ---- vision self-resolution --------------------------------------------------------
# The vision model is JIT-loaded by LM Studio, and that load FAILS whenever no GPU has
# free VRAM (observed 2026-08-12: both 16 GB GPUs pinned by the 35B chat model). ROOT
# CAUSE (gdb backtrace): clip_model_loader::load_tensors -> ggml abort — the mmproj
# (vision tower) allocates on CUDA even at --gpu off, so the JIT llama-server SIGABRTs
# whenever VRAM is exhausted. LM Studio 0.4.20 has no mmproj-offload setting (only
# llm.load.llama.gpuOffload exists in its config schema), so no lms/config flags can
# express "keep the vision tower on CPU".
#
# IgorLM therefore resolves its own requirement instead of staying dormant:
#   probe -> download a LOCAL copy if missing (lms get, hub id derived from whichever
#   device already has one) -> if VRAM fits, load via LM Studio (GPU, fastest) -> else
#   spawn OUR OWN llama-server on the CPU, ready only once it has answered one image.
# What holds that engine on the CPU (bug_vision_cpu_engine_vulkan): LM Studio ships CPU,
# CUDA and Vulkan runtimes at the same version, and CUDA_VISIBLE_DEVICES="" hides only CUDA.
# On the laptop (2026-11-19) the Vulkan build won a version tie, saw the GPU the chat model
# had filled, loaded the projector there and aborted (rc=-6). So: the pick refuses a runtime
# it cannot hold (_pick_backend), the argv adds --device none / --no-mmproj-offload /
# --no-op-offload when its --help lists them (_own_engine_args), and the env hides CUDA and
# Vulkan (_own_engine_env). V-2a on the laptop: that argv answered in 3.0 s, VRAM unchanged.
# describe_image resolves BEFORE its first request whenever nothing serves the model
# (2026-10-12: every cold call used to POST to LM Studio first, and its JIT load spent
# ~6 s and three SIGABRTs on a GPU with 565 MiB free before the fallback ran).
# The owned engine is adopted across daemon restarts via a pidfile, reaped after
# VISION_TTL idle, and placement is re-evaluated on every resolution — once VRAM
# frees up, vision moves back to the LM Studio GPU path by itself. While a
# multi-minute download runs, describe_image answers via any already-loaded
# vision-capable model, when one is loaded, so the call can still succeed.
LMS_BIN = os.environ.get("IGORLM_LMS", os.path.join(
    os.path.expanduser(os.path.join("~", ".lmstudio", "bin")), hosttools.exe_name("lms")))
VISION_CTX = int(os.environ.get("IGORLM_VISION_CTX", "8192"))
VISION_TTL = int(os.environ.get("IGORLM_VISION_TTL", "7200"))
# lms --estimate-only says 3.10 GiB for the weights; KV(8K) + compute buffers + mmproj
# add ~1.5 GiB. Below this much FREE VRAM we load on CPU rather than risk the same
# SIGABRT we are recovering from. On the CPU the engine is not small: VSWAP-0 (2026-12-09)
# measured its peak resident memory at about 8.1 GB, so every start is first checked against
# host RAM (vision_ram, bug_vision_cpu_host_ram).
VISION_VRAM_NEED_MB = int(os.environ.get("IGORLM_VISION_VRAM_MB", "5000"))
# Fresh machine with no copy on any LM Link device: the bare model key is NOT
# downloadable ('No staff picks found'); this verified Hugging Face URL is.
# A quant pinned in IGORLM_VISION_MODEL (EC-09: `key@q8_0`) carries over to the default URL,
# so the fallback download is the variant that will then match.
VISION_GET_FALLBACK = os.environ.get(
    "IGORLM_VISION_GET_FALLBACK",
    _variants.with_quant("https://huggingface.co/lmstudio-community/Qwen3-VL-4B-Instruct-GGUF"
                         "@q4_k_m", _variants.split_key(VISION_MODEL)[1]))
# The vision variant to use when LM Studio lists several (bug_vision_two_variants FR-2): the
# quant VISION_MODEL itself names, else the `@` suffix of the pinned download URL.
VISION_PIN_QUANT = (_variants.split_key(VISION_MODEL)[1]
                    or _variants.split_key(VISION_GET_FALLBACK)[1])
# Read per use (via _env_int), so a changed knob applies to the next call or engine start.
#   IGORLM_VISION_BUDGET_S: one describe_image call's wall-clock budget, below Claude
#     Code's 300 s "no response or progress" abort (FR-6).
#   IGORLM_VISION_IMAGE_MAX_TOKENS: llama.cpp's per-image token cap. 1024 is the minimum
#     llama.cpp advises for Qwen-VL; a 1920-px screenshot took ~4,000 tokens (E5).
#   IGORLM_VISION_THREADS: CPU threads. llama.cpp's own default was 4 on this 24-core
#     CPU. 8 (the P-core count here) is NOT measured yet: the plan's Task 2.1 sweep is open.
VISION_BUDGET_DEFAULT_S = 240
VISION_IMAGE_MAX_TOKENS_DEFAULT = 1024
VISION_THREADS_DEFAULT = max(1, min(8, os.cpu_count() or 4))
VISION_STALE_IDLE_S = 60               # idle time before an engine with old argv restarts
VISION_BOOT_RETRY_S = (15, 30, 60, 90, 105)   # boot listing retries: 300 s in total
# `lms ps --json` "status" of a loaded instance. lms takes it from its
# modelProcessingStatusSchema (idle|processingPrompt|generating|computingEmbedding); the
# last is for embedding models. A row without one is not trusted (EC-11).
_VISION_USABLE_STATUSES = frozenset({"idle", "processingprompt", "generating"})

_vision_state = {"state": "unknown", "detail": "", "ts": 0.0}
_vision_cv = threading.Condition()
_vision_thread = None


_lms_cap = threading.local()           # .deadline: monotonic cap on THIS thread's lms calls


@contextlib.contextmanager
def _lms_deadline(deadline):
    """Within the block, no lms call made by THIS thread runs past the monotonic
    `deadline`, so describe_image's budget bounds its own probes (gate M2: each had a fixed
    60 s timeout). Other threads, such as the resolver, keep their own timeouts; a call
    only ever waits for them within its budget."""
    prev = getattr(_lms_cap, "deadline", None)
    _lms_cap.deadline = deadline
    try:
        yield
    finally:
        _lms_cap.deadline = prev


def _capped_timeout(timeout, deadline, now):
    """`timeout` cut to what is left before the monotonic `deadline`: min(timeout,
    deadline - now). No deadline leaves it alone; a result <= 0 means 'do not start'."""
    return timeout if deadline is None else min(timeout, deadline - now)


def _run_capped(argv, timeout):
    """Run `argv` with output captured, its `timeout` cut to this thread's _lms_deadline;
    not started at all once that has passed. Returns (rc, combined output); never raises.
    rc 124: timed out or not started; 127: not found."""
    name = os.path.basename(argv[0])
    timeout = _capped_timeout(timeout, getattr(_lms_cap, "deadline", None), time.monotonic())
    if timeout <= 0:
        return 124, f"{name} {' '.join(argv[1:])} not run: the call's time budget is spent"
    try:
        # UTF-8 with replacement (lmstudio.run_cmd says why): never this process's own.
        r = subprocess.run(argv, capture_output=True, text=True, encoding="utf-8",
                           errors="replace", timeout=timeout)
        return r.returncode, (r.stdout or "") + (r.stderr or "")
    except FileNotFoundError:
        return 127, f"{name} not found at {argv[0]}"
    except subprocess.TimeoutExpired:
        return 124, f"{name} {' '.join(argv[1:])} timed out after {timeout:g}s"
    except OSError as e:
        return 1, str(e)


LMS_GATE_RC = 69                       # EX_UNAVAILABLE: lms not run, LM Studio is down
LMS_GATE_MSG = ("LM Studio is not running; IgorLM does not let lms start it implicitly "
                "(IGORLM_LMS_WAKE_GATE=0 turns this off)")
LMS_SHARED_GATE_MSG = ("LM Studio's API is not answering and another system owns LM Studio here, "
                       "so IgorLM runs no lms (it would start LM Studio in IgorLM's cgroup)")


def _lms(*args, timeout=120, wake=False, launching=False):
    """Run the lms CLI (_run_capped: bounded by this thread's _lms_deadline). Returns
    (rc, combined output). Never raises.

    FR-A3: EVERY lms command that talks to the local server starts LM Studio itself when it
    is down (lms's findOrStartLlmster), with the caller's environment, and blocks up to 60 s;
    on 2026-10-17/18 about 40 of the 60 app starts were IgorLM's own `lms ps`/`lms ls`
    probes. So while LM Studio is not running this returns (LMS_GATE_RC, LMS_GATE_MSG) at
    once without running lms; callers already read rc != 0 as unknown (FR-8). Only the
    launcher passes `wake=True` (its deliberate `lms daemon up`) or `launching=True` (its
    `lms server start` while its own launch is in progress).

    FR-K6: where another system owns LM Studio (lmstudio_owner.foreign_owned: the shared role,
    or a view-only host whose [lmstudio] table names an owner) the gate is strict and has no
    opt-out: lms runs only while the API answers, and `wake=True` is refused outright."""
    if _owner.foreign_owned(_lmstudio_role()):
        refused = _strict_gate_refusal(wake)
        if refused:
            return LMS_GATE_RC, refused
        return _run_capped([LMS_BIN, *args], timeout)
    gated = not wake and os.environ.get("IGORLM_LMS_WAKE_GATE", "1") != "0"
    if gated and not _lms_gate_open(launching):
        return LMS_GATE_RC, LMS_GATE_MSG
    return _run_capped([LMS_BIN, *args], timeout)


def _strict_gate_refusal(wake=False):
    """FR-K6's strict gate where another system owns LM Studio: LMS_SHARED_GATE_MSG unless its
    API answers (and never for a deliberate wake), else None. Asked only when foreign_owned."""
    if _owner.shared_lms_allowed(_url_ok(LMSTUDIO + "/models"), wake):
        return None
    return LMS_SHARED_GATE_MSG


def _long_lms_refusal():
    """The job runner's lms_gate port (deferral L1 of feature_shared_lmstudio_keeper): a long
    `lms` verb runs in a launcher, not through _lms, so it asks the strict gate here; None
    where IgorLM owns LM Studio (its long verbs run as before)."""
    return _strict_gate_refusal() if _owner.foreign_owned(_lmstudio_role()) else None


def _lms_gate_open(launching):
    """FR-A3 for one lms call: a live LM Studio process suffices (no network, NFR-2), except
    while a launch is in progress, when only the launcher itself may rely on it; otherwise
    the API must answer (lmstudio.lms_allowed)."""
    home, insts = _lmstudio_found()
    alive = bool(insts) and bool(_lmstudio.process_pid(home, insts))
    if _lmstudio.lms_allowed(alive, False, launching, alive and _launch_in_progress()):
        return True
    return _url_ok(LMSTUDIO + "/models")


def _lms_json(*args, timeout=60):
    rc, out = _lms(*args, "--json", timeout=timeout)
    if rc != 0:
        raise RuntimeError(out.strip()[:200])
    return json.loads(out[out.index("["):out.rindex("]") + 1])


def _lms_rows(cmd):
    """Rows of `lms <cmd> --json`, or None when the listing failed (LM Studio down or still
    waking up). None means UNKNOWN: never read it as "nothing there" (FR-8)."""
    try:
        return _lms_json(cmd)
    except (RuntimeError, ValueError):
        return None


def _is_vision_row(row):
    """True iff an `lms` row is VISION_MODEL: its identifier is the bare key, or its
    modelKey is the key or one of its `key@quant` variants (bug_vision_two_variants FR-1;
    the family rule reads modelKey only, never the identifier)."""
    return isinstance(row, dict) and (row.get("identifier") == VISION_MODEL
                                      or _variants.same_model(row.get("modelKey"),
                                                              VISION_MODEL))


def _is_local_vision_row(row):
    """An `lms ls` row for THIS machine's copy of VISION_MODEL, any variant (LM Link rows
    carry the remote device's hash in deviceIdentifier, FR-5)."""
    return (isinstance(row, dict) and _variants.is_local(row)
            and _variants.same_model(row.get("modelKey"), VISION_MODEL))


def _is_settled_here(row):
    """True iff an `lms ps` row is on THIS machine and settled: LM Link rows carry the remote
    device's hash in deviceIdentifier, and a row without a known status, or with an
    in-flight one, is not trusted (EC-11)."""
    return (isinstance(row, dict) and _variants.is_local(row)
            and str(row.get("status") or "").lower() in _VISION_USABLE_STATUSES)


def _is_local_settled_row(row, model):
    """True iff an `lms ps` row is `model` (identifier or modelKey, exactly), on THIS machine
    and settled (_is_settled_here). The chat path's matcher; vision uses its family rule."""
    return (isinstance(row, dict) and bool(model)
            and model in (row.get("identifier"), row.get("modelKey"))
            and _is_settled_here(row))


def _local_settled_vision_rows(ps_rows):
    """The `lms ps` rows that are a settled local instance of any variant of VISION_MODEL."""
    return [r for r in ps_rows or () if _is_vision_row(r) and _is_settled_here(r)]


def _vision_loaded_locally(ps_rows):
    """FR-1: True iff an `lms ps` row is VISION_MODEL (any variant: a JIT load is listed as
    `key@quant`, E2), on THIS machine and settled.

    LM Link rows carry the remote device's hash in deviceIdentifier (null only for local
    rows), and LM Studio serves an unloaded local model by JIT-loading it, so a remote
    instance must not count. Neither may a row without a known status. Whether lms lists
    an in-flight JIT load with a status of its own is unverified (lms's schema has no
    'loading' value); describe_image never starting such a load (FR-2) is the real fix."""
    return bool(_local_settled_vision_rows(ps_rows))


def _vision_instance(ps_rows):
    """The identifier to post to LM Studio for vision: a settled local instance of any
    variant, the pinned one first (EC-17); None when none is loaded (FR-3)."""
    row = _variants.choose(_local_settled_vision_rows(ps_rows), VISION_PIN_QUANT)
    return (row.get("identifier") or VISION_MODEL) if row else None


def _vision_variant(ls_rows):
    """THIS machine's `lms ls` row of VISION_MODEL to load and serve: the pinned variant when
    it is on disk, else another local one (D-1); None when there is none (FR-2)."""
    return _variants.pick_variant(ls_rows, VISION_MODEL, VISION_PIN_QUANT)


def _vision_variant_note(variant):
    """D-1's doctor note when the variant in use is not the pinned one, else ""."""
    if not variant or not VISION_PIN_QUANT:
        return ""
    quant = _variants.row_quant(variant)
    if quant is None or quant == VISION_PIN_QUANT:
        return ""
    return (f"using {variant.get('modelKey')} ({quant}): the pinned {VISION_PIN_QUANT} is not "
            f"on this machine")


def _vision_remote_ids(ps_rows):
    """Identifiers of VISION_MODEL instances on LM Link devices: reported, never used."""
    return [r.get("identifier") or "?" for r in ps_rows or ()
            if _is_vision_row(r) and not _variants.is_local(r)]


def _local_copy_state(ls_rows):
    """FR-8: True or False when `lms ls` listed models (a local copy of VISION_MODEL is or
    is not on disk); None when the listing failed, so whether one exists is unknown."""
    if ls_rows is None:
        return None
    return any(_is_local_vision_row(m) for m in ls_rows)


def _should_download(local_copy):
    """`lms get` only after a SUCCESSFUL listing showed no local copy (FR-8). At boot an
    unknown listing used to start a futile 3.3 GB download (8 boots, E7)."""
    return local_copy is False


class _VisionProbe(tuple):
    """`(loaded_locally, local_copy)`, unpacking like the pair _vision_probe has always
    returned, plus `.remote`: the LM Link instances doctor lists on their own line;
    `.variant`: the local `lms ls` row to load and serve (_vision_variant); `.instance`: the
    identifier of a settled local instance (_vision_instance); `.ls`: the `lms ls` rows as
    read (None when the listing failed)."""

    def __new__(cls, loaded, local, remote=(), variant=None, instance=None, ls=None):
        probe = super().__new__(cls, (loaded, local))
        probe.remote = list(remote)
        probe.variant, probe.instance, probe.ls = variant, instance, ls
        return probe


def _vision_probe():
    """(loaded_locally, local_copy) for VISION_MODEL: FR-1 over `lms ps`, and FR-8's
    tri-state over `lms ls` (None when the listing failed). An LM Link instance is never
    'loaded'; `.remote` names them. Still one `lms ps` and one `lms ls` (NFR-2)."""
    ps, ls = _lms_rows("ps"), _lms_rows("ls")
    return _VisionProbe(_vision_loaded_locally(ps), _local_copy_state(ls),
                        _vision_remote_ids(ps), variant=_vision_variant(ls),
                        instance=_vision_instance(ps), ls=ls)


def _vision_get_identifier(ls_rows=None):
    """What to pass to `lms get`: IGORLM_VISION_GET, else _vision_get_identifier_from over
    `ls_rows` (listed now when not given)."""
    env = os.environ.get("IGORLM_VISION_GET")
    if env:
        return env
    return _vision_get_identifier_from(_lms_rows("ls") if ls_rows is None else ls_rows)


def _vision_get_identifier_from(ls_rows):
    """Pure: the `lms get` identifier derived from `lms ls` rows. Neither the bare model key
    ('No staff picks found') nor publisher/repo ('artifact does not exist' — that form hits
    the LM Studio hub) is downloadable; a FULL Hugging Face URL is (verified 2026-08-12).
    Derive publisher/repo@quant from any device's copy of any variant, the pinned quant first
    (LM Link lists remote copies with a 'devicehash:' path prefix, FR-5), so the local
    download matches what already works elsewhere; VISION_GET_FALLBACK otherwise."""
    rows = _variants.variants(ls_rows, VISION_MODEL)
    pinned = [r for r in rows if _variants.row_quant(r) == VISION_PIN_QUANT]
    for row in pinned + [r for r in rows if r not in pinned]:
        parts = (_variants.weights_relpath(row) or "").split("/")
        if len(parts) >= 2:
            quant = _variants.row_quant(row)
            return (f"https://huggingface.co/{'/'.join(parts[:2])}"
                    + (f"@{quant}" if quant else ""))
    return VISION_GET_FALLBACK


# The GPU query tool. Env-overridable so a test can point it at nothing: the orphan reaper
# below acts on what it reports (EC-14: absent means 0 MiB free and no orphans).
NVIDIA_SMI = os.environ.get("IGORLM_NVIDIA_SMI", "nvidia-smi")


def _free_vram_mb():
    try:
        r = subprocess.run([NVIDIA_SMI, "--query-gpu=memory.free",
                            "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=10)
        return max(int(x) for x in r.stdout.split()) if r.returncode == 0 else 0
    except Exception:
        return 0


def _nvidia_smi_answers():
    """True iff nvidia-smi runs and lists at least one GPU (`-L`)."""
    try:
        r = subprocess.run([NVIDIA_SMI, "-L"], capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return False
    return r.returncode == 0 and bool(r.stdout.strip())


def _gpu_free_tristate():
    """Free VRAM in MiB, or None when no GPU can be measured (feature_model_profiles § Vision
    placement design: _free_vram_mb() answers 0 both for no GPU and for a full one, and its
    other callers keep that). nvidia-smi is asked a second time only when the first answer
    was 0."""
    free = _free_vram_mb()
    if free > 0:
        return free
    return 0 if _nvidia_smi_answers() else None


def _set_vision_state(state, detail=""):
    with _vision_cv:
        _vision_state.update(state=state, detail=detail, ts=time.time())
        _vision_cv.notify_all()
    print(f"igorlm: vision resolution -> {state}: {detail}", file=sys.stderr)


# ---- owned vision engine (CPU llama-server, held to the CPU) -----------------------
VISION_OWN_PORT = int(os.environ.get("IGORLM_VISION_PORT", "1237"))
VISION_SMOKE_TIMEOUT_S = 30            # FR-7's image check, per spawn (NFR-3)
_HELP_TIMEOUT_S = 10                   # one `llama-server --help` probe (NFR-2)
# The icon tests/live_vision.py uses; V-2a answered it in 3.0 s on the laptop's CPU.
_SMOKE_IMAGE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                            "assets", "warning.png")
_OWN_PIDFILE = os.path.join(LEDGER_DIR, "vision-server.pid")
_OWN_ARGSFILE = os.path.join(LEDGER_DIR, "vision-server.args")   # its spawn record (JSON)
_own = {"pid": None, "last": 0.0, "reaper": False, "stale": False}
_own_lock = threading.RLock()          # re-entered: _ensure_own_vision -> _touch_own


def _own_base():
    return f"http://127.0.0.1:{VISION_OWN_PORT}/v1"


def _models_list_has_vision(payload):
    """True iff a llama-server /v1/models reply names VISION_MODEL. Our engine lists its
    weights path (…/Qwen3-VL-4B-Instruct-Q4_K_M.gguf), hence the case-insensitive match on
    the key without any `@quant` (EC-09: the path never holds the `@`)."""
    if not isinstance(payload, dict):
        return False
    want = _variants.split_key(VISION_MODEL)[0].lower()
    return any(isinstance(m, dict) and isinstance(m.get("id"), str)
               and want in m["id"].lower() for m in payload.get("data") or [])


def _own_healthy(timeout=2):
    """True iff OUR vision engine serves on VISION_OWN_PORT: /health answers and /v1/models
    names VISION_MODEL, so a foreign service on the port never counts (FR-3). A port nothing
    listens on is settled by one bare connect first (loopback.port_answers, 0.25 s at most):
    Linux refuses such a connection at once, Windows only after about 2 s, and this probe
    runs before every start and in doctor."""
    root = f"http://127.0.0.1:{VISION_OWN_PORT}"
    if not loopback.port_answers("127.0.0.1", VISION_OWN_PORT):
        return False
    try:
        with _OPENER.open(urllib.request.Request(root + "/health"), timeout=timeout):
            pass
        with _OPENER.open(urllib.request.Request(root + "/v1/models"), timeout=timeout) as r:
            return _models_list_has_vision(json.load(r))
    except (OSError, ValueError, http.client.HTTPException):
        return False


class _Backend(NamedTuple):
    """One installed LM Studio llama.cpp runtime that ships a llama-server."""
    name: str                          # its directory, e.g. llama.cpp-linux-x86_64-avx2-2.73.0
    binp: str                          # its llama-server (llama-server.exe on Windows)
    version: tuple[int, ...]
    kinds: frozenset[str]              # the GPU backends it can load (_backend_gpu_kinds)
    flags: frozenset[str] = frozenset()   # what its --help lists, once probed (_probe_help)


_GPU_KIND_PREFIXES = (("cuda", "cuda"), ("vulkan", "vulkan"), ("rocm", "rocm"), ("hip", "rocm"))
_CPU_LIB_PARTS = ("base", "cpu", "blas")          # the ggml-<part> libraries that are no GPU
# A ggml backend library by its name without what the system adds (hosttools.library_stem):
# libggml-<part>*.so on Linux, ggml-<part>*.dll on Windows.
_GGML_LIB = re.compile(r"ggml-([a-z0-9]+)[\w.-]*")
ENGINE_PROGRAM = "llama-server"                    # the program a runtime directory ships
_FLAG_TOKEN = re.compile(r"(?<![\w-])--?[A-Za-z][\w-]*")
# Flash attention's value form (`--flash-attn [on|off|auto]`, current llama.cpp, whose default
# is auto) is told from the older on-only switch (default disabled) by a marker _help_flags
# adds to the flag set, so the cached probe keeps one shape (feature_model_profiles: the
# approved vision pin says flash attention false, and the own engine must run that).
_FA_VALUE_FORM = "--flash-attn=on|off|auto"
_FA_VALUE_HELP = re.compile(r"--flash-attn\s+(?:\[on\|off|FA\b|<?on\|off)")
_help_cache: dict[tuple[str, int, int], frozenset[str]] = {}
_help_lock = threading.Lock()          # one probe per binary, even from two threads


def _gpu_kind(word):
    """The GPU kind a name word or a libggml part names ("cuda12" -> "cuda"), or None."""
    return next((kind for prefix, kind in _GPU_KIND_PREFIXES if word.startswith(prefix)), None)


def _backend_gpu_kinds(dirname, filenames):
    """FR-4: the GPU backend kinds ("cuda", "vulkan", "rocm", "other-gpu") a runtime
    directory can load, from the words of its name and its ggml-<kind> libraries
    (libggml-<kind>*.so on Linux, ggml-<kind>*.dll on Windows; a listing is read the same
    way on both). The base, CPU and BLAS libraries are no GPU. Pure."""
    kinds = {k for k in map(_gpu_kind, re.split(r"[-_.]", dirname.lower())) if k}
    for f in filenames:
        m = _GGML_LIB.fullmatch(hosttools.library_stem(f) or "")
        if m and not m.group(1).startswith(_CPU_LIB_PARTS):
            kinds.add(_gpu_kind(m.group(1)) or "other-gpu")
    return frozenset(kinds)


def _cpu_hold(kinds, flags, has_mmproj):
    """FR-5: can a runtime with these GPU `kinds` and --help `flags` be held to the CPU?
    (ok, why). CUDA is hidden by the env (_own_engine_env); every other kind needs
    --device none and, with a projector, --no-mmproj-offload (mtmd places the projector
    itself). Pure."""
    other = sorted(set(kinds) - {"cuda"})
    if not other:
        return True, ""
    what = "/".join(other)
    if "--device" not in flags:
        return False, f"{what} backend, and its --help lists no --device flag"
    if has_mmproj and "--no-mmproj-offload" not in flags:
        return False, (f"{what} backend, and its --help lists no --no-mmproj-offload flag "
                       "(the vision projector would load on the GPU)")
    return True, ""


def _flavour_rank(backend):
    """D-2(a)'s tie-break at one version: CPU-only, then CUDA-only (hidden by the env),
    then the rest."""
    if not backend.kinds:
        return 0
    return 1 if backend.kinds == {"cuda"} else 2


def _pick_backend(cands, has_mmproj, flags_of=None):
    """FR-6: (the runtime the own engine runs, carrying its flags, or None; why each one
    tried before it was refused). Highest version first; a tie goes by _flavour_rank, then
    by name, never by os.listdir order (EC-13). `flags_of(backend)` gives its --help flags
    (default: those it carries). It is called in that order, only until one is held, so a
    working machine probes one binary. Pure when `flags_of` is."""
    flags_of = flags_of or (lambda b: b.flags)
    ordered = sorted(cands, key=lambda b: b.name)
    ordered.sort(key=_flavour_rank)
    ordered.sort(key=lambda b: b.version, reverse=True)
    reasons = []
    for b in ordered:
        b = b._replace(flags=frozenset(flags_of(b)))
        ok, why = _cpu_hold(b.kinds, b.flags, has_mmproj)
        if ok:
            return b, reasons
        reasons.append(f"{b.name}: {why}")
    return None, reasons


def _backend_candidates(root=None):
    """Every installed llama.cpp runtime (llama.cpp-linux-*, llama.cpp-win-*) that ships a
    llama-server this system can start (hosttools.program: the execute bit on Linux,
    llama-server.exe on Windows) and has a numeric version, with its GPU kinds (flags not
    probed yet). [] when nothing is readable."""
    root = root or lmstudio_power.backends_dir(_vision_lmstudio_home())
    try:
        names = os.listdir(root)
    except OSError:
        return []
    cands = []
    for d in names:
        tail = d.rsplit("-", 1)[-1].split(".")
        if not (d.startswith("llama.cpp-") and all(p.isdigit() for p in tail)):
            continue
        binp = hosttools.program(os.path.join(root, d), ENGINE_PROGRAM)
        if binp is None:
            continue
        try:
            files = os.listdir(os.path.join(root, d))
        except OSError:
            continue
        cands.append(_Backend(d, binp, tuple(int(p) for p in tail),
                              _backend_gpu_kinds(d, files)))
    return cands


def _help_flags(text):
    """FR-3: every `-x` / `--long-flag` token in a --help text, ANSI colour codes removed.
    A flag named only in prose counts too, which is harmless: only the CPU-hold flags are
    ever looked up (EC-9). Pure."""
    plain = _ANSI.sub("", text or "")
    flags = {t.rstrip("-") for t in _FLAG_TOKEN.findall(plain)}
    if _FA_VALUE_HELP.search(plain):
        flags.add(_FA_VALUE_FORM)
    return frozenset(flags)


def _help_cache_key(binp):
    """The --help cache key of a binary, (realpath, st_mtime_ns, st_size), so a replaced
    binary is probed again; None when it cannot be stat'ed."""
    try:
        real = os.path.realpath(binp)
        st = os.stat(real)
    except OSError:
        return None
    return real, st.st_mtime_ns, st.st_size


def _run_help(binp, env, timeout):
    """`binp --help` with the spawn env: its flags, or an empty set when it fails, times out
    or prints nothing. --help loads no model and allocates no buffers."""
    try:
        r = subprocess.run([binp, "--help"], env=env, stdin=subprocess.DEVNULL,
                           capture_output=True, timeout=timeout)
    except (OSError, subprocess.SubprocessError):
        return frozenset()
    if r.returncode != 0:
        return frozenset()
    return _help_flags((r.stdout + r.stderr).decode("utf-8", "replace"))


def _probe_help(binp, env, timeout=_HELP_TIMEOUT_S):
    """FR-3 / NFR-2: the flags `binp --help` lists, probed at most once per binary per
    process (cached by _help_cache_key, failures too). An empty set means "flags unknown",
    never "flags present" (EC-8)."""
    key = _help_cache_key(binp)
    if key is None:
        return frozenset()
    with _help_lock:
        if key not in _help_cache:
            _help_cache[key] = _run_help(binp, env, timeout)
        return _help_cache[key]


def _probed_flags(backend):
    """_pick_backend's `flags_of` for installed runtimes: the cached --help probe, run with
    the env the spawn would get."""
    return _probe_help(backend.binp, _own_engine_env(os.environ, backend.binp))


def _backend_llama_server(has_mmproj=True):
    """The llama-server the own engine would run now (_pick_backend over the installed
    runtimes), or None when none is installed or none can be held to the CPU."""
    pick, _reasons = _pick_backend(_backend_candidates(), has_mmproj, _probed_flags)
    return pick.binp if pick else None


def _vision_lmstudio_home():
    """LM Studio's home as lmstudio_locate finds it (IGORLM_LMSTUDIO_HOME, else two levels
    above its CLI, else ~/.lmstudio): where the own engine's runtimes and weights are. Both
    were read from a literal "~/.lmstudio" here, so an LM Studio home that is not under this
    user's home read as "no llama-server backend installed" and "no local model weights on
    disk" with both on disk (measured 2026-12-20, Windows 11, LM Studio 0.4.32). That literal
    remains only where LM Studio cannot be located."""
    try:
        return lmstudio_locate.locate_lmstudio()["home"]
    except NotImplementedError:
        return os.path.expanduser(os.path.join("~", ".lmstudio"))


def _vision_models_dir():
    """LM Studio's models folder as LM Studio itself has it (its home, then the
    downloadsFolder of its settings), which is where its catalog downloads go."""
    return lmstudio_locate.models_dir(_vision_lmstudio_home())


def _vision_model_files():
    """(weights_path, mmproj_path|None) of the LOCAL copy, from lms's own index."""
    return _vision_model_files_from(_lms_rows("ls"), _vision_models_dir())


def _vision_model_files_from(ls_rows, models_dir):
    """(weights_path, mmproj_path|None) under `models_dir` of the local variant
    _vision_variant picks from `ls_rows` (the pinned one when on disk), or (None, None).
    The own CPU engine's weights: the approved placement (bug_vision_two_variants, RT-08)."""
    rel = _variants.weights_relpath(_vision_variant(ls_rows) or {})
    if not rel:
        return None, None
    w = os.path.join(models_dir, *rel.split("/"))
    mm = sorted(globmod.glob(os.path.join(os.path.dirname(w), "mmproj-*.gguf")))
    return w, (mm[0] if mm else None)


def _cpu_hold_args(flags, has_mmproj):
    """The CPU-hold flags (FR-1) for a binary whose --help lists `flags`, in V-2a's order."""
    out = ["--device", "none"] if "--device" in flags else []
    if has_mmproj and "--no-mmproj-offload" in flags:
        out.append("--no-mmproj-offload")
    if "--no-op-offload" in flags:
        out.append("--no-op-offload")
    return out


def _own_flash_attn_args(flags):
    """`--flash-attn off` when the binary takes a value for it; nothing otherwise (the older
    switch only turns it on, and an unknown flag makes llama-server exit). Pure."""
    return ["--flash-attn", "off"] if _FA_VALUE_FORM in (flags or ()) else []


def _own_flash_attn_note(flags):
    """What the own engine's flash attention is, said honestly for doctor: "off" only when
    the argv says so, else the runtime's default. Pure."""
    return ("flash attention off" if _own_flash_attn_args(flags)
            else "flash attention: runtime default")


def _own_engine_args(binp, weights, mmproj, flags=None):
    """argv for our CPU engine (FR-5). ONE slot: four slots shared one 8,192-token KV pool,
    and two concurrent ~4,000-token screenshots evicted each other while a third failed
    with 'failed to process mtmd chunk' (E5). Image tokens are capped and the thread count
    is explicit. The knobs are read per spawn.

    `flags` is what the binary's --help lists (_probe_help). -ngl 0 keeps only the LLM's
    layers off the GPU; --device none, --no-op-offload and, with a projector,
    --no-mmproj-offload hold the rest on the CPU, and each is passed only when listed, since
    an unknown flag makes llama-server exit (bug_vision_cpu_engine_vulkan FR-1). None or an
    empty set gives the argv of a binary whose flags are unknown."""
    threads = max(1, _env_int("IGORLM_VISION_THREADS", VISION_THREADS_DEFAULT))
    image_tokens = max(1, _env_int("IGORLM_VISION_IMAGE_MAX_TOKENS",
                                   VISION_IMAGE_MAX_TOKENS_DEFAULT))
    args = [binp, "--model", weights, "--host", "127.0.0.1",
            "--port", str(VISION_OWN_PORT), "--ctx-size", str(VISION_CTX), "-ngl", "0"]
    args += _cpu_hold_args(flags or frozenset(), bool(mmproj))
    args += _own_flash_attn_args(flags)
    args += ["--parallel", "1", "--threads", str(threads),
             "--image-max-tokens", str(image_tokens)]
    if mmproj:
        args += ["--mmproj", mmproj]
    return args


# D-1 (adopted after V-2b on the laptop): CUDA's variable hides CUDA only; ggml's Vulkan
# list, empty, hides every Vulkan device. --device none is the primary hold; this is a
# second layer, and the CUDA one is what holds a CUDA build whose --help lists no --device.
_GPU_HIDE_ENV = (("CUDA_VISIBLE_DEVICES", ""), ("GGML_VK_VISIBLE_DEVICES", ""))


def _own_engine_env(base, binp):
    """FR-2: the own engine's env, the one builder for the spawn and the --help probe:
    `base` with the binary's directory where the loader looks for its libraries
    (hosttools.library_env: LD_LIBRARY_PATH on Linux, the front of PATH on Windows; its
    llama-server is a launcher that loads the ggml libraries beside it) and the GPU-hide
    vars. Pure: `base` is not mutated."""
    env = hosttools.library_env(base, os.path.dirname(binp))
    env.update(_GPU_HIDE_ENV)
    return env


class _OwnLaunch(NamedTuple):
    """What a spawn of the own engine runs: the picked runtime, carrying its flags, and argv."""
    backend: _Backend
    args: list[str]


def _own_launch(weights, mmproj):
    """(launch, "") for the own engine today, or (None, why): the pick (FR-6) and its argv
    (FR-1), for the spawn and the staleness check alike. When nothing can be held to the
    CPU, `why` names every runtime refused and the reason, and nothing is spawned."""
    cands = _backend_candidates()
    if not cands:
        return None, "no llama-server backend installed"
    pick, reasons = _pick_backend(cands, bool(mmproj), _probed_flags)
    if pick is None:
        return None, "no llama-server backend can be held to the CPU: " + "; ".join(reasons)
    return _OwnLaunch(pick, _own_engine_args(pick.binp, weights, mmproj, pick.flags)), ""


def _argv_digest(args):
    return hashlib.sha256("\0".join(args).encode()).hexdigest()[:16]


def _own_digest(args, env):
    """FR-10: the staleness digest of a spawn, over its argv and its GPU-hide env, so an
    engine started without the hide vars (pre-fix code recorded _argv_digest alone) or with
    other flags is stale and replaced when idle (EC-10). Other env vars do not count."""
    return _argv_digest(list(args) + [f"{k}={env[k]}" for k, _v in _GPU_HIDE_ENV if k in env])


def _own_record(launch, env, smoke_s):
    """The spawn record of a ready engine (FR-10, FR-11): its digest, runtime, GPU kinds,
    the CPU-hold flags it got and how long the image check took. Pure."""
    b = launch.backend
    return {"digest": _own_digest(launch.args, env), "backend": b.name,
            "kinds": sorted(b.kinds), "hold": _cpu_hold_args(b.flags, "--mmproj" in launch.args),
            "flash_attn": _own_flash_attn_note(b.flags), "smoke_s": round(smoke_s, 1)}


def _own_summary(rec):
    """One clause naming a recorded engine's runtime, GPU kinds, CPU hold and image check."""
    kinds = ", ".join(rec.get("kinds") or []) or "none"
    hold = " ".join(rec.get("hold") or []) or (
        "CUDA hidden by its env" if rec.get("kinds") else "a CPU-only build")
    fa = f"; {rec['flash_attn']}" if rec.get("flash_attn") else ""
    return (f"{rec.get('backend')} (GPU backends: {kinds}; held by {hold}), "
            f"image check answered in {rec.get('smoke_s')} s{fa}")


def _read_pidfile():
    try:
        return int(hostfiles.read_replaced(_OWN_PIDFILE).decode("utf-8").strip())
    except (OSError, ValueError):
        return None


def _read_own_record():
    """The spawn record the engine's spawner wrote (_write_own_files), {} when there is
    none. A pre-fix record held only the argv digest; it reads as {"digest": it}."""
    try:
        text = hostfiles.read_replaced(_OWN_ARGSFILE).decode("utf-8").strip()
    except OSError:
        return {}
    try:
        rec = json.loads(text)
    except ValueError:
        rec = None
    return rec if isinstance(rec, dict) else {"digest": text}


def _write_own_files(pid, record):
    """Record a ready engine: its pid, and its spawn record for doctor and the next daemon."""
    for path, text in ((_OWN_PIDFILE, str(pid)), (_OWN_ARGSFILE, json.dumps(record))):
        try:
            with open(path + ".tmp", "w", encoding="utf-8") as f:
                f.write(text)
            hostfiles.replace(path + ".tmp", path)   # a reader in another process never sees half
        except OSError:
            pass


def _adopted_engine_stale():
    """True when the engine being adopted was started with other argv or hide env than a
    spawn would use today, or by code that recorded none (EC-10). False when today's launch
    cannot be built (no local weights, or no runtime that can be held to the CPU): never
    stop an engine that cannot be replaced."""
    weights, mmproj = _vision_model_files()
    launch = _own_launch(weights, mmproj)[0] if weights else None
    if launch is None:
        return False
    env = _own_engine_env(os.environ, launch.backend.binp)
    return _read_own_record().get("digest", "") != _own_digest(launch.args, env)


def _touch_own():
    """Mark our engine used now. When this daemon did not start it, adopt its pid from the
    pidfile, so the reaper can stop it, and judge its argv once, at adoption."""
    with _own_lock:
        _own["last"] = time.time()
        pid = None if _own["pid"] else _read_pidfile()
        if not pid:
            _start_reaper()
            return
    # Judged off the lock: the first judgement in a process may run one --help probe (up
    # to 10 s), and the reaper and the dashboard's Unload must not wait on it. A caller that
    # holds the lock (_ensure_own_vision) re-enters it, as before.
    stale = _adopted_engine_stale()
    with _own_lock:
        # Only if the pidfile still names it: an Unload or a new spawn in the gap wins.
        if not _own["pid"] and _read_pidfile() == pid:
            _own.update(pid=pid, stale=stale)
        _start_reaper()


def _own_reap_due(idle, stale=False, busy=False):
    """Stop the engine now? Never while a request is in flight (`busy`). Otherwise after
    VISION_TTL idle, as always, or after VISION_STALE_IDLE_S idle when its argv is stale,
    so the next call starts it with today's flags (FR-5). Idle counts from the end of the
    last request (_engine_request)."""
    if busy:
        return False
    return idle > VISION_TTL or (stale and idle > VISION_STALE_IDLE_S)


def _own_engine_runs(pid):
    """Whether `pid` is still OUR engine and not another process that was given its number
    after the engine exited (a pid from a pidfile can be that). Its start time is the one
    recorded when it became ready (_own_ready). A record that holds none was written by older
    code: then its command line must name our port. False when the process is gone."""
    born = hostprocs.running_since(pid)
    if born is None:
        return False
    recorded = _read_own_record().get("started")
    if recorded is not None:
        return born == recorded
    argv = hostprocs.cmdline(pid) or []
    return any(arg == "--port" and argv[i + 1:i + 2] == [str(VISION_OWN_PORT)]
               for i, arg in enumerate(argv))


def _stop_own(pid):
    """Stop our engine and forget it. Only a process that is verifiably the engine is
    signalled (_own_engine_runs); its pid and record files are removed either way."""
    if _own_engine_runs(pid):
        try:
            hostprocs.terminate(pid)
        except OSError:
            pass
    elif hostprocs.alive(pid):
        print(f"igorlm: pid {pid} is not the vision engine the pidfile recorded (the number "
              "was reused): left alone", file=sys.stderr)
    _own.update(pid=None, stale=False)
    _unlink_quiet(_OWN_PIDFILE)
    _unlink_quiet(_OWN_ARGSFILE)


def _stop_own_vision():
    """feature_dashboard FR-31: stop OUR CPU vision engine now, the reaper's way (_stop_own,
    under _own_lock), when one runs: the one this daemon tracks, else one a previous run left,
    adopted from the pidfile only while it answers as ours (_touch_own's rule). Never while a
    vision request is in flight (the reaper's rule, _own_reap_due): it is left running and the
    answer says so. Returns Unload's clause about it, or None when none runs. The next vision
    call starts it again."""
    # Outside _own_lock on purpose, so it is never held for a 1 s probe; the pid is re-read inside.
    healthy = _own["pid"] is None and _own_healthy(timeout=1)   # probed outside the lock
    with _own_lock:
        pid = _own["pid"] or (_read_pidfile() if healthy else None)
        if not pid:
            return None
        if _vision_lane.busy(LANE_OWN):
            return f"left IgorLM's own vision engine (pid {pid}) running: it is answering a call"
        _stop_own(pid)
    print(f"igorlm: stopped the vision engine (pid {pid}) for the dashboard's Unload",
          file=sys.stderr)
    return f"stopped IgorLM's own vision engine (pid {pid})"


def _own_reaper():
    """Kill the owned engine after VISION_TTL idle so its host RAM (about 8.1 GB at peak,
    VSWAP-0) is not held forever, or sooner when its argv is stale; it is never stopped for
    memory (vision_ram checks starts only, bug_vision_cpu_host_ram FR-4). Placement is
    re-evaluated on next use — VRAM may be free by then. Each tick also reconciles a vision
    placement changed outside the dashboard (igorlmctl profile) or a stop/unload deferred
    while it answered (feature_model_profiles Task 3.4)."""
    while True:
        time.sleep(60)
        with _own_lock:
            pid, idle, stale = _own["pid"], time.time() - _own["last"], _own["stale"]
            if pid and _own_reap_due(idle, stale, _vision_lane.busy(LANE_OWN)):
                _stop_own(pid)
                why = "stale argv, " if stale else ""
                print(f"igorlm: reaped idle vision engine (pid {pid}, {why}"
                      f"idle {int(idle)}s)", file=sys.stderr)
        try:
            _reconcile_tick()
        except Exception as e:          # the reaper must outlive any one bad tick
            print(f"igorlm: vision placement reconcile failed: {type(e).__name__}: {e}",
                  file=sys.stderr)


def _start_reaper():
    if not _own["reaper"]:
        _own["reaper"] = True
        threading.Thread(target=_own_reaper, daemon=True,
                         name="igorlm-vision-reaper").start()


# FR-9: a GPU buffer, or a failed GPU allocation, in the engine's log. "CPU ... buffer size",
# "CUDA_Host" and "ggml_cuda_init: ... no CUDA-capable device" (CUDA hidden) never match.
_GPU_LOG = re.compile(r"ggml_(vulkan|cuda|rocm|hip): Device memory allocation"
                      r"|failed to allocate (Vulkan|CUDA|ROCm)\d* buffer"
                      r"|(Vulkan|CUDA|ROCm)\d+ (?:model|KV|compute) buffer size")
_GPU_LOG_NAMES = {"vulkan": "Vulkan", "cuda": "CUDA", "rocm": "ROCm", "hip": "ROCm"}
_GPU_OOM = re.compile(r"ErrorOutOfDeviceMemory|out of memory|failed to allocate", re.I)
_LOG_TIMESTAMP = re.compile(r"^\d+(?:\.\d+)+\s+")
# The lines worth quoting from a dead engine's log, best first (FR-8).
_LOG_ERROR_TIERS = (re.compile(r"GGML_ASSERT|terminate called|what\(\):"),
                    _GPU_OOM, re.compile(r"^E\s"))


def _log_gpu_match(text):
    """FR-9: the GPU ("Vulkan", "CUDA", "ROCm") an engine log shows a buffer on or a failed
    allocation for, or None. Pure."""
    m = _GPU_LOG.search(text or "")
    return _GPU_LOG_NAMES[next(g for g in m.groups() if g).lower()] if m else None


def _log_gpu_reached(text):
    """FR-9: True when an engine log shows GPU contact (_log_gpu_match). Pure."""
    return _log_gpu_match(text) is not None


def _log_error_lines(text, limit=3):
    """Up to `limit` distinct error lines of an engine log, best tier first, timestamps
    stripped, each cut at 200 characters. Pure."""
    lines = [_LOG_TIMESTAMP.sub("", ln).strip()[:200] for ln in (text or "").splitlines()]
    picked = []
    for tier in _LOG_ERROR_TIERS:
        for ln in lines:
            if len(picked) == limit:
                return picked
            if ln and ln not in picked and tier.search(ln):
                picked.append(ln)
    return picked


def _log_diagnosis(text):
    """The cause (when the log shows GPU contact) and the quoted error lines, as clauses."""
    parts = []
    kind = _log_gpu_match(text)
    if kind:
        full = " with no free memory" if _GPU_OOM.search(text) else ""
        parts.append(f"it reached a {kind} GPU{full}, though it must stay on the CPU")
    lines = _log_error_lines(text)
    if lines:
        parts.append("log: " + " | ".join(lines))
    return parts


def _signal_name(rc):
    """What ended a process abnormally, by name (hostprocs.died_of): "SIGABRT" for rc -6
    (Popen's form of a signal death) on Linux, the system status of a crash on Windows
    ("STATUS_DLL_NOT_FOUND"); "" for a normal exit."""
    return "" if rc is None else hostprocs.died_of(rc)


def _own_exit_detail(rc, segment, log_path=None):
    """FR-8: why the own engine died: rc and its signal, the cause when the log shows one,
    and up to 3 error lines of this spawn's log `segment`. Pure."""
    sig = _signal_name(rc)
    parts = [f"own llama-server exited rc={rc}" + (f" ({sig})" if sig else "")]
    parts += _log_diagnosis(segment)
    if log_path:
        parts.append(f"see {log_path}")
    return "; ".join(parts)


def _read_log_segment(path, start, limit=VISION_LOG_MAX_BYTES):
    """One spawn's part of the engine log: from `start`, or from 0 when the file is now
    shorter than that (it was rotated, EC-14); its last `limit` bytes when it is longer;
    "" when unreadable."""
    try:
        with open(path, "rb") as f:
            size = f.seek(0, os.SEEK_END)
            start = start if start <= size else 0
            f.seek(max(start, size - limit))
            return f.read(limit).decode("utf-8", "replace")
    except OSError:
        return ""


def _smoke_reply_text(payload):
    """The answer text of a chat-completions reply, stripped; "" for any other shape."""
    try:
        text = payload["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError):
        return ""
    return text.strip() if isinstance(text, str) else ""


def _own_smoke(timeout=VISION_SMOKE_TIMEOUT_S):
    """FR-7: send our engine one built-in image (_SMOKE_IMAGE). (ok, why, seconds): ok only
    for a non-empty answer within `timeout`, a wall-clock cap (_SocketDeadline)."""
    t0 = time.monotonic()
    watch = _SocketDeadline(timeout)
    try:
        with open(_SMOKE_IMAGE, "rb") as f:
            b64 = base64.b64encode(f.read()).decode()
        body = {"model": VISION_MODEL, "max_tokens": 8, "temperature": 0, "messages": [
            {"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": "data:image/png;base64," + b64}},
                {"type": "text", "text": "One word: what colour?"}]}]}
        req = urllib.request.Request(_own_base() + "/chat/completions",
                                     data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        req.deadline = watch
        with _OPENER.open(req, timeout=timeout) as r:
            text = _smoke_reply_text(json.load(r))
    except (OSError, ValueError, http.client.HTTPException) as e:
        why = f"no answer within {timeout} s" if watch.expired else f"{type(e).__name__}: {e}"
        return False, why, time.monotonic() - t0
    finally:
        watch.cancel()
    secs = time.monotonic() - t0
    return (True, "", secs) if text else (False, "an empty answer", secs)


class _OwnSpawn(NamedTuple):
    """A just-spawned own engine: the process, the env it got, and where its log starts."""
    proc: subprocess.Popen
    env: dict[str, str]
    log_path: str
    log_start: int                     # the log's size before this spawn wrote to it


def _stop_spawn(proc):
    """Stop a just-spawned engine that failed a check, and reap it."""
    if proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(10)
    except subprocess.TimeoutExpired:
        proc.kill()
        try:
            proc.wait(10)
        except subprocess.TimeoutExpired:   # unkillable (D state): nothing more to do here
            pass


def _spawn_own(binp, args):
    """Start llama-server held to the CPU (env from _own_engine_env, argv from
    _own_engine_args), logging to vision-server.log. Returns (_OwnSpawn, None) or
    (None, why)."""
    env = _own_engine_env(os.environ, binp)
    os.makedirs(LEDGER_DIR, exist_ok=True)
    logpath = os.path.join(LEDGER_DIR, "vision-server.log")
    # Opened "ab" once per engine start and never truncated. Rotate before opening
    # and keep one previous generation — enough to diagnose the launch that just
    # failed, bounded at 2 x VISION_LOG_MAX_BYTES forever.
    try:
        if os.path.getsize(logpath) > VISION_LOG_MAX_BYTES:
            os.replace(logpath, logpath + ".1")
    except OSError:
        pass
    try:
        start = os.path.getsize(logpath)
    except OSError:
        start = 0
    try:
        with open(logpath, "ab") as logf:
            # Detached (a new session; on Windows its own group and no console): it
            # survives a --doctor CLI exit, and the daemon adopts it later.
            proc = subprocess.Popen(args, stdout=logf, stderr=subprocess.STDOUT,
                                    env=env, **hostprocs.detached_kwargs())
        return _OwnSpawn(proc, env, logpath, start), None
    except OSError as e:
        return None, f"spawn failed: {e}"


def _await_own_healthy(spawn, launch):
    """Wait up to 120 s for a just-spawned engine to answer /health, then hold it to FR-9
    and FR-7 (_own_ready). Returns (ok, detail); a dead engine's detail is _own_exit_detail
    over this spawn's log segment."""
    proc = spawn.proc
    deadline = time.monotonic() + 120
    while time.monotonic() < deadline:
        if _own_healthy():
            return _own_ready(spawn, launch)
        if proc.poll() is not None:
            return False, _spawn_exit_detail(spawn)
        time.sleep(1)
    _stop_spawn(proc)
    return False, "own llama-server not healthy after 120s"


def _own_ready(spawn, launch):
    """A healthy engine is ready only when its log shows no GPU contact (FR-9) and it has
    answered the image check (FR-7, D-3(a): every spawn). Otherwise it is stopped and the
    detail says why. Only a ready engine is recorded and handed to the reaper."""
    proc = spawn.proc
    segment = _read_log_segment(spawn.log_path, spawn.log_start)
    if _log_gpu_reached(segment):
        _stop_spawn(proc)
        return False, "; ".join(["own llama-server started on a GPU, so it was stopped"]
                                + _log_diagnosis(segment) + [f"see {spawn.log_path}"])
    ok, why, secs = _own_smoke()
    if not ok:
        try:
            proc.wait(2)               # it may be dying of the image (the laptop's rc=-6)
        except subprocess.TimeoutExpired:
            _stop_spawn(proc)
            segment = _read_log_segment(spawn.log_path, spawn.log_start)
            return False, "; ".join([f"own llama-server did not answer the image check ({why}), "
                                     "so it was stopped"] + _log_diagnosis(segment)
                                    + [f"see {spawn.log_path}"])
        return False, "image check: " + _spawn_exit_detail(spawn)
    # Its start time goes into the record: with the pid it names this engine for good
    # (_own_engine_runs), whoever stops it later.
    record = dict(_own_record(launch, spawn.env, secs), started=hostprocs.started(proc.pid))
    _own.update(pid=proc.pid, last=time.time(), stale=False)
    _write_own_files(proc.pid, record)
    _start_reaper()
    return True, (f"own llama-server (CPU) on :{VISION_OWN_PORT}, pid {proc.pid}: "
                  f"{_own_summary(record)}")


def _spawn_exit_detail(spawn):
    """_own_exit_detail of a spawn whose process has exited, over its own log segment."""
    return _own_exit_detail(spawn.proc.returncode,
                            _read_log_segment(spawn.log_path, spawn.log_start), spawn.log_path)


# ---- the own engine's host-RAM gate (bug_vision_cpu_host_ram) ----------------------------
# vision_ram.record() of the last start attempt: its refusal, or None (FR-8). Written only under
# _own_lock, by _ensure_own_vision (the gate sets or clears it; a healthy engine clears it);
# read without that lock (the one key is replaced whole) by describe_image's text and the
# dashboard, always through vision_ram.standing(). The gate writes it before _place_vision
# settles the resolution state, so a reader woken by that state sees this attempt's record.
_own_ram = {"rec": None}


def _read_meminfo():
    """This host's memory as a /proc/meminfo text (hostprocs.meminfo: that file on Linux, the
    same keys from the system's memory status on Windows), or None when it cannot be read
    (FR-6: the check fails open)."""
    return hostprocs.meminfo()


def _vision_ram_now():
    """(vision_ram.verdict on this host now, the need setting in force). The override
    IGORLM_VISION_RAM_MB is read per call (FR-5); one read of the host's memory (NFR-1)."""
    setting = vision_ram.need_setting(os.environ.get(vision_ram.ENV))
    return vision_ram.verdict(_read_meminfo(), setting.need), setting


def _own_start_gate():
    """FR-1..FR-6: may OUR engine start now? Called by _ensure_own_vision, under _own_lock,
    right before every start (never for an engine already running, FR-4). Records the
    refusal, or clears an earlier one (never cached), and returns the verdict."""
    ram, _setting = _vision_ram_now()
    _own_ram["rec"] = vision_ram.record(ram, time.time())
    return ram


def _vision_ram_block():
    """The profiles port (FR-8): the refusal as the dashboard shows it while it stands (its
    failed resolution is still the latest), else None. No I/O."""
    rec = vision_ram.standing(_own_ram["rec"], dict(_vision_state))
    return None if rec is None else vision_ram.state_block(rec["verdict"], rec["at"])


def _ensure_own_vision():
    """Ensure OUR llama-server is serving the vision model on VISION_OWN_PORT.
    Adopts a live instance from a previous daemon/CLI run via the pidfile, without any
    memory check. Every start is first checked against host RAM (_own_start_gate), before
    the weights lookup and any --help probe, so a refusal spawns nothing and costs one
    read of the host's memory. Returns (ok, detail)."""
    with _own_lock:
        if _own_healthy():
            _own_ram["rec"] = None             # an engine runs: no refusal stands (FR-8)
            _touch_own()
            return True, f"own llama-server already up on :{VISION_OWN_PORT}"
        ram = _own_start_gate()
        if not ram.ok:
            return False, vision_ram.detail_text(ram)
        ok, detail = _start_own_vision()
        skipped = vision_ram.detail_text(ram)   # FR-6: "host RAM not readable: check skipped"
        return ok, (f"{detail}; {skipped}" if skipped else detail)


def _start_own_vision():
    """Start OUR engine once the host-RAM gate passed (under _own_lock): the local weights,
    the image check's picture, the launch, the spawn and its health wait. Returns
    (ok, detail)."""
    weights, mmproj = _vision_model_files()
    if not weights or not os.path.isfile(weights):
        return False, "no local model weights on disk"
    if not os.path.isfile(_SMOKE_IMAGE):
        return False, f"the image check's picture is missing: {_SMOKE_IMAGE}"
    launch, why = _own_launch(weights, mmproj)
    if launch is None:
        return False, why
    spawn, why = _spawn_own(launch.backend.binp, launch.args)
    if spawn is None:
        return False, why
    return _await_own_healthy(spawn, launch)


def _pick_vision_endpoint(own_ok, local_loaded, slot="auto", ps_rows=None, instance=None):
    """(base_url, model_id) for a vision request, or None: resolve placement first.
    Never LM Studio for a model it has not loaded locally — that POST is a JIT load,
    which crashes on a full GPU (FR-2).

    `slot` is the selection's vision slot (feature_lmstudio_multi_engine Task 3.3). "auto"
    is the rule above; LM Studio is posted `instance`, the loaded instance's identifier
    (_vision_instance: `key@quant` once a key has two variants, bug_vision_two_variants
    FR-3), never the bare key that would JIT-load another copy. An explicit slot's instance
    identifier is used, on this host's LM Studio
    (LMSTUDIO, never the saved connection URL, H2-12), only while `ps_rows` (`lms ps`) list
    it loaded and settled, here or on an LM Link peer; otherwise this raises _VisionFailure
    naming it, so nothing is ever posted for a model that would JIT-load (FR-10). "off"
    refuses."""
    if slot == "auto":
        if own_ok:
            return _own_base(), VISION_MODEL
        if local_loaded:
            return LMSTUDIO, instance or VISION_MODEL
        return None
    if slot == "off":
        raise _VisionFailure("VisionOff", (
            "IGORLM ERROR: describe_image is turned off in IgorLM Settings (vision: off) — "
            "set the vision model to auto or to a loaded model there (igorlmctl models "
            "vision auto), or do the work yourself instead."))
    if any(_is_settled_instance(r, slot) for r in ps_rows or ()):
        return LMSTUDIO, slot
    why = ("lms ps failed, so whether it is loaded is unknown" if ps_rows is None
           else "lms ps does not list it as loaded and settled")
    raise _VisionFailure("VisionUnavailable", (
        f"IGORLM ERROR: the vision model chosen in IgorLM Settings, {slot}, is not "
        f"available ({why}); IgorLM never loads it on demand — load it in LM Studio, or "
        f"set the vision model to auto in Settings, or do the work yourself instead."))


def _is_settled_instance(row, ident):
    """True iff an `lms ps` row is instance `ident`, settled, on this machine
    (_is_local_settled_row) or on an LM Link peer (a non-null deviceIdentifier)."""
    return _is_local_settled_row(row, ident) or (
        isinstance(row, dict) and bool(ident) and row.get("identifier") == ident
        and bool(row.get("deviceIdentifier"))
        and str(row.get("status") or "").lower() in _VISION_USABLE_STATUSES)


def _vision_slot():
    """The vision slot: "auto" until a selection is saved (one stat, no parse); after it the
    stored `vision` value, read without backends.toml ("auto" for an unusable file)."""
    if backends.selection_source() != "saved":
        return "auto"
    stored, _note = backends.stored_selection()
    return (stored or {}).get("vision") or "auto"


def _vision_auto(slot):
    """Pure (T-19): only the "auto" slot runs VISION_MODEL's own resolution (the boot
    download check, _await_vision, the placement after a chat eviction)."""
    return slot == "auto"


def _vision_endpoint():
    """Where a vision request goes now, or None when nothing serves VISION_MODEL. Our
    engine whenever it is healthy, whatever the pid or pidfile says (FR-3); LM Studio only
    when the model is loaded there, locally (FR-1). The placement in force picks between
    them (vision_placement.endpoint_policy): CPU never posts to LM Studio, GPU prefers it."""
    serving, probe = _serving_now(_placement_in_force()[0])
    if serving == _placement.OWN:
        _touch_own()
        return _pick_vision_endpoint(True, False)
    if serving == _placement.LMSTUDIO:
        return _pick_vision_endpoint(False, True, instance=getattr(probe, "instance", None))
    return None


# FR-7: `lms get` answers that cannot be acted on again until the listing changes, by get
# identifier: {ident: (listing signature after that get, failure detail)}. Per process,
# guarded by _vision_cv.
_vision_get_memo = {}
_ANSI = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")       # also _help_flags's
_DOWNLOAD_DETAIL_KEYS_MAX = 8


def _listing_signature(ls_rows):
    """What identifies an `lms ls` listing for FR-7: its LOCAL rows' (modelKey, path), so an
    LM Link peer joining or leaving does not count as a change."""
    return tuple(sorted((str(r.get("modelKey")), str(r.get("path")))
                        for r in ls_rows or () if _variants.is_local(r)))


def _last_output_line(out):
    """The last non-empty line of lms output, ANSI escapes and spinner residue stripped."""
    lines = [_ANSI.sub("", line).strip() for line in (out or "").replace("\r", "\n").split("\n")]
    return next((line for line in reversed(lines) if line), "")


def _says_already_downloaded(out):
    """True iff `lms get` output says the file is already there (E2: "Model already
    downloaded. To use, run: lms load ...")."""
    return "already downloaded" in _ANSI.sub("", out or "").lower()


def _download_outcome(rc, out, local_keys, ident=""):
    """Pure (FR-6): why `lms get <ident>` left no local copy IgorLM recognizes. (a) lms
    failed, (b) lms says the file is already there, so the listing is what IgorLM cannot
    match, (c) lms finished and the listing still shows none. `local_keys` are the local
    `lms ls` modelKeys after the get (None: that listing failed). Never "download failed"
    unless lms reported a failure."""
    if rc != 0:
        return f"lms get failed (rc={rc}): {_last_output_line(out) or 'no output'}"
    if local_keys is None:
        return (f"lms get finished (rc=0), but lms ls failed afterwards, so whether a local "
                f"copy of {VISION_MODEL} exists is unknown")
    if _says_already_downloaded(out):
        keys = list(local_keys)
        shown = ", ".join(keys[:_DOWNLOAD_DETAIL_KEYS_MAX]) or "none"
        if len(keys) > _DOWNLOAD_DETAIL_KEYS_MAX:
            shown += f", +{len(keys) - _DOWNLOAD_DETAIL_KEYS_MAX} more"
        return (f"lms get says {ident or VISION_MODEL} is already downloaded, but lms ls lists "
                f"no local copy IgorLM recognizes as {VISION_MODEL} (local rows: {shown})")
    return f"lms get finished (rc=0), but lms ls still lists no local copy of {VISION_MODEL}"


def _download_vision(ls_rows=None):
    """`lms get` VISION_MODEL. True iff a re-listing then confirms a local copy. `ls_rows`:
    the probe's listing. After an "already downloaded" answer, no `lms get` runs again for
    the same identifier until the listing changes (FR-7)."""
    ident = _vision_get_identifier(ls_rows)
    with _vision_cv:
        memo = _vision_get_memo.get(ident)
    if memo is not None and ls_rows is not None and memo[0] == _listing_signature(ls_rows):
        _set_vision_state("failed", f"{memo[1]}; lms get not run again until lms ls changes")
        return False
    size = " (~3.3 GB)" if ident == VISION_GET_FALLBACK else ""
    _set_vision_state("downloading", f"lms get {ident}{size}")
    rc, out = _lms("get", ident, "--yes", timeout=2400)
    after = _lms_rows("ls")
    if _vision_variant(after) is not None:
        return True
    local_keys = None if after is None else [str(r.get("modelKey")) for r in after
                                             if _variants.is_local(r)]
    detail = _download_outcome(rc, out, local_keys, ident)
    if rc == 0 and after is not None and _says_already_downloaded(out):
        with _vision_cv:
            _vision_get_memo[ident] = (_listing_signature(after), detail)
    _set_vision_state("failed", detail)
    return False


# ---- GPU placement: the chat model first (bug_lmstudio_autostart_vram_order, Bug B) ------
# 2026-10-18 19:38:44: doctor(fix=True) ran the chat-stack and the vision resolutions as two
# independent threads. Vision read free VRAM after the chat `lms load` had begun but before
# its 12,190.81 MiB weights buffer was allocated, loaded at gpu=max (5,010 MiB), and the chat
# load then failed `unable to allocate CUDA0 buffer`. Two rules now:
#   1. ONE placement at a time on this host, across threads AND processes (the daemon, a CLI
#      --doctor, stdio servers): the chat load and vision's GPU decision + load share
#      _gpu_placement. Vision only TRIES it and takes its own CPU engine when it is busy, so
#      describe_image never waits behind a chat load (FR-B2).
#   2. With a local chat model configured, vision goes on the GPU only once that model is
#      resident and settled, and the free VRAM measured AFTER that leaves it its headroom
#      (FR-B1). If the GPU is already taken, the chat load's OOM recovery (_load_chat) takes
#      it back from vision.
CHAT_VRAM_HEADROOM_DEFAULT_MB = 1024
GPU_LOCK_WAIT_S = 120                  # the chat load waits this long for the lock
_gpu_thread_lock = threading.Lock()


def _chat_vram_headroom_mb():
    """IGORLM_CHAT_VRAM_HEADROOM_MB, read per use: VRAM left free for the resident chat
    model's runtime buffers when vision shares the GPU with it."""
    return max(0, _env_int("IGORLM_CHAT_VRAM_HEADROOM_MB", CHAT_VRAM_HEADROOM_DEFAULT_MB))


def _vision_gpu_ok(free_mb, chat_required, chat_resident, need_mb, headroom_mb):
    """FR-B1: may vision load into LM Studio on the GPU? Without a local chat model, today's
    rule (free >= need). With one, only once it is resident, and with its headroom left.
    The rule itself is vision_placement.gpu_ok, which decide() asks."""
    return _placement.gpu_ok(free_mb, chat_required, chat_resident, need_mb, headroom_mb)


def _chat_required():
    """True when a local chat model is configured on this host's LM Studio, so it has the
    GPU first (EC-18: no autoload model, no gate)."""
    return _autoload_engine() is not None and _lmstudio_applies_here()


def _chat_resident(ps_rows):
    """True iff `lms ps` lists the autoload model locally and settled (None is unknown, so
    not)."""
    model = _chat_model()
    return any(_is_local_settled_row(r, model) for r in ps_rows or ())


def _gpu_lock_base():
    """The GPU-placement lock's path without `.lock` (statefile.state_lock appends it)."""
    return os.path.join(LEDGER_DIR, "gpu-placement")


@contextlib.contextmanager
def _gpu_placement(blocking=True, timeout=GPU_LOCK_WAIT_S):
    """FR-B2: the one GPU-placement critical section, a thread lock plus an flock on
    LEDGER_DIR/gpu-placement.lock. Yields True when held. Non-blocking (vision) yields False
    at once when another thread or process holds it; blocking (the chat load) waits up to
    `timeout` s in all. With no writable state dir there is no file to flock, so the thread
    lock alone is held: a chat load must never be blocked by a broken state dir."""
    t0 = time.monotonic()
    got = (_gpu_thread_lock.acquire(timeout=timeout) if blocking
           else _gpu_thread_lock.acquire(blocking=False))
    if not got:
        yield False
        return
    try:
        if not _lock_file_usable(_gpu_lock_base() + ".lock"):
            yield True
            return
        left = max(0.0, timeout - (time.monotonic() - t0)) if blocking else 0
        with statefile.state_lock(_gpu_lock_base(), timeout=left) as held:
            yield held
    finally:
        _gpu_thread_lock.release()


def _lock_file_usable(path):
    """True iff the lock file can be opened for flock (its directory made if need be), so
    a False from statefile.state_lock means BUSY, never "could not open"."""
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "a"):
            return True
    except OSError:
        return False


def _state_dir_writable():
    """True iff LEDGER_DIR exists (or can be made) and is writable."""
    try:
        os.makedirs(LEDGER_DIR, exist_ok=True)
    except OSError:
        return False
    return os.access(LEDGER_DIR, os.W_OK)


def _vision_gpu_decision():
    """(use_gpu, why) for vision now; called under the GPU-placement lock. The decision is
    vision_placement.decide() over the placement in force and _vision_facts(), and is kept as
    the placement record (feature_model_profiles Tasks 3.1-3.3)."""
    decision = _decide_vision()
    return decision.target == _placement.GPU, decision.reason


# ---- the vision placement in force (feature_model_profiles Phase 3) ----------------------
# The placement (cpu | gpu | auto) is a model profile setting: model_profiles.resolve() over
# the catalog's vision entry, the overrides file in LEDGER_DIR and this machine's GPU class.
# vision_placement.decide() is the one rule; the record says where vision was put and why
# (doctor, the dashboard). A change is reconciled at once from the dashboard (_kick_reconcile)
# and on the reaper's tick (_reconcile_tick, which covers igorlmctl profile).
_placement_lock = threading.Lock()
_placement_state = {"rec": None, "retry_at": None, "reconciled": None, "pending": False}
_reconcile_thread = None
_retry_thread = None


def _placement_reset():
    """Forget the record, the retry stamp and the reconcile memory (tests; a fresh process)."""
    with _placement_lock:
        _placement_state.update(rec=None, retry_at=None, reconciled=None, pending=False)


def _machine_accelerator(build=True):
    """This machine's GPU (H5), from the catalog panel's cache: one nvidia-smi read for the
    daemon's life once a GPU kind is found. `build` False never runs it (None before)."""
    return _SETTINGS.panel.accelerator(build)


def _vision_entry(entries=None):
    """The catalog's entry of VISION_MODEL (approved first), or None."""
    pool = catalog.load()[0] if entries is None else entries
    return model_profiles.role_entry(pool, "vision", VISION_MODEL)


def _placement_in_force():
    """(placement, source, note) of VISION_MODEL now. With no catalog entry for it, the
    environment knob, else auto (D-5)."""
    entry = _vision_entry()
    if entry is not None:
        res = model_profiles.resolve(entry, _machine_accelerator(), state=LEDGER_DIR)
        item = res["settings"][model_profiles.VISION_PLACEMENT]
        return item["value"], item["source"], item["note"]
    raw = (os.environ.get(model_profiles.PLACEMENT_ENV) or "").strip()
    try:
        return model_profiles.spec("vision", model_profiles.VISION_PLACEMENT).parse(raw), \
            model_profiles.SRC_ENV, ""
    except ValueError:
        note = f"unknown {model_profiles.PLACEMENT_ENV} {raw!r} is ignored" if raw else ""
        return _placement.AUTO, model_profiles.SRC_DEFAULT, note


def _vision_facts():
    """decide()'s facts. On a view-only host nothing is probed. Otherwise the chat model's
    residency is read before the free VRAM (FR-B1)."""
    headroom = _chat_vram_headroom_mb()
    if not _lmstudio_applies_here():
        return _placement.Facts(False, None, False, False, VISION_VRAM_NEED_MB, headroom)
    required = _chat_required()
    resident = _chat_resident(_lms_rows("ps")) if required else False
    return _placement.Facts(True, _gpu_free_tristate(), required, resident,
                            VISION_VRAM_NEED_MB, headroom, _chat_model() if required else "")


def _set_placement_record(placement, source, decision):
    with _placement_lock:
        _placement_state["rec"] = _placement.record(placement, source, decision, time.time())


def _placement_record():
    """A copy of the placement record, or None before the first decision in this process."""
    with _placement_lock:
        rec = _placement_state["rec"]
        return dict(rec) if rec else None


def _decide_vision(placement=None):
    """decide() over the placement in force (or `placement`) and the facts now; recorded."""
    in_force, source, _note = _placement_in_force()
    if placement is not None and placement != in_force:
        source = "requested"
    placement = placement or in_force
    facts = None if placement == _placement.CPU else _vision_facts()
    decision = _placement.decide(placement, facts)
    _set_placement_record(placement, source, decision)
    return decision


def _record_cpu_fallback(why, busy=False):
    """Record that vision is served on the CPU because the GPU load could not happen (the
    lock was busy, or `lms load` failed: EC-8); a refusal under GPU placement. A busy lock
    means another thread is placing right now, so its newer "on the GPU" record is kept."""
    placement, source, _note = _placement_in_force()
    with _placement_lock:
        rec = _placement_state["rec"]
        if busy and rec and rec["target"] == _placement.GPU:
            return
    refused = placement == _placement.GPU
    _set_placement_record(placement, source, _placement.Decision(_placement.CPU, why, refused))


def _doctor_placement_line():
    """doctor's placement line (FR-16), indented under the vision line."""
    rec = _placement_record()
    if rec is not None:
        return "             " + _placement.doctor_line(rec)
    placement, source, note = _placement_in_force()
    line = (f"             {_placement.PLACEMENT_LABEL}{_placement.LABELS[placement]} ({source})"
            " — not decided yet in this process")
    return line + (f"; {note}" if note else "")


def _vision_load_target(variant):
    """What `lms load` names for vision: the picked local variant's own modelKey (the bare
    key with one variant, `key@quant` with several, which loads exactly that file), or
    VISION_MODEL when none is known (bug_vision_two_variants FR-2)."""
    return (variant or {}).get("modelKey") or VISION_MODEL


def _place_vision_on_gpu(variant=None):
    """The LM Studio GPU load, decided and done under the GPU-placement lock, which is only
    TRIED (FR-B2). `variant`: the probe's local row (listed here when not given). Returns
    (placed, why_not). The rule is vision_placement.decide(): under CPU placement the lock is
    not even tried; under GPU a "no" is a refusal, recorded with its reason."""
    if _placement_in_force()[0] == _placement.CPU:
        return False, _decide_vision(_placement.CPU).reason
    if _lmstudio_disturbed():            # feature_lmstudio_management FR-15: never mid-job
        return False, LMSTUDIO_HELD
    with _gpu_placement(blocking=False) as held:
        if not held:
            why = "the GPU is being placed (a chat model load holds it)"
            _record_cpu_fallback(why, busy=True)
            return False, why
        use_gpu, why = _vision_gpu_decision()
        if not use_gpu:
            return False, why
        target = _vision_load_target(variant or _vision_variant(_lms_rows("ls")))
        _set_vision_state("loading", f"lms load --gpu max --context-length {VISION_CTX}")
        rc, _out = _lms("load", target, "--yes", "--gpu", "max",
                        "--context-length", str(VISION_CTX), "--ttl", str(VISION_TTL),
                        timeout=600)
        loaded, _ = _vision_probe()
        if rc == 0 and loaded and _placement_in_force()[0] == _placement.CPU:
            # The placement became CPU while the load ran: no GPU instance outlives it.
            _unload_local_vision(_local_vision_ids(_lms_rows("ps")))
            why = "the vision placement changed to CPU during the GPU load"
            _decide_vision(_placement.CPU)
            return False, why
    if rc == 0 and loaded:
        return True, ""
    print(f"igorlm: lms load failed despite free VRAM (rc={rc}); "
          "falling back to own engine", file=sys.stderr)
    why = f"lms load failed despite free VRAM (rc={rc})"
    _record_cpu_fallback(why)
    return False, why


def _place_vision(variant=None):
    """Serve the local copy (`variant`: the probe's local row) with what fits now. Returns
    the final state.

    Placement: LM Studio GPU load only when the weights + vision tower actually fit in
    free VRAM — its mmproj loader allocates on CUDA even at --gpu off and SIGABRTs when
    VRAM is exhausted (gdb-verified 2026-08-12) — and, with a local chat model, only after
    that model is resident (FR-B1). Otherwise run our own engine, held to the CPU,
    outside the GPU-placement lock (it never touches the GPU)."""
    placed, why = _place_vision_on_gpu(variant)
    if placed:
        _set_vision_state("ready", f"loaded in LM Studio (gpu=max, ctx={VISION_CTX}, "
                                   f"ttl={VISION_TTL}s)")
        return "ready"
    _set_vision_state("loading", f"starting own llama-server on the CPU: {why}")
    ok, detail = _ensure_own_vision()
    _set_vision_state("ready" if ok else "failed", detail)
    return "ready" if ok else "failed"


def _serving_now(placement):
    """(OWN | LMSTUDIO | None, probe or None): what serves VISION_MODEL now under
    `placement` (vision_placement.endpoint_policy). A healthy own engine answers without an
    `lms` probe unless the placement is GPU, which prefers a loaded LM Studio instance."""
    own_ok = _own_healthy()
    if own_ok and placement != _placement.GPU:
        return _placement.OWN, None
    probe = _vision_probe()
    return _placement.endpoint_policy(placement, own_ok, probe[0]), probe


def _resolve_vision(load=True):
    """Blocking resolver: ensure VISION_MODEL is downloaded locally and (if load=True)
    served with whatever fits CURRENT resources. Returns the final state. Under CPU placement
    an LM Studio instance does not count as serving it (feature_model_profiles FR-13)."""
    serving, probe = _serving_now(_placement_in_force()[0])
    if serving == _placement.OWN:                         # FR-3: our engine serves it
        _touch_own()
        _set_vision_state("ready", f"own llama-server on :{VISION_OWN_PORT}")
        return "ready"
    if serving == _placement.LMSTUDIO:
        _set_vision_state("ready", "already loaded in LM Studio")
        return "ready"
    probe = probe or _vision_probe()
    local = probe[1]
    if local is None:
        _set_vision_state("failed", "lms ls failed (LM Studio not up yet?), so whether a "
                                    "local copy exists is unknown; nothing downloaded")
        return "failed"
    if _should_download(local) and not _download_vision(getattr(probe, "ls", None)):
        return "failed"
    if not load:
        _set_vision_state("downloaded", "local copy present; loads on first use")
        return "downloaded"
    return _place_vision(getattr(probe, "variant", None))


def _kick_vision_resolution(load=True):
    """Start the resolver in the background unless one is already running.
    Returns the current state immediately."""
    global _vision_thread
    with _vision_cv:
        if _vision_thread and _vision_thread.is_alive():
            return _vision_state["state"]
        # Mark BEFORE starting the thread — the same fix _kick_stack_resolution already
        # carries. Without it, describe_image's self-heal (_wait_vision) sees the SETTLED
        # state left by a PREVIOUS resolution, returns immediately, and skips the wait it
        # just asked for: a stale "ready" sends it straight back to the model that failed
        # to load, a stale "downloaded" makes it take the download-finished branch on a
        # resolution that has not started.
        _vision_state.update(state="starting", detail="", ts=time.time())
        _vision_thread = threading.Thread(target=_resolve_vision, kwargs={"load": load},
                                          daemon=True, name="igorlm-vision-resolve")
        _vision_thread.start()
        return "started"


# ---- reconcile a placement change; the GPU retry (feature_model_profiles 3.4, 3.5) --------
def _stop_own_for_gpu():
    """Under GPU placement, once the LM Studio instance answers: stop our CPU engine, never
    while it answers a request. True when it is left running for now (a deferred stop). An
    engine a previous daemon left is adopted from the pidfile while it answers as ours, as
    _stop_own_vision does: under GPU it is never touched, so nothing else would stop it."""
    healthy = _own["pid"] is None and _own_healthy(timeout=1)    # probed outside the lock
    with _own_lock:
        pid = _own["pid"] or (_read_pidfile() if healthy else None)
        if not _placement.stop_own_for_gpu(_placement.GPU, True, bool(pid),
                                           _vision_lane.busy(LANE_OWN)):
            return bool(pid)
        _stop_own(pid)
    print(f"igorlm: stopped the CPU vision engine (pid {pid}): vision is on the GPU",
          file=sys.stderr)
    return False


def _reconcile_cpu():
    """CPU in force: record it, and unload IgorLM's local LM Studio vision instances where
    IgorLM manages LM Studio, never while one answers. True when an unload is deferred."""
    _decide_vision(_placement.CPU)
    if not _lmstudio_applies_here():
        return False
    # Under the GPU-placement lock, so a GPU load in flight finishes (and sees CPU) first.
    with _gpu_placement(blocking=True) as held:
        if not held:
            return True
        ids = _local_vision_ids(_lms_rows("ps"))
        if not ids:
            return False
        if not _placement.unload_for_cpu(_placement.CPU, True, True,
                                         _vision_lane.busy(LANE_LMSTUDIO)):
            return True
        done, failed = _unload_local_vision(ids)
    _set_vision_state("evicted", f"unloaded {', '.join(done) or 'nothing'} from LM Studio: the "
                                 "vision placement is CPU, so IgorLM's own engine serves the "
                                 "next request" + (f"; lms unload failed for {', '.join(failed)}"
                                                   if failed else ""))
    return False


def _reconcile_gpu():
    """GPU in force: place it now when there is room (decide() refuses otherwise, and the
    refusal is recorded), then stop the own CPU engine once the GPU instance answers. A view-
    only host only records the refusal. True when the stop is deferred."""
    if not _lmstudio_applies_here():
        _decide_vision(_placement.GPU)
        return False
    if _vision_loaded_locally(_lms_rows("ps")):
        placement, source, _note = _placement_in_force()
        _set_placement_record(placement, source, _placement.Decision(
            _placement.GPU, "loaded in LM Studio", False))
    else:
        placed, _why = _place_vision_on_gpu()
        if not placed:
            return False
        _set_vision_state("ready", f"loaded in LM Studio (gpu=max, ctx={VISION_CTX}, "
                                   f"ttl={VISION_TTL}s)")
    return _stop_own_for_gpu()


_reconcile_lock = threading.Lock()      # one reconcile at a time (the kick and the tick)


def _reconcile_vision_placement(blocking=True):
    """Bring vision to the placement in force (FR-14): CPU unloads, GPU places, Auto only
    records what it would do. Only for the "auto" vision slot (EC-7). Never stops or unloads
    what is answering; a deferred action is retried on the reaper's tick. One at a time:
    with `blocking` False (the tick) it returns False at once while another one runs. The
    placement is noted as reconciled when it starts, so a tick never repeats it."""
    if not _reconcile_lock.acquire(blocking=blocking):
        return False
    try:
        if not _vision_auto(_vision_slot()):
            return True
        if _lmstudio_disturbed():        # feature_lmstudio_management FR-15: never mid-job
            with _placement_lock:            # deferred: the reaper's tick retries it
                _placement_state["pending"] = True
            return True
        placement = _placement_in_force()[0]
        with _placement_lock:            # pending until it finishes: a failure is retried
            _placement_state.update(reconciled=placement, pending=True)
        pending = False
        if placement == _placement.CPU:
            pending = _reconcile_cpu()
        elif placement == _placement.GPU:
            pending = _reconcile_gpu()
        else:
            _decide_vision(_placement.AUTO)
        with _placement_lock:
            _placement_state["pending"] = pending
        return True
    finally:
        _reconcile_lock.release()


def _reconcile_tick():
    """The reaper's tick: reconcile only when the placement in force changed since the last
    reconcile (igorlmctl profile) or an action was deferred, so an unchanged GPU refusal is
    not re-decided every minute (FR-15 keeps the retry to vision requests). The first tick
    only notes the placement: a daemon start is not a change, so nothing the user loaded is
    unloaded because IgorLM restarted (a dashboard change still reconciles at once)."""
    placement = _placement_in_force()[0]
    with _placement_lock:
        if _placement_state["reconciled"] is None:
            _placement_state["reconciled"] = placement
            return
        due = placement != _placement_state["reconciled"] or _placement_state["pending"]
    if due:
        _reconcile_vision_placement(blocking=False)


def _kick_reconcile():
    """The dashboard's change port (NFR-4): reconcile in a worker thread, at once; one at a
    time. Returns "started" or "running"."""
    global _reconcile_thread
    with _placement_lock:
        if _reconcile_thread and _reconcile_thread.is_alive():
            return "running"
        _reconcile_thread = threading.Thread(target=_reconcile_logged, daemon=True,
                                             name="igorlm-vision-reconcile")
        _reconcile_thread.start()
    return "started"


def _reconcile_logged():
    try:
        _reconcile_vision_placement()
    except Exception as e:             # a worker thread: say why, never die silently
        print(f"igorlm: vision placement reconcile failed: {type(e).__name__}: {e}",
              file=sys.stderr)


def _retry_gpu():
    """The background GPU retry (FR-15): place on the GPU if decide() now allows it, then
    stop the own CPU engine. A worker thread: a failure is logged, never raised."""
    try:
        _retry_gpu_once()
    except Exception as e:
        print(f"igorlm: vision GPU retry failed: {type(e).__name__}: {e}", file=sys.stderr)


def _retry_gpu_once():
    if _place_vision_on_gpu()[0]:
        _set_vision_state("ready", f"loaded in LM Studio (gpu=max, ctx={VISION_CTX}, "
                                   f"ttl={VISION_TTL}s)")
        _stop_own_for_gpu()


def _maybe_retry_gpu(now=None):
    """FR-15: under GPU placement while vision is served on the CPU, a vision request tries
    the GPU again in the background, at most once per vision_placement.RETRY_S and never while
    the chat model loads. The request itself is served by what answers now. True when a
    retry was started."""
    global _retry_thread
    now = time.monotonic() if now is None else now
    # The caller was served by the own engine, so vision is on the CPU now whatever an older
    # record says (gate M2, re-gate R1): the placement in force alone decides.
    if _placement_in_force()[0] != _placement.GPU:
        return False
    with _placement_lock:
        if not _placement.retry_due(now, _placement_state["retry_at"], _stack_state["state"]):
            return False
        _placement_state["retry_at"] = now
        _retry_thread = threading.Thread(target=_retry_gpu, daemon=True,
                                         name="igorlm-vision-gpu-retry")
        _retry_thread.start()
    return True


def _retry_join(timeout=15):
    """Wait for a GPU retry started by _maybe_retry_gpu (tests, shutdown)."""
    th = _retry_thread
    if th is not None:
        th.join(timeout)


def _boot_vision_resolution(delays=VISION_BOOT_RETRY_S):
    """The daemon's boot check: a download-only resolution, once LM Studio can list models.

    30 s after boot LM Studio is often still waking up; its failed `lms ls` used to read as
    "no local copy" and start a futile `lms get` (8 boots, E7). Retry the listing with
    backoff (300 s in total), then kick anyway: an unknown listing ends "failed", never in
    a download (FR-8). An explicit or "off" vision slot runs none of it (Task 3.3)."""
    if not _vision_auto(_vision_slot()):
        return
    for delay in delays:
        if _lms_rows("ls") is not None:
            break
        print(f"igorlm: lms ls failed (LM Studio waking up?); vision boot check retries "
              f"in {delay}s", file=sys.stderr)
        time.sleep(delay)
    _kick_vision_resolution(load=False)


def _wait_vision(timeout):
    """Wait until the resolver reaches a settled state or timeout. True iff ready."""
    deadline = time.monotonic() + timeout
    with _vision_cv:
        while _vision_state["state"] not in ("ready", "failed", "downloaded"):
            left = deadline - time.monotonic()
            if left <= 0:
                break
            _vision_cv.wait(left)
        return _vision_state["state"] == "ready"


def _vision_fallback_model():
    """An already-loaded vision-capable model to stand in while the real one
    resolves. Prefers a local instance (no LM Link hop)."""
    try:
        return _vision_fallback_from(_lms_json("ps"))
    except Exception:
        return None


def _vision_fallback_from(ps_rows):
    """Pure: the stand-in's identifier from `lms ps` rows, or None. Never VISION_MODEL itself
    on this machine (any variant: that is "loaded", not a fallback), and never an instance
    whose identifier is a VISION_MODEL key (`key` or `key@quant`): posted to LM Studio, that
    name is also a local modelKey once two variants are on disk, so it could JIT-load the
    local file (FR-2). A peer's instance under another identifier is a fine stand-in."""
    cands = [m for m in ps_rows or () if isinstance(m, dict) and m.get("vision")
             and not _variants.same_model(m.get("identifier"), VISION_MODEL)
             and not (_is_vision_row(m) and _variants.is_local(m))]
    cands.sort(key=lambda m: bool(m.get("deviceIdentifier")))
    return cands[0].get("identifier") if cands else None


def _is_load_failure(code, detail):
    d = detail.lower()
    return code in (400, 404) and ("failed to load" in d or "model_not_found" in d
                                   or "no model" in d or VISION_MODEL in detail)


# ---- chat-stack self-healing -------------------------------------------------------
# "IgorLM got called but LM Studio is not open" (user, 2026-08-20) — and worse: LM
# Studio can be RUNNING while an ORPHANED llama-server from a previous instance squats
# on the GPU (observed live that day: 14.8 GB held by an engine reparented to
# systemd --user, `lms ps` listing nothing local, every reload dying with 'unable to
# allocate CUDA0 buffer'). The chat path heals every layer, in dependency order:
#   1. reap orphaned GPU engines (llama-server from ~/.lmstudio, parent = systemd)
#   2. if :1234 is down, _ensure_lmstudio: start LM Studio THE RIGHT WAY, or say within
#      seconds why not. Until 2026-10-18 this step was a bare `lms server start`, on the
#      premise "headless, the GUI is not required". That premise is false for a desktop-app
#      install: lms then starts the GUI app with the CALLER's environment, and from the
#      boot-started daemon (no WAYLAND_DISPLAY/XAUTHORITY) all 22 launches since 09-18
#      failed (the one kept crash report: SIGSEGV 1 s after start). RT-A1 pins the
#      replacement. See igorlm/lmstudio.py.
#   3. `lms load <the autoload model>` if no local instance is loaded, under the GPU-placement
#      lock, unloading VISION_MODEL once if it is what holds the GPU (Bug B; _load_chat).
#      Only the autoload entry is ever loaded (FR-9: [engine.local] until a selection is
#      saved, the enabled `autoload` entry after it); with none in a saved selection the step
#      is left out (_heal_plan)
#   4. start the balancer's systemd unit if :1235 is down (needs a live backend)
#   5. wait out the balancer's 30 s backend cooldown so the retry actually routes
_CONFIG_ERROR = None                     # the backends.toml error that left no chat model
# The first answer read from a good config; `stale` once the saved view has been seen (L-b).
_autoload_last = {"value": None, "good": False, "stale": False}


def _autoload_engine():
    """The chat model the healer loads (feature_lmstudio_multi_engine Task 3.2): {"name",
    "model", "ctx", "parallel"}, or None when there is none. Replaces d665c05's import-time
    CHAT_MODEL / CHAT_CTX / CHAT_PARALLEL; every reader goes through here.

    Until a selection is saved: [engine.local] with IGORLM_CHAT_MODEL / _CTX / _PARALLEL
    overriding its fields, the env model alone when there is no such engine, as at d665c05.
    That answer is read once, like d665c05's import-time read and like the balancer, which
    keeps its tables until a reload or restart (NFR-1, H2-6: a backends.toml edited or broken
    mid-session changes nothing); only a config that has never loaded is read again.
    After a save it is read live: the enabled `autoload` entry of the CURRENT models.json, its
    fields overridden by the same env vars, and None without one, whatever the env says
    (FR-9: no autoload entry, no `lms load`). With no good backends.toml read yet the error is
    logged once (stderr: the journal) and kept in _CONFIG_ERROR, so a chat failure with no
    model can name the real cause instead of a low-level network error.
    Seeing the saved view marks the migrated answer stale (L-b, EC-21): after a `models reset`
    the healer reads [engine.local] again, as the balancer's reload does, instead of keeping
    its boot-time one; while that re-read fails it keeps the last good answer. Before any save
    nothing changes (NFR-1)."""
    if backends.selection_source() == "saved":
        _autoload_last["stale"] = True
        value = _saved_autoload()
        if value is not _VANISHED:
            return value
    if _autoload_last["good"] and not _autoload_last["stale"]:
        return _autoload_last["value"]
    try:
        engines = backends.load()
    except (backends.ConfigError, OSError) as e:
        if _autoload_last["good"]:
            return _autoload_last["value"]        # a stale re-read failed: keep the last good
        _note_config_error(e)
        return _chat_engine("local", None, None, None)
    local = next((x for x in engines if x["name"] == "local"), None) or {}
    value = _chat_engine("local", local.get("model"), local.get("context_budget"),
                         local.get("limit"), _load_keys_of(local))
    _autoload_last.update(value=value, good=True, stale=False)
    return value


_VANISHED = object()         # the selection was removed since the stat: d665c05's view
_UNSET = object()            # an optional argument the caller did not pass


def _saved_autoload():
    """_autoload_engine's saved view: the first enabled entry flagged autoload, None without
    one (or with no good backends.toml read yet), _VANISHED when the file has gone. The entry
    must still be enabled and flagged in the stored file (read without backends.toml), so a
    last good selection kept over a broken backends.toml never loads a model a later save
    disabled or unflagged (FR-9)."""
    try:
        eff = _saved_effective()
    except (backends.ConfigError, OSError) as e:
        _note_config_error(e)
        return None
    if eff.source != "saved":
        return _VANISHED
    entry = next((e for e in eff.selection["entries"]
                  if e["enabled"] and e["autoload"] and e.get("engine")), None)
    if entry is None or not _still_autoload(entry["name"]):
        return None
    engine = entry["engine"]
    return _chat_engine(entry["name"], engine["model"], engine["context_budget"],
                        engine["limit"], _load_keys_of(engine))


def _still_autoload(name):
    """True iff the stored models.json (no TOML read) has entry `name` enabled with autoload."""
    stored, _note = backends.stored_selection()
    return any(e.get("name") == name and e.get("enabled") is True and e.get("autoload") is True
               for e in (stored or {}).get("entries", ()))


def _load_keys_of(engine):
    """An engine's `model_key` and `gpu` (feature_shared_lmstudio_keeper FR-K7), only those it
    has: a TOML engine's own, or the copy a saved selection's reference entry carries."""
    return {k: engine[k] for k in ("model_key", "gpu") if k in engine}


def _effective_model_and_keys(model, load_keys):
    """(the autoload identifier, its load keys): IGORLM_CHAT_MODEL wins over the engine's
    model, and then the engine's model_key/gpu no longer describe it (dropped)."""
    env_model = os.environ.get("IGORLM_CHAT_MODEL")
    keys = load_keys if load_keys and (not env_model or env_model == model) else {}
    return env_model or model or "", keys


def _chat_engine(name, model, ctx, parallel, load_keys=None):
    """The autoload dict from an engine's fields, each env override winning as at d665c05;
    None when no model results. A non-integer IGORLM_CHAT_PARALLEL is logged and ignored
    (d665c05 kept it as text and never read it while the balancer answered). `load_keys`
    (model_key, gpu: FR-K7) are kept only while the model is the engine's own: an env model
    override is another identifier, which the engine's key does not describe."""
    model, keys = _effective_model_and_keys(model, load_keys)
    if not model:
        return None
    env_par = os.environ.get("IGORLM_CHAT_PARALLEL")
    try:
        par = int(env_par or parallel or 1)
    except ValueError:
        _note_config_error(f"IGORLM_CHAT_PARALLEL={env_par!r} is not an integer; ignored")
        par = int(parallel or 1)
    return {"name": name, "model": model,
            "ctx": int(os.environ.get("IGORLM_CHAT_CTX") or ctx or 0), "parallel": par,
            **keys}


def _note_config_error(e):
    """Keep a config error for _heal_failure and log it once per distinct text."""
    global _CONFIG_ERROR
    if _CONFIG_ERROR != str(e):
        _CONFIG_ERROR = str(e)
        print(f"igorlm: {e}", file=sys.stderr)


def _chat_model():
    """The autoload model's identifier, "" when there is none (d665c05's CHAT_MODEL)."""
    engine = _autoload_engine()
    return engine["model"] if engine else ""


def _chat_load_applies():
    """Whether the healer's step 3 runs (_heal_plan): always until a selection is saved
    (d665c05 tried a load even with no model configured), after a save only with an
    autoload entry, and never while any hold is live (_load_hold_text: a bench session's,
    FR-C15, whose restore kicks the healer once the hold is released; a management job's;
    the user's; another system's hold file: feature_shared_lmstudio_keeper Task 3.5)."""
    return "load-chat" in _heal_plan(_autoload_engine(), backends.selection_source(),
                                     held=_load_hold_text() is not None)


def _heal_plan(autoload, source, held=False):
    """The healer's steps in order (pure, T-17): d665c05's five, less "load-chat" when a
    saved selection has no enabled autoload entry (FR-9) or while a hold is live (`held`,
    feature_igorlm_bench FR-C15 / T-C12, generalised by feature_shared_lmstudio_keeper
    FR-K15 / T-K21)."""
    if held or (autoload is None and source == "saved"):
        return ("reap", "lmstudio", "balancer", "settle")
    return ("reap", "lmstudio", "load-chat", "balancer", "settle")


_autoload_engine()           # at import, as d665c05 read it: logs a config error once
BALANCER_UNIT = os.environ.get("IGORLM_BALANCER_UNIT", "igorlm-balancer.service")

_stack_state = {"state": "unknown", "detail": "", "ts": 0.0, "cause": ""}
_stack_cv = threading.Condition()
_stack_thread = None
STACK_SETTLE_S = 35                      # step 5: the balancer's cooldown, plus slack
VRAM_RELEASE_S = 3                       # after an unload, before the chat load retries
CHAT_HOLD_S = 60                         # FR-B4: no chat load retried for this long
_chat_hold = {"until": 0.0, "why": ""}   # monotonic deadline of the current hold-off


class StackDown(RuntimeError):
    """The chat stack is down and self-healing failed for a reason the caller should read:
    LM Studio could not be started (and why), or the GPU is held by something else."""


def _is_chat_load_400(code, body, model=None):
    """FR-B5: an HTTP 400 whose body reports `Failed to load model "<model>"` (default
    the autoload model): LM Studio's JIT load of the chat model failed, so the STACK needs
    healing.
    The balancer relays LM Studio's error as a JSON string inside JSON, so the quotes around
    the id may be escaped twice (the 19:39:00 ledger body); the id must end at the quote."""
    model = _chat_model() if model is None else model
    if code != 400 or not model or not isinstance(body, str):
        return False
    pattern = r"failed to load model[\s\\\"']*" + re.escape(model) + r"[\\\"']"
    return re.search(pattern, body, re.IGNORECASE) is not None


def _is_stack_failure(e):
    """Connection-level or gateway failures mean the STACK is down, not that the
    request is bad. HTTPError first — it subclasses URLError. A 400 counts only when LM
    Studio failed to load the chat model itself (FR-B5), or (catalog Phase 3, Task 3.4) when
    it answers model_not_found for a catalog autoload identifier that is not loaded."""
    if isinstance(e, urllib.error.HTTPError):
        if e.code == 400:
            body = _http_detail(e)
            return _is_chat_load_400(e.code, body) or _is_autoload_not_loaded(body)
        return e.code in (502, 503)
    return isinstance(e, urllib.error.URLError)


_NAMED_ID = re.compile(r"model identifier[\s\\\"']*([^\s\\\"']+)", re.IGNORECASE)


def _is_autoload_not_loaded(body):
    """True when a relayed 400 says the model cannot be reached (upstream_errors.
    model_unavailable, the balancer's own rule: LM Studio's "Invalid model identifier"
    model_not_found) and the healer can load the autoload identifier (_autoload_loadable).
    LM Studio cannot JIT-load such an identifier (it is not a model key), so without this an
    unloaded one was never healed. When the body names an identifier it must be the autoload
    one; every other autoload identifier keeps today's classification."""
    model = _chat_model()
    if not model or not upstream_errors.model_unavailable(body):
        return False
    named = _NAMED_ID.search(body or "")
    if named and named.group(1) != model:
        return False
    return _autoload_loadable(model)


def _autoload_loadable(model):
    """FR-K8, the ONE predicate "the healer can load identifier `model`": the autoload engine
    carries a model_key for it (FR-K7), or it is a catalog identity of this host."""
    return _autoload_load_keys(model) is not None or _catalog_identity(model) is not None


def _autoload_load_keys(model):
    """(model_key, gpu or None) when `model` is the autoload identifier and its engine names
    the LM Studio model key to load it from (FR-K7), else None."""
    engine = _autoload_engine()
    if not engine or engine.get("model") != model or not engine.get("model_key"):
        return None
    return engine["model_key"], engine.get("gpu")


def _loopback_closed(url):
    """Whether `url` names a port of THIS machine that accepts no connection now
    (hostnet.loopback_down, the host layer's one answer: a tenth of a millisecond on Linux,
    about one on Windows, where the refused loopback connect itself costs 2 s and the healer
    asks "is it up" at every step; never more than hostnet.port_open's quarter second). False
    for every other host and for a URL with no readable port: those are asked the usual way,
    with the caller's own timeout."""
    return hostnet.loopback_down(url)


def _open_local(url, timeout):
    """_OPENER.open(url) for an "is it up" read of a local service (LM Studio's API, the
    balancer's /status). The request is marked `local_probe`, so the opener's handler
    (_DeadlineHTTPHandler) raises URLError at once for a closed loopback port, as the refused
    connect itself would after 2 s on Windows; an open one, and any other host, is read
    exactly as before, so a healthy answer needs what it always needed."""
    req = urllib.request.Request(url)
    req.local_probe = True
    return _OPENER.open(req, timeout=timeout)


def _url_ok(url, timeout=3):
    try:
        with _open_local(url, timeout):
            return True
    except Exception:
        return False


def _set_stack_state(state, detail="", cause=""):
    """Publish the resolver's progress. `cause` ("lmstudio" or "gpu") marks a failure whose
    detail the failed call surfaces as StackDown instead of its bare network error (FR-A9).
    Inside _unpublished() (the keeper's loads, on the keeper's thread) nothing is published:
    the step is only noted for the caller, so the resolver's state, its waiters and the busy
    rule never see a load that is not the resolver's."""
    note = getattr(_stack_quiet, "note", None)
    if note is not None:
        note.update(state=state, detail=detail, cause=cause)
        return
    with _stack_cv:
        _stack_state.update(state=state, detail=detail, ts=time.time(), cause=cause)
        _stack_cv.notify_all()
    print(f"igorlm: stack resolution -> {state}: {detail}", file=sys.stderr)


_stack_quiet = threading.local()         # .note: the keeper thread's unpublished last step


@contextlib.contextmanager
def _unpublished():
    """Run the healer's load path without publishing to _stack_state (on this thread only):
    yields a dict that holds the last step it would have published ({"state", "detail",
    "cause"}), for the keeper's own journal (feature_shared_lmstudio_keeper Task 3.2)."""
    _stack_quiet.note = {"state": "", "detail": "", "cause": ""}
    try:
        yield _stack_quiet.note
    finally:
        _stack_quiet.note = None


_ENGINE_DIR_MARK = ".lmstudio/extensions/backends/"     # where LM Studio keeps its engines


def _is_lmstudio_engine(argv):
    """Whether a command line is an LM Studio llama-server engine: it names a llama-server
    under LM Studio's backends directory (either path separator: one spelling is compared on
    both systems). Pure."""
    cmd = " ".join(argv or ()).replace("\\", "/")
    return _ENGINE_DIR_MARK in cmd and ENGINE_PROGRAM in cmd


def _is_orphan_engine(pid):
    """THE orphan rule, one definition for both systems: `pid` is an LM Studio llama-server
    engine (_is_lmstudio_engine), it runs as this user, and the process that started it has
    exited (hostprocs.orphaned: on Linux it was handed to init or to systemd --user; on
    Windows its recorded parent is gone or that number now names a younger process). A
    process that is gone, unreadable or another user's is never one."""
    return (_is_lmstudio_engine(hostprocs.cmdline(pid))
            and hostprocs.owner(pid) == hostprocs.me() and hostprocs.orphaned(pid))


def _orphan_engines():
    """PIDs of GPU compute processes that are orphaned LM Studio llama-server engines
    (_is_orphan_engine): the app that started them is gone, LM Studio no longer tracks them,
    and they hold VRAM no load can use. A legitimate engine's parent is the LM Studio app;
    our owned vision server is CPU-only and never appears in compute-apps."""
    orphans = []
    try:
        r = subprocess.run([NVIDIA_SMI, "--query-compute-apps=pid",
                            "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=10)
        for pid in (int(x) for x in r.stdout.split()):
            if _is_orphan_engine(pid):
                orphans.append(pid)
    except Exception:
        pass
    return orphans


def _chat_model_loaded():
    model = _chat_model()
    try:
        return any(m.get("identifier") == model and not m.get("deviceIdentifier")
                   for m in _lms_json("ps"))
    except Exception:
        return False


def _balancer_status_url():
    return BALANCER.rsplit("/v1", 1)[0] + "/status"


def _chat_load_settings(engine=_UNSET):
    """(context_length, parallel) to load the chat model with: the BALANCER's
    contract for the autoload entry's backend ('local' until a selection is saved;
    configured context_budget + limit). A reload with LM Studio's defaults silently shrank
    the context to 98,304 on 2026-08-26 and every large digest 400'd. The autoload entry's
    own fields (env-overridable) if the balancer is down. `engine` is the autoload dict the
    caller already resolved (default: read it now)."""
    if engine is _UNSET:
        engine = _autoload_engine()
    engine = engine or {"name": "local", "ctx": 0, "parallel": 1}
    try:
        with _open_local(_balancer_status_url(), 3) as r:
            for b in json.load(r).get("backends", []):
                if b.get("name") == engine["name"]:
                    ctx = b.get("configured_context_budget") or b.get("context_budget")
                    if ctx:
                        return int(ctx), int(b.get("limit") or engine["parallel"])
    except Exception:
        pass
    return engine["ctx"], engine["parallel"]


def _reap_orphans():
    """Step 1: stop orphaned GPU engines (SIGTERM; Windows ends them at once), giving the
    driver time to release their VRAM. Each is checked against the orphan rule again right
    before it is stopped, so a number reused since the listing is never signalled.
    FR-K4: where another system owns LM Studio they are only reported, never signalled."""
    orphans = _orphan_engines()
    refused = _lifecycle_refusal("signalling orphaned engines") if orphans else None
    if refused:
        print(f"igorlm: orphaned GPU engine pid(s) {', '.join(map(str, orphans))} left "
              f"alone: {refused}", file=sys.stderr)
        return
    for pid in orphans:
        if not _is_orphan_engine(pid):
            continue
        try:
            hostprocs.terminate(pid)
            _set_stack_state("reaping", f"killed orphaned GPU engine pid {pid}")
        except OSError:
            pass
        time.sleep(3)                    # let the driver actually release the VRAM


# `lms load` output meaning the GPU had no room (seen 2026-10-18 with the CUDA backend). Any
# other text is a plain failure (FR-B4's fallback); another backend's marker belongs here.
_GPU_OOM_PATTERNS = (re.compile(r"unable to allocate cuda\d* buffer"),
                     re.compile(r"cudamalloc failed: out of memory"))


def _classify_load_failure(out):
    """RT-B4: "gpu-oom" when a failed `lms load` reads as CUDA out of memory, else "other"."""
    text = out.lower() if isinstance(out, str) else ""
    return "gpu-oom" if any(p.search(text) for p in _GPU_OOM_PATTERNS) else "other"


def _local_models(ps_rows):
    """Identifiers of the models `lms ps` lists on THIS machine, the chat model aside."""
    chat = _chat_model()
    return [r.get("identifier") or r.get("modelKey") or "?" for r in ps_rows or ()
            if isinstance(r, dict) and not r.get("deviceIdentifier")
            and chat not in (r.get("identifier"), r.get("modelKey"))]


def _local_vision_ids(ps_rows):
    """Identifiers of every VISION_MODEL instance `lms ps` lists on THIS machine, any
    variant (_is_vision_row's family rule; FR-4)."""
    return [r.get("identifier") or VISION_MODEL for r in ps_rows or ()
            if _is_vision_row(r) and _variants.is_local(r)]


def _gpu_recovery_plan(ps_rows, kind):
    """FR-B3/FR-B4: what a failed chat load may do about the GPU. ("unload-vision", ids)
    names every LOCAL instance of VISION_MODEL, a hand-loaded one included (the user's
    decision of 2026-10-18); ("refuse", why) otherwise, naming the resident local models. No
    other model and no LM Link instance is ever unloaded."""
    if kind != "gpu-oom":
        return "refuse", "not a GPU out-of-memory failure"
    if ps_rows is None:
        return "refuse", "lms ps failed, so what holds the GPU is unknown"
    ids = _local_vision_ids(ps_rows)
    if ids and VISION_MODEL != _chat_model():
        return "unload-vision", ids
    return "refuse", (f"{VISION_MODEL} is not what holds the GPU; resident local models: "
                      f"{', '.join(_local_models(ps_rows)) or 'none'}")


def _chat_hold_left():
    """(seconds, detail) left of the FR-B4 hold-off; (0, "") when there is none."""
    left = _chat_hold["until"] - time.monotonic()
    return (left, _chat_hold["why"]) if left > 0 else (0, "")


def _hold_chat(why):
    """Start the FR-B4 hold-off (no retry storm) and return the failure detail naming it."""
    detail = f"{why}; no chat load is retried for {CHAT_HOLD_S} s"
    _chat_hold.update(until=time.monotonic() + CHAT_HOLD_S, why=detail)
    return detail


# ---- the catalog's healer load (feature_lmstudio_model_catalog Phase 3, Task 3.4) -----------
# "Catalog identity and instance view": ONE identity (_catalog_identity, the only caller of
# catalog.identifier_for/entry_for_identifier and of lmstudio_locate.hostname outside catalog.py)
# and ONE residency reader (catalog.instance_view over RAW `lms ps --json` rows). The healer's
# only changes are _chat_load_once (its argv now comes from _load_spec) and the catalog-only
# branch of _is_stack_failure; _load_chat, _chat_load_with_recovery and _chat_model_loaded are
# unchanged.
CATALOG_REFUSED_RC = 78                 # EX_CONFIG: a catalog load refused before `lms load`


def _catalog_identity(identifier=None, *, entry_id=None):
    """(entry, identifier) of this host's catalog instance, or None.

    By identifier: the valid catalog's visible `role: chat` entry whose identifier_for(entry,
    this host) equals `identifier` (None for a non-catalog identifier, another host's slug, a
    hidden candidate, a vision entry or an invalid catalog); where approved entries of one model
    key in different GPU classes share it, the one this machine's GPU selects (read only
    then, from the panel's cache). By `entry_id`: that visible entry
    and its identifier on this host, as the Panel shows every card. The host is
    lmstudio_locate.hostname() (G10: the short hostname); nothing else reads it."""
    entries, problems = catalog.load()
    if problems:
        return None
    candidates_on = catalog.candidates_setting(briefing_log.state_dir()).read()[0] == "on"
    host = lmstudio_locate.hostname()
    if entry_id is not None:
        found = next((e for e in catalog.visible(entries, candidates_on)
                      if e["id"] == entry_id), None)
        return (found, catalog.identifier_for(found, host)) if found else None
    found = catalog.entry_for_identifier(identifier, host, entries, candidates_on,
                                         machine=_machine_accelerator)
    return (found, identifier) if found else None


class LoadSpec(NamedTuple):
    """What _chat_load_once runs: `argv` for `lms` (None: refused, `detail` says why), the
    stack-state `detail`, the K/V `config` to merge first (catalog.load_plan's) and whether it
    is the catalog plan."""
    argv: list | None
    detail: str
    config: dict | None
    catalog: bool


def _plain_spec(model, ctx, par, note="", keyed=None):
    """Today's argv for a non-catalog identifier, byte for byte, with `ctx`/`par` from the
    caller (_chat_load_settings). With `keyed` = (model_key, gpu) (FR-K7: the autoload engine
    names the LM Studio key of an identifier that is not one) the key is loaded under the
    identifier: `lms load <key> --identifier <model> [--gpu <gpu>] [--local] --yes ...`, with
    --local when LMS_CAPS says this lms takes it (so a load never lands on an LM Link peer)."""
    if keyed is None:
        return LoadSpec(["load", model, "--yes", "--context-length", str(ctx), "--parallel",
                         str(par)],
                        f"lms load {model} --context-length {ctx} --parallel {par}{note}", None,
                        False)
    key, gpu = keyed
    argv = (["load", key, "--identifier", model] + (["--gpu", gpu] if gpu else [])
            + (["--local"] if catalog.LMS_CAPS.get("local_flag") is True else [])
            + ["--yes", "--context-length", str(ctx), "--parallel", str(par)])
    return LoadSpec(argv, f"lms {' '.join(argv)}{note}", None, False)


def _load_spec(model, ctx, par, rows=None):
    """The healer's load for `model` (Task 3.4): today's argv for any identifier that is not a
    catalog identifier of this host (the keyed argv when the autoload engine names its model
    key, FR-K7), else the catalog plan or a refusal. `rows(cmd)` reads
    `lms ps`/`lms ls` rows (default _lms_rows; None means the read failed) and is called only
    for a catalog identifier, so a non-catalog load runs no extra `lms`. In order: the files
    proven by the hash cache (EC-24), no stray projector (D-C19), the instance view's refusal
    (catalog.load_refusal: lms ps failed, EC-16, EC-09), this machine's `lms ls` row for the
    verified file (P3-1), then load_plan with LMS_CAPS (--local, D-C20). An invalid catalog
    keeps today's argv and says so in the detail."""
    rows = _lms_rows if rows is None else rows
    keyed = _autoload_load_keys(model)
    entries, problems = catalog.load()
    if problems:
        return _plain_spec(model, ctx, par, f" (the catalog is invalid, so no catalog plan "
                                            f"applies: {'; '.join(problems)[:200]})", keyed)
    ident = _catalog_identity(model)
    if ident is None:
        return _plain_spec(model, ctx, par, keyed=keyed)
    entry, identifier = ident
    return _catalog_load_spec(entry, identifier, rows)


def _catalog_load_spec(entry, identifier, rows):
    """The ONE catalog load (feature_igorlm_bench Task C2.1, NFR-C4): the LoadSpec of catalog
    `entry` as `identifier`, or its refusal, in _load_spec's order (the hash cache, a stray
    projector, the instance view, the `lms ls` row, then load_plan). The healer's _load_spec
    and the bench session's _bench_load both call it; `rows(cmd)` reads `lms ps`/`lms ls`."""
    models_dir = catalog_jobs.default_models_dir()     # the folder the Panel and the job read
    cache = catalog.read_hash_cache(briefing_log.state_dir())
    why = ("" if catalog.files_verified(entry, models_dir, cache)
           else catalog.files_refusal(entry, models_dir, cache))
    why = why or catalog.projector_reason(entry, models_dir)   # the install job's own verdict
    why = why or catalog.load_refusal(entry, catalog.instance_view(entry, identifier,
                                                                   rows("ps")),
                                      catalog.LMS_CAPS)
    target = None
    if not why:
        target, why = catalog.load_target(entry, rows("ls"))
    if why:
        return LoadSpec(None, why, None, True)
    plan = catalog.load_plan(entry, identifier, catalog.LMS_CAPS, target)
    detail = (f"lms {' '.join(plan.argv)} (catalog {entry['id']}: context and parallel are the "
              f"catalog's pins; IGORLM_CHAT_CTX/_PARALLEL and the list's budget do not "
              f"override them)")
    return LoadSpec(plan.argv, detail, plan.config, True)


def _place_pin_fields(config):
    """Merge the catalog's K/V pins into LM Studio's per-model defaults file before the load
    (catalog.apply_pin_fields; a one-time backup in the state dir). "" when done, else the
    refusal: an unpinned K/V cache at the pinned context would not fit, so a merge that fails
    is never loaded on a guess."""
    try:
        home = lmstudio_locate.locate_lmstudio()["home"]     # the home the models folder is in
    except NotImplementedError as e:
        return f"K/V pins not written: {e}; the load is refused"
    try:
        catalog.apply_pin_fields(home, config, briefing_log.state_dir())
    except (OSError, ValueError) as e:
        where = os.path.join(home, *config["path"].split("/"))
        return f"K/V pins not written to {where} ({str(e)[:60]}); the load is refused"
    return ""


def _spec_refusal(spec):
    """"" when `spec` may run (its K/V pins merged first when it has them), else why not: the
    spec's own refusal, or a K/V merge that failed (_place_pin_fields)."""
    if spec.argv is None:
        return spec.detail
    return _place_pin_fields(spec.config) if spec.config else ""


def _chat_load_once(ctx, par, model=None):
    """One `lms load` of `model` (default: the autoload model), its argv from _load_spec: a
    catalog identifier loads its catalog plan (the K/V pins merged first), anything else
    today's argv. A refusal runs no `lms` and returns (False, CATALOG_REFUSED_RC, why), which
    _chat_load_with_recovery reports as a plain chat-load failure (never gpu-oom, never
    retried). Returns (loaded, rc, output)."""
    model = _chat_model() if model is None else model
    spec = _load_spec(model, ctx, par)
    why = _spec_refusal(spec)
    if why:
        return False, CATALOG_REFUSED_RC, why
    _set_stack_state("loading-chat", spec.detail)
    rc, out = _lms(*spec.argv, timeout=900)
    return rc == 0 and _chat_model_loaded(), rc, out


def _unload_local_vision(ids):
    """`lms unload` each local VISION_MODEL instance in `ids`: (done, failed "<id> (rc=N)").
    The one unloader of vision instances: the chat OOM eviction (FR-B3) and the switch to CPU
    placement (feature_model_profiles Task 3.4) both call it; their wording, state and waits
    stay with them. Nothing is unloaded while LM Studio is held for maintenance (FR-15)."""
    if _lmstudio_disturbed():
        return [], [f"{ident} ({LMSTUDIO_HELD})" for ident in ids]
    return _lms_unload_each(ids)


def _lms_unload_each(ids):
    """`lms unload` each identifier in `ids`: (done, failed "<id> (rc=N)"); a failure's
    output goes to the journal. The vision unloader and the bench session's restore use it.
    An identifier _unload_refusal refuses (protected, no maintenance window open) runs no lms:
    it is failed as "<id> (<why>)", and the journal's kept line says so (_journal_kept)."""
    done, failed = [], []
    for ident in ids:
        why = _unload_refusal(ident)
        if why:
            failed.append(f"{ident} ({why})")
            _journal_kept(ident, why)
            continue
        rc, out = _lms("unload", ident, timeout=60)
        if rc == 0:
            done.append(ident)
            continue
        failed.append(f"{ident} (rc={rc})")
        print(f"igorlm: lms unload {ident} failed (rc={rc}): {out.strip()[-200:]}",
              file=sys.stderr)
    return done, failed


def _evict_vision(ids):
    """FR-B3: unload the local VISION_MODEL instances holding the GPU the chat model needs,
    and say so in the vision state (FR-B6), naming any unload that failed. Returns the
    failures ("<id> (rc=N)")."""
    _set_stack_state("loading-chat", f"chat load ran out of GPU memory; unloading "
                                     f"{', '.join(ids)} (vision) so the chat model fits")
    done, failed = _unload_local_vision(ids)
    detail = (f"unloaded {', '.join(done) or 'nothing'} from LM Studio so the chat model "
              "fits; vision is placed again after the chat load")
    if failed:
        detail += f"; lms unload failed for {', '.join(failed)}"
    _set_vision_state("evicted", detail)
    time.sleep(VRAM_RELEASE_S)
    return failed


def _gpu_oom_detail(why):
    """FR-B4's message: what holds the GPU, and how much VRAM is free."""
    return f"chat load ran out of GPU memory: {why}; free VRAM {_free_vram_mb()} MiB"


def _chat_load_with_recovery(ctx, par, model=None, before_retry=None):
    """(loaded, failure_detail, evicted, gpu): the chat load, retried ONCE after unloading
    vision when vision is what holds the GPU (FR-B3); any other GPU holder is named and a
    hold-off set (FR-B4). `gpu` marks a GPU-side failure. `before_retry()` runs right before
    the retried load: the keeper's lease refresh (feature_shared_lmstudio_keeper, the
    `loading` lease covers one attempt); None for every other caller."""
    ok, rc, out = _chat_load_once(ctx, par, model)
    if ok:
        return True, "", False, False
    if _classify_load_failure(out) != "gpu-oom":
        return False, f"chat load failed (rc={rc}): {out.strip()[-300:]}", False, False
    action, info = _gpu_recovery_plan(_lms_rows("ps"), "gpu-oom")
    if action != "unload-vision":
        return False, _hold_chat(_gpu_oom_detail(info)), False, True
    unload_failed = _evict_vision(info)
    if before_retry is not None:
        before_retry()
    ok, rc, out = _chat_load_once(ctx, par, model)
    if ok:
        return True, "", True, False
    if _classify_load_failure(out) != "gpu-oom":            # another failure: say which
        return (False, f"chat load failed after unloading {', '.join(info)} (rc={rc}): "
                       f"{out.strip()[-300:]}", True, False)
    rows = _lms_rows("ps")
    why = (f"still out of memory after unloading {', '.join(info)}"
           + (f" (lms unload failed for {', '.join(unload_failed)})" if unload_failed else "")
           + f"; resident local models: {', '.join(_local_models(rows)) or 'none'}")
    return False, _hold_chat(_gpu_oom_detail(why)), True, True


def _load_chat(recheck=None, unload_first=False, before_retry=None):
    """Step 3, under the GPU-placement lock (FR-B2). True iff the chat model is loaded. After
    an eviction, vision is placed again once the lock is released (under FR-B1's gate).

    The keeper's two additions (feature_shared_lmstudio_keeper Task 3.2): `recheck()` runs
    inside the lock before any `lms` (it raises keeper.Skip when a hold appeared while the
    keeper waited for the lock; with it given, a busy lock and a model someone else loaded
    meanwhile are Skips too, so no attempt is counted for a load that never ran), and
    `unload_first` unloads the chat identifier (owned by definition) before the load, so a
    drifted instance is reloaded at the healer's context and parallel. The keeper also hands
    `before_retry` (its lease refresh before the one retried load). Without them this is the
    healer's step 3 as before."""
    left, held_why = _chat_hold_left()
    if left:
        _set_stack_state("failed", f"{held_why} ({int(left) + 1} s left)", cause="gpu")
        return False
    engine = _autoload_engine()          # resolved once: ctx, parallel and model agree
    ctx, par = _chat_load_settings(engine)
    with _gpu_placement(blocking=True) as held:
        if not held:
            why = (f"the GPU-placement lock stayed busy for {GPU_LOCK_WAIT_S} s (a vision GPU "
                   "load, or another IgorLM process's chat load, holds it)")
            if recheck is not None:
                raise _keeper.Skip(why)
            _set_stack_state("failed", why, cause="gpu")
            return False
        ok, detail, evicted, gpu = _chat_load_locked(
            (ctx, par), (engine or {}).get("model", ""), recheck, unload_first, before_retry)
    if evicted and _vision_auto(_vision_slot()):   # an explicit slot is never placed here
        _kick_vision_resolution(load=True)
    if not ok:
        _set_stack_state("failed", detail, cause="gpu" if gpu else "")
    return ok


def _chat_load_locked(settings, model, recheck, unload_first, before_retry=None):
    """_load_chat's part inside the GPU-placement lock, at `settings` (context, parallel):
    (loaded, failure detail, evicted, gpu), as _chat_load_with_recovery answers."""
    ctx, par = settings
    if recheck is not None:
        recheck()
    if unload_first:
        why = _unload_chat_for_reload(model)
        if why:
            return False, why, False, False
    elif _chat_model_loaded():           # whoever held the lock loaded it
        if recheck is not None:
            raise _keeper.Skip(f"{model} was loaded meanwhile")
        return True, "", False, False
    return _chat_load_with_recovery(ctx, par, model, before_retry)


def _unload_chat_for_reload(model):
    """The keeper's reload: `lms unload <chat identifier>` (IgorLM's own instance), then
    VRAM_RELEASE_S for the driver to free its memory. "" when done, else why it failed.

    Raises:
        keeper.Skip: _unload_refusal refuses the unload: a stand-down, not a failed attempt. A
            belt only: the keeper's protected-drift rule (FR-K30) decides before the GPU lock
            and before any "reloading" record, so a protected chat model never reaches here.
    """
    why = _unload_refusal(model)
    if why:
        raise _keeper.Skip(why)
    _done, failed = _lms_unload_each([model])
    if failed:
        return f"lms unload failed for {', '.join(failed)}"
    time.sleep(VRAM_RELEASE_S)
    return ""


def _ensure_balancer():
    """Step 4: start the balancer's unit if :1235 is down. True iff it answers."""
    if _url_ok(_balancer_status_url()):
        return True
    _set_stack_state("starting-balancer", service_control.start_text(BALANCER_UNIT))
    try:
        started = service_control.start(BALANCER_UNIT)      # systemd | Task Scheduler
        if not started.ok:                  # for the journal; the answer on :1235 decides
            print(f"igorlm: balancer start: {started.message}", file=sys.stderr)
    except Exception:
        pass
    time.sleep(2)
    if not _url_ok(_balancer_status_url()):
        _set_stack_state("failed", "balancer did not come up on :1235")
        return False
    return True


def _await_balancer_healthy():
    """Step 5: the balancer holds a failed backend in a 30 s cooldown; wait for at least one
    healthy backend or the immediate retry will 503 against a healed stack."""
    deadline = time.monotonic() + STACK_SETTLE_S
    while time.monotonic() < deadline and not _balancer_has_healthy():
        time.sleep(2)


def _balancer_has_healthy():
    """True iff the balancer's /status lists at least one healthy backend."""
    try:
        with _open_local(_balancer_status_url(), 3) as r:
            return any(b.get("healthy") for b in json.load(r).get("backends", []))
    except Exception:
        return False


def _resolve_stack(force_launch=False):
    """Blocking chat-stack resolver. Returns the final state ('ready'/'failed').
    `force_launch` (doctor fix=True, the CLI --doctor) lets one LM Studio launch attempt
    through the backoff (FR-A6, EC-19). It always ends settled: a waiter (_post_chat's
    300 s _wait_stack) must never wait on a resolver that died."""
    try:
        return _resolve_stack_steps(force_launch)
    except Exception as e:       # a resolver thread's last line of defence
        _set_stack_state("failed", f"the resolver hit {type(e).__name__}: {e}")
        return "failed"


def _resolve_stack_steps(force_launch):
    """The healer's steps 1-5, in dependency order (see the comment above _CONFIG_ERROR)."""
    _reap_orphans()
    if not _url_ok(LMSTUDIO + "/models"):
        _set_stack_state("starting-server", "LM Studio's API is down: checking whether and "
                                            "how to start it")
        ok, detail = _ensure_lmstudio(force=force_launch)
        if not ok:
            _set_stack_state("failed", f"LM Studio is not running: {detail}", cause="lmstudio")
            return "failed"
    if not _chat_step():
        return "failed"
    if not _ensure_balancer():
        return "failed"
    _await_balancer_healthy()
    _set_stack_state("ready", "chat stack healthy")
    return "ready"


def _chat_step():
    """Step 3 of the resolver: load the chat model when the plan has load-chat and it is not
    loaded. While a hold is live nothing is loaded and the resolution fails with the hold's
    text (FR-K15: an IgorLM call then fails loud naming the hold). A successful load clears
    the "Free until needed" marker (the model was needed again). True when the step is done."""
    if "load-chat" not in _heal_plan(_autoload_engine(), backends.selection_source()) \
            or _chat_model_loaded():
        return True
    held = _load_hold_text()
    if held is not None:
        _set_stack_state("failed", f"{held}: IgorLM loads no chat model until it ends",
                         cause="held")
        return False
    if not _load_chat():
        return False
    _keeper.clear_freed(LEDGER_DIR)
    return True


def _kick_stack_resolution(force_launch=False):
    global _stack_thread
    with _stack_cv:
        if _stack_thread and _stack_thread.is_alive():
            return _stack_state["state"]
        # Mark BEFORE starting the thread — a waiter must never see a stale
        # 'ready' from a previous resolution and retry against a dead stack.
        _stack_state.update(state="starting", detail="", ts=time.time(), cause="")
        _stack_thread = threading.Thread(target=_resolve_stack,
                                         kwargs={"force_launch": force_launch}, daemon=True,
                                         name="igorlm-stack-resolve")
        _stack_thread.start()
        return "started"


def _kick_after_save():
    """FR-9's resolver kick after a save whose autoload identifier changed (Task 3.5), and Load
    now's. "started" when a resolution starts now. When one is already running it may have
    read the old autoload model, so a follower waits for it to end and kicks once more
    (EC-23): exactly one resolution starts after the save is on disk ("queued")."""
    if _kick_stack_resolution() == "started":
        return "started"
    running = _stack_thread

    def follow():
        if running is not None:
            running.join()
        _kick_stack_resolution()
    threading.Thread(target=follow, daemon=True, name="igorlm-stack-after-save").start()
    return "queued"


def _wait_stack(timeout):
    deadline = time.monotonic() + timeout
    with _stack_cv:
        while _stack_state["state"] not in ("ready", "failed"):
            left = deadline - time.monotonic()
            if left <= 0:
                break
            _stack_cv.wait(left)
        return _stack_state["state"] == "ready"


# ---- LM Studio lifecycle (bug_lmstudio_autostart_vram_order, Bug A) -------------------------
# The pure half (detection, the plan, the session check, backoff, the unit's outcome, the
# doctor line) is igorlm/lmstudio.py; this is the wiring: the facts it is given, the
# commands it decides on, the state file it persists across processes, and the journal.
def _lmstudio_urls():
    """The URLs LM Studio would serve here (lmstudio_owner.engine_urls): every engine
    backends.effective() admits to, plus LMSTUDIO when IGORLM_LMSTUDIO sets it explicitly
    (its default is loopback on every host). The saved connection URL is never one of them
    unless an entry uses it (H2-12)."""
    return _owner.engine_urls(LMSTUDIO if os.environ.get("IGORLM_LMSTUDIO") else None)


def _lmstudio_applies_here():
    """FR-A2: True when this host's own LM Studio serves an engine (lmstudio.this_host)."""
    return _lmstudio.applies(_lmstudio_urls())


def _detected_owner():
    """The foreign unit ref (lmstudio_owner.detect_owner) of the running LM Studio process's
    cgroup, or None. Reads the install files, the pid lock and /proc only (no command)."""
    home, insts = _lmstudio_found()
    return _owner.detect_owner(_lmstudio.process_pid(home, insts) if insts else None)


def _lmstudio_role():
    """FR-K3: this host's LM Studio role (lmstudio_owner.role): view-only, shared or own. Read
    fresh on every call (backends.toml, models.json, /proc), so a config edit or url switch
    needs no restart; the cgroup is read only when the role could still be own."""
    return _owner.host_role(_lmstudio_applies_here(), _owner.read_config(), _detected_owner)


def _lifecycle_refusal(action):
    """FR-K4, the ONE guard of the lifecycle primitives (launch, `lms server start`, Quit,
    restart/update jobs, the orphan reaper): the refusal text naming LM Studio's owner, or
    None when IgorLM may take `action` here."""
    return _owner.lifecycle_refusal(_lmstudio_role(), action)


def _protected_listed():
    """`[lmstudio] protected_identifiers` (FR-K28), read fresh as the role is."""
    return _owner.read_config().protected_identifiers


def _unload_refusal(ident):
    """Why IgorLM may not `lms unload` `ident` here now (lmstudio_owner.unload_refusal: a
    protected identifier, listed or the chat model where another system owns LM Studio, while
    no maintenance window is open), or None. Every unload path asks it: the runner, the
    keeper's reload, the bench restore and Power's unload_refusal port. The window file is
    read only for a protected identifier (NFR-K9)."""
    role, chat, listed = _lmstudio_role(), _chat_model(), _protected_listed()
    if not _owner.is_protected(ident, role, chat, listed):
        return None
    now = time.time()
    return _owner.unload_refusal(ident, role, chat, now, listed,
                                 lmstudio_jobs.window_span(LEDGER_DIR, now))


def _journal_kept(ident, why):
    """Journal a refused unload as the kept line ("igorlm: kept <id> loaded (protected):
    ..."), which never reads as an unload (Task 6.3: a monitor greps the journal for unloads)."""
    print(_owner.kept_line(ident, why), file=sys.stderr, flush=True)


def _is_protected(ident):
    """FR-K30's fact for the keeper: `ident` is protected here (window or not)."""
    return _owner.is_protected(ident, _lmstudio_role(), _chat_model(), _protected_listed())


def _lmstudio_role_doctor_lines():
    """doctor's `lm studio role` line(s) (FR-K2, FR-K16's first half): none on an own host
    with no [lmstudio] table, as before."""
    return _owner.doctor_lines(_lmstudio_role(), _owner.read_config())


# A whole launch under the lock: show-environment 5 s + reset-failed 5 s + systemd-run 15 s
# + the API wait (each poll may overrun it by a 5 s probe and a 2 s URL check) + slack.
LAUNCH_LOCK_WAIT_S = _lmstudio.LAUNCH_WAIT_S + 60
SERVER_START_WAIT_S = 30                            # API wait after `lms server start`
_LAUNCH_SPEC = statefile.StateSpec("LM Studio launch state", 1, (), lambda _roots: {"schema": 1})


def _launch_state_path():
    """lmstudio-launch.json in the state dir (its flock: lmstudio-launch.json.lock)."""
    return os.path.join(LEDGER_DIR, "lmstudio-launch.json")


def _read_launch_state():
    """The persisted launch state (attempts, last outcome, in-progress launch), shared by
    every IgorLM process on the host; empty when absent or unreadable."""
    return statefile.read_state(_launch_state_path(), _LAUNCH_SPEC) or {"schema": 1}


def _save_launch_state(state):
    try:
        statefile.save_state(_launch_state_path(), dict(state, schema=1))
    except OSError as e:
        print(f"igorlm: lmstudio launch state not saved: {e}", file=sys.stderr)


def _set_launch_state(state, detail):
    """FR-A7: every launch step in the journal, in one greppable form."""
    print(f"igorlm: lmstudio launch -> {state}: {detail}", file=sys.stderr)


def _launch_in_progress():
    """True while some IgorLM process on this host is in the middle of a launch (its
    in-progress mark is fresh and its pid alive)."""
    return _lmstudio.launch_in_progress(_read_launch_state(), time.time())


def _autostart_on():
    """FR-A10: IGORLM_LMSTUDIO_AUTOSTART=0 turns launching off (detection stays on)."""
    return os.environ.get("IGORLM_LMSTUDIO_AUTOSTART", "1") != "0"


def _clear_stale_lock_enabled():
    """Phase 3 contingency switch (NFR-6): OFF unless IGORLM_LMSTUDIO_CLEAR_STALE_LOCK=1."""
    return os.environ.get("IGORLM_LMSTUDIO_CLEAR_STALE_LOCK") == "1"


def _launcher_cmd(argv, timeout):
    """The launcher's runner for systemd-run and systemctl (bounded; (rc, output), never
    raises). One seam, so the healer's wiring is testable without starting anything. It is
    also the runner service_control's launch calls go through (show_environment,
    run_transient, kept_properties); on Windows those run no command, so it is not called."""
    return _run_capped(list(argv), timeout)


def _lmstudio_found():
    """(home, installs) for this host's LM Studio, from its own files: every installed kind,
    the one lms would wake first (FR-A1, FR-A5)."""
    home = _lmstudio.home(LMS_BIN)
    return home, _lmstudio.installs(home)


def _lmstudio_running():
    """FR-A3/FR-A5: an LM Studio process of ANY installed kind is alive for this user (its
    pid lock, else a /proc scan; ~0.03 ms when it is up, NFR-2), or its API answers."""
    home, insts = _lmstudio_found()
    if insts and _lmstudio.process_pid(home, insts):
        return True
    return _url_ok(LMSTUDIO + "/models")


def _launch_facts(insts, state, force=False, observed=None, read_owner=True):
    """LaunchFacts for now, the session left unchecked. `observed` is (running, api_up)
    when the caller already knows them; else they are probed (inside the launch lock, so a
    concurrent IgorLM process's launch is seen: FR-A5, EC-11). In the shared role (FR-K5)
    the owner unit's ActiveState is read (read only) while the API is down, unless
    `read_owner` is False (doctor runs no command)."""
    running, api_up = observed or (_lmstudio_running(), _url_ok(LMSTUDIO + "/models"))
    due, next_at = _lmstudio.next_due(state, time.time(), force)
    role = _lmstudio_role()
    shared = role.name == _owner.SHARED
    owner_state = _owner_state(role.owner) if shared and read_owner and not api_up else None
    return _lmstudio.LaunchFacts(kind=insts[0]["kind"] if insts else None,
                                 applies=role.name != _owner.VIEW_ONLY, running=bool(running),
                                 api_up=bool(api_up), session_ok=None, autostart=_autostart_on(),
                                 due=due, next_at=next_at, held=_hold_reason(), shared=shared,
                                 owner=role.owner if shared else None, owner_state=owner_state)


def _owner_state(owner):
    """The owner unit's ActiveState (`systemctl [--user] show`, read only, bounded), or None
    when there is no unit or systemctl did not answer."""
    argv = _owner.owner_state_argv(owner)
    if argv is None:
        return None
    rc, out = _launcher_cmd(argv, 5)
    return (out.strip() or None) if rc == 0 else None


def _owner_plan_text(facts, plan):
    """What an owner plan ("owner-down" / "owner-busy") says, with the configured recovery."""
    return _owner.owner_text_for(plan, facts.owner or _owner.OWNER_EXTERNAL, facts.owner_state,
                                 _owner.read_config().recovery)


LMSTUDIO_HELD = "LM Studio is held for maintenance"


def _lmstudio_disturbed():
    """A maintenance hold is live, or an LM Studio management job is past waiting-idle: no
    IgorLM path may load or unload in LM Studio now (feature_lmstudio_management FR-15). The
    vision placement's reconcile, its one GPU loader (_place_vision_on_gpu, behind the request
    path and the background retry) and its one unloader (_unload_local_vision) ask this."""
    return _hold_reason() is not None or \
        lmstudio_jobs.disturbing(lmstudio_jobs.read_record(LEDGER_DIR))


def _hold_reason():
    """The live maintenance hold's reason (lmstudio_jobs, feature_lmstudio_management FR-15),
    or None: while a management job holds LM Studio, the healer and A1 launch nothing. The
    user's hold (`igorlmctl lmstudio hold`, feature_shared_lmstudio_keeper FR-K15) holds the
    same way: no launch, no vision placement, no load."""
    now = time.time()
    hold = lmstudio_jobs.active_hold(LEDGER_DIR, now)
    if hold:
        return hold.get("reason") or "maintenance"
    user = lmstudio_jobs.active_user_hold(LEDGER_DIR, now)
    return lmstudio_jobs.hold_text(user) if user else None


def _load_hold():
    """(text, end) of the live hold that stops every IgorLM load (the healer's load-chat
    and the keeper: feature_shared_lmstudio_keeper FR-K12, FR-K15), or None: IgorLM's own
    hold (a management job's, a bench session's, the user's: lmstudio_jobs.hold_text, ending
    at its `until`) or an [lmstudio] external_hold_files path that exists (another system's
    hold file, OD-K9; its end is unknown: None)."""
    now = time.time()
    doc = lmstudio_jobs.active_hold(LEDGER_DIR, now) or \
        lmstudio_jobs.active_user_hold(LEDGER_DIR, now)
    if doc is not None:
        return lmstudio_jobs.hold_text(doc), float(doc["until"])
    text = _owner.external_hold(_owner.read_config().external_hold_files)
    return (text, None) if text else None


def _load_hold_text():
    """The text of the live hold (_load_hold), or None."""
    held = _load_hold()
    return held[0] if held else None


def _ensure_lmstudio(force=False):
    """Step 2 of the healer: make LM Studio's API answer, the right way, or say within
    seconds why not (FR-A9). Returns (ok, detail). One launcher per host at a time: the
    whole decision and launch run under the launch-state flock (FR-A5)."""
    if _url_ok(LMSTUDIO + "/models"):
        return True, "LM Studio's API answers"
    if not _state_dir_writable():           # no backoff could be kept: never launch blind
        return False, (f"the state dir {LEDGER_DIR} is not writable, so a launch could not be "
                       "coordinated or backed off; start LM Studio yourself")
    with statefile.state_lock(_launch_state_path(), timeout=LAUNCH_LOCK_WAIT_S) as held:
        if not held:
            return False, "another IgorLM process holds the LM Studio launch lock"
        return _ensure_lmstudio_locked(force)


def _launch_preview():
    """What _ensure_lmstudio(force=True) would do now, read-only: the same LaunchFacts and
    launch_plan(), with no lock, no launch and no session check (feature_lmstudio_setup_assistant
    Task 3.2: the start action's will_run and refusals). {"plan", "detail" (plan_detail()'s
    text), "in_progress" (a launch is running now), "lms" (LMS_BIN, the binary _lms runs) and
    "lms_found" (whether it exists)}."""
    home, insts = _lmstudio_found()
    state = _read_launch_state()
    facts = _launch_facts(insts, state, force=True)
    plan = _lmstudio.launch_plan(facts)
    why = _owner_plan_text(facts, plan) if plan in _lmstudio.OWNER_PLANS else facts.held or ""
    return {"plan": plan, "detail": _lmstudio.plan_detail(plan, state, time.time(), home, why),
            "in_progress": _launch_in_progress(), "lms": LMS_BIN,
            "lms_found": os.path.isfile(LMS_BIN)}


def _ensure_lmstudio_locked(force):
    """_ensure_lmstudio inside the launch lock: decide (re-reading every fact, so a
    concurrent launch is seen), then launch once, or refuse and say why."""
    home, insts = _lmstudio_found()
    state = _read_launch_state()
    facts = _launch_facts(insts, state, force)
    plan = _lmstudio.launch_plan(facts)
    method, why = "", facts.held if plan == "held" else ""
    if plan in _lmstudio.OWNER_PLANS:
        why = _owner_plan_text(facts, plan)
    if plan == "launch-app":
        rc, text = service_control.show_environment(run=_launcher_cmd)
        session_ok, why, method = _lmstudio.choose_method(rc, text, os.environ,
                                                          session=hostsession.desktop)
        if not session_ok:
            plan = "refuse:no graphical session"
    if plan == "none":
        return True, "LM Studio's API answers"
    if plan in ("launch-app", "daemon-up", "server-start", "owner-start"):
        return _attempt_launch(plan, insts, home, state, method)
    now = time.time()
    detail = _lmstudio.plan_detail(plan, state, now, home, why)
    if plan == "refuse:no graphical session":       # EC-6: counts as an attempt (backoff)
        _save_launch_state(_lmstudio.record_attempt(
            state, False, f"refused: no graphical session ({why})", now, plan=plan))
    _set_launch_state(plan.split(":", 1)[0], detail)
    return False, detail


def _launch_label(plan, method):
    """How a launch action reads in the journal, doctor and the launch state."""
    if plan == "server-start":
        return "lms server start"
    if plan == "daemon-up":
        return "lms daemon up"
    if plan == "owner-start":
        return " ".join(_owner.owner_start_argv(_lmstudio_role().owner) or ["owner start"])
    if method == _lmstudio.DIRECT:
        return "direct start (no systemd user manager)"
    return service_control.transient_text(_lmstudio.UNIT)


def _maybe_clear_stale_lock(home, state, stale):
    """Phase 3 contingency, OFF by default: before the second consecutive failed launch,
    move a stale llmster-pid.lock aside (renamed, never deleted)."""
    if stale is None or not _clear_stale_lock_enabled() or not state.get("attempts"):
        return
    moved = _lmstudio.move_stale_lock(home, time.time())
    if moved:
        _set_launch_state("stale-lock", f"moved llmster-pid.lock (pid {stale}) aside to {moved}")


def _run_launch(plan, inst, method):
    """The launch action itself. (ok, outcome); an unexpected error is an outcome too, so
    the attempt is still recorded and its in-progress mark cleared. FR-K4: every launch of
    IgorLM's own is refused where another system owns LM Studio; "owner-start" (a user
    unit owner's `systemctl --user start`, FR-K5) is the one start allowed there."""
    try:
        if plan == "owner-start":
            return _launch_owner_start()
        refused = _lifecycle_refusal(f"starting LM Studio ({plan})")
        if refused:
            return False, refused
        if plan == "server-start":
            return _launch_server_start()
        if plan == "daemon-up":
            return _launch_daemon_up()
        return _launch_app(inst, method)
    except Exception as e:       # the launch state must never be left "in progress"
        return False, f"launcher error: {type(e).__name__}: {e}"


def _attempt_launch(plan, insts, home, state, method):
    """Run ONE launch action of the preferred install, then record and journal its outcome
    (FR-A6, FR-A7). The in-progress mark lets doctor in any process show the launch, and
    holds every other lms call to the API until it ends (FR-A3). Returns (ok, detail)."""
    label = _launch_label(plan, method)
    stale = (_lmstudio.stale_lock(home, insts)
             if plan not in ("server-start", "owner-start") else None)
    _maybe_clear_stale_lock(home, state, stale)
    _save_launch_state(dict(state, in_progress={"since": time.time(), "method": label,
                                                "pid": os.getpid()}))
    _set_launch_state("launching", f"{label} (attempt {int(state.get('attempts') or 0) + 1})")
    _set_stack_state("starting-server", f"starting LM Studio: {label}")
    ok, outcome = _run_launch(plan, insts[0] if insts else None, method)
    new = _lmstudio.record_attempt(state, ok, outcome, time.time(), method=label, plan=plan,
                                   stale_lock_seen=stale is not None)
    _save_launch_state(new)
    if ok:
        _set_launch_state("up", f"{label}: {outcome}")
        return True, outcome
    detail = (f"{label}: {outcome}; next attempt in "
              f"{_lmstudio.age_text(_lmstudio.backoff(new['attempts']))}")
    if stale is not None:
        detail += f" (llmster-pid.lock named pid {stale}, not a live LM Studio)"
    _set_launch_state("failed", detail)
    return False, detail


def _await_lmstudio(t0, probe, wait=_lmstudio.LAUNCH_WAIT_S, server_started=False):
    """Wait for LM Studio's API after a launch action, at most `wait` s from t0. An early
    death read by `probe(elapsed)` ends the wait at once (FR-A6, EC-8). Once the app is
    alive but its API is still down after SERVER_START_AFTER_S, one `lms server start`.
    Returns (ok, outcome)."""
    while True:
        elapsed = time.monotonic() - t0
        if _url_ok(LMSTUDIO + "/models", timeout=2):
            return True, f"up after {elapsed:.1f} s"
        seen = probe(elapsed) if probe else None
        if seen is not None and seen.state == "dead":
            return False, seen.text
        if elapsed >= wait:
            state = seen.text if seen else "no process state"
            return False, f"API not answering on {LMSTUDIO} after {wait} s ({state})"
        server_started = _nudge_server(elapsed, server_started, wait)
        time.sleep(1)


def _nudge_server(elapsed, started, wait):
    """During a launch wait: once the app is alive but its API is still down after
    SERVER_START_AFTER_S, run `lms server start` once, within what is left of the wait.
    Returns whether it has run."""
    if started or elapsed < _lmstudio.SERVER_START_AFTER_S or not _lmstudio_running():
        return started
    if _lifecycle_refusal("`lms server start`") is None:
        _lms("server", "start", timeout=max(1.0, min(30.0, wait - elapsed)), launching=True)
    return True


def _launch_server_start():
    """EC-4: LM Studio runs with its API off. Only `lms server start`, never a second app."""
    t0 = time.monotonic()
    rc, out = _lms("server", "start", timeout=SERVER_START_WAIT_S, launching=True)
    ok, outcome = _await_lmstudio(t0, None, wait=SERVER_START_WAIT_S, server_started=True)
    if not ok and rc != 0:
        outcome = f"lms server start rc={rc}: {out.strip()[-160:]}"
    return ok, outcome


def _launch_owner_start():
    """FR-K5: a shared host whose owner is a USER unit and no LM Studio process alive: only
    `systemctl --user start <unit>` (never stop, restart or kill; never a system unit), then
    the API wait with no `lms server start` nudge."""
    argv = _owner.owner_start_argv(_lmstudio_role().owner)
    if argv is None:
        return False, "internal: only a user unit owner may be started"
    t0 = time.monotonic()
    rc, out = _launcher_cmd(argv, 15)
    if rc != 0:
        return False, f"{' '.join(argv)} failed (rc={rc}): {out.strip()[-200:]}"
    return _await_lmstudio(t0, None, server_started=True)


def _launch_daemon_up():
    """EC-7: a headless llmster install. `lms daemon up` needs no display."""
    t0 = time.monotonic()
    rc, out = _lms("daemon", "up", "--json", timeout=60, wake=True)
    if rc != 0:
        return False, f"lms daemon up failed (rc={rc}): {out.strip()[-200:]}"
    return _await_lmstudio(t0, None)


def _unit_probe(unit, elapsed):
    """The launched unit's state now (unit_outcome); "unknown" when its manager (systemctl
    on Linux) does not answer."""
    return _lmstudio.unit_outcome(_lmstudio.unit_show(unit, run=_launcher_cmd), elapsed)


def _spawn_lmstudio_direct(inst):
    """EC-20's fallback: no user manager, but the daemon's own environment has a session.
    Its own session and a log file; it stays in IgorLM's cgroup (documented)."""
    logpath = os.path.join(LEDGER_DIR, "lmstudio-launch.log")
    try:
        os.makedirs(LEDGER_DIR, exist_ok=True)
        with open(logpath, "ab") as logf:
            return subprocess.Popen(_lmstudio.direct_argv(inst), cwd=inst["cwd"],
                                    stdin=subprocess.DEVNULL, stdout=logf,
                                    stderr=subprocess.STDOUT,
                                    **hostprocs.detached_kwargs()), None
    except OSError as e:
        return None, f"direct start failed: {e}"


def _launch_app(inst, method):
    """FR-A4: the desktop app as the transient unit, kept after it ends so an early death
    stays readable (service_control.run_transient(collect=False): on Linux reset-failed
    first, so the previous attempt's failed unit does not block the name, then
    _lmstudio.launch_argv(); on Windows a supervisor of its own outside the daemon's Job
    Object), or EC-20's direct start."""
    t0 = time.monotonic()
    if method == _lmstudio.DIRECT:
        proc, why = _spawn_lmstudio_direct(inst)
        if proc is None:
            return False, why
        return _await_lmstudio(t0, lambda el: _lmstudio.popen_outcome(proc.poll(), el))
    started = service_control.run_transient(
        _lmstudio.UNIT, _lmstudio.direct_argv(inst), log_path=None,
        description=_lmstudio.DESCRIPTION, cwd=inst["cwd"], collect=False, run=_launcher_cmd)
    if not started.ok:
        return False, started.message
    return _await_lmstudio(t0, lambda el: _unit_probe(_lmstudio.UNIT, el))


def _lmstudio_doctor_line(api_up, n_ids, error):
    """doctor's `lm studio` line (FR-A7): UP, or DOWN with the launcher's state. Reads
    files and /proc only; it never runs a command."""
    home, insts = _lmstudio_found()
    state, now = _read_launch_state(), time.time()
    pid = _lmstudio.process_pid(home, insts) if insts else None
    facts = _launch_facts(insts, state, observed=(bool(pid), api_up), read_owner=False)
    plan = _lmstudio.launch_plan(facts)
    owner_text = _owner_plan_text(facts, plan) if plan in _lmstudio.OWNER_PLANS else ""
    return _lmstudio.doctor_line({"api_up": api_up, "n_ids": n_ids, "url": LMSTUDIO,
                                  "error": error, "plan": plan,
                                  "kind": facts.kind, "pid": pid, "state": state, "now": now,
                                  "home": home, "lms": LMS_BIN, "held": facts.held,
                                  "owner": facts.owner or "", "owner_text": owner_text,
                                  "launch_how": service_control.transient_text(_lmstudio.UNIT),
                                  "launch_log": service_control.log_text(_lmstudio.UNIT)})


def _read_capped(rawfile, budget=None, *, model_key):
    """Read a raw-output file into the local model's window: whole if it fits,
    else head 60% + tail 40% with a LOUD omission marker. Returns (fed, note). `budget` is
    the window in chars; None is _window_chars(model_key), and a refit passes the
    engine-measured one. `model_key` is required (H2-10); None only with a budget."""
    size = os.path.getsize(rawfile)
    budget = _window_chars(model_key) if budget is None else budget
    with open(rawfile, errors="replace") as f:
        if size <= budget:
            return f.read(), ""
        head = f.read(int(budget * 0.6))
        f.seek(max(0, size - int(budget * 0.4)))
        tail = f.read()
    fed = (head + "\n... ⚠ MIDDLE OMITTED (output exceeded the local model's "
           "window) ...\n" + tail)
    return fed, (f"⚠ OUTPUT TRUNCATED ({size:,} bytes; middle omitted) — "
                 "treat as partial coverage. ")


# feature_search_output FR-7: the server lists every hit itself (search_hits.py), so the
# model writes only a short synthesis over the listing. IGORLM_SEARCH_LISTING=0 gives
# search main's prose answer back, with main's prompt, kept here byte for byte.
SEARCH_SYSTEM = (
    "You are IgorLM, a distillation engine. You are given ripgrep output "
    "(file:line:text, with -C context lines). The server lists every hit under your "
    "answer itself (files, counts and line numbers), so do not list or quote hits. Answer "
    "the question in at most 6 lines: say which hits matter for it and why, citing each "
    "as file:line. If no hit is relevant, say exactly that — never guess. Be compact: the "
    "caller pays for every token."
)
SEARCH_SYSTEM_NO_LISTING = (
    "You are IgorLM, a distillation engine. You are given ripgrep output "
    "(file:line:text, with -C context lines). Answer the question by listing the "
    "RELEVANT hits as file:line with a short verbatim quote each, grouped by file. "
    "Ignore irrelevant matches. If nothing relevant is present, say exactly that — "
    "never guess. Be compact: the caller pays for every token."
)
SEARCH_CLEW_HINT = (" If a clew dossier is attached, use it for callers/callees/definition "
                    "and cite its file:line.")
CLEW_SYSTEM = (
    "You are IgorLM, a distillation engine. You are given results from `clew`, a "
    "code-structure index (JSON: symbol dossiers with signature, file, line span, "
    "callers, callees, threads, locks, requirements, body; and/or search hits). "
    "Answer the question using ONLY these results. Name symbols exactly and cite "
    "file:line from the JSON. If the results carry a staleness warning, say so in "
    "one line. If the answer is not present, say exactly that — never guess. Be "
    "compact: the caller pays for every token."
)
COMMIT_SYSTEM = (
    "You write git commit messages in Conventional Commits style from a diff. "
    "Output ONLY the message: a subject line '<type>(<scope>): <summary>' under 72 "
    "chars, a blank line, then 2-8 bullet lines stating WHAT changed and WHY, drawn "
    "strictly from the diff. No markdown fences, no commentary."
)


# The path rule is worded after locate's (locate.py) and added to digest by D5 of
# bug_bench_unverified_citations: dig-06 cited `/quarry/orders.py` for the header
# `=== FILE: <corpus>/sources/quarry/orders.py ===`.
DIGEST_PATH_RULE = "Copy each file's path exactly from its === FILE: header."
DIGEST_SYSTEM_NUMBERED = (
    "You are IgorLM, a distillation engine. Answer the question using ONLY the "
    "provided content. Cite file and line numbers (file:line) for every claim — the "
    f"content has TAB-separated line numbers. {DIGEST_PATH_RULE} If the answer is not "
    "present, say exactly that — never guess. Be compact: the caller pays for every token."
)
DIGEST_SYSTEM_PLAIN = (
    "You are IgorLM, a distillation engine. Answer the question using ONLY the "
    "provided content. Support every claim with the file name and a short VERBATIM "
    "quote — do NOT invent line numbers; the content is not line-numbered. "
    f"{DIGEST_PATH_RULE} If the answer is not present, say exactly that — never guess. "
    "Be compact."
)
RUN_SYSTEM = (
    "You are IgorLM, a distillation engine. Answer the question using ONLY the "
    "command output provided. Quote the exact relevant output lines verbatim as "
    "evidence. If the answer is not present, say exactly that — never guess. "
    "Be compact: the caller pays for every token."
)


# ---- the evidence pack and the one answer tail ------------------------------------------
# feature_evidence_pack: after the model answers (and after any grounding gate passed),
# digest, search, clew_digest and clew_explore append the lines the answer cites, read by
# evidence.py from what the model was fed (digest) or from disk inside the call's scope
# (search, the clew tools). Default on; IGORLM_EVIDENCE=0 turns it off server-wide, and
# evidence.pick_arm holds out a random share of calls for the A/B the user decided on
# 2026-10-12. The arm and the block's stats go into the call's ledger row.
CUT_OFF_MARKER = "\n⚠ ANSWER CUT OFF at max_answer_tokens — it may be incomplete."
# Worded by its parts: "cite exact file:start-end ranges" drew a literal "file:1-616" and bare
# "line 521" (live 2026-10-12, 0 of 3 single-file digests parseable; this wording: 3 of 3).
EVIDENCE_PROMPT = (" The server appends the lines you cite, verbatim, after your answer, so "
                   "write every citation as the file's path, a colon and its exact line range "
                   "(start-end), and do not paste code.")
_HIT_PATH_RE = re.compile(r"^(.+?):\d+:", re.M)     # a ripgrep match line: path:N:text
# A path clew's JSON names. The one escape read is `\\` (JSON for one backslash): the separator
# in a path a clew on Windows may write (`"file": "src\\a.py"`, unverified: no clew there yet).
_CLEW_FILE_RE = re.compile(r'"(?:file|path)":\s*"((?:[^"\\]|\\\\)+)"')


def _clew_files(text):
    """The files a clew result names in a "file" or "path" field, in order."""
    return [name.replace("\\\\", "\\") for name in _CLEW_FILE_RE.findall(text)]


def _cut_off(text, finish):
    """The answer, with the cut-off marker when the model stopped at max_answer_tokens."""
    return text + CUT_OFF_MARKER if finish == "length" else text


class _Evidence:
    """One call's evidence pack: its A/B arm (evidence.pick_arm, noted for the ledger row),
    its caps (the environment, read once per call) and the line source the tool sets once
    it knows what the model was fed. Only the `on` arm adds the prompt sentence and the
    block, so the holdout arm's request and answer are exactly the shipped ones."""

    def __init__(self, wanted):
        self.caps = _evidence.read_caps()
        try:
            self.arm = _evidence.pick_arm(wanted, LEDGER_DIR)
        except Exception as e:                    # the A/B must never cost a call
            print(f"igorlm: evidence A/B arm failed ({type(e).__name__}: {e}); evidence "
                  "stays at its default", file=sys.stderr)
            self.arm = _evidence.ARM_ON if wanted and self.caps.on else _evidence.ARM_OFF
        self.source, self.stale = None, False
        self.verified = []                        # (file, start, end) of each ✓ citation
        _call_facts(evidence_arm=self.arm, evidence_chars=0)

    @property
    def on(self):
        return self.arm == _evidence.ARM_ON

    def system(self, prompt):
        """`prompt` plus the evidence sentence when this call's evidence is on (FR-9)."""
        return prompt + EVIDENCE_PROMPT if self.on else prompt

    def from_memory(self, fed):
        """Quote only what the model was fed: _gather's {path: (lines, total)}."""
        self.source = _evidence.MemoryLines(fed)

    def from_disk(self, roots, known, display_base=None, fresh=""):
        """Read cited lines from disk under `roots`, only from the `known` files (those the
        model was shown; None: any), which also resolve bare file names. A clew freshness
        note (`fresh`) that warns marks the lines as possibly moved: every warning
        clew_state.freshness_note writes raises STALE, and only those do."""
        if self.on:
            self.source = _evidence.DiskLines(roots, known, self.caps.scan_bytes, display_base)
            self.stale = "STALE" in answer_signals.flags(fresh)

    def from_clew(self, root, fed, fresh):
        """The clew tools: the repo root; quotable are only the files the clew results fed
        name in a "file"/"path" field. A path mentioned inside a JSON string (a dossier
        body) names a file the model never saw."""
        self.from_disk([root], _clew_files(fed), root, fresh)

    def block(self, text, finish, only=None):
        """The block for the model's `text`, its stats noted for the ledger row; "" when
        off. `only` keeps just those citations (search's listing owns the rest). NEVER
        raises: a fault here must not cost the answer."""
        if not (self.on and self.source is not None):
            return ""
        try:
            block, stats = _evidence.build(text, self.source, finish=finish,
                                           stale=self.stale, caps=self.caps, only=only,
                                           keep=self.verified)
        except Exception as e:                    # the answer survives without its block
            why = f"{type(e).__name__}: {e}"
            print(f"igorlm: evidence failed ({why}); answer kept without it",
                  file=sys.stderr)
            _call_facts(evidence_error=why[:80])
            return ""
        _call_facts(**stats)
        return block


class _Listing(NamedTuple):
    """search's part of the shared tail (feature_search_output)."""
    block: str                          # the hits block, "" when the listing is off
    only: "list | None"                 # the citations left to the evidence pack (None: all)
    counterfactual: "int | None"        # chars Claude's own grep would have shown


def _answer_tail(head, text, finish, row, ev=None, listing=None):
    """The ONE success tail of digest, search, clew_digest and clew_explore, run after every
    gate passed. In order: the evidence block, built from the model's own text (so a
    citation cut off mid-number is still recognisable); the cut-off marker; out = head +
    text + search's hits block + evidence block; the ledger row charged len(out). Both blocks
    are part of what Claude receives, so their chars come out of the call's avoided tokens,
    which search counts against its `listing.counterfactual` (FR-10) instead of every source
    byte. _tracked appends the footer after this returns, so the footer stays the last line.
    The ✓ citations go to the gate journal as `cite` records (feature_igorlm_share_boost
    FR-7), which changes no byte of the answer. row = (tool, source_bytes, usage, ms, note)."""
    only = listing.only if listing is not None else None
    block = ev.block(text, finish, only) if ev is not None else ""
    out = head + _cut_off(text, finish) + (listing.block if listing else "") + block
    tool, source_bytes, usage, ms, note = row
    worth = listing.counterfactual if listing is not None else None
    _ledger(tool, source_bytes, usage, len(out), ms, note,
            None if worth is None else worth // 4 - len(out) // 4)
    if ev is not None and ev.verified:
        _journal_cites(ev.verified)
    return out


# ---- tools -----------------------------------------------------------------------
@_tool()
@_tracked
def digest(paths: list[str], question: str, model: str = "fast",
           line_numbers: bool = True, max_answer_tokens: int = 2000,
           evidence: bool = True) -> str:
    """Read files, directories or globs SERVER-SIDE and answer a question about them — the
    content never enters your context; a directory reads every text file below it. Use
    instead of Read whenever you need understanding rather than exact text to edit
    (orientation reads, 'how does X work', 'where is Y handled', log/doc analysis). Returns
    a compact answer with citations.
    model: 'fast' (no reasoning, default) or 'smart' (reasoning, for judgment calls).
    evidence: append the cited lines, read verbatim by the server (default on; pass
    false when you need only locations). Pass absolute paths: the shared daemon refuses
    relative ones (`~/x` is fine).
    """
    refused = _relative_paths_refusal(paths)
    if refused:
        return refused
    expansion = _expand_paths(paths)
    gathered = _gather(paths, line_numbers, model_key=model, expansion=expansion)
    if gathered[0] is None:
        return gathered[2]
    ev = _Evidence(evidence and line_numbers)
    system = ev.system(DIGEST_SYSTEM_NUMBERED) if line_numbers else DIGEST_SYSTEM_PLAIN

    def build(budget):
        content, total, note, fed = (gathered if budget is None
                                     else _regather(paths, line_numbers, budget, expansion))
        return _Attempt([{"role": "system", "content": system},
                         {"role": "user", "content": f"{content}\n\nQUESTION: {question}"}],
                        len(content), (total, note, fed))

    try:
        (text, usage, ms, finish), (total, note, fed), refit = _chat_fitted(
            model, build, max_answer_tokens)
    except Exception as e:
        return _err(e, tool="digest")
    ev.from_memory(fed)                           # the accepted window only (EC-11)
    if not text:
        _ledger_fail("digest", "EmptyAnswer", "empty answer from local model", ms, note[:80])
        return "IGORLM ERROR: empty answer from local model — do the work yourself instead."
    head = refit + (note + "\n\n" if note else "") + _note(usage)
    return _answer_tail(head, text, finish, ("digest", total, usage, ms, note[:80]), ev)


LOCATE_BUDGET_S = 60                    # IGORLM_LOCATE_BUDGET_S: queueing, prefill and decode
LOCATE_ANSWER_TOKENS = 300
LOCATE_MAX_HITS = 20
LOCATE_RETRY_MIN_S = 10                 # budget a whole-file retry needs left to be tried
LOCATE_EXCERPTED = 3                    # excerpted ranges the row names


def _locate_budget():
    """locate's wall-clock budget in seconds (IGORLM_LOCATE_BUDGET_S, read per call)."""
    try:
        value = float(os.environ.get("IGORLM_LOCATE_BUDGET_S") or LOCATE_BUDGET_S)
    except ValueError:
        return LOCATE_BUDGET_S
    return value if value > 0 else LOCATE_BUDGET_S


def _locate_hits(max_hits):
    """max_hits clamped to 1..LOCATE_MAX_HITS (8 when it is not a number)."""
    try:
        return max(1, min(int(max_hits), LOCATE_MAX_HITS))
    except (TypeError, ValueError):
        return 8


def _locate_narrow_chars():
    """The narrowing threshold in chars (IGORLM_LOCATE_NARROW_CHARS, read per call): a
    whole-file feed over it is narrowed to keyword windows that fit it; 0 turns narrowing
    off; a malformed or negative value keeps the default (narrow.BUDGET)."""
    try:
        value = int(os.environ.get("IGORLM_LOCATE_NARROW_CHARS") or _narrow.BUDGET)
    except ValueError:
        return _narrow.BUDGET
    return value if value >= 0 else _narrow.BUDGET


@_tool()
@_tracked
def locate(paths: list[str], question: str, max_hits: int = 8, excerpt: bool = False) -> str:
    """WHERE is something: returns only verified `path:START-END  label` ranges (a few words
    each, absolute paths, no prose), so you Read just those lines with offset/limit instead
    of a whole file or region. Every range is checked against the lines the model was given;
    anything it cannot verify is dropped. excerpt=True also returns the located lines'
    text, verbatim from the file (up to 40 lines / 2,400 chars): use it for "show me the
    lines" instead of a follow-up Read. Fast model, a 60 s budget and a 200 KB input cap; a
    larger input is narrowed to the lines around the question's keywords. paths: files,
    directories or globs; a directory reads every text file below it. For HOW something
    works use digest. Pass absolute paths: the shared daemon refuses relative ones (`~/x`
    is fine).
    """
    refused = _relative_paths_refusal(paths)
    if refused:
        return refused
    cap = min(_max_input_chars("fast") - PROMPT_FRAMING, view_policy.locate_max_input())
    expansion = _expand_paths(paths)
    gathered = _gather(paths, True, cap, model_key="fast", expansion=expansion)
    if gathered[0] is None:
        return gathered[2]
    return _locate_call(paths, question, _locate_hits(max_hits),
                        _locate_plan(paths, question, cap, gathered, expansion), bool(excerpt))


# ---- narrowing (feature_offset_gaps_round2 Phase 1) -------------------------------------
# A whole-file feed over IGORLM_LOCATE_NARROW_CHARS (40,000) is replaced by the keyword
# windows narrow.plan picks within it (and within the cap): the files are read whole for
# the scan (at most narrow.SCAN_CHARS per call), the windows keep their true line numbers,
# and locate.answer verifies against them (WindowLines). No keyword, no hit, nothing that
# fits: today's whole-file feed. A narrowed pass that verifies nothing is retried once on
# the whole files when LOCATE_RETRY_MIN_S of the budget is left (FR-1.3).
class _Feed(NamedTuple):
    """One locate pass's input: _gather's (content, total, note, fed), and how to rebuild it
    at a refit budget in chars (_chat_fitted)."""
    gathered: tuple
    regather: object


class _LocatePlan(NamedTuple):
    """What locate feeds: the first pass, the whole-file feed a retry falls back to (None
    when the first pass is already the whole-file feed), and the row's narrowing facts."""
    first: _Feed
    whole: "_Feed | None"
    facts: dict


class _Scan(NamedTuple):
    """The files read whole for the keyword scan: [(path, lines)], the _Expansion they came
    from (its notes go on the feed, as _gather's do), and the files past the call's scan
    budget (not scanned, named loudly)."""
    files: list
    expansion: _Expansion
    unscanned: list


def _scan_file(fp, left):
    """(lines, chars read) of one whole file for the scan, or None past `left` chars. An
    unreadable file raises OSError (the caller then feeds whole files)."""
    if os.path.getsize(fp) > left:
        return None
    with open(fp, errors="replace") as f:
        text = f.read(left + 1)
    if len(text) > left:
        return None
    lines = text.split("\n")
    if lines[-1] == "":
        lines.pop()                     # the newline ending the last line, as _shown_lines
    return lines, len(text)


def _locate_scan(paths, expansion=None):
    """_Scan of `paths` (expanded by _expand_paths, as _gather does; `expansion`, when given,
    is the call's own), within narrow.SCAN_CHARS; None when a file cannot be read now (the
    whole-file feed stands)."""
    exp = _expand_paths(paths) if expansion is None else expansion
    files, unscanned, left = [], [], _narrow.SCAN_CHARS
    for fp in exp.files:
        try:
            read = _scan_file(fp, left)
        except OSError:
            return None
        if read is None:
            unscanned.append(fp)
            continue
        files.append((fp, read[0]))
        left -= read[1]
    return _Scan(files, exp, unscanned)


def _narrow_note(narrowed, scan):
    """The narrowed feed's note: the expansion's notes (as _gather's), what was shown of how
    much, the files not shown, and a loud TRUNCATED line for files past the scan budget."""
    notes = _expansion_notes(scan.expansion)
    shown = (f"narrowed to {narrowed.windows} keyword window"
             f"{'' if narrowed.windows == 1 else 's'} ({len(narrowed.content):,} of "
             f"{narrowed.scanned_chars:,} chars scanned)")
    if narrowed.missed:
        shown += "; no keyword window shown for " + _cap_list(narrowed.missed, unit="files")
    notes.append(shown)
    if scan.unscanned:
        notes.append(f"⚠ INPUT TRUNCATED — not scanned for keywords (over the "
                     f"{_narrow.SCAN_CHARS // 2 ** 20} MB scan budget): "
                     + _cap_list(scan.unscanned, unit="files")
                     + ". Treat the answer as PARTIAL coverage.")
    return " | ".join(notes)


def _narrowed_gather(scan, question, budget):
    """_gather's (content, total, note, fed) for the keyword windows within `budget`, or
    None when nothing narrows."""
    narrowed = _narrow.plan(scan.files, question, budget)
    if narrowed is None:
        return None
    return (narrowed.content, len(narrowed.content), _narrow_note(narrowed, scan),
            narrowed.fed), narrowed.windows


def _locate_plan(paths, question, cap, gathered, expansion=None):
    """_LocatePlan: the whole-file feed (`gathered`, today's path) when it is within the
    narrowing threshold, narrowing is off, or nothing narrows; else the keyword windows,
    within the threshold and the cap, with the whole-file feed kept for the retry. Every
    feed reads the call's one `expansion` (_expand_paths) when given."""
    def whole_regather(budget):
        return _regather(paths, True, budget, expansion)
    whole = _Feed(gathered, whole_regather)
    facts = {"narrow": "off", "narrow_chars": 0, "full_chars": gathered[1], "windows": 0}
    threshold = _locate_narrow_chars()
    if not threshold or gathered[1] <= threshold:
        return _LocatePlan(whole, None, facts)
    facts["narrow"] = "none"
    scan = _locate_scan(paths, expansion)
    first = _narrowed_gather(scan, question, min(threshold, cap)) if scan else None
    if first is None:
        return _LocatePlan(whole, None, facts)

    def regather(budget):                       # a refit narrows again, smaller
        again = _narrowed_gather(scan, question, budget)
        return whole_regather(budget) if again is None else again[0]
    facts.update(narrow="hit", narrow_chars=first[0][1], windows=first[1])
    return _LocatePlan(_Feed(first[0], regather), whole, facts)


class _Pass(NamedTuple):
    """One locate model call and what it located: the _locate.Located answer, the chars
    fed, the feed's note, the model's usage and ms, and the refit's header line."""
    located: _locate.Located
    total: int
    note: str
    usage: dict
    ms: int
    refit: str


def _locate_pass(feed, question, hits, deadline, excerpt):
    """_Pass for one feed, under `deadline` seconds (queueing, refit and retry included)."""
    system = _locate.system_prompt(hits)

    def build(window):
        content, total, note, fed = feed.gathered if window is None else feed.regather(window)
        return _Attempt([{"role": "system", "content": system},
                         {"role": "user", "content": f"{content}\n\nQUESTION: {question}"}],
                        len(content), (total, note, fed))
    (text, usage, ms, _), (total, note, fed), refit = _chat_fitted(
        "fast", build, LOCATE_ANSWER_TOKENS, deadline=deadline)
    return _Pass(_locate.answer(text, fed, hits, excerpt), total, note, usage, ms, refit)


def _summed(first, second):
    """`second` with the token counts and ms of both passes added (one row per call)."""
    usage = dict(second.usage)
    for key in ("prompt_tokens", "completion_tokens"):
        usage[key] = (first.usage.get(key) or 0) + (second.usage.get(key) or 0)
    return second._replace(usage=usage, ms=first.ms + second.ms)


def _locate_retry(plan, question, hits, budget, t0, excerpt, first):
    """(the pass to answer with, a note line): the whole-file retry of a narrowed pass that
    located nothing, when LOCATE_RETRY_MIN_S of the budget is left; else the narrowed pass,
    saying why there was no retry."""
    if plan.whole is None or first.located.hits:
        return first, ""
    left = budget - (time.monotonic() - t0)
    if left < LOCATE_RETRY_MIN_S:
        return first, (f"the keyword windows located nothing; {max(0, left):.0f} s of the "
                       "budget left, too little for a whole-file retry\n")
    _call_facts(narrow="retry")
    retried = _locate_pass(plan.whole, question, hits, left, excerpt)
    return (_summed(first, retried),
            "the keyword windows located nothing; retried on the whole files\n")


def _excerpted_fact(located):
    """The row's `excerpted`: at most LOCATE_EXCERPTED [path, first, last], paths clipped."""
    return [[answer_signals.clip_path(p, answer_signals.CITED_PATH_CHARS), a, b]
            for p, a, b in located.excerpted[:LOCATE_EXCERPTED]]


def _locate_call(paths, question, hits, plan, excerpt=False):
    """locate after its gather: the model under the budget (a narrowed pass, then at most
    one whole-file retry), then parse, verify, shape, excerpt; one ledger row with honest
    avoided tokens (FR-6, FR-1.6); the kept ranges journaled as cites."""
    budget, t0 = _locate_budget(), time.monotonic()
    _call_facts(**plan.facts)
    try:
        first = _locate_pass(plan.first, question, hits, budget, excerpt)
        done, retry_note = _locate_retry(plan, question, hits, budget, t0, excerpt, first)
    except DeadlineExceeded as e:
        _err(e, tool="locate")
        return (f"IGORLM ERROR: locate exceeded its {budget:g} s budget (queueing, prefill "
                "and decode) — do the work yourself instead: Read the lines you need directly "
                "with offset/limit; ranged Reads and Bash views of these paths pass the gates "
                "for 10 minutes.")
    except Exception as e:
        return _err(e, tool="locate")
    found = done.located
    out = (done.refit + retry_note + (done.note + "\n" if done.note else "")
           + _note(done.usage) + found.text)
    _call_facts(excerpt_chars=found.excerpt_chars, excerpted=_excerpted_fact(found))
    _ledger("locate", done.total, done.usage, len(out), done.ms, done.note[:80],
            _locate.avoided(done.total, found.read_chars, len(out)))
    _journal_cites((h.path, h.start, h.end) for h in found.hits)
    return out


# feature_offset_gaps_round2 Phase 2: a script whose combined output (stdout and stderr) is at
# most IGORLM_PASSTHROUGH_BYTES comes back verbatim, with no model call: 59% of calls had
# that little output and still paid for a model to restate it. 0 turns it off. An env knob
# only, so the tool's schema (and its description) stays as it was.
PASSTHROUGH_BYTES = 2_000
PASSTHROUGH_KIND = "passthrough"        # the ledger row's `kind`; the analyzer reads this value


def _passthrough_limit():
    """The pass-through threshold in bytes (IGORLM_PASSTHROUGH_BYTES, read per call): an
    output of at most this many bytes is returned as it is; 0 turns pass-through off; a
    malformed or negative value keeps the default (PASSTHROUGH_BYTES)."""
    try:
        value = int(os.environ.get("IGORLM_PASSTHROUGH_BYTES") or PASSTHROUGH_BYTES)
    except ValueError:
        return PASSTHROUGH_BYTES
    return value if value >= 0 else PASSTHROUGH_BYTES


def _passed_through(code, rawfile, size, limit, script):
    """run_and_digest's answer for an output within the pass-through limit: the exit code,
    a one-line tag, the raw-output path and the output itself, verbatim (undecodable bytes
    replaced; "(no output)" when empty). The question goes nowhere. The ledger row says
    `passthrough`: no local tokens, nothing avoided (a small output costs Claude what it
    costs), no model time, and no flags or citations (_outcome_fields reads none from a
    command's own output)."""
    _call_facts(raw_path=rawfile)
    with open(rawfile, encoding="utf-8", errors="replace", newline="") as f:   # \r kept
        text = f.read() or "(no output)"
    out = (f"exit code: {code}\n(passed through: output under {limit:,} bytes, no model call)\n"
           f"full raw output: {rawfile}\n\n{text}")
    _ledger("run_and_digest", size, {}, len(out), 0, script[:60], avoided=0,
            kind=PASSTHROUGH_KIND)
    return out


class _NoBash(OSError):
    """There is no bash to run a script with on this machine."""


def _bash():
    """The bash run_and_digest's scripts run in (hosttools.bash: `bash` on PATH on Linux, Git
    for Windows' bash on Windows, never the WSL launcher; $IGORLM_BASH overrides), so "a bash
    script" means the same on both systems. Raises _NoBash naming the fix when there is
    none."""
    path = hosttools.bash()
    if path is None:
        raise _NoBash(f"run_and_digest needs bash and found none: {hosttools.BASH_FIX}")
    return path


def _run_to_file(script, timeout_s, fd):
    """Run `script` in bash (_bash) with its combined output streamed straight to the open
    file descriptor `fd`, never buffered in RAM. Returns the exit code; a script still running
    at `timeout_s` is killed with everything it started (hostprocs.stop_tree: its background
    jobs and pipelines too, so nothing keeps running or holds the raw file open) and recorded
    as a Timeout failure, and gives None."""
    with os.fdopen(fd, "w", errors="replace") as sink:
        # hosttools.command: the script reaches bash as written (Git for Windows' bash
        # would otherwise read every `\\` in it as one backslash).
        proc = hostprocs.start_tree(hosttools.command([_bash(), "-c", script]), stdout=sink,
                                    stderr=subprocess.STDOUT)
        try:
            return proc.wait(timeout_s)
        except subprocess.TimeoutExpired:
            hostprocs.stop_tree(proc)
            proc.wait()
            _ledger_fail("run_and_digest", "Timeout", f"script exceeded {timeout_s}s timeout",
                         0, script[:60])
            return None
        except BaseException:               # an interrupt: never leave the script running
            hostprocs.stop_tree(proc)
            proc.wait()
            raise


@_tool()
@_tracked
def run_and_digest(script: str, question: str, timeout_s: int = 120,
                   model: str = "fast", max_answer_tokens: int = 2000) -> str:
    """Run a bash script SERVER-SIDE and answer a question about its output — the
    raw output never enters your context. Use instead of Bash whenever the output
    will be large and you only need conclusions (test runs, log greps, build output,
    diagnostic sweeps). Multi-line scripts are fine. Returns exit code + distilled
    answer (with verbatim quotes as evidence) + the path to the full raw output."""
    fd, rawfile = _new_raw_file("run-", ".out")
    try:
        code = _run_to_file(script, timeout_s, fd)
        if code is None:
            return (f"IGORLM ERROR: script exceeded {timeout_s}s timeout; "
                    f"partial output (if any): {rawfile}")
        size = os.path.getsize(rawfile)
        limit = _passthrough_limit()
        if limit and size <= limit:
            return _passed_through(code, rawfile, size, limit, script)
        window = _read_capped(rawfile, model_key=model)
        _call_facts(raw_path=rawfile)
    except OSError as e:
        return f"IGORLM ERROR: {e}"

    def build(budget):
        fed, note = window if budget is None else _read_capped(rawfile, budget, model_key=model)
        return _Attempt([{"role": "system", "content": RUN_SYSTEM},
                         {"role": "user", "content": f"COMMAND OUTPUT (exit code {code}):\n"
                                                     f"{fed}\n\nQUESTION: {question}"}],
                        len(fed), (fed, note))

    try:
        (text, usage, ms, finish), (fed, note), refit = _chat_fitted(
            model, build, max_answer_tokens)
    except Exception as e:
        return _err(e, tool="run_and_digest")
    if not text:
        _ledger_fail("run_and_digest", "EmptyAnswer",
                     "empty answer from local model", 0, script[:60])
        return (f"IGORLM ERROR: empty answer from local model; "
                f"raw output: {rawfile}")
    out = (f"exit code: {code}\n{refit}{note}full raw output: {rawfile}\n\n{_note(usage)}"
           f"{_cut_off(text, finish)}")
    # Honesty: Claude's Bash tool would NOT have ingested unbounded output — the
    # harness diverts large results to disk. Count at most 50KB as avoided source.
    _ledger("run_and_digest", len(fed), usage, len(out), ms, script[:60],
            avoided=min(size, 50_000) // 4 - len(out) // 4)
    return out


# ---- describe_image: one call, one budget, one ledger row per exit ---------------------
LANE_OWN, LANE_LMSTUDIO = "own", "lmstudio"


class _VisionLane:
    """Vision requests in flight, in arrival order, per engine kind (LANE_OWN: our engine;
    LANE_LMSTUDIO: an LM Studio instance). Our engine has one slot, so a request cut at the
    budget while an EARLIER one to it was still in flight never left the queue: its error
    then says 'queue', not 'inference' (EC-8). Every endpoint holds a ticket, so "never stop
    or unload what is answering" is one busy() call (feature_model_profiles register 3.4)."""

    def __init__(self):
        self._lock = threading.Lock()
        self._seq = 0
        self._active = {}                 # ticket -> kind

    def enter(self, kind=LANE_OWN):
        with self._lock:
            self._seq += 1
            self._active[self._seq] = kind
            return self._seq

    def leave(self, ticket):
        with self._lock:
            self._active.pop(ticket, None)

    def queued(self, ticket):
        """True while an earlier request to the same engine kind is still in flight."""
        with self._lock:
            kind = self._active.get(ticket)
            return any(t < ticket and k == kind for t, k in self._active.items())

    def busy(self, kind=None):
        """True while a request is in flight: to `kind` (LANE_OWN for the reaper), or to any
        engine when None."""
        with self._lock:
            return any(kind is None or k == kind for k in self._active.values())


_vision_lane = _VisionLane()


@contextlib.contextmanager
def _engine_request(base):
    """Bracket one vision request with a lane ticket of its engine's kind. A request to OUR
    engine (its queue position, and 'busy' for the reaper) also restarts the engine's idle
    clock when it ends, however it ends (gate M1: idle used to count from the request's
    start). A request to LM Studio holds an LM Studio ticket, so a placement switch never
    unloads the instance answering it. Yields the ticket."""
    own = base == _own_base()
    ticket = _vision_lane.enter(LANE_OWN if own else LANE_LMSTUDIO)
    try:
        yield ticket
    finally:
        _vision_lane.leave(ticket)
        if own:
            _own["last"] = time.time()


def _vision_budget_s():
    """describe_image's wall-clock budget in seconds (IGORLM_VISION_BUDGET_S, FR-6)."""
    return max(1, _env_int("IGORLM_VISION_BUDGET_S", VISION_BUDGET_DEFAULT_S))


def _budget_left(t0, budget, now=None):
    """Seconds left of a budget that started at monotonic time t0; never negative."""
    now = time.monotonic() if now is None else now
    return max(0.0, budget - (now - t0))


def _budget_error(stage, elapsed, budget):
    """FR-6's loud error: the stage the budget ran out in, and after how long."""
    return (f"IGORLM ERROR: describe_image ran out of its {budget:.0f} s budget at stage "
            f"'{stage}' after {elapsed:.0f} s (IGORLM_VISION_BUDGET_S) — retry shortly, "
            "or do the work yourself instead.")


def _timeout_stage(base, queued):
    """The stage a request cut at the budget was in."""
    if base == LMSTUDIO:
        return "lmstudio"
    return "queue" if queued else "inference"


def _ms_since(t0):
    return int((time.monotonic() - t0) * 1000)


class _VisionFailure(Exception):
    """A loud describe_image refusal: `kind` for the ledger row, `msg` for the caller."""

    def __init__(self, kind, msg):
        super().__init__(msg)
        self.kind, self.msg = kind, msg


class _VisionCall:
    """One describe_image request and its wall-clock budget, counted from entry (t0)."""

    def __init__(self, t0, messages, max_tokens):
        self.t0, self.messages, self.max_tokens = t0, messages, max_tokens
        self.budget = _vision_budget_s()
        self.deadline = t0 + self.budget

    def left(self):
        return _budget_left(self.t0, self.budget)

    def out_of_budget(self, stage):
        return _VisionFailure("BudgetExceeded", _budget_error(
            stage, time.monotonic() - self.t0, self.budget))


def _vision_fail(kind, msg, t0, note=""):
    """Every describe_image IGORLM ERROR exit goes through here: exactly one ok:false
    ledger row, with ms measured from entry (FR-7). Returns msg."""
    _ledger_fail("describe_image", kind, msg, _ms_since(t0), note)
    return msg


def _image_messages(fp, question):
    """The chat messages carrying one image file (as a data: URL) and the question."""
    ext = os.path.splitext(fp)[1].lower().lstrip(".") or "png"
    if ext == "jpg":
        ext = "jpeg"
    with open(fp, "rb") as f:
        b64 = base64.b64encode(f.read()).decode()
    return [
        {"role": "user", "content": [
            {"type": "image_url",
             "image_url": {"url": f"data:image/{ext};base64,{b64}"}},
            {"type": "text", "text": question},
        ]},
    ]


def _vision_post(call, ep, extra=None):
    """One inference request inside the call's budget; returns _chat's (text, usage, ms,
    finish). A request still running when the budget ends has its connection closed, so it
    does not outlive the call, and becomes a _VisionFailure naming the stage."""
    base, model_id = ep
    left = call.left()
    if left < 1:
        raise call.out_of_budget("resolve")
    with _engine_request(base) as ticket:
        try:
            return _chat(None, call.messages, call.max_tokens, base=base, model_id=model_id,
                         extra=extra, timeout=left)
        except DeadlineExceeded:
            queued = _vision_lane.queued(ticket)
            raise call.out_of_budget(_timeout_stage(base, queued)) from None


def _await_vision(call):
    """Kick a load=True resolution and wait for it within the call's budget. A
    download-only pass that was already running (the boot check) is followed by a load
    pass. True iff ready."""
    _kick_vision_resolution(load=True)
    ready = _wait_vision(min(90, call.left()))
    if not ready and _vision_state["state"] == "downloaded":
        _kick_vision_resolution(load=True)     # download-only pass finished; now load
        ready = _wait_vision(min(60, call.left()))
    return ready


def _vision_recover(call):
    """Nothing serves VISION_MODEL, or it failed to load: resolve it, then answer on the
    resolved endpoint. While resolution is unfinished or failed, answer via any loaded
    vision-capable stand-in. Returns (text, usage, ms, note)."""
    ep = _vision_endpoint() if _await_vision(call) else None
    if ep is not None:
        text, usage, ms, _ = _vision_post(call, ep)
        return text, usage, ms, f"(self-resolved: {_vision_state['detail']})\n"
    if call.left() < 1:
        raise call.out_of_budget("resolve")
    st, rec = dict(_vision_state), _own_ram["rec"]
    fb = _vision_fallback_model()
    if not fb:
        raise _VisionFailure(*_vision_unavailable(st, rec))
    text, usage, ms, _ = _vision_post(call, (LMSTUDIO, fb), extra={"reasoning_effort": "none"})
    return text, usage, ms, _vision_stand_in_note(fb, st, rec)


def _vision_unavailable(st, rec):
    """(kind, text) of describe_image's refusal when nothing serves vision and no stand-in
    answers (bug_vision_cpu_host_ram Task 2.2). Pure over the resolution state `st` and the
    host-RAM gate's record `rec`: a refusal that still stands gives HostMemoryLow and its own
    text (no "retry shortly": waiting frees no memory); anything else keeps the generic text."""
    if vision_ram.standing(rec, st) is not None:
        return vision_ram.KIND, vision_ram.refusal_text(rec["verdict"])
    return "VisionUnavailable", (
        f"IGORLM ERROR: vision model unavailable; self-resolution {st['state']}: "
        f"{st['detail']} — retry shortly, or do the work yourself instead.")


def _vision_stand_in_note(fb, st, rec):
    """The note on an answer from the stand-in `fb`. Pure; it names a standing host-RAM
    refusal (FR-3), and is otherwise today's note."""
    why = f": {st['detail']}" if vision_ram.standing(rec, st) is not None else ""
    return (f"(answered by fallback vision model {fb}; {VISION_MODEL} resolution: "
            f"{st['state']}{why})\n")


def _vision_answer(call):
    """(text, usage, ms, note) for one call. When nothing serves the model, placement is
    resolved BEFORE the first request (FR-2); a load failure on the way is still recovered
    (the safety net). Raises _VisionFailure for each loud refusal. A vision slot other than
    "auto" has its own path, which never resolves, falls back or JIT-loads."""
    slot = _vision_slot()
    if not _vision_auto(slot):
        return _vision_slot_answer(call, slot)
    ep = _vision_endpoint()
    if ep is None:
        return _vision_recover(call)
    if ep[0] == _own_base():
        _maybe_retry_gpu()                 # FR-15: GPU chosen, served on the CPU for now
    try:
        text, usage, ms, _ = _vision_post(call, ep)
    except urllib.error.HTTPError as e:
        detail = _http_detail(e)
        if not _is_load_failure(e.code, detail):
            raise _VisionFailure("HTTPError", f"IGORLM ERROR: local stack HTTP {e.code}: "
                                 f"{detail[:300]} — do the work yourself instead.") from None
        return _vision_recover(call)       # the vision model could not load after all
    return text, usage, ms, ""


def _vision_slot_answer(call, slot):
    """(text, usage, ms, note) on the slot's model, posted only while `lms ps` lists it
    settled (_pick_vision_endpoint raises otherwise); an HTTP error is loud, never a
    resolution, a stand-in or a JIT load (FR-10)."""
    ep = _pick_vision_endpoint(False, False, slot, _lms_rows("ps"))
    try:
        text, usage, ms, _ = _vision_post(call, ep)
    except urllib.error.HTTPError as e:
        raise _VisionFailure("HTTPError", f"IGORLM ERROR: local stack HTTP {e.code} from "
                                          f"vision model {slot}: {_http_detail(e)[:300]} — do "
                                          "the work yourself instead.") from None
    return text, usage, ms, ""


@_tool()
@_tracked
def describe_image(path: str, question: str = "Describe this image precisely, "
                   "including any visible text, error messages, and UI state.",
                   max_answer_tokens: int = 1200) -> str:
    """Analyze an image file SERVER-SIDE with a local vision model — the image bytes
    never enter your context. Use for screenshots saved to disk (error dialogs, UI
    states, plots) instead of Reading the image. One pasted screenshot costs ~100x
    more context than this tool's text answer."""
    t0 = time.monotonic()
    fp = os.path.expanduser(path)
    name = os.path.basename(fp)
    if not os.path.isfile(fp):
        return _vision_fail("FileNotFoundError", f"IGORLM ERROR: no such file: {path}", t0,
                            name)
    size = os.path.getsize(fp)
    if size > 8_000_000:
        return _vision_fail("ImageTooLarge",
                            f"IGORLM ERROR: image is {size/1e6:.1f} MB (cap 8 MB)", t0, name)
    try:
        call = _VisionCall(t0, _image_messages(fp, question), max_answer_tokens)
        with _lms_deadline(call.deadline):           # probes count against the budget too
            text, usage, ms, note = _vision_answer(call)
    except _VisionFailure as f:
        return _vision_fail(f.kind, f.msg, t0, name)
    except Exception as e:                  # any other failure: loud, and ledgered by _err
        return _err(e, tool="describe_image", ms=_ms_since(t0), note=name)
    if not text:
        return _vision_fail("EmptyAnswer", "IGORLM ERROR: empty answer from vision model",
                            t0, name)
    out = note + _note(usage) + text
    # Base64 bytes/4 wildly overstates what Claude's vision tokenizer would have
    # charged; use the vision model's own prompt_tokens as the honest proxy.
    _ledger("describe_image", size, usage, len(out), ms, name,
            avoided=usage.get("prompt_tokens", 0) - len(out) // 4)
    return out


@_tool()
@_tracked
def draft(instruction: str, out_path: str, context_paths: list[str] = [],
          model: str = "fast", overwrite: bool = False,
          max_tokens: int = context_fit.DRAFT_ANSWER_TOKENS) -> str:
    """Generate a file from a decided spec SERVER-SIDE and write it to disk — the
    content never enters your context; review it afterwards with targeted reads or
    a diff. Use for boilerplate, scaffolds, configs, docstrings, repetitive code.
    Do NOT use for novel core logic — the local model needs review there and you
    would pay to read it all anyway. Refuses to overwrite unless overwrite=true. Pass
    absolute paths: the shared daemon refuses relative ones (`~/x` is fine)."""
    refused = _relative_paths_refusal([out_path] + list(context_paths))
    if refused:
        return refused
    dst = os.path.expanduser(out_path)
    # lexists: a DANGLING symlink must trip the guard too, or we'd silently write
    # through it to wherever it points (confirmed CRITICAL in review).
    if os.path.lexists(dst) and not overwrite:
        return f"IGORLM ERROR: {out_path} exists; pass overwrite=true to replace"
    gathered, expansion = ("", 0, "", {}), None
    if context_paths:
        expansion = _expand_paths(context_paths)
        gathered = _gather(context_paths, line_numbers=False, model_key=model,
                           expansion=expansion)
        if gathered[0] is None:
            return gathered[2]

    def build(budget):
        ctx, total, note, _ = (gathered if budget is None
                               else _regather(context_paths, False, budget, expansion))
        material = f"REFERENCE MATERIAL:\n{ctx}\n\n" if context_paths else ""
        return _Attempt([{"role": "system", "content":
                          "You produce exactly one file. Output ONLY the raw file content — "
                          "no markdown fences, no commentary, no preamble."},
                         {"role": "user", "content":
                          f"{material}FILE TO PRODUCE ({out_path}):\n{instruction}"}],
                        len(ctx), (total, note))

    try:
        (text, usage, ms, finish), (total, note), refit = _chat_fitted(model, build, max_tokens)
    except Exception as e:
        return _err(e, tool="draft")
    if not text:
        return "IGORLM ERROR: empty draft from local model"
    if finish == "length":
        return ("IGORLM ERROR: draft hit the max_tokens ceiling — the file would "
                "be TRUNCATED mid-content. Nothing was written. Raise max_tokens or "
                "split the file.")
    if text.startswith("```"):
        lines = text.split("\n")
        if lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines)
    # Atomic write: temp file in the destination directory, then os.replace().
    # Replaces a symlink ITSELF rather than writing through it, and a failure
    # mid-write can never destroy an existing file.
    d = os.path.dirname(dst) or "."
    os.makedirs(d, exist_ok=True)
    tfd, tmp = tempfile.mkstemp(dir=d, prefix=".igorlm-")
    try:
        with os.fdopen(tfd, "w") as f:
            f.write(text)
        os.replace(tmp, dst)
    except OSError as e:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        return f"IGORLM ERROR: write failed: {e}"
    head = "\n".join(f"  {l}" for l in text.split("\n")[:5])
    # The reference material's own note (a cut or unmatched context path) reaches the caller:
    # until 2026-10-14 it was dropped, so a draft written from cut material looked whole.
    out = (refit + (note + "\n" if note else "") + _note(usage)
           + f"wrote {dst} ({len(text):,} bytes, {len(text.splitlines())} lines)\n"
           f"first lines:\n{head}\n"
           f"Review with a diff or targeted read — do NOT re-read the whole file.")
    # draft's savings are OUTPUT tokens Claude did not generate (billed ~5x input).
    _ledger("draft", total + len(text), usage, len(out), ms, out_path)
    return out


@_tool()
@_tracked
def search(pattern: str, paths: list[str], question: str, regex: bool = True,
           context: int = 2, ignore_case: bool = False, all_files: bool = True,
           model: str = "fast", max_answer_tokens: int = 1500, evidence: bool = True) -> str:
    """Grep SERVER-SIDE (ripgrep) across files/dirs/globs and answer a question about
    the hits — raw matches never enter your context. Use instead of `grep -rn` /
    Grep for 'where is X handled / used / defined' sweeps. Returns a short answer over
    a grep-like listing the server builds from EVERY hit: each file with its hit count,
    line numbers and verbatim hit lines (capped, loudly), and `no hits:` for searched
    paths that matched nothing; when nothing matches, it says exactly what was searched.
    regex=false treats the pattern as a fixed string.
    ignore_case=true matches regardless of case, like `grep -i` — use it whenever an
    identifier might be spelled pyWidget / pywidget / PyWidget.
    all_files=true (default) gives `grep -rn` parity: hidden files and files listed in
    .gitignore ARE searched. Set false to honour ripgrep's own ignore rules.
    evidence: show the hit lines' text (default on; pass false when you need only files,
    counts and line numbers). Pass absolute paths: the shared daemon refuses relative ones
    (`~/x` is fine), and a path that does not exist is named on a NOT SEARCHED line."""
    refused = _relative_paths_refusal(paths)
    if refused:
        return refused
    targets, missing = _search_targets(paths)
    if not targets:
        return "IGORLM ERROR: no such paths: " + ", ".join(repr(p) for p in paths)
    rg, grep = _search_engines()
    if not rg and not grep:
        return f"IGORLM ERROR: {NO_SEARCH_ENGINE}"
    # The engine is given each path as a Unix tool takes it (hosttools.slashed: forward
    # slashes on Windows, where the engines join what they walk with `/`), so every path in
    # the raw output has one separator. Everything said to the caller names `targets`.
    engine_targets = [hosttools.slashed(t) for t in targets]
    if rg:
        # -H forces the filename on EVERY line. Without it a single explicit file target
        # yields bare "12:code" lines, the distiller cannot cite file:line, and it answers
        # "no relevant hits found" over a rawfile that plainly has matches (2026-09-08).
        cmd = [rg, "-n", "-H", "--no-heading", "--color", "never", f"-C{max(0, context)}",
               *hosttools.RIPGREP_ARGS]     # Windows: one separator in every printed path
        # ripgrep's DEFAULTS skip .gitignore'd files, hidden files and binaries, but this
        # tool sells itself as a replacement for `grep -rn`, which skips none of them. The
        # defaults silently turn a real hit into "no matches" — a false negative the caller
        # cannot tell from a genuine absence. Measured 2026-09-08 on a 3-hit fixture: rg
        # returned 1 where grep -rn returned 3, dropping a hidden-dir and a .gitignore'd file.
        if all_files:
            cmd += ["--no-ignore", "--hidden", "--glob", "!.git/"]
        if ignore_case:
            cmd.append("-i")
        cmd += ["-e", pattern] + ([] if regex else ["-F"]) + ["--"] + engine_targets
    else:
        # The walk skips compiled Python, unless a target is itself named *.pyc (that call
        # runs as before): see _GREP_WALK_SKIPS.
        cmd = [grep, "-rnH", f"-C{max(0, context)}"] + _grep_walk_skips(targets) \
              + (["-E"] if regex else ["-F"]) + (["-i"] if ignore_case else []) \
              + ["-e", pattern, "--"] + engine_targets
    mode = _search_hits.describe_mode(regex, ignore_case, bool(rg) and not all_files)
    fd, rawfile = _new_raw_file("search-", ".out")
    os.close(fd)
    cap = RAW_MAX_BYTES
    try:
        # stderr is deliberately kept OUT of the rawfile. Merged into stdout (as it was
        # until 2026-09-08) an engine warning reaches the model as if it were search
        # output, and the model faithfully summarises it as "no hits found" — a silent
        # false negative. Engine complaints must surface as errors, never as results.
        # The raw file is capped at RAW_MAX_BYTES (FR-9): _run_engine stops the engine there.
        def _run(c):
            run = _run_engine(c, rawfile, cap)
            return run if rg else _grep_notices_apart(run, rawfile)
        r = _run(cmd)
        stderr = (r.stderr or "").strip()
        # An ERE engine that meets PCRE syntax only WARNS, matches nothing and exits 1 —
        # indistinguishable from "no matches". Measured 2026-09-08:
        #   /usr/bin/grep -rnE -e '(?i)foo'  ->  "warning: ? at start of expression", rc=1
        # ripgrep's default engine likewise rejects look-around (rc=2). The PCRE engine
        # handles both, so retry there once before believing an empty result. An older grep
        # (3.0, the one Git for Windows ships) does not even warn: it matches nothing and
        # exits 1 in silence, so a pattern holding `(?` is retried there too.
        if regex and (stderr or "(?" in pattern) and os.path.getsize(rawfile) == 0:
            alt = list(cmd)
            if rg and "--pcre2" not in alt:
                alt.insert(1, "--pcre2")
            elif not rg and "-E" in alt:
                alt[alt.index("-E")] = "-P"
            if alt != cmd:
                r_alt = _run(alt)
                if not (r_alt.stderr or "").strip():
                    cmd, r, stderr = alt, r_alt, ""      # PCRE understood the pattern
                else:
                    r = _run(cmd)                        # keep the original, truthful error
                    stderr = (r.stderr or "").strip()
        size = os.path.getsize(rawfile)
        # Both of these return WITHOUT the rawfile path, so nothing can ever read it —
        # keeping it only grows the directory. (rc==1 with no output is ripgrep/grep for
        # "no matches", not an error.)
        if r.returncode == 1 and size == 0:
            _unlink_quiet(rawfile)
            if stderr:
                return ("IGORLM ERROR: the search engine reported a problem AND matched "
                        "nothing, so this is NOT a confirmed absence — fix and re-run:\n"
                        + stderr[:500])
            tip = ""
            if not ignore_case and pattern.islower():
                tip = (" — pattern is all lower-case and the search was CASE-SENSITIVE; "
                       "retry with ignore_case=True before concluding it is absent")
            return (_absence_report(pattern, targets, mode) + tip
                    + ("\n" + _not_searched_line(missing).rstrip("\n") if missing else ""))
        if r.returncode > 1:
            with open(rawfile, errors="replace") as f:
                head = f.read(300)
            _unlink_quiet(rawfile)
            return f"IGORLM ERROR: search failed (rc={r.returncode}): {stderr[:300] or head}"
        fed, note = _read_capped(rawfile, model_key=model)
        # The header notes the window does not decide, kept apart so a refit keeps them.
        extra = _raw_cap_note(cap) if r.capped else ""
        if stderr:
            extra += f"⚠ engine wrote to stderr, results may be PARTIAL: {stderr[:200]} "
        nlines = fed.count("\n")
        _call_facts(raw_path=rawfile, nlines=nlines)
    except (OSError, subprocess.TimeoutExpired) as e:
        return f"IGORLM ERROR: {e}"
    run = _SearchRun(pattern, targets, rawfile, size, fed, note + extra, nlines, max(0, context),
                     mode, tuple(_HIT_PATH_RE.findall(fed)), extra=extra, missing=tuple(missing),
                     capped=r.capped)
    return _search_answer(run, question, model, max_answer_tokens, evidence)


NO_SEARCH_ENGINE = ("search needs ripgrep (rg) or grep and found neither: install ripgrep "
                    "and put rg on PATH (on Windows, installing Git for Windows is enough: "
                    "its grep is used)")


def _search_engines():
    """(rg, grep): the path of each search engine this machine has, None for one it lacks.
    ripgrep on PATH is preferred, as always; grep is the fallback (hosttools.find: on PATH,
    and on Windows the grep Git for Windows installs, which it leaves off PATH). grep is
    only looked for when there is no rg."""
    rg = hosttools.on_path("rg")        # PATH only, and a program the system can start
    return rg, (None if rg else hosttools.find("grep"))


class _EngineRun(NamedTuple):
    """What _run_engine reports of one ripgrep/grep run."""
    returncode: int             # the engine's; 0 when it was stopped at the cap (it had output)
    stderr: str
    capped: bool                # stopped at the cap: the raw file holds only the first part


def _copy_capped(src, sink, cap):
    """Copy the byte stream `src` into `sink` until EOF or `cap` bytes, whichever comes first,
    ending on a whole line (EC-18: a line the cap would cut is left out). When not even one
    whole line fits, the first `cap` bytes are kept, cut mid-line, rather than nothing. True
    when the cap stopped it."""
    written = line_end = 0
    while True:
        chunk = src.read1(65536)
        if not chunk:
            return False
        if written + len(chunk) > cap:
            nl = chunk.rfind(b"\n", 0, cap - written)
            if nl >= 0:
                sink.write(chunk[:nl + 1])
                line_end = written + nl + 1
            elif line_end == 0:                 # one line longer than the cap
                sink.write(chunk[:cap - written])
                return True
            sink.truncate(line_end)
            return True
        sink.write(chunk)
        nl = chunk.rfind(b"\n")
        if nl >= 0:
            line_end = written + nl + 1
        written += len(chunk)


# What the grep fallback's walk skips. grep reports each binary file's match on stderr, and
# search then flags a complete result PARTIAL (live 2026-10-14: `grep: …/__pycache__/…pyc:
# binary file matches`); ripgrep skips binary files without a word. A file named *.pyc is
# compiled Python, always binary (NUL bytes in its header); the skip goes by name, so a text
# file misnamed *.pyc is the one text hit it can hide. -I would skip every binary file, but
# it also drops, with nothing on stderr, a text line holding a non-UTF-8 byte (in a UTF-8
# locale) and every hit after a NUL past grep's first buffer; LC_ALL=C would cure the first
# and change what `.`, `\w` and ignore_case match. Every other binary file keeps grep's
# notice, as on main.
_GREP_WALK_SKIPS = ("--exclude=*.pyc",)


def _grep_walk_skips(targets):
    """_GREP_WALK_SKIPS, unless the caller named a .pyc: --exclude also skips a file named on
    the command line, and a file the caller named is always searched."""
    return [] if any(t.endswith(".pyc") for t in targets) else list(_GREP_WALK_SKIPS)


# An older grep's notice of a binary file that matched, which it writes among its results.
_OLD_BINARY_NOTICE = re.compile(rb"^Binary file (.+) matches\r?\n", re.M)


def _grep_notices_apart(run, rawfile):
    """`run` with an older grep's binary-file notices taken out of `rawfile` and put where a
    newer grep writes them: on stderr, in its words (`grep: <file>: binary file matches`).

    grep 3.5 and later reports a binary file that matched on stderr, and search then flags
    the result PARTIAL. Before 3.5 the line `Binary file <file> matches` goes to stdout,
    among the hits: it reached the model as a search result and nothing was flagged. Git for
    Windows ships grep 3.0, so that is every grep-fallback search on Windows (and on a Linux
    whose grep is that old). Only a line that is exactly that notice and names an existing
    file is moved (a hit line starts `<file>:<line>:`); a grep that words it in another
    language is left as it was. Raises OSError when the raw file cannot be rewritten."""
    with open(rawfile, "rb") as f:
        data = f.read()
    if b"Binary file " not in data:
        return run
    notices = []

    def _take(m):
        name = m.group(1).decode(errors="replace")
        if not os.path.isfile(name):
            return m.group(0)
        notices.append(f"grep: {name}: binary file matches\n")
        return b""

    kept = _OLD_BINARY_NOTICE.sub(_take, data)
    if not notices:
        return run
    with open(rawfile, "wb") as f:
        f.write(kept)
    return run._replace(stderr=run.stderr + "".join(notices))


def _kill_engine(proc):
    """Kill a search engine this call started and still holds (the timeout, or a failed
    copy), through the host layer so its return code reads as a kill on both systems
    (hostprocs.killed); nothing when it has already exited."""
    if proc.poll() is None:
        try:
            hostprocs.kill(proc.pid)
        except OSError:
            pass                            # it exited between the check and the kill


def _run_engine(cmd, rawfile, cap, timeout=120):
    """Run a search engine with stdout into `rawfile`, at most `cap` bytes of it (FR-9), and
    stderr kept apart. At the cap the engine is terminated: the hits parse reads no further,
    and one search on 2026-10-14 wrote 617 MB in 4 s. Past `timeout` seconds the engine is
    killed and subprocess.TimeoutExpired raised, as subprocess.run(timeout=) did."""
    # hosttools.command: Git for Windows' grep splits its command line by its own rules, and
    # would otherwise expand the pattern as a file pattern and drop its backslashes.
    proc = subprocess.Popen(hosttools.command(cmd), stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE,
                            env=hosttools.unix_env())     # a UTF-8 locale where it has none
    err, expired = [], threading.Event()

    def _expire():
        expired.set()
        _kill_engine(proc)              # its pipes close, so the copy below sees EOF

    drain = threading.Thread(target=lambda: err.append(proc.stderr.read()), daemon=True)
    drain.start()
    timer = threading.Timer(timeout, _expire)
    timer.daemon = True                 # a pending timer must never hold up a daemon shutdown
    timer.start()
    capped = copied = False
    try:
        with proc.stdout, open(rawfile, "wb") as sink:
            capped = _copy_capped(proc.stdout, sink, cap)
        copied = True
    finally:
        if capped:
            proc.terminate()            # the cap: nothing downstream reads further
        elif not copied:
            _kill_engine(proc)          # the copy failed: never leave the engine running
        proc.wait()                     # still under the timer
        timer.cancel()
        drain.join()
        proc.stderr.close()
    # A timer that fired just after the engine exited on its own killed nothing: only a run the
    # kill ended (hostprocs.killed: SIGKILL, or the host layer's kill code on Windows) is a
    # timeout.
    if expired.is_set() and not capped and hostprocs.killed(proc.returncode):
        raise subprocess.TimeoutExpired(cmd, timeout)
    stderr = b"".join(err).decode(errors="replace")
    return _EngineRun(0 if capped else proc.returncode, stderr, capped)


def _raw_cap_note(cap):
    """FR-9's header note for a raw output the engine was stopped at."""
    return (f"⚠ OUTPUT TRUNCATED: the search engine was stopped at {cap:,} bytes of raw output "
            "(the hits listed cover only that part; narrow the paths or pattern for the rest) ")


# ---- search after its engine (feature_search_output) ----------------------------------
# The engine above runs through _run_engine, which caps the raw file at RAW_MAX_BYTES
# (bug_search_context_overflow FR-9). After it: the hits are parsed from the FULL raw file, the
# model writes a short synthesis, and the server appends the grep-like hits block
# (search_hits.render) through the shared tail. The ledger credits one grep's worth of
# output, SEARCH_COUNTERFACTUAL_CHARS, the cap the analyzer's M4 uses (eff_classify.SEARCH_CAP,
# bound by a parity test because the daemon does not import the analyzer); until 2026-10-12
# it credited up to 100 KB. effectiveness.CLAIM_BREAKS dates that change as an A4 series
# break, from the first row carrying `claim_cap`.
#
# One owner per citation, so no line is quoted twice: the hits block owns every citation of
# a file with hits (`*` and its context when it is a hit or context line, else `unverified`:
# the model never saw that line). A citation of a file without hits is the evidence pack's
# when a clew dossier was attached (it quotes the dossier's files from disk, after the hits
# block), else the hits block marks it `unverified`. The hits' text is evidence: it follows
# the call's evidence arm (the `evidence` argument, IGORLM_EVIDENCE and the A/B holdout),
# and without it the block keeps every count and line number.
SEARCH_COUNTERFACTUAL_CHARS = 30_000


class _SearchRun(NamedTuple):
    """What search's engine left for the steps after it."""
    pattern: str
    targets: list
    raw: str                    # the raw hits file
    size: int                   # its size in bytes
    fed: str                    # what the model is fed (the capped window)
    note: str                   # the header's warnings
    nlines: int
    context: int                # the -C the engine ran with
    mode: tuple                 # search_hits.describe_mode words
    shown: tuple = ()           # the files whose hits the model was fed (_HIT_PATH_RE)
    clew_files: tuple = ()      # the files the attached clew dossier names
    extra: str = ""             # the notes in `note` the window does not decide (raw cap, stderr)
    missing: tuple = ()         # the given paths that do not exist (FR-6)
    capped: bool = False        # the engine was stopped at RAW_MAX_BYTES (FR-9)


def _absence_report(pattern, targets, mode):
    """FR-6: a search that matched nothing names what it searched (paths, pattern kind, case
    rule, file rule), so the absence can be trusted without a re-sweep. It still starts
    `no matches`, the wording the analyzer's NOT_FOUND flag reads."""
    return (f"no matches for {pattern!r} in {len(targets)} path(s): "
            f"{_cap_list(targets, unit='paths')} ({', '.join(mode)})")


def _search_messages(pattern, fed, question, listing):
    """The model's messages: the synthesis prompt while the listing is on, main's otherwise."""
    system = (SEARCH_SYSTEM if listing else SEARCH_SYSTEM_NO_LISTING) + SEARCH_CLEW_HINT
    return [{"role": "system", "content": system},
            {"role": "user", "content": f"SEARCH RESULTS for {pattern!r}:\n{fed}\n\n"
                                        f"QUESTION: {question}"}]


def _parse_hits(run):
    """The raw output's hits while the listing is on (IGORLM_SEARCH_LISTING), their
    counts noted for the row; None when it is off or the raw file cannot be parsed, and
    search then answers as main did. NEVER raises."""
    if not _search_hits.listing_enabled():
        return None
    try:                        # the raw text is kept for FR-9 up to the env-tuned block size
        hits = _search_hits.parse(run.raw, run.targets,
                                  keep_raw=_search_hits.read_caps().chars,
                                  raw_truncated=run.capped)
    except Exception as e:                        # the answer must survive without a listing
        print(f"igorlm: search hits not parsed ({type(e).__name__}: {e}); answering "
              "without the listing", file=sys.stderr)
        return None
    facts = {"hits_total": hits.total, "hit_files": len(hits.files)}
    if hits.partial:
        facts["hits_partial"] = True              # the parse or raw cap cut the counts (FR-8)
    _call_facts(**facts)
    return hits


def _with_clew(run, clew, fresh, budget=None, *, model_key):
    """`run` with the clew dossier `clew` attached to what the model is fed, when it fits the
    window (`budget` chars; None is the usual one for `model_key`, required, H2-10), and the
    files the dossier names. A refit re-checks it against the refit budget (EC-10)."""
    if budget is None:
        budget = _window_chars(model_key)
    if not clew or len(run.fed) + len(clew) >= budget:
        return run
    fed = (f"{run.fed}\n\n=== clew dossier for {run.pattern} (code index: definition, "
           f"callers, callees) ===\n{clew}")
    return run._replace(fed=fed, note=run.note + "clew dossier attached. " + fresh,
                        clew_files=tuple(_clew_files(clew)))


def _refit_run(run, budget):
    """`run` with its window re-read at a refit budget: the fed text, its note (the raw-cap and
    stderr notes kept), its line count (noted for the row) and the files it shows."""
    fed, note = _read_capped(run.raw, budget, model_key=None)
    nlines = fed.count("\n")
    _call_facts(nlines=nlines)
    return run._replace(fed=fed, note=note + run.extra, nlines=nlines,
                        shown=tuple(_HIT_PATH_RE.findall(fed)))


def _search_answer(run, question, model, max_tokens, evidence):
    """search after its engine: the hits parsed, the clew dossier attached, the model's
    synthesis (a failed call is a loud error, as on main; an overflow refits once, FR-2),
    then _search_finish. The hits are parsed from the raw file, not the window, so the
    listing covers every parsed hit whatever window the model was given."""
    hits = _parse_hits(run)
    clew, fresh = _clew_enrich(run.pattern, run.targets[0])
    ev = _Evidence(evidence)

    def build(budget):
        r = _with_clew(run if budget is None else _refit_run(run, budget), clew, fresh, budget,
                       model_key=model)
        return _Attempt(_search_messages(r.pattern, r.fed, question, hits is not None),
                        len(r.fed), r)

    try:
        reply, accepted, refit = _chat_fitted(model, build, max_tokens)
    except Exception as e:
        return _err(e, tool="search")
    return _search_finish(accepted, hits, reply, ev, refit)


def _search_listing(run, hits, text, finish, ev):
    """The hits block for the synthesis `text`, with the citations it leaves to the evidence
    pack (see the owner rule above); None when the block fails, and the caller falls back to
    the evidence pack's search path. NEVER raises: the answer must survive."""
    tail = _evidence.CUT_TAIL if finish == "length" else 0
    spans, _ = answer_signals.cited_spans(text, drop_tail=tail)
    to_pack = bool(run.clew_files) and ev.on
    try:
        listing = _search_hits.render(hits, spans, verbatim=ev.on, context=run.context,
                                      mode=run.mode, caps=_search_hits.read_caps(),
                                      mark_foreign=not to_pack)
    except Exception as e:
        print(f"igorlm: search listing failed ({type(e).__name__}: {e}); answer kept "
              "without it", file=sys.stderr)
        return None
    _call_facts(**listing.stats)
    if to_pack:
        ev.from_disk(run.targets, list(run.clew_files))
    return _Listing(listing.text, listing.foreign if to_pack else [], None)


def _search_finish(run, hits, reply, ev, refit=""):
    """The answer of a search whose model replied: the header, the synthesis, the hits block
    (or, with the listing off or failed, feature_evidence_pack's search path: cited lines
    read from disk), through the shared tail, charged against one grep's worth of output.
    The header opens with the refit line (FR-3) and the paths not searched (FR-6), if any."""
    text, usage, ms, finish = reply
    head = (f"{refit}{_not_searched_line(run.missing)}{run.note}~{run.nlines:,} result lines "
            f"scanned; raw hits: {run.raw}\n\n{_note(usage)}")
    listing = _search_listing(run, hits, text, finish, ev) if hits is not None else None
    if listing is None:
        ev.from_disk(run.targets, list(run.shown) + list(run.clew_files))
        listing = _Listing("", None, None)
    _call_facts(claim_cap=SEARCH_COUNTERFACTUAL_CHARS)
    worth = min(run.size, SEARCH_COUNTERFACTUAL_CHARS)
    return _answer_tail(head, text, finish, ("search", run.size, usage, ms, run.pattern[:60]),
                        ev, listing._replace(counterfactual=worth))


# ---- clew bridge -------------------------------------------------------------------
# clew (the code-structure MCP plugin) answers structural questions in one call, but
# its replies are big — a single dossier measured 12.9 KB of JSON (2026-08-26). IgorLM
# acts as an MCP CLIENT: spawn `clew-mcp --repo <root>` over stdio, call dossier/search,
# keep the JSON on disk, and hand Claude only the distilled answer.
CLEW_MCP_NAME = clew_state.CLEW_MCP_NAME


def _clew_find() -> str:
    """Where clew-mcp is: clew_state.find_clew_mcp, the ONE detection order
    (feature_clew_index_build FR-1), over this process's environment. No version gate:
    "detected" means the executable resolves; an older clew-trace is only warned about
    (clew_state.upgrade_note)."""
    return clew_state.find_clew_mcp()


# Resolved once, at import; it stays a plain module attribute because the suites assign it.
CLEW_MCP = _clew_find()
# The doxygen clew builds with: a name resolved on the daemon's PATH (the PATH the clew
# child is given), or a path. clew_state.doxygen_ready is the one rule that judges it
# (feature_clew_index_build FR-15). A module attribute, assignable by the suites.
DOXYGEN = "doxygen"


def _clew_available() -> bool:
    """Is clew detected? The ONE check: clew_digest, clew_explore, search's enrichment
    and doctor all ask here."""
    return bool(CLEW_MCP) and hosttools.is_program(CLEW_MCP)


def _clew_missing_reason() -> str:
    """Why no clew tool can run when clew is not detected; it names what was searched."""
    return (f"clew-mcp not found at {CLEW_MCP} (looked at "
            f"$IGORLM_CLEW_MCP, then ~/.local/bin/{CLEW_MCP_NAME}, then PATH; "
            "pipx install clew-trace)")


def _clew_missing() -> str:
    """The reply of a clew tool when clew is not detected."""
    return f"IGORLM ERROR: {_clew_missing_reason()}"

# Longest alternatives first, or "cpp" matches as "c" and the \b check misfires.
_SRC_EXT = ("cpp|cxx|hpp|dtsi|cmake|yaml|proto|json|java|asm|dts|inl|yml|cc|hh|go|js|ts|"
            "kt|rs|py|md|mk|sh|ld|c|h|s|S")
# A source path as the grounding gate sees one.
_SRC_PATH_RE = re.compile(rf"(?<![\w./-])[\w./-]*\w\.(?:{_SRC_EXT})\b")   # starts a run: linear


def _ungrounded_paths(answer, evidence):
    """File paths the answer cites that appear NOWHERE in the clew evidence — the
    fabrication signature (2026-08-31: a found-nothing dossier was turned into two
    invented source files with plausible signatures and callers; CLEW_SYSTEM already
    said "never guess", so the guard must be mechanical, not prompt). Compared by
    basename, so `src/a.c` cited in the answer is grounded by `a.c` appearing anywhere
    in the JSON."""
    cited = _SRC_PATH_RE.findall(answer)
    return sorted({p for p in cited if p.rsplit("/", 1)[-1] not in evidence})


def _grounded_by_question(bad, question):
    """(named, invented): the ungrounded paths Claude's own question names, by file name
    with its extension or by path, and the rest (feature_offset_gaps_round2 FR-3.4). A
    bare word never names a file: `main` is not `main.c` (EC-3.5)."""
    asked = {p.rsplit("/", 1)[-1] for p in _SRC_PATH_RE.findall(question or "")}
    named = [p for p in bad if p.rsplit("/", 1)[-1] in asked]
    return named, [p for p in bad if p not in named]


def _ungrounded_verdict(answer, evidence, question):
    """(refuse, note): the ONE grounding rule of clew_digest and clew_explore. `refuse` is
    every ungrounded path when any of them is in neither the clew evidence nor Claude's
    question (the 2026-08-31 fabrication guard, unchanged); else [] and, when the question
    named them all, the visible note for the answer's head, with the count noted for the
    ok row (`ungrounded_in_question`). A file Claude named is not a fabrication."""
    bad = _ungrounded_paths(answer, evidence)
    named, invented = _grounded_by_question(bad, question)
    if invented:
        return bad, ""
    if not named:
        return [], ""
    _call_facts(ungrounded_in_question=len(named))
    return [], (f"(cites {', '.join(named[:5])}, named in your question, absent from the "
                "clew evidence) ")


def _repo_root(path):
    """Walk up from a path to the repo root (.git or .clew.yaml); else the path. The ONE
    rule is clew_state.repo_root (feature_offset_gaps_round2 FR-3.3), so the clew gate
    names exactly the root clew_digest derives."""
    return clew_state.repo_root(path)


class ClewNotIndexed(Exception):
    """A clew-mcp spawn was attempted for a root clew has not built. Refused, because
    clew's query tools would start a WHOLE-repository first build of it (Defect A,
    2026-10-07: clew_digest on a never-indexed repo indexed it as a side effect)."""


def _clew_target(target):
    """(root, verdict) for any path inside a repo — every clew entry point derives the
    root and the indexed verdict the same way (clew_state.lookup is the one rule)."""
    root = _repo_root(target)
    return root, clew_state.lookup(root)


def _spawn_refusal(root: str, for_build: bool, repair: bool = False) -> str:
    """Why a clew-mcp must NOT be spawned for `root`, or '' when it may be — the ONE
    spawn rule (feature_clew_index_build FR-10). It reads clew's registry, the filesystem
    and the job table, and starts no process.

    clew 1.3.0's query tools still build an absent index on their own and have no switch
    for it (Defect A), so this rule is the only thing between a question and a
    whole-repository build.

    A query session needs an indexed root, and no build job running for it. A build
    session needs the opposite: `root` itself an eligible, unindexed repository root, and
    the build switch on. A REPAIR session is a build session for an INDEXED root, which
    must pass every other eligibility check. The size limit is not judged here: that is
    `clew_build`'s question to the caller (allow_large), asked before a job exists.

    Args:
        root: the repository root the session would be spawned on (`clew-mcp --repo`).
        for_build: True only for the build job's own session.
        repair: with `for_build`, the session rebuilds an index that already exists.

    Returns:
        '' to allow the spawn, else the reason, ready to show.
    """
    if not for_build:
        building = _build_job(root)
        return _building_note(building) if building else clew_state.lookup(root).reason
    if clew_state.build_mode() == "never":
        return "building a clew index is switched off (IGORLM_CLEW_BUILD=never)"
    eligible = clew_state.build_eligible(root, count=False)
    if repair and eligible.ok:
        return f"{eligible.root} is not indexed by clew, so there is no index to repair"
    if not eligible.ok and not (repair and eligible.code == "indexed"):
        return eligible.reason
    if os.path.realpath(root) != eligible.root:
        return f"{root} is not the repository root; the root to build is {eligible.root}"
    return ""


# Freshness: clew answers from its index, and an index goes stale as sources change.
# clew_state.classify_status reads index(action='status') into one of clew_state.STATES.
# Only two are fixable by a refresh: 'data' (sources changed -> refresh; measured 17 s
# incremental on an 887-file repo) and 'schema_older' (index predates the server -> refresh
# force=True). 'partial' (an empty or partial index) is never refreshed from here: its
# repair is a forced whole-repository rebuild, which no question may start.
# Policy: refresh only those, in the background, de-duplicated per repo, wait a bounded
# time, and NEVER hide staleness — an answer from a stale index says so, accurately.
CLEW_REFRESH = os.environ.get("IGORLM_CLEW_REFRESH", "auto")        # auto | never
CLEW_REFRESH_WAIT = int(os.environ.get("IGORLM_CLEW_REFRESH_WAIT", "60"))
# The background refresh job's cap. Generous on purpose: a call timeout now KILLS the
# clew-mcp session, and a forced (schema_older) rebuild of a large tree can take well over
# 15 min — a short cap would kill it on every attempt and it would never complete.
CLEW_REFRESH_TIMEOUT = int(os.environ.get("IGORLM_CLEW_REFRESH_TIMEOUT", "3600"))
_clew_jobs = {}
_clew_lock = threading.Lock()


def _job_alive(job) -> bool:
    return bool(job) and job["thread"].is_alive()


def _same_root(a: str, b: str) -> bool:
    return os.path.realpath(a) == os.path.realpath(b)


def _clew_start_job(root: str, kind: str, run, detail: str = "",
                    extra: dict | None = None) -> tuple[dict, str]:
    """Start an index-writing job for `root`, or hand back the one that is in the way —
    the ONE place that enforces "one job per root, one build in the daemon" (FR-5).

    Args:
        root: the job's key in `_clew_jobs`, and the repo it writes the index of.
        kind: "refresh" (the freshness policy's background refresh) or "build".
        run: the job body, called as `run(job)` on a daemon thread. It records its end
            in `job["state"]` and `job["detail"]`.
        detail: the record's first detail.
        extra: more fields for the record, set before the thread starts.

    Returns:
        (job, how). "started": a new job is running. "joined": `job` is the live job of
        this root (any kind; for a build, under any spelling of the root), and nothing
        was started. "busy": only for a build — `job` is the build of ANOTHER root that
        is running, and nothing was started.
    """
    with _clew_lock:
        job = _clew_jobs.get(root)
        if _job_alive(job):
            return job, "joined"
        if kind == "build":
            live = [j for j in _clew_jobs.values() if _job_alive(j)]
            for other in live:
                if _same_root(other.get("root", ""), root):
                    return other, "joined"
            for other in live:
                if other.get("kind") == "build":
                    return other, "busy"
        job = dict(extra or {}, state="running", detail=detail, ts=time.time(),
                   kind=kind, root=root)
        job["thread"] = threading.Thread(target=run, args=(job,), daemon=True,
                                         name=f"igorlm-clew-{kind}")
        job["thread"].start()
        _clew_jobs[root] = job
    return job, "started"


def _build_job(root: str | None = None) -> dict | None:
    """The BUILD job that is running — for `root` (under any spelling), or any when
    `root` is None — else None. The daemon runs at most one."""
    with _clew_lock:
        for job in _clew_jobs.values():
            if (job.get("kind") == "build" and _job_alive(job)
                    and (root is None or _same_root(job["root"], root))):
                return job
    return None


def _elapsed_s(job: dict) -> int:
    return int(time.time() - job["ts"])


def _building_note(job: dict) -> str:
    """What a question is told while a build job runs for its root (FR-9, FR-10)."""
    return (f"clew is building the index of {job['root']} "
            f"({_elapsed_s(job)} s so far); retry shortly")


def _clew_status(root):
    """(state, detail) from index(action='status'), state one of clew_state.STATES;
    'unknown' when the status call itself fails."""
    try:
        (_, txt, err), = _clew_call(root, [("index", {"action": "status"})], timeout=30)
        if err:
            return "unknown", txt[:160]
        return clew_state.classify_status(json.loads(txt))
    except Exception as e:
        return "unknown", f"{type(e).__name__}: {e}"[:120]


def _clew_ensure_fresh(root, wait):
    """Refresh a fixable stale index in the background (one job per repo) with
    clew_state.refresh_args, and wait up to `wait` s. Returns the note for the caller
    to surface — clew_state.freshness_note, '' only when the index is current."""
    if CLEW_REFRESH == "never":
        return ""
    state, detail = _clew_status(root)
    args = clew_state.refresh_args(state)
    if args is None:
        return clew_state.freshness_note(state, detail, "none")

    def _run(job):
        try:
            (_, txt, err), = _clew_call(root, [("index", args)],
                                        timeout=CLEW_REFRESH_TIMEOUT)
            job["state"], job["detail"] = ("failed", txt[:160]) if err else ("done", "refreshed")
        except Exception as e:
            job["state"], job["detail"] = "failed", f"{type(e).__name__}: {e}"[:120]
        print(f"igorlm: clew refresh {root} -> {job['state']}: {job['detail']}",
              file=sys.stderr)

    job, _ = _clew_start_job(root, "refresh", _run, detail)
    if job.get("kind") == "build":          # a repair began meanwhile: never wait on a build
        return clew_state.freshness_note(state, detail, "running")
    job["thread"].join(timeout=max(0, wait))
    return clew_state.freshness_note(state, detail, job["state"], job["detail"])


def _clew_ready(tool: str | None,
                target: str) -> tuple[str, clew_state.Verdict | None, str]:
    """May a QUESTION about the repo holding `target` go to clew? The ONE entry check of
    clew_digest, clew_explore and search's enrichment (feature_clew_index_build FR-9).
    It spawns nothing, starts no job and never waits on one.

    Args:
        tool: the tool to answer for; None for search's enrichment, which stays silent.
        target: any path inside the repo.

    Returns:
        (root, verdict, refusal). `refusal` is '' when the call may proceed. Otherwise,
        for a tool, it is the IGORLM ERROR to return, and its failure row is written:
        clew is not detected (no row: the call's own early row records it); a build job
        is running for the root (`Building`: "retry shortly"); or the root is not indexed
        (`NotIndexed`: clew_state.query_refusal names `clew_build`, or says why the root
        cannot be built). With `tool` None the refusal is only that kind: no text is
        composed, so no eligibility rule runs and nothing looks for doxygen on a search.
    """
    if not _clew_available():
        return "", None, _clew_missing()
    root, verdict = _clew_target(target)
    building = _build_job(root)
    if building is None and verdict.indexed:
        return root, verdict, ""
    kind = "Building" if building else "NotIndexed"
    if tool is None:
        return root, verdict, kind
    reason = (_building_note(building) if building
              else clew_state.query_refusal(root, DOXYGEN) or verdict.reason)
    _ledger_fail(tool, kind, reason, 0, root[-60:])
    return root, verdict, f"IGORLM ERROR: {reason}."


def _clew_enrich(pattern, first_path):
    """OPPORTUNISTIC: if clew is installed and the repo containing `first_path` is
    indexed (clew_state.lookup: registered AND built), return a compact dossier for
    `pattern` (an identifier) to append to a search's evidence; any failure or absence
    returns "" silently — clew is a bonus, never a dependency (user rule 2026-08-26:
    not every machine/project has it). An unindexed repo is never spawned against,
    not even for the freshness check: clew would build it. A repo whose index is being
    built is skipped the same way: a search never starts a build and never waits on one."""
    if not re.fullmatch(r"[A-Za-z_]\w*", pattern or ""):
        return "", ""
    try:
        root, _, refusal = _clew_ready(None, first_path)
        if refusal:
            return "", ""
        fresh = _clew_ensure_fresh(root, wait=0)          # kick, never wait, on a search
        (tool, text, err), = _clew_call(root, [("dossier", {"subject": pattern,
                                                            "max_body_lines": 30})], timeout=30)
        if err or not clew_state.found(tool, text):
            return "", ""
        return text, fresh
    except Exception:
        return "", ""


class ClewSessionDead(Exception):
    """The clew-mcp session failed to start, timed out, or its process died; every later
    call on that session raises this at once."""


# A clew-mcp child may be MID-BUILD when a caller's wait runs out: clew's query-time
# refresh bounds only its lock wait (120 s, clew server.py _LOCK_WAIT_SECONDS) and then
# rebuilds synchronously, unbounded, in that very child. Killing it there throws the build
# away (the next query starts it again) — the old _clew_call never did, because its
# executor exit waited for the child. Every clew build path (query-time refresh,
# background loop, explicit refresh) holds an flock on `<db>.buildlock` (clew
# buildlock.py), so "is MY child building" is read passively from /proc/locks
# (hostprocs.lock_holders; Windows has no such table, so there the answer is always "not
# known" and a child that outlives its caller's wait is killed, never left detached). buildlock.py
# is clew's ONLY flock user, so the child holding ANY flock means it is building — whichever
# target (a sub-index too), and independent of how the filesystem reports device ids.
# VERIFIED AGAINST clew-trace 1.0.39. Re-checked on 1.3.0 (2026-11-16, the clew_build
# spike): a FIRST build through clew-mcp takes the flock on `clew.db.buildlock`, visible
# in /proc/locks. Not re-checked on 1.3.0: that buildlock.py is still clew's only flock
# user, and the 120 s lock wait of the query-time refresh. Re-check after a clew upgrade.
CLEW_CHILD_MAX_LIFETIME = CLEW_REFRESH_TIMEOUT     # cap on a child's life, counted from spawn


def _flock_holders(path=None):
    """PIDs holding an flock — on `path`, or on anything when path is None
    (hostprocs.lock_holders: /proc/locks on Linux, read-only; never raises). The empty set
    where the system has no such table (Windows): no holder is known."""
    return hostprocs.lock_holders(path)


def _timeout_action(child_pid, holders, life_left=None):
    """'detach' — leave the child to finish, for at most `life_left` more seconds of its
    CLEW_CHILD_MAX_LIFETIME — only when the child ITSELF holds a build lock and has more
    than a close-grace of life left; otherwise 'kill' (no clew-mcp outlives its session,
    NFR-7). Another process building means ours is merely waiting. The margin makes the
    refresh job (timeout == lifetime, so it lands ms from the cap) a deterministic kill."""
    if life_left is None:
        life_left = CLEW_CHILD_MAX_LIFETIME
    if (child_pid is None or child_pid not in holders
            or life_left <= _ClewSession.CLOSE_GRACE):
        return "kill"
    return "detach"


CLEW_SESSION_ENV = "IGORLM_CLEW_SESSION"      # the token a session's own child carries


def _child_with_token(token):
    """PID of this process's child whose environment carries `token`, else None
    (hostprocs.children and hostprocs.environ: the same question on Linux and Windows)."""
    for pid in hostprocs.children(os.getpid()):
        if (hostprocs.environ(pid) or {}).get(CLEW_SESSION_ENV) == token:
            return pid
    return None


def _clew_child_params(root: str, token: str) -> tuple[list[str], dict[str, str]]:
    """(arguments, environment) of a clew-mcp spawn — the ONE place they are decided
    (FR-18).

    The arguments are always `--repo <root>`: without it clew-mcp adopts
    $CLAUDE_PROJECT_DIR as its target. The environment is the MCP SDK's default set (it
    does not inherit this process's own, so doxygen is found through the PATH it copies),
    plus the state home the guard just read, clew's background refresh loop switched off
    (a short-lived session must not START builds it will then end), and the token the
    session finds its own child by. CLAUDE_PROJECT_DIR is removed whatever the SDK's
    default set holds.
    """
    from mcp.client.stdio import get_default_environment

    env = dict(get_default_environment(), CLEW_STATE_HOME=clew_state.state_home(),
               CLEW_REFRESH_INTERVAL="0", **{CLEW_SESSION_ENV: token})
    env.pop("CLAUDE_PROJECT_DIR", None)
    return ["--repo", root], env


# ---- stopping a build's processes (feature_clew_index_build Task 2.4) ------------------
# Killing clew-mcp alone is not enough. clew starts doxygen in its own session, and its
# parse workers outlive it: orphaned, they HOLD the flock on clew.db.buildlock, and the next
# build of the repo waits clew's 180 s lock timeout (measured on clew-trace 1.3.0,
# 2026-11-16). So a build session lists its child's descendants BEFORE the kill, while the
# parent links still exist, and stops exactly those afterwards. The listing and the stops go
# through the host layer (hostprocs: /proc and signals on Linux, the process snapshot and
# TerminateProcess on Windows). Where no process table can be read at all, `_descendants`
# says "cannot list" (None) and nothing is signalled.
STOP_TERM_GRACE = 10                  # s a SIGTERMed process gets before SIGKILL
STOP_KILL_WAIT = 2                    # s to wait after SIGKILL before naming a survivor
CLEW_LOCK_WAIT = 180                  # s clew waits for its build lock (clew buildlock.py)


def _is_pid(pid) -> bool:
    return isinstance(pid, int) and not isinstance(pid, bool) and pid > 1


def _proc_start(pid) -> int | None:
    """The start time of a RUNNING process (hostprocs.running_since: field 22 of
    /proc/<pid>/stat on Linux, the process's creation time on Windows), which with the pid
    identifies one process for good. None when it is gone, a zombie, or unreadable."""
    try:
        return hostprocs.running_since(int(pid))
    except (ValueError, TypeError):
        return None


def _process_children() -> dict[int, list[int]] | None:
    """{pid: its children} of every process, from one read of the process table
    (hostprocs.parents), or None when the table cannot be read at all."""
    table = hostprocs.parents()
    if not table:
        return None
    kids: dict[int, list[int]] = {}
    for child, parent in table.items():
        kids.setdefault(parent, []).append(child)
    return kids


def _descendants(pid) -> list[tuple[int, int]] | None:
    """Every descendant of `pid` as (pid, start time), from one read of the process table
    (_process_children). It must be called while `pid` is alive: once it dies its children
    are re-parented (Linux) or keep a dead parent's number (Windows), and the link is gone.

    Returns:
        The listing ([] when there is none), or None when descendants cannot be listed
        at all: the process table cannot be read, or no usable pid.
    """
    kids = _process_children() if _is_pid(pid) else None
    if kids is None:
        return None
    found, queue, seen = [], [pid], {pid}
    while queue:
        for kid in sorted(kids.get(queue.pop(), ())):
            start = None if kid in seen else _proc_start(kid)
            seen.add(kid)
            if start is not None:
                found.append((kid, start))
                queue.append(kid)
    return found


def _child_tree(pid, start) -> list[tuple[int, int]] | None:
    """The descendants of a build's clew-mcp, for the stop that follows its kill — taken
    only from a child that is verifiably still the one that was started (pid AND start
    time), because a child that already died has lost its children to re-parenting.

    Returns:
        [] when no child was ever started (`pid` is None on a machine that can list);
        the listing while the child is alive; None when the tree cannot be known: the
        process table cannot be read, or the child is already gone (crashed, OOM-killed),
        in which case whatever it started may still be running.
    """
    if pid is None:
        return None if _process_children() is None else []
    if start is None or _proc_start(pid) != start:
        return None
    return _descendants(pid)


def _stoppable(listing) -> list[tuple[int, int]]:
    """The entries of a `_descendants` listing that may be signalled NOW (NFR-8): still
    running, with the listed start time (so a reused pid is someone else's process), and
    never pid 0 or 1, this process or its parent. This filter is the only way to a
    signal."""
    own = (os.getpid(), os.getppid())
    keep = []
    for entry in listing or []:
        if not (isinstance(entry, tuple) and len(entry) == 2):
            continue
        pid, start = entry
        if _is_pid(pid) and pid not in own and _proc_start(pid) == start:
            keep.append((pid, start))
    return keep


def _signal_process(pid: int, now: bool) -> None:
    """Stop one verified process (hostprocs.end_group: SIGTERM, or SIGKILL with `now`; on
    Windows always at once): its process group when it leads one (doxygen does, and the
    group takes helpers it started after the listing), else the process alone. Never this
    process's own group, and never an error for a process gone between the check and the
    stop."""
    hostprocs.end_group(pid, now)


def _stop_processes(listing, grace: float | None = None) -> list[int]:
    """Stop the listed processes: SIGTERM, wait up to `grace` s (default
    STOP_TERM_GRACE), then SIGKILL whatever is left. Only entries `_stoppable` passes
    are ever signalled.

    Returns:
        The pids still running after the kill — the survivors ([] when none).
    """
    grace = STOP_TERM_GRACE if grace is None else grace
    for now, wait in ((False, grace), (True, STOP_KILL_WAIT)):
        targets = _stoppable(listing)
        if not targets:
            return []
        for pid, _ in targets:
            _signal_process(pid, now)
        deadline = time.monotonic() + wait
        while _stoppable(listing) and time.monotonic() < deadline:
            time.sleep(0.05)
    return [pid for pid, _ in _stoppable(listing)]


class ClewToolRefused(Exception):
    """A build session was asked for a tool other than `index`. Refused before the
    request is queued: on an unindexed root clew's `search` and `dossier` start clew's
    OWN background build (FR-10)."""


CLEW_BUILD_TOOL = "index"             # the only tool a build session may call


class ClewCallTimeout(ClewSessionDead):
    """A clew call outlived the caller's timeout. The session is unusable for that caller
    either way; whether the child was killed or left to finish a build is the session's
    decision (_timeout_action)."""


def _settle(fut, result=None, error=None):
    """Resolve a caller's Future unless the caller already gave up on it (cancelled on
    timeout) — settling a cancelled Future raises, which would kill the session task."""
    try:
        if error is not None:
            fut.set_exception(error)
        else:
            fut.set_result(result)
    except concurrent.futures.InvalidStateError:
        pass


# The clew replies whose line extents are fed to the model for citation (Defect B of
# bug_bench_unverified_citations): clamped once, here, for every caller of the session.
CLEW_CLAMPED_TOOLS = frozenset({"dossier", "search"})


def _clew_reply(root: str, reply: tuple[str, str, bool]) -> tuple[str, str, bool]:
    """A session reply (tool, text, is_error) as its callers get it: a `dossier` or `search`
    reply that is not an error has every line extent clamped to its file under `root`
    (clew_state.clamp_extents, which never raises and returns the very same text when
    nothing changes); anything else is handed back as it came."""
    tool, text, is_error = reply
    if is_error or tool not in CLEW_CLAMPED_TOOLS:
        return reply
    clamped = clew_state.clamp_extents(text, root)
    return reply if clamped is text else (tool, clamped, is_error)


class _ClewSession:
    """One long-lived clew-mcp process for many sequential calls — THE spawn site: every
    clew request IgorLM makes goes through here, so the spawn guard (_spawn_refusal),
    the child's inputs (_clew_child_params) and the build-session tool rule exist once.

    A BUILD session (`for_build`, with `repair` for a rebuild of an existing index) is
    opened by the build job and by nothing else. It may call `index` only, it is never
    left detached, and `close(cancel=True)` on it also stops every process the child
    started (`survivors` then names what could not be stopped; None when the processes
    could not be listed). Query and refresh sessions close as they always did.

    anyio cancel scopes must be exited by the task that entered them, so a session cannot
    be opened in one asyncio.run and used from another. Instead ONE dedicated thread runs
    asyncio.run(_main()); _main enters stdio_client + ClientSession in a single task and
    serves a request queue. Sync callers submit through the loop thread-safely and block
    on a concurrent.futures.Future with a timeout. A timeout or transport failure marks
    the session dead and closes it; close() is idempotent and bounded, and leaving the
    context managers terminates the child (NFR-7: no clew-mcp outlives its session)."""

    CLOSE_GRACE = 10                              # s per close stage (graceful, cancel)

    def __init__(self, root, open_timeout=60, for_build=False, repair=False):
        self.root, self.open_timeout = root, open_timeout
        self.for_build, self.repair = for_build, repair
        self.survivors = []                       # set by a build session's cancel-close
        self._stop_lock = threading.Lock()        # one cancel-close of a build at a time
        self.dead = ""                            # reason, once dead
        self._ready = threading.Event()
        self._open_error = None
        self._loop = self._queue = self._task = self._thread = None
        self._pending = set()
        self._plock = threading.Lock()
        self._closed = False
        self.detached = False                     # left to finish a build (M2)
        self._token = os.urandom(8).hex()         # finds OUR child among the daemon's
        self._pid = None
        self._pid_start = None                    # with _pid, identifies the child for good
        self._cap_timer = None

    def __enter__(self):
        refusal = _spawn_refusal(self.root, self.for_build, self.repair)
        if refusal:
            raise ClewNotIndexed(refusal)
        self._t0 = time.monotonic()               # the lifetime cap counts from here
        self._thread = threading.Thread(target=self._thread_main, daemon=True,
                                        name="igorlm-clew-session")
        self._thread.start()
        if not self._ready.wait(self.open_timeout):
            self.close(cancel=True)
            raise ClewSessionDead(f"clew-mcp did not initialise within {self.open_timeout}s")
        if self._open_error is not None:
            err = self._open_error
            self.close()
            raise ClewSessionDead(f"clew-mcp failed to start "
                                  f"({type(err).__name__}: {err})"[:300]) from err
        return self

    def __exit__(self, *exc):
        self.close()
        return False

    def _thread_main(self):
        import asyncio
        try:
            asyncio.run(self._main())
        except BaseException as e:                # noqa: BLE001 — recorded, never lost
            if not self._ready.is_set():
                self._open_error = e
            self.dead = self.dead or f"clew-mcp session ended ({type(e).__name__}: {e})"[:300]
        finally:
            if self._cap_timer is not None:
                self._cap_timer.cancel()
            self.dead = self.dead or "clew-mcp session closed"
            self._ready.set()
            with self._plock:
                pending, self._pending = list(self._pending), set()
            for fut in pending:
                _settle(fut, error=ClewSessionDead(self.dead))

    async def _main(self):
        import asyncio
        from mcp import ClientSession
        from mcp.client.stdio import stdio_client, StdioServerParameters

        self._task = asyncio.current_task()       # before _loop: close() reads both (L1)
        self._queue = asyncio.Queue()
        self._loop = asyncio.get_running_loop()
        if self._closed:                          # closed (open timeout) before we got here
            return
        # The child's arguments and environment are decided in one place. The token in
        # the environment lets the session find its own child (M2).
        args, env = _clew_child_params(self.root, self._token)
        params = StdioServerParameters(command=CLEW_MCP, args=args, env=env)
        async with stdio_client(params) as (r, w), ClientSession(r, w) as sess:
            await sess.initialize()
            if self._closed:                      # the opener gave up while we started
                return
            self._pid = _child_with_token(self._token)
            self._pid_start = _proc_start(self._pid) if self._pid else None
            self._ready.set()
            while await self._serve_one(sess, await self._queue.get()):
                pass

    async def _serve_one(self, sess, item):
        """Serve one queued request; False ends the session (the close sentinel, or a
        dead child)."""
        from mcp.shared.exceptions import MCPError
        from mcp_types import CONNECTION_CLOSED

        if item is None:
            return False
        tool, args, fut = item
        if fut.done():
            return True                           # the caller already gave up on it
        try:
            res = await sess.call_tool(tool, args)
        except MCPError as e:
            # mcp 2.0.0 reports a DEAD child as MCPError(CONNECTION_CLOSED), not as a
            # transport exception (live IT-11, 2026-10-09). Any other MCPError is a
            # protocol-level error reply: the session lives on.
            if getattr(e, "code", None) != CONNECTION_CLOSED:
                _settle(fut, error=e)
                return True
            self.dead = f"clew-mcp exited (connection closed: {e})"[:300]
            _settle(fut, error=ClewSessionDead(self.dead))
            return False
        except Exception as e:                    # transport gone: the session is dead
            self.dead = f"clew call failed ({type(e).__name__}: {e})"[:300]
            _settle(fut, error=ClewSessionDead(self.dead))
            return False
        text = "\n".join(c.text for c in res.content if getattr(c, "type", "") == "text")
        _settle(fut, (tool, text, bool(getattr(res, "is_error", False))))
        return True

    def call(self, tool, args, timeout=120):
        """(tool, text, is_error) for one clew tool call, a dossier or search reply with
        its line extents clamped to the files (_clew_reply); ClewSessionDead if the
        session is (or on timeout becomes) dead. A build session raises ClewToolRefused
        for any tool but `index`, before anything is queued."""
        if self.for_build and tool != CLEW_BUILD_TOOL:
            raise ClewToolRefused(f"a clew build session calls {CLEW_BUILD_TOOL!r} only; "
                                  f"{tool!r} was refused before it reached clew")
        if self.dead or self._closed or self._loop is None:
            raise ClewSessionDead(self.dead or "clew session is not open")
        fut = concurrent.futures.Future()
        with self._plock:
            self._pending.add(fut)
        try:
            self._loop.call_soon_threadsafe(self._queue.put_nowait, (tool, args, fut))
        except RuntimeError as e:                 # the loop already closed
            self.dead = self.dead or f"clew session loop closed ({e})"
            raise ClewSessionDead(self.dead) from e
        try:
            return _clew_reply(self.root, fut.result(timeout=max(0.1, timeout)))
        except concurrent.futures.TimeoutError:
            self.dead = f"clew call {tool} exceeded {timeout:g}s"
            fut.cancel()
            life_left = CLEW_CHILD_MAX_LIFETIME - (time.monotonic() - self._t0)
            # A build session is never detached: its job is over at the cap (FR-6), so
            # the child and everything it started are stopped.
            if (not self.for_build
                    and _timeout_action(self._pid, _flock_holders(), life_left) == "detach"):
                self.dead += " (clew-mcp is mid-build: left to finish it, detached)"
                self._detach(life_left)
            else:
                self.close(cancel=True)
            raise ClewCallTimeout(self.dead) from None
        finally:
            with self._plock:
                self._pending.discard(fut)

    def close(self, cancel=False):
        """Idempotent and bounded: ask the owner task to leave (or cancel it when a
        request is stuck in flight), then join. Leaving stdio_client ends the child.

        On a BUILD session, `cancel=True` is the one stop that cancel, the time cap and a
        failed build all reach (Task 2.4): the child's descendants are listed first, while
        it is alive, and stopped once it is gone. A second closer waits for that stop to
        finish, so `survivors` is final when its own close returns. A close without
        cancel lists and signals nothing: the build ended, so its processes already did."""
        if not self.for_build:
            self._close(cancel)
            return
        with self._stop_lock:
            if self._closed:
                return
            if not (cancel and self._thread is not None):    # a normal end, or never opened
                self._close(cancel)
                return
            pid, start = self._pid, self._pid_start
            if pid is None:                       # stopped while it was still starting
                pid = _child_with_token(self._token)
                start = _proc_start(pid) if pid else None
            listing = _child_tree(pid, start)
            self._close(cancel)
            self.survivors = None if listing is None else _stop_processes(listing)

    def _close(self, cancel):
        """close()'s own steps, the same for every session."""
        if self._closed:
            return
        self._closed = True
        t, loop = self._thread, self._loop
        if t is None or not t.is_alive() or loop is None:
            return
        try:
            if cancel and self._task is not None:
                loop.call_soon_threadsafe(self._task.cancel)
            else:
                loop.call_soon_threadsafe(self._queue.put_nowait, None)
        except RuntimeError:
            return                                # loop already gone
        t.join(self.CLOSE_GRACE)
        if t.is_alive() and not cancel:
            try:
                loop.call_soon_threadsafe(self._task.cancel)
            except RuntimeError:
                return
            t.join(self.CLOSE_GRACE)
        if t.is_alive():
            print(f"igorlm: clew session for {self.root} did not stop within "
                  f"{2 * self.CLOSE_GRACE}s", file=sys.stderr)

    def _detach(self, life_left=None):
        """Close WITHOUT killing a child that is mid-build: queue the close sentinel behind
        the in-flight request, so the child finishes it (the build) and then exits through
        the normal stdio_client teardown. The caller does not wait. A timer cancels the
        owner task when the child's lifetime (CLEW_CHILD_MAX_LIFETIME from spawn) runs out,
        in case the build never ends."""
        if self._closed:
            return
        self._closed, self.detached = True, True
        loop, task = self._loop, self._task
        if life_left is None:
            life_left = CLEW_CHILD_MAX_LIFETIME - (time.monotonic() - self._t0)

        def _cap():
            try:
                loop.call_soon_threadsafe(task.cancel)
            except RuntimeError:
                pass                              # it finished on its own
        # Armed BEFORE the sentinel: the owner's finally must always find it to cancel.
        self._cap_timer = threading.Timer(max(0.0, life_left), _cap)
        self._cap_timer.daemon = True
        self._cap_timer.start()
        try:
            loop.call_soon_threadsafe(self._queue.put_nowait, None)
        except RuntimeError:
            self._cap_timer.cancel()
            return                                # loop already gone: nothing to leave
        if not self._thread.is_alive():
            self._cap_timer.cancel()
        print(f"igorlm: clew-mcp for {self.root} is mid-build — left to finish it "
              f"(at most {max(0, life_left):.0f}s more)", file=sys.stderr)


def _clew_call(root, calls, timeout=120):
    """Run [(tool, args), ...] against a fresh clew-mcp for `root` (one _ClewSession) and
    return [(tool, text, is_error), ...]. `timeout` bounds the whole batch, spawn
    included. Raises ClewNotIndexed (before any spawn) for a root clew has not built —
    defence in depth behind the entry checks — and ClewSessionDead on timeout/death."""
    deadline = time.monotonic() + timeout
    with _ClewSession(root, open_timeout=timeout) as sess:
        return [sess.call(tool, args, timeout=max(1, deadline - time.monotonic()))
                for tool, args in calls]


# ---- the build job (feature_clew_index_build Phase 2) ----------------------------------
# A build is ONE job: one build session, ONE `index` refresh call bounded by
# CLEW_REFRESH_TIMEOUT, and the reply judged by clew_state.build_reply. No status call is
# sent on the build's session and none is polled: the refresh is synchronous on clew-trace
# 1.3.0 and its one reply carries the final status. A repair is the same job with
# `repair=True` (clew's refresh with force). The job outlives the call that started it, so
# it writes its own ledger row and transcript and prints its end to stderr.
# The local model takes no part, and nothing is written into clew's state home: what a
# stopped build leaves there is reported, never removed (D-B13).
CLEW_BUILD_OPEN_TIMEOUT = 60          # s for the build's clew-mcp to start and initialise
BUILD_STATES = ("running", "done", "degraded", "indexed", "failed", "cancelled")
BUILD_ERROR_SHOWN = 1000              # chars of clew's own error text kept in the detail


class _BuildEnd(NamedTuple):
    """How a build attempt ended: the job's final `state`, the line to show, the ledger
    kind of a failure, and what clew replied. `died`: the end is a clew session that died
    (ClewSessionDead), the one failure a cancel in flight explains. `stop_seen` is False
    when the job gave up waiting for a canceller's close, so what that stop left running
    is not known."""
    state: str
    detail: str
    fail_kind: str = ""
    reply: clew_state.BuildReply | None = None
    raw: str = ""
    is_error: bool = False
    died: bool = False
    stop_seen: bool = True


def _build_failed(detail: str, fail_kind: str = "BuildFailed",
                  died: bool = False) -> _BuildEnd:
    return _BuildEnd("failed", detail, fail_kind, died=died)


def _build_after_cancel(end: _BuildEnd, cancel: bool) -> _BuildEnd:
    """The end of a job whose cancel flag is `cancel`. A session that DIED after a cancel
    is the cancel, and is relabelled; its detail is kept for the transcript. A reply clew
    already gave, the time cap, a guard refusal, a refused call or an internal error
    stays the failure it was."""
    by_cancel = (cancel and end.state == "failed" and end.died and end.reply is None
                 and end.fail_kind == "BuildFailed")
    return end._replace(state="cancelled", fail_kind="") if by_cancel else end


def _build_verdict(root: str, repair: bool, reply: clew_state.BuildReply) -> tuple[str, str]:
    """(state, detail) for a refresh reply — FR-12's mapping, with its post-condition:
    whatever clew says, a build that is not a failure needs `lookup(root)` to agree."""
    indexed = clew_state.lookup(root).indexed
    verb = "rebuilt" if repair else "built"
    if reply.verdict == "unreadable":
        return "failed", reply.detail
    if reply.verdict == "error":
        return "failed", f"clew could not build the index: {reply.detail[:BUILD_ERROR_SHOWN]}"
    if reply.verdict == "empty":
        remedy = (f"an EMPTY index is now registered for {root}; "
                  f"{clew_state.repair_remedy(root)}" if indexed else
                  f"nothing was registered for {root}")
        return "failed", f"clew reported the build as done, but {reply.detail}: {remedy}"
    if not indexed:
        said = ("returned without building" if reply.verdict == "no_build"
                else "reported the index as built")
        return "failed", f"clew {said}, but its registry holds no built index for {root}"
    if reply.verdict == "no_build":
        return "indexed", f"{root} is already indexed (clew built nothing on this call)"
    if reply.verdict == "partial":
        return "degraded", (f"{verb} the clew index of {root}, but it is DEGRADED "
                            f"({reply.detail}); answers may be missing code: "
                            f"{clew_state.repair_remedy(root)}")
    return "done", f"{verb} the clew index of {root}"


def _build_open(sess, root: str, repair: bool) -> _BuildEnd | None:
    """Open the build session; None when it is open, else how the attempt ended. A guard
    refusal spawned nothing; a root that something else indexed meanwhile is not an
    error for a first build."""
    try:
        sess.__enter__()        # not a `with`: a failed end must stop the tree BEFORE close
    except ClewNotIndexed as e:
        if not repair and clew_state.lookup(root).indexed:
            return _BuildEnd("indexed", f"{root} is already indexed (it was built by "
                             "something else in the meantime)")
        return _build_failed(str(e))
    except ClewSessionDead as e:
        return _build_failed(str(e), died=True)
    return None


def _build_attempt(sess, root: str, job: dict, repair: bool) -> _BuildEnd:
    """Open, send the ONE refresh call, judge its reply, close. A failed end closes with
    cancel, which stops the child's process tree; a cancelled job's session is closed by
    the canceller, and this side waits for that close to finish."""
    from mcp.shared.exceptions import MCPError

    end = _build_open(sess, root, repair)
    if end is not None:
        return end
    try:
        _, text, is_error = sess.call(CLEW_BUILD_TOOL, clew_state.build_args(force=repair),
                                      timeout=CLEW_REFRESH_TIMEOUT)
        reply = clew_state.build_reply(text, is_error)
        state, detail = _build_verdict(root, repair, reply)
        end = _BuildEnd(state, detail, "BuildFailed" if state == "failed" else "",
                        reply, text, is_error)
    except ClewCallTimeout as e:
        end = _build_failed(f"the build did not finish within its cap ({e})", "BuildTimeout")
    except ClewSessionDead as e:
        end = _build_failed(f"the build's clew session died ({e})", died=True)
    except MCPError as e:
        end = _build_failed(f"clew refused the refresh call ({type(e).__name__}: {e})")
    if job["cancel"]:
        # The canceller is closing this session with cancel, tree stop included. Wait
        # for THAT close: closing here first would end the session without the stop.
        # A wait that runs out leaves the stop's result unknown, not empty.
        end = end._replace(stop_seen=job["stopped"].wait(3 * STOP_TERM_GRACE))
    else:
        sess.close(cancel=end.state == "failed")
    return end


# The files a stopped build can leave in clew's state home (D-B13: named with their sizes,
# never removed), as kind -> (what the file is, what becomes of it). Observed on the
# 2026-11-16 live run: no later build removes a `clew.db.<pid>.tmp`, so one accumulates
# per stopped build. doxygen's sqlite is clew's warm-build cache: a later build reuses it
# when the sources are unchanged ("tree unchanged — reusing cached output") and rewrites
# it otherwise, so only one this build wrote (DOXYGEN_DB_SLACK) is named as left by it.
_LEFTOVER_KINDS = {
    "temp_db": ("clew's temp database",
                "no later build removes it: each stopped build leaves its own, so they "
                "accumulate until deleted by hand"),
    "doxygen_db": ("doxygen's database",
                   "it is clew's doxygen cache: the next build of this repo reuses it when "
                   "the sources are unchanged, otherwise rewrites it"),
}
DOXYGEN_DB_SLACK = 1.0     # s: a file's mtime (coarse kernel clock) may trail time.time()


def _leftover_entry(path: str, size: int, kind: str) -> dict:
    """One leftover file as the reply, the job record and the transcript carry it."""
    what, fate = _LEFTOVER_KINDS[kind]
    return {"path": path, "bytes": size, "kind": kind, "what": what, "fate": fate}


def _leftovers_of(paths: list[str], kind: str, since: float | None = None) -> list[dict]:
    """`_leftover_entry` records for the files in `paths` that still exist and, when
    `since` is given, were modified at or after it (less DOXYGEN_DB_SLACK)."""
    found = []
    for path in paths:
        try:
            st = os.stat(path)
        except OSError:
            continue
        if since is None or st.st_mtime >= since - DOXYGEN_DB_SLACK:
            found.append(_leftover_entry(path, st.st_size, kind))
    return found


def _build_leftovers(pid: int | None, root: str, since: float) -> list[dict]:
    """The files a stopped build of `root` left in clew's state home: `clew.db.<pid>.tmp`,
    where the pid is the build's own clew-mcp, then the doxygen sqlite database(s) of that
    root, at the path clew derives for it, that were written since the build started at
    `since` (time.time()); an older one is an earlier build's cache. Read only (NFR-9)."""
    temp = []
    if _is_pid(pid):
        temp = sorted(globmod.glob(os.path.join(globmod.escape(clew_state.state_home()),
                                                "targets", "*", f"clew.db.{pid}.tmp")))
    return (_leftovers_of(temp, "temp_db")
            + _leftovers_of(clew_state.doxygen_db_paths(root), "doxygen_db", since))


def _build_stop_note(survivors: list[int] | None, leftovers: list[dict],
                     stop_seen: bool = True, doxygen_path: str = "") -> str:
    """What a stopped build left behind, in words (FR-7, NFR-9): the processes that
    survived the stop (None: they could not be listed) and the files in clew's state
    home (`_leftover_entry` records), each named with its size and fate, never removed.
    `doxygen_path`: the child was stopped while it was building, so a doxygen still
    running may yet write its database there; said only when processes may survive and
    no database was found at that path."""
    lock = ("one that is may hold clew's build lock, so the next build of this repo can "
            f"wait up to {CLEW_LOCK_WAIT} s before it starts")
    if survivors is None:
        why = ("the process table could not be read, or clew-mcp was already gone when "
               "the build was stopped" if stop_seen else
               "the stop had not finished when the job recorded its end")
        note = (f"the processes the build started could not be listed ({why}), so some "
                "(doxygen, clew's parse workers) may still be running; " + lock)
    elif survivors:
        pids = ", ".join(f"pid {pid}" for pid in survivors)
        note = f"still running after the stop: {pids}; {lock}"
    else:
        note = "nothing the build started was left running"
    for e in leftovers:
        note += (f"; left in clew's state directory, not removed: {e['what']} {e['path']} "
                 f"({e['bytes'] / 2**20:.1f} MB); {e['fate']}")
    found_doxygen = any(e["path"] == doxygen_path for e in leftovers)
    if doxygen_path and survivors != [] and not found_doxygen:
        note += (f"; a doxygen still running may yet write its database at {doxygen_path} "
                 f"(up to several hundred MB); {_LEFTOVER_KINDS['doxygen_db'][1]}")
    return note


def _build_figures(end: _BuildEnd, db_bytes: int | None) -> str:
    """What the build cost and covered, read from clew's reply and the db on disk."""
    reply = end.reply
    parts = []
    if reply.duration_ms is not None:
        parts.append(f"{reply.duration_ms / 1000:.1f} s")
    if reply.package_version:
        parts.append(f"clew {reply.package_version}")
    if reply.files_in_scope is not None:
        parts.append(f"{reply.files_in_scope} files in scope")
    if reply.indexed_files is not None:
        parts.append(f"{reply.indexed_files} indexed")
    if db_bytes is not None:
        parts.append(f"clew.db {db_bytes / 2**20:.1f} MB")
    return f" ({'; '.join(parts)})" if parts else ""


def _build_write_transcript(record: dict) -> str:
    """The job's audit trail on disk; returns its path. Never raises."""
    try:
        fd, path = _new_raw_file("clew-build-", ".json")
        with os.fdopen(fd, "w", errors="replace") as f:
            json.dump(record, f, indent=1, ensure_ascii=False, default=str)
        return path
    except OSError as e:
        return f"(transcript write failed: {e})"


def _db_bytes(root: str) -> int | None:
    try:
        return os.path.getsize(clew_state.lookup(root).db_path)
    except OSError:
        return None


def _build_end_detail(root: str, end: _BuildEnd, ms: int, left: dict) -> str:
    """The line a build job ends with: what happened, what it cost and covered, and, for
    a build that was stopped, what the stop left behind (`left`: survivors, leftovers)."""
    if end.state == "cancelled":
        detail = f"the build of {root} was cancelled after {ms / 1000:.0f} s"
    elif end.state in ("done", "degraded"):
        detail = end.detail + _build_figures(end, left["db_bytes"])
    else:
        detail = end.detail
    if end.state in ("failed", "cancelled"):
        mid_build = end.state == "cancelled" or end.fail_kind == "BuildTimeout"
        note = _build_stop_note(left["survivors"], left["leftovers"], end.stop_seen,
                                clew_state.doxygen_db_path(root) if mid_build else "")
        detail += f"; {note}"
    return detail


def _build_finish(root: str, job: dict, sess, end: _BuildEnd, t0: float) -> None:
    """Record a build job's end: the job record, the transcript, one ledger row and one
    stderr line (FR-8, FR-11). The job's thread is the only writer of its end."""
    ms = _ms_since(t0)
    stopped = end.state in ("failed", "cancelled")
    survivors = getattr(sess, "survivors", []) if end.stop_seen else None
    left = {"survivors": survivors if stopped else [],
            "leftovers": (_build_leftovers(getattr(sess, "_pid", None), root, job["ts"])
                          if stopped else []),
            "db_bytes": None if stopped else _db_bytes(root)}
    detail = _build_end_detail(root, end, ms, left)
    version = end.reply.package_version if end.reply else None
    transcript = _build_write_transcript({
        "tool": "clew_build", "root": root, "repair": job["repair"], "outcome": end.state,
        "fail_kind": end.fail_kind, "detail": detail, "started": job["ts"], "ms": ms,
        "facts": job["facts"], "clew_version": version, "reply": end.raw,
        "is_error": end.is_error, "survivors": left["survivors"],
        "leftovers": left["leftovers"],
        "cause": end.detail if end.state == "cancelled" else ""})
    if end.state == "failed":
        detail += f". Full reply and timings: {transcript}"
    with _clew_lock:
        job.update(left, detail=detail, fail_kind=end.fail_kind, reply=end.reply, ms=ms,
                   transcript=transcript, session=None, ended=time.time(), state=end.state)
    if end.state == "failed":
        _ledger_fail("clew_build", end.fail_kind, detail, ms, "job:failed")
    else:
        _ledger("clew_build", 0, {}, 0, ms, note=f"job:{end.state}", avoided=0)
    print(f"igorlm: clew build {root} -> {end.state}: {detail}", file=sys.stderr)


def _build_run(root: str, job: dict, repair: bool = False) -> None:
    """The build job's body, on the job's own thread: one build session, one refresh
    call, the reply judged, the end recorded. It is the ONLY place that opens a build
    session.

    Args:
        root: the canonical repository root to build.
        job: the job record `_clew_start_job` made; its `session` is set here, so a
            cancel can close it.
        repair: True rebuilds an index that already exists (clew's refresh with force).
    """
    t0 = time.monotonic()
    sess = None
    try:
        sess = _ClewSession(root, open_timeout=CLEW_BUILD_OPEN_TIMEOUT, for_build=True,
                            repair=repair)
        with _clew_lock:
            job["session"] = sess
            cancelled = job["cancel"]
        end = (_BuildEnd("cancelled", "") if cancelled
               else _build_attempt(sess, root, job, repair))
    except Exception as e:      # noqa: BLE001 — thread boundary: the job must record its end
        if sess is not None:
            sess.close(cancel=True)
        end = _build_failed(f"internal error in the build job ({type(e).__name__}: {e})")
    end = _build_after_cancel(end, job["cancel"])
    try:
        _build_finish(root, job, sess, end, t0)
    except Exception as e:      # noqa: BLE001 — thread boundary: never leave it "running"
        with _clew_lock:
            job.update(state="failed", fail_kind="BuildFailed", session=None,
                       ended=time.time(),
                       detail=f"the build's end could not be recorded ({type(e).__name__}: {e})")
        print(f"igorlm: clew build {root} -> failed: {job['detail']}", file=sys.stderr)


def _build_start(root: str, repair: bool = False,
                 facts: dict | None = None) -> tuple[dict, str]:
    """Start the build job of `root`, or hand back the job that is in the way.

    The caller has already decided the build is wanted and allowed (the switch, the
    doxygen preflight, eligibility, the size limit, and for a repair that the index is
    degraded): nothing here asks again, except the spawn guard in the session itself.

    Args:
        root: the repository root; the job is keyed by its realpath.
        repair: True for the forced rebuild of an existing index (FR-17).
        facts: what the caller knows that belongs in the transcript (the eligibility
            verdict, the doxygen preflight's result).

    Returns:
        (job, how) as `_clew_start_job` returns them: "started", "joined" (`job` may be
        this root's live REFRESH job: check `job["kind"]`) or "busy" (`job` is the build
        of another root).
    """
    root = os.path.realpath(root)
    extra = {"repair": repair, "facts": dict(facts or {}), "cancel": False,
             "stopped": threading.Event(), "session": None, "fail_kind": "",
             "reply": None, "ms": None, "survivors": [], "leftovers": [],
             "transcript": "", "db_bytes": None, "reported": False, "ended": None}
    return _clew_start_job(root, "build", lambda job: _build_run(root, job, repair),
                           extra=extra)


def _build_cancel(root: str) -> dict | None:
    """Stop the build job running for `root`: close its session with cancel, which on
    Linux stops clew-mcp and every process it started, then wait for the job to record
    its end.

    Returns:
        The job, whose `state` is then "cancelled" (or the real end, when the build
        finished first) with the stop's report in `detail` and `survivors`; None when no
        build is running for `root`.
    """
    job = _build_job(root)
    if job is None:
        return None
    with _clew_lock:
        job["cancel"] = True
        sess = job["session"]
    try:
        if sess is not None:
            sess.close(cancel=True)
    finally:
        job["stopped"].set()                # the job thread waits for this close
    job["thread"].join(STOP_TERM_GRACE)
    return job


def _build_stop_at_exit() -> None:
    """A daemon that exits cleanly stops a running build as a cancel does (NFR-6, best
    effort). A daemon that is killed cannot: the build's processes then run on."""
    job = _build_job()
    if job is not None:
        _build_cancel(job["root"])


atexit.register(_build_stop_at_exit)


# ---- clew_build: the tool (feature_clew_index_build Phase 3) ---------------------------
# The ONE call that builds an index (D-B1): a question never does. It decides whether a
# build is wanted and allowed, starts or joins the one job, waits a bounded time and
# reports. Every call writes one zero-token ledger row (FR-11): a build claims no savings.
CLEW_BUILD_WAIT = 60                  # s a call waits for its build by default (D-B2)
CLEW_BUILD_WAIT_MAX = 600             # the most `wait_s` may ask for
# FR-19: what a build costs, in measured terms (clew-trace 1.3.0, doxygen 1.9.8,
# 2026-11-16). The ONE sentence; the over-limit refusal and the BUILDING reply show it.
CLEW_BUILD_COST = ("a first build takes about a minute per 2,000 source files, and near "
                   "5,000 files several minutes and 2 to 5 GB of memory; it does not scale "
                   "evenly")
BUILD_NEXT = "clew_digest and clew_explore can now answer for this repo"
# An end nobody waited for is told to the next call only this long after it (s): later, the
# call is a new request and is judged as one.
BUILD_REPORT_MAX_AGE = 3600


class _BuildAsk(NamedTuple):
    """One clew_build call: what was asked, the canonical root, and when it began."""
    target: str
    root: str
    allow_large: bool
    force: bool
    wait_s: int
    t0: float


def _build_wait_s(wait_s: object) -> int:
    """`wait_s` clamped to 0-CLEW_BUILD_WAIT_MAX; anything that is not a number means the
    default."""
    try:
        return max(0, min(CLEW_BUILD_WAIT_MAX, int(wait_s)))
    except (TypeError, ValueError, OverflowError):
        return CLEW_BUILD_WAIT


def _build_say(note: str, text: str, t0: float) -> str:
    """A clew_build answer that is not a failure, with the call's zero-token row."""
    _ledger("clew_build", 0, {}, len(text), _ms_since(t0), note=note, avoided=0)
    return text


def _build_refuse(reason: str, t0: float, kind: str = "BuildRefused",
                  note: str = "refused") -> str:
    """A clew_build refusal or failure: the IGORLM ERROR and the call's failure row."""
    _ledger_fail("clew_build", kind, reason, _ms_since(t0), note)
    return f"IGORLM ERROR: {reason}"


def _building_reply(job: dict) -> str:
    """What a call is told while the build job runs: not an error (D-B2, FR-19)."""
    root = job["root"]
    verb = "rebuilding" if job.get("repair") else "building"
    return (f"BUILDING: clew is {verb} the index of {root} ({_elapsed_s(job)} s so far). "
            f"For scale, {CLEW_BUILD_COST}. The build continues in the background; re-call "
            f"clew_build(target={root!r}) for status or pass cancel=True to stop it. Until "
            'it ends, clew_digest and clew_explore on this repo answer "retry shortly".')


def _age(seconds: float) -> str:
    return f"{int(seconds)} s" if seconds < 120 else f"{int(seconds // 60)} min"


def _build_report(job: dict, t0: float, how: str = "") -> str:
    """What a call says about a build job, from the job's record: BUILDING while it runs
    (`how`: this call "started" or "joined" it), else its end. An end told to a caller is
    marked reported; `how` '' means the job ended with nobody waiting, and says when."""
    with _clew_lock:
        state, detail, kind = job["state"], job["detail"], job["fail_kind"]
        ended = job.get("ended")
        if state != "running":
            job["reported"] = True
    if state == "running":
        return _build_say(how or "joined", _building_reply(job), t0)
    if not how and ended:
        detail += (f"; this build ended {_age(time.time() - ended)} ago, with no call "
                   "waiting")
    if state in ("failed", "cancelled"):
        if not how:
            detail += f". Re-call clew_build(target={job['root']!r}) to build again"
        return _build_refuse(detail, t0, kind or "BuildFailed", state)
    return _build_say(state, f"{detail}. {BUILD_NEXT}.", t0)


def _unreported_end(job: dict, root: str, now: float) -> bool:
    """Is `job` a build of `root` that ended recently and that no call was told about?"""
    if job.get("kind") != "build" or job["state"] == "running" or job.get("reported"):
        return False
    recent = now - (job.get("ended") or 0) <= BUILD_REPORT_MAX_AGE
    return recent and _same_root(job["root"], root)


def _build_unreported(root: str) -> dict | None:
    """The build job of `root` that ENDED within BUILD_REPORT_MAX_AGE and whose end no
    call has been told yet, else None. A BUILDING reply promises the outcome on re-call:
    without this, a build that failed after its caller left would be started again by
    every status call, and never seen. A success counts only while the root is still
    indexed."""
    now = time.time()
    with _clew_lock:
        found = [job for job in _clew_jobs.values() if _unreported_end(job, root, now)]
    if not found:
        return None
    stopped = found[0]["state"] in ("failed", "cancelled")
    return found[0] if stopped or clew_state.lookup(root).indexed else None


def _build_cancel_reply(root: str, t0: float) -> str:
    """clew_build(cancel=True): stop the running build of `root` and say what the stop
    left behind (FR-7). Nothing running is not an error."""
    job = _build_cancel(root)
    if job is None:
        other = _build_job()
        also = f" (a build of {other['root']} is running)" if other else ""
        return _build_say("no_build", f"no build is running for {root}{also}; nothing was "
                          "stopped", t0)
    with _clew_lock:
        state, detail = job["state"], job["detail"]
    if state == "running":
        return _build_say("cancelled", f"the cancel reached the build of {root}, but the "
                          "job has not recorded its end yet; re-call "
                          f"clew_build(target={root!r}) for it", t0)
    if state != "cancelled":
        return _build_report(job, t0, "joined")      # it ended before the cancel landed
    with _clew_lock:
        job["reported"] = True
    return _build_say("cancelled", f"{detail}.", t0)


def _build_indexed(ask: _BuildAsk) -> str | None:
    """The reply for a root that is already indexed, or None when a repair is to start:
    clew's status says the index is degraded AND the caller passed force (FR-17, D-B9 a).
    One status call on an ordinary session; never a job for a healthy index."""
    root = ask.root
    state, detail = _clew_status(root)
    if state == "partial":
        if ask.force:
            return None
        text = (f"{root} is already indexed by clew, but {detail}; answers may be missing "
                f"most or all of the code: {clew_state.repair_remedy(root)}")
    elif state == "unknown":
        text = f"{root} is already indexed by clew (health not checked: {detail})"
        if ask.force:
            text += ("; not rebuilt, because force=True rebuilds only an index clew "
                     "reports as empty or partial")
    elif ask.force:
        text = (f"the clew index of {root} is healthy, not rebuilt (force=True rebuilds "
                "only an index clew reports as empty or partial)")
    else:
        text = f"{root} is already indexed by clew; nothing to build"
    return _build_say("indexed", text, ask.t0)


def _build_size_refusal(ask: _BuildAsk, eligible: clew_state.Eligibility) -> str:
    """Why this build needs allow_large=True, or '' (FR-4). A first build was counted by
    `build_eligible`; a repair's root is indexed, so it is counted here."""
    if ask.allow_large:
        return ""
    if eligible.code == "large":
        return eligible.reason
    if eligible.code == "indexed":
        return clew_state.size_refusal(ask.root, clew_state.build_max_files())[1]
    return ""


def _build_target_root(target: object) -> str:
    """The canonical repository root a clew_build `target` names, judged by where a
    symlink points (as clew_state.build_eligible judges it); '' for a target that is not
    an absolute path, which names nothing this daemon can resolve."""
    if not isinstance(target, str) or not hostpaths.absolute(os.path.expanduser(target)):
        return ""
    try:
        return os.path.realpath(_repo_root(os.path.realpath(os.path.expanduser(target))))
    except (ValueError, OSError):           # an embedded NUL: build_eligible says "unusable"
        return ""


def _build_begin(ask: _BuildAsk) -> str:
    """Decide a new build and start it: the doxygen preflight, eligibility, for an indexed
    root the health question and the repair, the size limit, then start-or-join and the
    bounded wait."""
    dox = clew_state.doxygen_ready(DOXYGEN)
    if not dox.ok:
        return _build_refuse("clew_build cannot build an index on this machine: "
                             f"{dox.reason}", ask.t0)
    limit = None if ask.allow_large else clew_state.build_max_files()
    eligible = clew_state.build_eligible(ask.target, max_files=limit)
    if eligible.code == "indexed":
        reply = _build_indexed(ask)
        if reply is not None:
            return reply
    elif not eligible.ok and eligible.code != "large":
        return _build_refuse(eligible.reason, ask.t0)
    too_large = _build_size_refusal(ask, eligible)
    if too_large:
        return _build_refuse(f"{too_large}. For scale, {CLEW_BUILD_COST}", ask.t0)
    facts = {"eligibility": eligible._asdict(), "doxygen": dox._asdict()}
    job, how = _build_start(ask.root, repair=eligible.code == "indexed", facts=facts)
    if how == "busy":
        other = job["root"]
        return _build_refuse(
            f"clew is already building the index of {other} ({_elapsed_s(job)} s so far), "
            "and the daemon builds one index at a time: wait for it, or stop it with "
            f"clew_build(target={other!r}, cancel=True)", ask.t0)
    if job["kind"] != "build":
        return _build_say("running", f"a refresh of the clew index of {ask.root} is running "
                          f"({_elapsed_s(job)} s so far), so no build was started; retry "
                          "shortly", ask.t0)
    job["thread"].join(ask.wait_s)
    return _build_report(job, ask.t0, how)


@_tool()
@_tracked
def clew_build(target: str, wait_s: int = 60, allow_large: bool = False,
               cancel: bool = False, force: bool = False) -> str:
    """Build the clew code index of ONE repository, so clew_digest and clew_explore can
    answer about it. The only IgorLM call that builds an index: a question never does.
    `target`: an absolute path inside the repo (the root is derived). The root must be a
    git work tree or hold a `.clew.yaml`; never /, the home directory or a parent of it.
    The build runs in the daemon, through clew itself. No model is used and nothing is
    written into the repo: the index goes to clew's state directory. clew needs a system
    doxygen with sqlite3 support (`sudo apt install doxygen`); without it this refuses
    and says how to fix it. COST: about a minute per 2,000 source files at first, several
    minutes and 2 to 5 GB of memory near 5,000, and it does not scale evenly. Without a
    `.clew.yaml` clew indexes the WHOLE repository (for a Rust repo, cargo may use the
    network). A repo over 5,000 files (tracked, plus untracked and not ignored) is
    refused with its count unless allow_large=True. The call waits up to `wait_s` seconds
    (default 60, 0-600): a build that ends in time is reported with its duration, file
    counts and index size; a longer one returns BUILDING and continues in the background,
    so re-call with the same target for status. One build runs at a time. cancel=True
    stops the running build of that repo (on Linux, with every process it started). An
    indexed repo is not rebuilt: if clew reports its index as empty or partial the reply
    says so, and force=True rebuilds it. force never rebuilds a healthy index."""
    t0 = time.monotonic()
    reply = _clew_build_reply(target, wait_s, allow_large, cancel, force, t0)
    note = clew_state.upgrade_note(CLEW_MCP) if _clew_available() else ""
    return f"{reply}\n⚠ clew upgrade: {note}" if note else reply


def _clew_build_reply(target: str, wait_s: int, allow_large: bool, cancel: bool,
                      force: bool, t0: float) -> str:
    """clew_build's reply before any version note: the switch, clew's detection, the
    target, a cancel, a running or unreported job, else a new build (_build_begin)."""
    root = _build_target_root(target)
    if clew_state.build_mode() == "never":
        remedy = clew_state.build_remedy(root or None)
        return _build_refuse("building a clew index is switched off "
                             f"(IGORLM_CLEW_BUILD=never). {remedy}", t0)
    if not _clew_available():
        return _build_refuse(_clew_missing_reason(), t0)
    if not root:
        return _build_refuse(clew_state.build_eligible(target, count=False).reason, t0)
    if cancel:
        return _build_cancel_reply(root, t0)
    running = _build_job(root)
    if running is not None:                 # a status re-call: answered from the record
        running["thread"].join(_build_wait_s(wait_s))
        return _build_report(running, t0, "joined")
    past = None if (force or allow_large) else _build_unreported(root)
    if past is not None:                    # a retry with force or allow_large is a new ask
        return _build_report(past, t0)
    return _build_begin(_BuildAsk(target, root, allow_large, force, _build_wait_s(wait_s), t0))


# ---- clew_digest: one structural question over ONE clew session ------------------------
# feature_igorlm_share_boost Phase B (FR-17..FR-21, D-8). Every clew request of one call
# runs in ONE session, because the follow-ups depend on earlier replies: a name the index
# lacks is searched for (FR-18), a name several symbols share is expanded (FR-19), a
# zero-hit search of several words is retried word by word (FR-20), and the subject's
# direct callees and the symbols the question names are co-dossiered (D-8). The subject's
# own requests are sent exactly as before (RT-B1). A follow-up that fails costs only itself;
# a dead session stops the follow-ups and the answer says so. CLEW_DIGEST_TIMEOUT bounds the
# whole session, spawn included, as it bounded _clew_call's single batch.
CLEW_DIGEST_TIMEOUT = 120             # s for one call's clew session, spawn included
CLEW_SUBJECTS_MAX = 8                 # clew's dossier takes a list of up to 8 names
CLEW_RESOLVE_TOP = 3                  # FR-18/19: at most this many identities answered for
CLEW_BODY_LINES = 200                 # body lines of the subject (and of a resolved name)
CLEW_CO_BODY_LINES = 60               # body lines of a co-dossier (D-8)
CLEW_CALLEES_MAX = 6                  # direct callees co-dossiered (D-8)
CLEW_QUESTION_SYMBOLS_MAX = 4         # question-named symbols co-dossiered (D-8)
CLEW_SPELLING_LIMIT = 50              # rows of the close-spelling search (FR-18)
# feature_offset_gaps_round2 FR-3.2: an ambiguous name the question's words do not narrow to
# CLEW_RESOLVE_TOP is narrowed by a short dossier of each identity (at most this many),
# kept when its callers or callees hold an identifier the question names.
CLEW_NARROW_PROBES = 6
CLEW_NARROW_BODY_LINES = 20
# D-8's switch: IGORLM_CLEW_CODOSSIER=off sends the subject's own requests only.
CLEW_CODOSSIER = os.environ.get("IGORLM_CLEW_CODOSSIER", "on").strip().lower() != "off"
CLEW_TOOLS = ("clew_digest", "clew_explore")


def _clew_grant_root(tool, params, result):
    """The repo root a finished clew tool call grants direct clew access to (B.3, FR-21),
    else None: its answer is an IGORLM ERROR or is flagged NOT_FOUND (answer_signals,
    which reads neither the evidence block nor the footer). The ONE decision; _finish_call
    writes the grant (_grant_roots), which lets the clew gate pass the fallback dossier."""
    target = params.get("target") if tool in CLEW_TOOLS else None
    if not isinstance(target, str) or not hostpaths.absolute(os.path.expanduser(target)):
        return None                    # as _grant_targets: a relative path names nothing here
    flagged = {"ERROR", "NOT_FOUND"} & set(answer_signals.flags(result))
    return _repo_root(target) if flagged else None


class _ClewRefusal(Exception):
    """A clew_digest answer decided without the model; `kind` is its ledger failure kind
    (None: the row is the call's early row, as for a clew error reply)."""

    def __init__(self, kind, message):
        super().__init__(message)
        self.kind = kind


class _ClewRequest(NamedTuple):
    """One clew_digest call's arguments, `subject` as a list of names (FR-17)."""
    question: str
    subjects: list
    search: str
    corpus: str
    depth: int
    qualified: str
    kind: str
    model: str
    max_answer_tokens: int
    evidence: bool

    def dossier_args(self):
        """The subject's dossier request: exactly the shipped one when neither
        `qualified` nor `kind` is given (RT-B1)."""
        args = {"subject": self.subjects[0] if len(self.subjects) == 1 else self.subjects}
        args.update((k, v) for k, v in (("qualified", self.qualified), ("kind", self.kind))
                    if v)
        args.update(depth=self.clamped_depth(), max_body_lines=CLEW_BODY_LINES)
        return args

    def clamped_depth(self):
        return max(1, min(6, self.depth))

    def label(self):
        """The ledger row's note: the subject names, else the search text."""
        return ", ".join(self.subjects) or self.search


class _ClewSection(NamedTuple):
    label: str                        # "=== clew <label> ===" in the model's input
    text: str
    counted: bool                     # charged as avoided source (False: D-8 context)


class _ClewSubject(NamedTuple):
    name: str
    text: str                         # its found single dossier
    index: int                        # its section


class _ClewGather:
    """One clew_digest's clew results over one session: the sections in feed order, the
    notes for the answer head, the names already dossiered, the ONE subject dossier the
    D-8 callees come from (None when there are several), resolved_via and the co-dossier
    count."""

    def __init__(self, sess, req, root, deadline):
        self.sess, self.req, self.root, self.deadline = sess, req, root, deadline
        self.sections, self.notes, self.subject = [], [], None
        self.names = {t for s in req.subjects for t in clew_state.normalize_subject(s)}
        self.resolved_via, self.co_names, self.stopped = None, 0, ""

    def call(self, tool, args, primary=False):
        """The reply text, or None for a follow-up that failed (an error reply, a protocol
        error, a dead session). The subject's own request raises instead."""
        if self.stopped:
            return None
        try:
            _, text, err = self.sess.call(tool, args,
                                          timeout=max(1, self.deadline - time.monotonic()))
        except Exception as e:                    # a follow-up never costs the answer
            if primary:
                raise
            self._lost(tool, e)
            return None
        if err and primary:
            raise _ClewRefusal(None, f"IGORLM ERROR: clew: {text[:300]} — build the index "
                                     "(clew index action='refresh') or use clew directly.")
        return None if err else text

    def _lost(self, tool, e):
        """A follow-up that raised: a dead session stops the rest, and the answer says so;
        any other error (a protocol error reply; the session lives on) costs that call."""
        if isinstance(e, ClewSessionDead):
            self.stopped = str(e)[:120]
            self.notes.append(f"(clew follow-up calls stopped: {self.stopped}) ")
        else:
            print(f"igorlm: clew_digest follow-up {tool} failed ({type(e).__name__}: "
                  f"{e})"[:300], file=sys.stderr)

    def add(self, label, text, counted=True):
        self.sections.append(_ClewSection(label, text, counted))
        return len(self.sections) - 1

    def joined(self, counted_only=False):
        return "\n\n".join(f"=== clew {s.label} ===\n{s.text}" for s in self.sections
                           if s.counted or not counted_only)

    def facts(self):
        """The row facts this call's resolution and co-dossiers earned (FR-21, D-8)."""
        return {k: v for k, v in (("resolved_via", self.resolved_via),
                                  ("co_dossiers", self.co_names)) if v}


def _clew_subjects(subject, qualified):
    """(names, problem): `subject` as a list of up to CLEW_SUBJECTS_MAX names ([] for
    none), or an IGORLM ERROR for a shape clew's dossier refuses (FR-17)."""
    names = [subject] if isinstance(subject, str) else list(subject or [])
    problem = _subjects_problem(names, qualified)
    return ([], problem) if problem else ([n for n in names if n], "")


def _subjects_problem(names, qualified):
    """The IGORLM ERROR for a `subject` / `qualified` shape the dossier refuses, or ''."""
    if not all(isinstance(n, str) for n in names):
        return "IGORLM ERROR: `subject` takes a symbol name or a list of names (strings)"
    count = len([n for n in names if n])
    if count > CLEW_SUBJECTS_MAX:
        return (f"IGORLM ERROR: `subject` takes at most {CLEW_SUBJECTS_MAX} names "
                f"(got {count}) — split the question")
    if qualified and count != 1:
        return ("IGORLM ERROR: `qualified` picks one identity of ONE name — give a "
                "single `subject` with it")
    return ""


def _clew_gather(root, req):
    """Every clew request of one clew_digest call, over ONE session (CLEW_DIGEST_TIMEOUT
    overall, spawn included). Raises _ClewRefusal for an answer decided without the
    model, and the session's own exceptions."""
    deadline = time.monotonic() + CLEW_DIGEST_TIMEOUT
    with _ClewSession(root, open_timeout=CLEW_DIGEST_TIMEOUT) as sess:
        g = _ClewGather(sess, req, root, deadline)
        if req.search:
            _gather_search(g)
        if req.subjects:
            _gather_subjects(g)
        if CLEW_CODOSSIER:
            _gather_co_dossiers(g)
    return g


def _gather_search(g):
    """The search request, as shipped; a text of several words that matched nothing as a
    whole is retried with up to 3 distinctive words, and the answer says so (FR-20)."""
    req = g.req
    text = g.call("search", {"text": req.search, "corpus": req.corpus, "limit": 25},
                  primary=True)
    g.add("search", text)
    if clew_state.found("search", text) or len(req.search.split()) < 2:
        return
    words = clew_state.distinct_words(req.search, 3, clew_state.token_hits(text))
    if not words:
        return
    g.notes.append(f"(search `{req.search}` matched no single symbol; retried word by "
                   f"word: {', '.join(words)}) ")
    if [w for w in words if _search_word(g, w)]:
        g.resolved_via = "per_word"


def _search_word(g, word):
    """One per-word retry; its rows join the evidence when it found any."""
    text = g.call("search", {"text": word, "corpus": g.req.corpus, "limit": 25})
    if not clew_state.found("search", text):
        return False
    g.add(f"search (word: {word})", text)
    return True


def _gather_subjects(g):
    """The subject's dossier request, as shipped. A list's missing names are resolved
    and noted when they stay missing; a single name the index lacks is resolved or
    refused; a found single name several symbols share is expanded (FR-17..FR-19)."""
    text = g.call("dossier", g.req.dossier_args(), primary=True)
    if len(g.req.subjects) > 1:
        g.add("dossier", text)
        _resolve_missing(g, clew_state.missing_subjects(text),
                         clew_state.found("dossier", text))
        return
    name = g.req.subjects[0]
    if clew_state.found("dossier", text):
        g.subject = _ClewSubject(name, text, g.add("dossier", text))
        _expand_ambiguous(g, name)
        return
    if g.req.qualified:
        raise _qualified_refusal(g, name)     # never answered for another identity (M1)
    resolved = _resolve(g, name, required=True)
    if len(resolved) == 1:
        g.subject = resolved[0]
        _expand_ambiguous(g, name)


def _qualified_refusal(g, name):
    """M1: the caller's `qualified` matched no identity. Refused, never answered for another
    one and never searched for: the plain dossier says which identities the index holds
    under `name` (several: SymbolAmbiguous; one or none: SymbolNotFound)."""
    text = g.call("dossier", {"subject": name, "depth": g.req.clamped_depth(),
                              "max_body_lines": CLEW_BODY_LINES}, primary=True)
    sigs, total = clew_state.known_identities(text)
    kind = "SymbolAmbiguous" if total > 1 else "SymbolNotFound"
    return _ClewRefusal(kind, _qualified_message(name, g.req.qualified, sigs, total, g.root))


def _resolve_missing(g, missing, found_any):
    """EC-B1: resolve only the list's missing names; the ones that stay missing are noted,
    and refused only when the list found nothing at all."""
    unresolved = [n for n in missing if not _resolve(g, n, required=False)]
    if unresolved and not found_any and len(unresolved) == len(missing):
        raise _ClewRefusal("SymbolNotFound", _not_found_message(", ".join(unresolved), [],
                                                                g.root))
    if unresolved:
        g.notes.append(f"(not in the index: {', '.join(unresolved)}) ")


def _resolve(g, name, required):
    """FR-18: dossier what a missed `name` most likely meant, at most CLEW_RESOLVE_TOP of
    the best-ranked candidates, and note it. Returns the _ClewSubject of each dossiered.
    Nothing to dossier refuses a required name (SymbolNotFound, naming the files that
    mention it); a tie of more than CLEW_RESOLVE_TOP is narrowed by the question
    (feature_offset_gaps_round2 FR-3.2, _narrowed) and refused when that leaves none or
    still too many (SymbolAmbiguous). An optional name is only noted."""
    cands, files = _search_candidates(g, name)
    chosen, tied = clew_state.pick_resolution(cands, CLEW_RESOLVE_TOP)
    if tied:
        chosen = _narrowed(g, tied, name, lambda c: {"subject": c.name, "kind": c.kind})
        if chosen:
            g.notes.append(f"(picked by your question from {len(tied)} equal matches) ")
        elif required:
            raise _ClewRefusal("SymbolAmbiguous", _tie_message(name, tied, g.root))
    got = [s for s in (_dossier_candidate(g, name, c) for c in chosen) if s]
    if got:
        _note_resolved(g, name, got, cands)
    elif required:
        raise _ClewRefusal("SymbolNotFound", _not_found_message(name, files, g.root))
    return got


def _search_candidates(g, name):
    """(ranked candidates, files that mention it) for a missed name: a search of each
    normalized try until one ranks a followable row, then one close-spelling search."""
    files = []
    for t in clew_state.normalize_subject(name):
        text = g.call("search", {"text": t, "corpus": "symbols", "limit": 25})
        files = files or clew_state.file_rows(text)
        cands = clew_state.rank_candidates(text, name)
        if cands:
            return cands, files
    query = clew_state.spelling_query(name)
    if not query:
        return [], files
    text = g.call("search", {"text": query, "corpus": "symbols", "limit": CLEW_SPELLING_LIMIT})
    return clew_state.rank_candidates(text, name), files


def _dossier_candidate(g, name, c):
    """Dossier one resolution candidate (with its kind); its _ClewSubject, or None."""
    text = g.call("dossier", {"subject": c.name, "kind": c.kind,
                              "depth": g.req.clamped_depth(), "max_body_lines": CLEW_BODY_LINES})
    if not clew_state.found("dossier", text):
        return None
    g.names.add(c.name)
    return _ClewSubject(c.name, text, g.add(f"dossier (resolved from {name})", text))


def _note_resolved(g, name, got, cands):
    answered = ", ".join(f"`{s.name}`" for s in got)
    others = list(dict.fromkeys(c.name for c in cands
                                if c.name not in {s.name for s in got}))[:3]
    closest = f" — closest others: {', '.join(others)}" if others else ""
    g.notes.append(f"(subject `{name}` is not in the index; answered for {answered}"
                   f"{closest}) ")
    g.resolved_via = "search"


def _expand_ambiguous(g, written):
    """FR-19: the subject's found dossier names several symbols. Answer for the ones the
    question (or the written name) points at, else for all of them when at most
    CLEW_RESOLVE_TOP, each identity beyond the one clew described through `qualified=`;
    else refuse with the signatures to pick from (SymbolAmbiguous)."""
    if g.req.qualified or g.subject is None:
        return
    sigs, primary, total = clew_state.ambiguous_signatures(g.subject.text)
    if sigs:
        picked = _pick_identities(g, sigs, total, written)
        got = [x for x in (_dossier_qualified(g, s) for s in picked if s != primary) if x]
        _adopt_identities(g, picked, primary in picked, got, total)


def _adopt_identities(g, picked, kept_primary, got, total):
    """What an expansion answered for: drop the identity clew described when it is not
    one of them, say so in the head, and keep ONE subject for the D-8 callees only when
    one identity was picked."""
    if got:
        if not kept_primary:
            g.sections.pop(g.subject.index)   # clew described an identity not meant
        g.notes.append(f"(`{g.subject.name}` names {total} symbols; answered for "
                       f"{', '.join(s.qualified for s in picked)}) ")
        g.resolved_via = g.resolved_via or "qualified"
    g.subject = None if len(picked) > 1 else (got[0] if got else g.subject)


def _pick_identities(g, sigs, total, written):
    """The identities to answer for (at most CLEW_RESOLVE_TOP), or the refusal: the ones
    the question points at (_narrowed), else all of them when there are few enough."""
    name = g.subject.name
    picked = _narrowed(g, sigs, written, lambda s: {"subject": name, "qualified": s.qualified})
    picked = picked or (sigs if total <= CLEW_RESOLVE_TOP else [])
    if not picked or len(picked) > CLEW_RESOLVE_TOP:
        raise _ClewRefusal("SymbolAmbiguous", _signatures_message(name, sigs, total, g.root))
    return picked


def _narrowed(g, items, written, probe):
    """FR-3.2 (feature_offset_gaps_round2): at most CLEW_RESOLVE_TOP of `items` (an
    ambiguous dossier's identities, or a tie's search candidates) that the question points
    at, else []. The ONE narrowing for both refusal sites. Stage 1, the question's words:
    the file, directory or name parts it writes (clew_state.narrow_identities). Stage 2,
    when stage 1 leaves more than CLEW_RESOLVE_TOP and at most CLEW_NARROW_PROBES and the
    question names other identifiers: the ones whose callers or callees hold one of them,
    from a short dossier of each (`probe(item)` is its request)."""
    picked = clew_state.narrow_identities(items, f"{g.req.question} {written}")
    pool = picked or items
    if len(pool) <= CLEW_RESOLVE_TOP:
        return picked
    named = clew_state.question_symbols(g.req.question, g.names | {written},
                                        CLEW_NARROW_PROBES)
    if not named or len(pool) > CLEW_NARROW_PROBES:
        return []
    kept = _by_neighbours(g, pool, set(named), probe)
    return kept if len(kept) <= CLEW_RESOLVE_TOP else []


def _by_neighbours(g, pool, named, probe):
    """FR-3.2 stage 2: the items whose short dossier's callers or callees hold a name in
    `named`. Any probe that fails (an error reply, a dead session) abandons the stage,
    [] (EC-3.2): the caller then refuses as stage 1 would have."""
    kept = []
    for item in pool:
        text = g.call("dossier", dict(probe(item), depth=1,
                                      max_body_lines=CLEW_NARROW_BODY_LINES))
        if text is None:
            return []
        if named & clew_state.neighbour_names(text):
            kept.append(item)
    return kept


def _dossier_qualified(g, sig):
    text = g.call("dossier", {"subject": g.subject.name, "qualified": sig.qualified,
                              "depth": g.req.clamped_depth(), "max_body_lines": CLEW_BODY_LINES})
    if not clew_state.found("dossier", text):
        return None
    return _ClewSubject(g.subject.name, text,
                        g.add(f"dossier (qualified {sig.qualified})", text))


def _gather_co_dossiers(g):
    """D-8: after the subject, the bodies of its direct callees (a "what does it do / how"
    question about ONE found symbol at depth 1) and the symbols the question names, each
    group in one dossier request with shorter bodies. Context for the model, never charged
    as avoided source."""
    s = g.subject
    if s is not None and g.req.clamped_depth() == 1 and clew_state.wants_callees(
            g.req.question):
        callees = clew_state.callee_names(s.text, CLEW_CALLEES_MAX)
        _co_dossier(g, [n for n in callees if n not in g.names], f"callees of {s.name}")
    named = clew_state.question_symbols(g.req.question, g.names, CLEW_QUESTION_SYMBOLS_MAX)
    _co_dossier(g, named, "named in the question")


def _co_dossier(g, names, why):
    if not names or g.stopped:
        return
    text = g.call("dossier", {"subject": names if len(names) > 1 else names[0],
                              "depth": 1, "max_body_lines": CLEW_CO_BODY_LINES})
    g.names.update(names)
    if clew_state.found("dossier", text):
        g.add(f"dossier ({why})", text, counted=False)
        g.co_names += len(names)


def _not_found_message(name, files, root):
    mention = f" Files that mention it: {', '.join(files)}." if files else ""
    return (f"IGORLM ERROR: clew has no symbol {name!r} in {root}'s index, and searching "
            "the index for it found none either — refusing to answer from an empty dossier "
            "(a model given nothing invents plausible files; happened 2026-08-31)."
            f"{mention} Find the right spelling with clew search (or the `search=` "
            "argument here), or use the clew tools directly.")


def _tie_message(name, tied, root):
    listed = ", ".join(f"{c.name} ({c.file})" if c.file else c.name for c in tied[:12])
    more = f" and {len(tied) - 12} more" if len(tied) > 12 else ""
    return (f"IGORLM ERROR: clew has no symbol {name!r} in {root}'s index, and "
            f"{len(tied)} symbols match it equally ({tied[0].tier}): {listed}{more}. Re-ask "
            "clew_digest with subject= set to the one you mean.")


def _signatures_message(name, sigs, total, root):
    listed = ", ".join(f"{s.qualified} ({s.file}:{s.line})" for s in sigs)
    shown = f"{len(sigs)} of {total} shown; clew search lists the rest" \
        if total > len(sigs) else f"{total} in all"
    return (f"IGORLM ERROR: `{name}` names {total} symbols in {root}'s index and the "
            "question points at none of them — re-ask clew_digest with qualified= set to "
            f"one of: {listed} ({shown}).")


def _qualified_message(name, qualified, sigs, total, root):
    head = (f"IGORLM ERROR: qualified={qualified!r} is not an identity of `{name}` in "
            f"{root}'s index, so nothing was answered for another one.")
    if not sigs:
        return (f"{head} The index has no symbol {name!r} either — find the right spelling "
                "with clew search (or the `search=` argument here), or use the clew tools "
                "directly.")
    listed = ", ".join(f"{s.qualified} ({s.file}:{s.line})" for s in sigs)
    shown = f" ({len(sigs)} of {total} shown)" if total > len(sigs) else ""
    redo = "with qualified= set to one of them" if total > 1 else "without qualified="
    return f"{head} It holds {total} named `{name}`: {listed}{shown}. Re-ask clew_digest {redo}."


def _clew_refuse(refusal, req):
    """A refusal decided without the model: its failure row (when it has a kind) and its
    text."""
    if refusal.kind:
        _ledger_fail("clew_digest", refusal.kind, str(refusal)[:200], 0, req.label()[:60])
    return str(refusal)


def _clew_keep(g):
    """Write the joined clew results to a raw file (its path is returned, and noted)."""
    fd, rawfile = _new_raw_file("clew-", ".json")
    with os.fdopen(fd, "w", errors="replace") as f:
        f.write(g.joined())
    _call_facts(raw_path=rawfile, **g.facts())
    return rawfile


def _clew_ungrounded(text, fed, ms, rawfile, req):
    """(withheld, note): the withheld-answer refusal when the answer cites files absent
    from the clew evidence the model was fed and from Claude's question (the 2026-08-31
    fabrication guard, _ungrounded_verdict), else (None, the question note or "")."""
    bad, note = _ungrounded_verdict(text, fed, req.question)
    if not bad:
        return None, note
    _ledger_fail("clew_digest", "UngroundedAnswer",
                 f"answer cited files absent from clew evidence: {', '.join(bad[:5])}",
                 ms, req.label()[:60])
    return ("IGORLM ERROR: withheld an UNGROUNDED answer — the model cited "
            f"{', '.join(bad[:5])}, which appear nowhere in the clew evidence "
            f"(kept at {rawfile}). Use the clew tools directly for this question."), ""


def _clew_builder(root, question, rawfile, ev, *, model_key):
    """_chat_fitted's build(budget): the clew prompt over the raw results, read whole (the
    window for `model_key`, the key the call sends, H2-10) or cut to the engine-measured
    budget on a refit."""
    window = _read_capped(rawfile, model_key=model_key)

    def build(budget):
        fed, note = window if budget is None else _read_capped(rawfile, budget,
                                                               model_key=model_key)
        return _Attempt([{"role": "system", "content": ev.system(CLEW_SYSTEM)},
                         {"role": "user",
                          "content": f"REPO: {root}\n{fed}\n\nQUESTION: {question}"}],
                        len(fed), (fed, note))
    return build


def _clew_answer(root, g, fresh):
    """The model's answer over the gathered clew results, behind the shipped grounding gate
    and through the one success tail; the head carries the gather's notes."""
    joined, req = g.joined(), g.req
    if not joined.strip():
        return ("IGORLM ERROR: clew returned nothing — is the repo indexed? "
                "(clew index action=refresh)")
    rawfile, ev = _clew_keep(g), _Evidence(req.evidence)
    try:
        (text, usage, ms, finish), (fed, note), refit = _chat_fitted(
            req.model, _clew_builder(root, req.question, rawfile, ev, model_key=req.model),
            req.max_answer_tokens)
    except Exception as e:
        return _err(e, tool="clew_digest")
    withheld, asked = _clew_ungrounded(text, fed, ms, rawfile, req)
    if withheld:
        return withheld
    ev.from_clew(root, fed, fresh)
    head = (f"{refit}{fresh}{note}{''.join(g.notes)}{asked}clew results: {len(joined):,} "
            f"chars kept at {rawfile}\n\n{_note(usage)}")
    row = ("clew_digest", len(g.joined(counted_only=True)), usage, ms, req.label()[:60])
    return _answer_tail(head, text, finish, row, ev)


@_tool()
@_tracked
def clew_digest(question: str, target: str, subject: str | list[str] = "", search: str = "",
                corpus: str = "symbols", depth: int = 1, model: str = "fast",
                max_answer_tokens: int = 1500, evidence: bool = True, qualified: str = "",
                kind: str = "") -> str:
    """Ask a STRUCTURAL question through the clew code index SERVER-SIDE — who calls
    X, what X calls, where it is defined, which thread/locks/requirements — and get
    only the distilled answer; the dossier JSON (10-40 KB per symbol) never enters
    your context. `subject`: a symbol name, or a list of up to 8 (dossier; `depth` 2-6
    adds a causal chain). A name the index lacks is searched for, and the answer says
    what it answered for. A name several symbols share is answered for all of them (up
    to 3, or the ones the question names), else their signatures come back: re-ask with
    `qualified=` set to one; `kind` narrows by kind. The subject's direct callees and
    the symbols the question names are read too. `search`: free text to find names
    (corpus symbols|prose|files|config|locks|threads); several words that match nothing
    together are retried one by one. Give one or both. `target`: any path inside the
    repo (root is derived). An unindexed repo fails loud BEFORE starting clew and names
    `clew_build(target)`, the one call that builds an index (a question does not); during
    a build this says to retry shortly.
    evidence: append the cited lines, read verbatim by the server from the repo (default
    on; pass false when you need only locations)."""
    subjects, problem = _clew_subjects(subject, qualified)
    if problem:
        return problem
    if not (subjects or search):
        return "IGORLM ERROR: give `subject` (symbol name) and/or `search` (text)"
    root, _, refusal = _clew_ready("clew_digest", target)
    if refusal:
        return refusal
    fresh = _clew_ensure_fresh(root, CLEW_REFRESH_WAIT)
    req = _ClewRequest(question, subjects, search, corpus, depth, qualified, kind, model,
                       max_answer_tokens, evidence)
    try:
        g = _clew_gather(root, req)
    except _ClewRefusal as refusal:
        return _clew_refuse(refusal, req)
    except Exception as e:
        return f"IGORLM ERROR: clew call failed ({type(e).__name__}: {e}) — use clew directly."
    return _clew_answer(root, g, fresh)


# ---- clew_explore: the local model drives clew ----------------------------------------
# clew_digest is single-shot: Claude must already know the symbol. clew_explore hands the
# WALK to the local model — search for names, dossier them, follow callers (backward) or
# callees (forward) — in a bounded loop over ONE clew-mcp session, and returns one answer.
# Nothing here trusts the model: the repository is pinned server-side (clew honours a
# model-supplied `target`, verified 2026-10-09), every argument is whitelisted and
# clamped, every bound forces a final answer with tools WITHHELD, and the same mechanical
# gates as clew_digest (found-evidence, _ungrounded_paths) decide what Claude sees.
EXPLORE_MAX_STEPS = 16
EXPLORE_CALLS_PER_STEP = 4
EXPLORE_CALL_TIMEOUT = 180            # s per clew call (clew's own auto-refresh may lock 120 s)
EXPLORE_OPEN_TIMEOUT = 60             # s for clew-mcp to start and initialise
EXPLORE_FINAL_FLOOR = 120             # s the forced final answer gets, even past the deadline
EXPLORE_TURN_OVERHEAD = 600           # chars per step: the assistant echo + tool-message wrappers
# One answer budget for every model turn, the forced final one included (max_tokens is an
# upper bound: a tool turn that stops early costs nothing). Raised 1,500 -> 3,000 default and
# 4,000 -> 6,000 top (feature_offset_gaps_round2 FR-3.1); the top stays inside the answer
# margin _max_input_chars keeps free (BUDGET_MARGIN_TOKENS), so the evidence budget is
# unchanged.
EXPLORE_ANSWER_TOKENS = (100, 6000)
EXPLORE_CORPORA = ("symbols", "prose", "files", "config", "locks", "threads")
# clew 1.0.39 accepts forward(s)/downstream and backward(s)/upstream — and REFUSES "back"
# (verified live 2026-10-09), though models trained on clew's prose may say it.
_EXPLORE_DIRECTIONS = {"forward": "forward", "forwards": "forward", "downstream": "forward",
                       "backward": "backward", "backwards": "backward", "back": "backward",
                       "upstream": "backward"}

EXPLORE_SYSTEM = (
    "You are IgorLM, a code-structure investigator. Answer ONE question about a code "
    "repository by calling two read-only tools over its `clew` index, then answering.\n"
    "- dossier(subject): a FUNCTION/VARIABLE NAME (or a list of up to 8) -> signature, "
    "file, line span, callers, callees, body. Subjects are symbol names, never file "
    "paths. To walk a call chain use depth 2-6: direction='backward' walks CALLERS "
    "upstream (who calls X, and who calls those); direction='forward' walks CALLEES "
    "downstream (what X calls, and what those call).\n"
    "- search(text): find names when you have none. EVERY word must match one symbol, so "
    "give one or two distinctive words, never a phrase.\n"
    "Procedure: if the question names something that is likely a symbol (e.g. 'the "
    "search tool' -> search, 'the spawn site' -> a spawn/session function), dossier that "
    "name first. 'Trace from A down to B' = dossier A with direction='forward' and depth "
    "3-4; 'who ultimately calls X' = dossier X with direction='backward'. Follow the names "
    "the results give you; stop as soon as they answer the question and never repeat a "
    "call. Then answer WITHOUT calling tools: name symbols exactly and cite file:line "
    "ONLY from the tool results. If the results do not contain the answer, say it was not "
    "found — never guess. Be compact: the caller pays for every token."
)
EXPLORE_NUDGE = ("Your last reply was empty. Either call search or dossier, or answer the "
                 "question now from the results above.")
EXPLORE_FINAL = ("{why} No more tool calls are possible. Answer the question now using ONLY "
                 "the clew results above, citing file:line from them; say plainly what is "
                 "missing if they do not suffice.")

_SUB_INDEX_PROP = {"type": "string", "description":
                   "Only for a split repository: a built sub-index such as 'first-party'. "
                   "Normally omit."}
CLEW_EXPLORE_TOOLS = [
    {"type": "function", "function": {
        "name": "search",
        "description": "Find symbol/file names in the code index from words. Use when you "
                       "do not know the exact name; then dossier the names it returns.",
        "parameters": {"type": "object", "properties": {
            "text": {"type": "string", "description": "Two or three distinctive words."},
            "corpus": {"type": "string", "enum": list(EXPLORE_CORPORA),
                       "description": "symbols (default) | prose | files | config | "
                                      "locks | threads"},
            "limit": {"type": "integer", "description": "Max rows, 1-50 (default 25)."},
            "sub_index": _SUB_INDEX_PROP},
            "required": ["text"]}}},
    {"type": "function", "function": {
        "name": "dossier",
        "description": "Everything the index knows about a named symbol: signature, file, "
                       "line span, callers, callees, body. depth 2-6 walks a call chain: "
                       "direction='backward' = callers upstream, 'forward' = callees "
                       "downstream.",
        "parameters": {"type": "object", "properties": {
            "subject": {"anyOf": [{"type": "string"},
                                  {"type": "array", "items": {"type": "string"}}],
                        "description": "A symbol name, or a list of up to 8 names."},
            "depth": {"type": "integer", "description": "1 (default) to 6."},
            "direction": {"type": "string", "enum": ["forward", "backward"],
                          "description": "Walk direction for depth >= 2."},
            "kind": {"type": "string", "description": "Narrow when a name has several kinds."},
            "qualified": {"type": "string",
                          "description": "Exact signature from an ambiguous reply."},
            "max_body_lines": {"type": "integer", "description": "Source lines, <= 200."},
            "max_neighbors": {"type": "integer", "description": "Callers/callees, <= 20."},
            "sub_index": _SUB_INDEX_PROP},
            "required": ["subject"]}}},
]


class _ExploreRefusal(Exception):
    """A defined clew_explore refusal (not a fault): `kind` is its ledger kind."""
    def __init__(self, kind, message):
        super().__init__(message)
        self.kind = kind


def _env_int(name, default):
    try:
        return int(os.environ.get(name) or default)
    except ValueError:
        return default


def _explore_clamps(max_steps, max_answer_tokens):
    """(max_steps, max_answer_tokens) clamped to 1-EXPLORE_MAX_STEPS / EXPLORE_ANSWER_TOKENS."""
    lo, hi = EXPLORE_ANSWER_TOKENS
    return (max(1, min(EXPLORE_MAX_STEPS, int(max_steps))),
            max(lo, min(hi, int(max_answer_tokens))))


def _explore_tools(built_sub_indexes):
    """The tool surface for one root: `sub_index` is offered only when the root HAS a
    built sub-index (a model shown the parameter on a plain repo guesses one, live
    2026-10-09, and wastes a step on the refusal)."""
    if built_sub_indexes:
        return CLEW_EXPLORE_TOOLS
    tools = json.loads(json.dumps(CLEW_EXPLORE_TOOLS))
    for t in tools:
        t["function"]["parameters"]["properties"].pop("sub_index", None)
    return tools


def _explore_reserve(question, max_steps):
    """Window chars that are NOT evidence: framing, tool schemas, prompts, per-turn echo."""
    return (PROMPT_FRAMING + len(json.dumps(CLEW_EXPLORE_TOOLS)) + len(EXPLORE_SYSTEM)
            + len(EXPLORE_FINAL) + len(question) + max_steps * EXPLORE_TURN_OVERHEAD)


def _explore_budget(question, max_steps, *, model_key):
    """Total evidence chars one exploration may feed: the configured cap, never more than
    the local window (for `model_key`, the key its turns send, H2-10) leaves after the
    reserve, never negative."""
    cap = _env_int("IGORLM_EXPLORE_EVIDENCE_CHARS", 200_000)
    window = _max_input_chars(model_key)
    return max(0, min(cap, window - _explore_reserve(question, max_steps)))


def _parse_tool_args(raw):
    """(dict, None) from a tool call's arguments string, else (None, error text). A
    truncated string (finish=length) is just one more kind of invalid JSON."""
    if isinstance(raw, dict):
        return raw, None
    try:
        args = json.loads(raw) if (raw or "").strip() else {}
    except (TypeError, ValueError) as e:
        return None, f"arguments are not valid JSON ({e})"
    if not isinstance(args, dict):
        return None, "arguments must be a JSON object"
    return args, None


def _clamp_int(value, lo, hi):
    if isinstance(value, bool):
        raise ValueError("boolean is not an integer")
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("not a finite number")   # JSON 1e999 parses to inf
    return max(lo, min(hi, int(value)))


def _explore_subject(subj):
    """A dossier subject (a name, or a list capped at 8 names), or None if invalid."""
    if isinstance(subj, str) and subj.strip():
        return subj.strip()
    if isinstance(subj, list) and subj and all(isinstance(x, str) and x.strip() for x in subj):
        return [x.strip() for x in subj][:8]
    return None


def _explore_dossier_args(raw):
    subj = _explore_subject(raw.get("subject"))
    if subj is None:
        return None, "dossier needs `subject`: a symbol name, or a list of up to 8 names"
    out = {"subject": subj}
    if "depth" in raw:
        out["depth"] = _clamp_int(raw["depth"], 1, 6)
    if "direction" in raw:
        d = _EXPLORE_DIRECTIONS.get(str(raw["direction"]).strip().lower())
        if d is None:
            return None, "direction must be 'forward' (callees) or 'backward' (callers)"
        out["direction"] = d
    for k in ("kind", "qualified"):
        if k in raw:
            if not isinstance(raw[k], str):
                return None, f"`{k}` must be a string"
            out[k] = raw[k]
    out["max_body_lines"] = _clamp_int(raw.get("max_body_lines", 80), 1, 200)
    if "max_neighbors" in raw:
        out["max_neighbors"] = _clamp_int(raw["max_neighbors"], 1, 20)
    return out, None


def _explore_search_args(raw):
    text = raw.get("text")
    if not isinstance(text, str) or not text.strip():
        return None, "search needs `text`: two or three distinctive words"
    out = {"text": text.strip()}
    if "corpus" in raw:
        if raw["corpus"] not in EXPLORE_CORPORA:
            return None, f"corpus must be one of {', '.join(EXPLORE_CORPORA)}"
        out["corpus"] = raw["corpus"]
    if "limit" in raw:
        out["limit"] = _clamp_int(raw["limit"], 1, 50)
    return out, None


def _explore_args(tool, raw, built_sub_indexes, root):
    """THE sanitiser every model-supplied argument passes through: (args, None) for clew,
    or (None, error). A per-tool key whitelist — so a model-supplied `target` (or any other
    unknown key) is dropped and the repository stays pinned — with server-side clamps, and
    `sub_index` only when it names a BUILT sub-index of the pinned root.

    The model can never pick `target`. The server adds it, set to `root` (the pinned root,
    the string given to `--repo`), exactly when a sub-index is named: clew 1.3.0 refuses
    `sub_index` without `target` (live 2026-11-16). A call without `sub_index` carries no
    `target`. With `target` sent, clew BUILDS a named part that has no database, so the
    built-only check here is the one thing that keeps a build out of the loop. `root` has
    no default on purpose: a caller that forgot it would send `sub_index` alone again."""
    if tool not in ("dossier", "search"):
        return None, f"unknown tool {tool!r} — only dossier and search are available"
    if not isinstance(raw, dict):
        return None, "arguments must be a JSON object"
    raw = {k: v for k, v in raw.items() if v is not None}
    try:
        out, err = (_explore_dossier_args if tool == "dossier" else _explore_search_args)(raw)
    except (TypeError, ValueError, OverflowError):
        return None, ("depth, limit, max_body_lines and max_neighbors must be integers")
    if err:
        return None, err
    if "sub_index" in raw:
        si = raw["sub_index"]
        if not (isinstance(si, str) and si in built_sub_indexes):
            return None, (f"sub_index {si!r} is not a built sub-index of this repository "
                          f"(built: {', '.join(sorted(built_sub_indexes)) or 'none'}) — omit it")
        out["sub_index"], out["target"] = si, root    # together, or neither
    return out, None


def _explore_built(run, raw):
    """The built sub-index set ONE call is checked against. A call that names a
    `sub_index` re-reads the registry (one small JSON read and a file check), because the
    run's own set was read once at the start and clew would build a part whose clew.db has
    gone since. `lookup` never raises and reports no sub-index for a root it cannot
    confirm, so this fails closed. Any other call uses the run's set, unread."""
    if raw.get("sub_index") is None:
        return run.built
    return clew_state.lookup(run.root).built_sub_indexes


def _call_key(tool, args):
    """Identity of a sanitised call, independent of key order (dedupe)."""
    return tool + " " + json.dumps(args, sort_keys=True)


class _ExploreEvidence:
    """The one record of exactly what the model was fed: per-result cap, total budget,
    found-evidence (judged on the FULL result), the grounding corpus, dedupe map and the
    raw byte count for the ledger."""

    def __init__(self, budget, result_cap):
        self.budget = max(0, int(budget))
        self.result_cap = max(1, int(result_cap))
        self.used = self.raw_bytes = self.truncated = self.calls = 0
        self.any_found = self.last_found = False
        self.exhausted = self.budget == 0
        self.seen = {}                            # _call_key -> step that made the call
        self._fed = []

    @property
    def remaining(self):
        return max(0, self.budget - self.used)

    @property
    def corpus(self):
        return "\n".join(self._fed)

    def add(self, tool, args, text, is_error):
        """The text to feed for one clew result (head-only with a loud marker past the
        cap), or None — and exhausted — when it would overrun the budget."""
        self.calls += 1
        self.raw_bytes += len(text.encode(errors="replace"))
        self.last_found = (not is_error) and clew_state.found(tool, text)
        fed, cut = text, len(text) > self.result_cap
        if cut:
            fed = (text[:self.result_cap] + f"\n... ⚠ RESULT TRUNCATED: {len(text):,} chars, "
                   f"only the first {self.result_cap:,} shown — narrow the call "
                   "(max_body_lines, a more specific subject) for the rest.")
        if len(fed) > self.remaining:
            self.exhausted, self.last_found = True, False
            return None
        self.used += len(fed)
        self.truncated += cut
        self.any_found = self.any_found or self.last_found
        self._fed.append(fed)
        return fed


def _assistant_echo(turn):
    """The assistant message to thread back: content and tool calls, never reasoning."""
    return {"role": "assistant", "content": turn["content"] or "",
            "tool_calls": [{"id": c["id"], "type": "function",
                            "function": {"name": c["name"], "arguments": c["arguments"]}}
                           for c in turn["tool_calls"]]}


class _ExploreRun:
    """Mutable state of one clew_explore call: conversation, evidence, usage, bound hit,
    and the transcript records."""

    def __init__(self, question, root, model, max_steps, max_answer_tokens, built, fresh):
        self.question, self.root, self.model = question, root, model
        self.max_steps, self.max_answer_tokens = max_steps, max_answer_tokens
        self.built, self.fresh = built, fresh
        self.tools = _explore_tools(built)
        self.messages = [{"role": "system", "content": EXPLORE_SYSTEM},
                         {"role": "user", "content": f"REPO: {root}\nQUESTION: {question}"}]
        self.ev = _ExploreEvidence(_explore_budget(question, max_steps, model_key=model),
                                   _env_int("IGORLM_EXPLORE_RESULT_CHARS", 24_000))
        self.deadline = _env_int("IGORLM_EXPLORE_DEADLINE", 300)
        self.t0 = time.monotonic()
        self.usage = {"prompt_tokens": 0, "completion_tokens": 0}
        self.turns = self.tool_turns = self.requested = 0
        self.bound, self.bound_detail = "", ""
        self.records = []
        self.evidence = None                      # clew_explore sets the call's _Evidence
        self.asked_note = ""                      # FR-3.4: files only the question named

    def remaining(self):
        return self.deadline - (time.monotonic() - self.t0)

    def ms(self):
        return int((time.monotonic() - self.t0) * 1000)


def _explore_turn(run, tools, timeout=None):
    """One model turn; usage summed, the turn recorded in the transcript."""
    turn, usage, _ms, finish = _chat_turn(
        run.model, run.messages, run.max_answer_tokens, tools=tools,
        timeout=max(1, run.remaining() if timeout is None else timeout))
    run.turns += 1
    for k in run.usage:
        run.usage[k] += int((usage or {}).get(k) or 0)
    run.records.append({"type": "turn", "n": run.turns, "tools_offered": tools is not None,
                        "finish": finish, "content": turn["content"],
                        "tool_calls": turn["tool_calls"]})
    return turn, finish


def _explore_one(run, sess, tc, rec):
    """Execute ONE requested tool call; returns the text for its role:tool message."""
    args, err = _parse_tool_args(tc["arguments"])
    if err is None:
        args, err = _explore_args(tc["name"], args, _explore_built(run, args), run.root)
    if err:
        rec["refused"] = err
        return f"ERROR: {err}"
    rec["args"] = args
    key = _call_key(tc["name"], args)
    if key in run.ev.seen:
        rec["duplicate_of_step"] = run.ev.seen[key]
        return (f"ERROR: duplicate of a call already made in step {run.ev.seen[key]} — its "
                "result is above; do not repeat calls.")
    cap = min(EXPLORE_CALL_TIMEOUT, run.remaining())
    try:
        tool, text, is_error = sess.call(tc["name"], args, timeout=max(1, cap))
    except ClewCallTimeout as e:
        # Cut short by the DEADLINE (the cap came from run.remaining()) is the time bound,
        # not a dead session; only the per-call ceiling itself means clew is stuck.
        run.bound = "time" if cap < EXPLORE_CALL_TIMEOUT else "dead"
        run.bound_detail = str(e)
        rec["error"] = f"ClewCallTimeout: {e}"
        return f"ERROR: clew call timed out ({e}); no further calls are possible."
    except ClewSessionDead as e:
        run.bound, run.bound_detail = "dead", str(e)
        rec["error"] = f"ClewSessionDead: {e}"
        return f"ERROR: the clew session died ({e}); no further calls are possible."
    except Exception as e:                        # MCPError reply: the session is alive
        rec["error"] = f"{type(e).__name__}: {e}"[:300]
        return f"ERROR: clew call failed ({type(e).__name__}: {e})"[:400]
    fed = run.ev.add(tool, args, text, is_error)
    if fed is not None:
        run.ev.seen[key] = run.tool_turns          # only a FED result can be "above"
    rec.update(is_error=is_error, result_chars=len(text), found=run.ev.last_found,
               fed=fed is not None, result_fed=fed or "")
    if fed is None:
        run.bound = "evidence"
        return ("ERROR: evidence budget exhausted — this result was NOT added; answer from "
                "the results above.")
    return fed


def _explore_execute(run, sess, calls):
    """Answer EVERY tool_call id of one turn: at most EXPLORE_CALLS_PER_STEP executed, the
    rest (and any after a bound is hit) answered with a skip, so the conversation stays
    well-formed for the next request."""
    for i, tc in enumerate(calls):
        run.requested += 1
        rec = {"type": "call", "step": run.tool_turns, "id": tc["id"], "tool": tc["name"],
               "raw_args": tc["arguments"][:2000]}
        run.records.append(rec)
        if i >= EXPLORE_CALLS_PER_STEP:
            text = (f"ERROR: skipped: max {EXPLORE_CALLS_PER_STEP} per step — request it "
                    "again next turn if still needed.")
        elif run.bound:
            text = f"ERROR: skipped: {run.bound} bound reached — answer from the results above."
        elif run.remaining() <= 0:
            run.bound = "time"
            text = "ERROR: skipped: time budget exhausted — answer from the results above."
        else:
            text = _explore_one(run, sess, tc, rec)
        if text.startswith("ERROR: skipped"):
            rec["skipped"] = text
        run.messages.append({"role": "tool", "tool_call_id": tc["id"], "content": text})


def _explore_loop(run, sess):
    """Model turns with tools until the model answers or a bound is hit. Returns the
    outcome for _explore_finish as a dict: answer/finish, or error."""
    nudged = False
    while not run.bound:
        if run.tool_turns >= run.max_steps:
            run.bound = "step"
            break
        if run.remaining() <= 0:
            run.bound = "time"
            break
        try:
            turn, finish = _explore_turn(run, run.tools)
        except TimeoutError:
            # The turn overran its remaining-deadline cap: that IS the time bound (FR-9) —
            # answer from the evidence, never throw it away behind a generic error.
            if not run.ev.any_found:
                return {"error": _ExploreRefusal(
                    "TimeBudget", f"a model turn ran past the time budget ({run.deadline}s "
                                  "deadline) before any clew evidence was found")}
            run.bound = "time"
            break
        if turn["tool_calls"]:
            run.tool_turns += 1
            run.messages.append(_assistant_echo(turn))
            _explore_execute(run, sess, turn["tool_calls"])
            continue
        if turn["content"]:
            return {"answer": turn["content"], "finish": finish}
        if nudged:
            return {"error": _ExploreRefusal(
                "EmptyTurn", "the local model returned two empty turns in a row")}
        nudged = True
        run.messages.append({"role": "user", "content": EXPLORE_NUDGE})
    return _explore_forced_final(run)


_EXPLORE_BOUND_WHY = {
    "step": "The step budget is used up.",
    "evidence": "The evidence budget is used up.",
    "time": "The time budget is used up.",
    "dead": "The clew session has died.",
}


def _explore_forced_final(run):
    """One last turn with tools WITHHELD (omitted, not merely discouraged) — unless there is
    nothing to answer from, in which case the gates refuse without asking. A final turn
    that overruns its own cap is the time bound too, never a generic error."""
    if run.bound == "dead" and not run.ev.any_found:
        return {"error": ClewSessionDead(run.bound_detail)}
    if run.bound == "time" and not run.ev.any_found:
        return {"error": _ExploreRefusal(
            "TimeBudget", f"the time budget ({run.deadline}s deadline) ran out before any "
                          "clew evidence was found")}
    if not run.ev.any_found:
        return {"answer": "", "finish": ""}       # _explore_finish refuses (NoEvidence)
    run.messages.append({"role": "user", "content": EXPLORE_FINAL.format(
        why=_EXPLORE_BOUND_WHY.get(run.bound, ""))})
    cap = max(EXPLORE_FINAL_FLOOR, run.remaining())
    try:
        turn, finish = _explore_turn(run, None, timeout=cap)
    except TimeoutError:
        return {"error": _ExploreRefusal(
            "TimeBudget", f"the forced final answer overran its {cap:.0f}s cap — the "
                          "evidence gathered is in the transcript")}
    return {"answer": turn["content"], "finish": finish}


def _explore_bound_note(run):
    if run.bound == "step":
        return (f"⚠ step budget exhausted (max_steps={run.max_steps}) — the answer was "
                "forced from the evidence gathered so far. ")
    if run.bound == "evidence":
        return (f"⚠ evidence budget exhausted ({run.ev.used:,} of {run.ev.budget:,} chars "
                "fed) — the answer was forced from the evidence gathered so far. ")
    if run.bound == "time":
        return (f"⚠ time budget exhausted ({run.deadline}s deadline) — the answer was forced "
                "from the evidence gathered so far. ")
    if run.bound == "dead":
        return (f"⚠ PARTIAL — clew session died mid-exploration ({run.bound_detail}); "
                "answered from the evidence gathered before it died. ")
    return ""


def _explore_write_transcript(run, outcome):
    """The full audit trail (every turn, every call with sanitised args, every result as
    fed, the outcome) on disk; returns its path. Never raises."""
    try:
        fd, path = _new_raw_file("clew-", ".json")
        with os.fdopen(fd, "w", errors="replace") as f:
            json.dump({"tool": "clew_explore", "root": run.root, "question": run.question,
                       "model": run.model, "max_steps": run.max_steps,
                       "evidence_budget": run.ev.budget, "evidence_fed": run.ev.used,
                       "bound": run.bound, "records": run.records, "outcome": outcome},
                      f, indent=1, ensure_ascii=False, default=str)
        return path
    except OSError as e:
        return f"(transcript write failed: {e})"


def _explore_gate(run, answer, error):
    """(kind, message) when the outcome must be refused, else None. Order: a defined
    refusal/death, zero tool calls, no found evidence, no answer, ungrounded paths."""
    if isinstance(error, _ExploreRefusal):
        return error.kind, str(error)
    if isinstance(error, ClewSessionDead):
        return "ClewSessionDead", (f"the clew session died before any evidence was gathered "
                                   f"({error})")
    if run.requested == 0:
        return "NoToolCalls", ("the local model answered without calling clew at all, so "
                               "nothing grounds its answer (an engine that ignores `tools` "
                               "does this)")
    if not run.ev.any_found:
        return "NoEvidence", (f"none of the {run.ev.calls} clew call(s) found anything — "
                              "refusing to answer from empty results (a model given nothing "
                              "invents plausible files)")
    if not answer:
        return "EmptyAnswer", "the local model's final answer was empty"
    bad, run.asked_note = _ungrounded_verdict(answer, run.ev.corpus, run.question)
    if bad:
        return "UngroundedAnswer", (f"withheld an UNGROUNDED answer — the model cited "
                                    f"{', '.join(bad[:5])}, which appear nowhere in the clew "
                                    "evidence")
    return None


def _explore_finish(run, answer=None, finish="", error=None):
    """EVERY exit of clew_explore once the session was attempted ends here: the gates,
    the transcript, the ledger row and the output. Faults (balancer/LM Studio errors)
    go through _err; refusals are loud IGORLM ERRORs naming the transcript."""
    if error is not None and not isinstance(error, (_ExploreRefusal, ClewSessionDead)):
        path = _explore_write_transcript(run, {"error": f"{type(error).__name__}: {error}"})
        return (_err(error, tool="clew_explore", ms=run.ms(), note=run.question[:60])
                + f" (transcript: {path})")
    refused = _explore_gate(run, answer, error)
    if refused:
        kind, message = refused
        path = _explore_write_transcript(run, {"refused": kind, "message": message,
                                               "answer": answer})
        _ledger_fail("clew_explore", kind, message, run.ms(), run.question[:60])
        return (f"IGORLM ERROR: clew_explore: {message} — use the clew tools directly "
                f"(transcript: {path}).")
    path = _explore_write_transcript(run, {"answer": _cut_off(answer, finish),
                                           "finish": finish})
    trunc = (f"⚠ {run.ev.truncated} clew result(s) cut to the per-result cap "
             f"({run.ev.result_cap:,} chars). " if run.ev.truncated else "")
    head = (f"{run.fresh}{_explore_bound_note(run)}{trunc}{run.asked_note}clew_explore: "
            f"{run.turns} model turn(s), {run.ev.calls} clew call(s), {run.ev.used:,} chars "
            f"of evidence; transcript: {path}\n\n{_note(run.usage)}")
    if run.evidence is not None:
        run.evidence.from_clew(run.root, run.ev.corpus, run.fresh)
    return _answer_tail(head, answer, finish, ("clew_explore", run.ev.raw_bytes, run.usage,
                                               run.ms(), run.question[:60]), run.evidence)


@_tool()
@_tracked
def clew_explore(question: str, target: str, model: str = "fast", max_steps: int = 8,
                 max_answer_tokens: int = 3000, evidence: bool = True) -> str:
    """Answer a MULTI-HOP structural question by letting the LOCAL model drive the clew
    code index SERVER-SIDE — it searches for names, pulls dossiers and walks callers
    (upstream) or callees (downstream) itself, in one clew session — and get back one
    cited answer plus the path of a full transcript; no clew JSON enters your context.
    Use it for chains and unknown names ('trace the path from X to where Y happens',
    'who ultimately calls Z'); use clew_digest when you already know the one symbol.
    `target`: any path inside the repo (root is derived). An unindexed repo fails loud
    BEFORE starting clew and names `clew_build(target)`, the one call that builds an
    index. Bounded by max_steps (1-16), an evidence budget and a deadline; a
    bound forces an answer from what was found and says so. max_answer_tokens (100-6000)
    caps every model turn, the final answer included. Answers citing files absent from
    the evidence are withheld, unless your question named them. model: 'fast' (default)
    or 'smart'. evidence: append the cited lines, read verbatim by the server from the
    repo (default on; pass false when you need only locations)."""
    max_steps, max_answer_tokens = _explore_clamps(max_steps, max_answer_tokens)
    if not (question or "").strip():
        return "IGORLM ERROR: give a `question`"
    root, verdict, refusal = _clew_ready("clew_explore", target)
    if refusal:
        return refusal
    fresh = _clew_ensure_fresh(root, CLEW_REFRESH_WAIT)
    run = _ExploreRun(question, root, model, max_steps, max_answer_tokens,
                      verdict.built_sub_indexes, fresh)
    run.evidence = _Evidence(evidence)
    try:
        with _ClewSession(root, open_timeout=EXPLORE_OPEN_TIMEOUT) as sess:
            outcome = _explore_loop(run, sess)
    except ClewNotIndexed as e:                   # the registry changed under us
        outcome = {"error": _ExploreRefusal("NotIndexed", str(e))}
    except Exception as e:                        # balancer/LM Studio faults, clew start
        outcome = {"error": e}
    return _explore_finish(run, **outcome)


@_tool()
@_tracked
def commit_message(repo_path: str = ".", staged: bool = True,
                   hint: str = "", model: str = "fast") -> str:
    """Draft a Conventional-Commits message SERVER-SIDE from the staged diff (or the
    working-tree diff with staged=false) — the diff never enters your context.
    Refuses loudly if the diff exceeds the local window: then summarize with
    `git diff --stat` and write it yourself. `hint` adds intent the diff can't show.
    Pass repo_path as an absolute path: the shared daemon refuses a relative one, the
    default "." included."""
    refused = _relative_paths_refusal([repo_path])     # the default "." included (FR-7)
    if refused:
        return refused
    repo = os.path.expanduser(repo_path)
    args = ["git", "-C", repo, "diff", "--cached"] if staged else ["git", "-C", repo, "diff"]
    try:
        r = subprocess.run(args, capture_output=True, text=True, encoding="utf-8",
                           errors="replace", timeout=60)
    except (OSError, subprocess.TimeoutExpired) as e:
        return f"IGORLM ERROR: git failed: {e}"
    if r.returncode != 0:
        return f"IGORLM ERROR: git diff rc={r.returncode}: {r.stderr.strip()[:300]}"
    diff = r.stdout
    if not diff.strip():
        return "IGORLM ERROR: empty diff — nothing " + ("staged" if staged else "changed")
    budget = _max_input_chars(model) - PROMPT_FRAMING
    if len(diff) > budget:
        return (f"IGORLM ERROR: diff is {len(diff):,} chars, over the local window "
                f"({budget:,}) — run `git diff {'--cached ' if staged else ''}--stat` "
                "and write the message yourself, or commit in smaller pieces.")
    stat = subprocess.run(args + ["--stat"], capture_output=True, text=True,
                          errors="replace", timeout=60).stdout
    try:
        text, usage, ms, finish = _chat(model, [
            {"role": "system", "content": COMMIT_SYSTEM},
            {"role": "user", "content": (f"INTENT HINT: {hint}\n\n" if hint else "")
             + f"DIFFSTAT:\n{stat}\nDIFF:\n{diff}"},
        ], 600)
    except Exception as e:
        return _err(e, tool="commit_message")
    if text.startswith("```"):
        text = "\n".join(l for l in text.split("\n") if not l.startswith("```"))
    _ledger("commit_message", len(diff), usage, len(text), ms, repo[-40:])
    return _note(usage) + text.strip()


_COPY_WHERE = {True: "local copy on disk", False: "NO local copy",
               None: "local copy unknown: lms ls failed"}
_VISION_SETTLED = ("ready", "failed", "downloaded", "evicted")


def _vision_loaded_line(probe):
    """doctor's READY line for an LM Studio instance: the instance's identifier when it is
    not the bare key (a `key@quant` variant), plus D-1's note when the variant in use is not
    the pinned one. One bare-key variant reads as before (NFR-4)."""
    inst = getattr(probe, "instance", None)
    shown = f"{VISION_MODEL} as {inst}" if inst and inst != VISION_MODEL else VISION_MODEL
    note = _vision_variant_note(getattr(probe, "variant", None))
    return (f"vision     : READY — {shown} loaded in LM Studio"
            + (f" ({note})" if note else ""))


def _vision_copy_where(probe):
    """doctor's local-copy text for a probe: _COPY_WHERE's, plus D-1's note naming the
    variant in use when it is not the pinned one (bug_vision_two_variants)."""
    where = _COPY_WHERE[probe[1]]
    note = _vision_variant_note(getattr(probe, "variant", None)) if probe[1] else ""
    return f"{where}, {note}" if note else where


def _vision_resolution_note(st, now):
    """FR-B6: the vision resolver's detail as what it is, the LAST resolution and its age.
    After an external unload it no longer reads as if vision were still loaded."""
    if not st.get("ts"):
        return "no resolution yet"
    age = _lmstudio.age_text(now - st["ts"])
    detail = st.get("detail") or "idle"
    if st.get("state") in _VISION_SETTLED:
        return f"last resolution {st['state']} ({age} ago): {detail}"
    return f"resolution {st.get('state')} for {age}: {detail}"


def _doctor_own_line(rec):
    """FR-11: doctor's line for our healthy engine, from its spawn record. READY only when
    its spawner recorded the image check (FR-7); one without (started by older code) is
    UNVERIFIED. Pure."""
    if rec.get("smoke_s") is None:
        return (f"vision     : UNVERIFIED — own llama-server on :{VISION_OWN_PORT} answers "
                "/health, but no image check is recorded for it (started by older IgorLM "
                "code?)")
    return (f"vision     : READY — own llama-server (CPU) on :{VISION_OWN_PORT}: "
            f"{_own_summary(rec)}")


def _doctor_vision_lines(fix):
    """doctor's vision lines. Only a local instance or our engine is READY; an LM Link
    instance is listed on a line of its own (FR-1). The local copy is tri-state (FR-8). A
    vision slot other than "auto" has lines of its own (Task 3.3)."""
    slot = _vision_slot()
    if not _vision_auto(slot):
        return _doctor_slot_lines(slot)
    probe = _vision_probe()
    loaded, local = probe
    remote = getattr(probe, "remote", [])      # a bare (loaded, local) pair lists none
    st = dict(_vision_state)
    lines = []
    unused = loaded and _placement_in_force()[0] == _placement.CPU   # FR-13: never posted
    own_up = _own_healthy()          # also read when LM Studio's copy serves: the RAM line
    if loaded and not unused:
        lines.append(_vision_loaded_line(probe))
    elif own_up:
        note = _vision_variant_note(getattr(probe, "variant", None))
        lines.append(_doctor_own_line(_read_own_record()) + (f" ({note})" if note else ""))
    else:
        lines.append(f"vision     : NOT LOADED — {VISION_MODEL} ({_vision_copy_where(probe)}; "
                     f"{_vision_resolution_note(st, time.time())})")
        fb = _vision_fallback_model()
        lines.append(f"             fallback: {fb or 'none available'}")
        if fix and st["state"] not in ("downloading", "loading"):
            lines.append(f"             fix: resolution {_kick_vision_resolution(load=True)} "
                         "(background — run doctor again for progress)")
    lines.append(_doctor_placement_line())
    lines.append(_doctor_host_ram_line(own_up))
    if unused:
        lines.append("             LM Studio's local instance is loaded but not used: the vision "
                     "placement is CPU")
    if remote:
        lines.append(f"             remote (LM Link) instances, not used: {', '.join(remote)}")
    return lines


def _doctor_host_ram_line(running):
    """doctor's host RAM line (bug_vision_cpu_host_ram FR-7), indented under the vision line:
    a fresh verdict on this host's memory now, display only (doctor never starts or stops an
    engine because of it). `running`: OUR engine is up."""
    ram, setting = _vision_ram_now()
    return "             " + vision_ram.doctor_line(ram, running, setting)


def _doctor_engines(engines):
    """doctor's engines line: each configured engine with its model, window and fast method
    (backends.fast_method; "none" when it serves smart work only)."""
    return "engines    : " + ", ".join(
        f"{e['name']} ({e['model']}, ctx={e['context_budget']:,}, "
        f"fast: {backends.fast_method(e) or 'none'})" for e in engines)


def _doctor_fast_warning(status_backends):
    """The warning for backends the balancer's /status says have no fast method, "" when
    there are none. A balancer older than /status `fast_method` is read through its
    suppresses_reasoning instead — which is what that balancer itself admits on."""
    def fast(b):
        return b.get("fast_method") if "fast_method" in b else b.get("suppresses_reasoning", True)
    nosup = [b.get("name", "?") for b in status_backends if not fast(b)]
    if not nosup:
        return ""
    return (f"  ⚠ {', '.join(nosup)} does not suppress reasoning — fast work avoids it "
            f"(pinned fast policies 400)")


def _doctor_clew_lines() -> list[str]:
    """doctor's clew block: the clew line and, only when clew is detected, the doxygen
    line (FR-15: clew cannot build an index without a doxygen that has sqlite3 support).
    The clew line names the installed clew-trace version when it can be read, and a
    clew-trace older than clew_state.CLEW_TESTED adds one warning line with the upgrade
    command (bug_bench_unverified_citations); it is never refused."""
    if not _clew_available():
        return ["clew       : not installed — clew_digest/clew_explore fail loud, search "
                "runs without dossiers (optional)"]
    n = clew_state.built_count()                     # registry entries with a clew.db
    version = clew_state.clew_version(CLEW_MCP)
    named = f", clew-trace {version}" if version else ""
    lines = [f"clew       : available ({CLEW_MCP}{named}), {n} built target(s) — "
             "clew_digest + clew_explore + search enrichment on; clew_build builds an "
             "unindexed repo"]
    warning = clew_state.version_warning(version)
    if warning:
        lines.append(f"  ⚠ clew upgrade: {warning}")
    dox = clew_state.doxygen_ready(DOXYGEN)
    if dox.ok:
        lines.append(f"doxygen    : ok ({dox.exe})")
    else:
        state = "MISSING" if dox.code == "missing" else "UNUSABLE"
        lines.append(f"doxygen    : {state} — clew_build cannot build an index: {dox.reason}")
    return lines


def _doctor_migrated_head():
    """doctor's engine, balancer and mode lines until a selection is saved: d665c05's, byte
    for byte (NFR-1). Returns (lines, balancer up)."""
    lines, bal_up = [], False
    try:
        engines = backends.load()
        lines.append(_doctor_engines(engines))
    except backends.ConfigError as e:
        engines = None
        lines.append(f"engines    : IGORLM ERROR: {e}")
    unavailable = [m for m, ok in routing_mode.available(engines).items() if not ok]
    mode, mnote = routing_mode.read_mode()
    pol = routing_mode.policies(mode)
    mline = (f"mode       : {mode} — {routing_mode.label(mode)} "
             f"(fast→{pol['fast']}, smart→{pol['smart']})")
    if mnote:
        mline += f"  {mnote}"
    if unavailable:
        mline += f"  ⚠ unavailable without more config: {', '.join(unavailable)}"
    try:
        with _open_local(_balancer_status_url(), 4) as r:
            d = json.load(r)
        bal_up = True
        lines.append(_doctor_balancer_up_line(d.get("backends", [])))
        missing = [pid for pid in pol.values() if pid not in d.get("policies", {})]
        if missing:
            # TWO causes, and "restart the balancer" only helps one of them. If the
            # config on disk does not DERIVE the id (no engine suppresses reasoning →
            # no "*-fast" id exists for any mode), no restart can conjure it; say what
            # would — the same sentence `igorlmctl mode set` now gives,
            # and consistent with the suppression note added just below.
            # NB `advice`, never `fix`: `fix` is doctor()'s boolean PARAMETER (this block
            # lived there), and rebinding it to an advice string made doctor(fix=False)
            # perform repairs (a truthy string) and doctor(fix=True) skip them (an empty one).
            _short, advice = routing_mode.unavailable_reason(mode, engines)
            mline += (f"  ⚠ balancer lacks policy id(s) {', '.join(missing)} — " +
                      (advice if advice else
                       f"backends.toml does derive them, so restart {BALANCER_UNIT} "
                       "to pick up the current POLICIES table"))
        mline += _doctor_fast_warning(d.get("backends", []))
    except Exception as e:
        lines.append(_doctor_balancer_down_line(e))
    lines.append(mline)
    return lines, bal_up


def _doctor_balancer_up_line(rows):
    """doctor's balancer line for an answering balancer. A row the balancer marked down
    (`healthy`) or whose last probe was refused (`reachable: false`) is not listed as
    healthy, and the refused ones are named (bug_dashboard_followups FR-A3)."""
    healthy = [b["name"] for b in rows if b.get("healthy") and b.get("reachable") is not False]
    unreachable = [b["name"] for b in rows if b.get("reachable") is False]
    line = f"balancer   : UP — healthy backends: {', '.join(healthy) or 'NONE'}"
    return line + (f"; unreachable: {', '.join(unreachable)}" if unreachable else "")


def _doctor_balancer_down_line(exc):
    """doctor's balancer line when its /status could not be read (`exc` says why)."""
    return f"balancer   : DOWN ({type(exc).__name__}) — digest/draft will fail loud"


def _doctor_balancer_status():
    """(the balancer's /status payload or None, doctor's balancer line)."""
    try:
        with _open_local(_balancer_status_url(), 4) as r:
            status = json.load(r)
        return status, _doctor_balancer_up_line(status.get("backends", []))
    except Exception as e:
        return None, _doctor_balancer_down_line(e)


_DOCTOR_WHERE = {"local": "this machine", "link": "LM Link peer", "unknown": "unknown location"}


def _doctor_saved_head():
    """doctor's head once a selection is saved (Task 3.5): the selection source, one line
    per entry in rank order, the note from backends.effective(), then the balancer line and
    the mode line. Returns (lines, balancer up)."""
    lines = []
    try:
        eff = _saved_effective()
    except (backends.ConfigError, OSError) as e:
        eff = None
        lines.append(f"models     : IGORLM ERROR: {e}")
    if eff is not None and eff.source != "saved":     # removed since the stat
        return _doctor_migrated_head()
    status, bal_line = _doctor_balancer_status()
    if eff is not None:
        lines += _doctor_model_lines(eff, status)
    lines.append(bal_line)
    lines.append(_doctor_saved_mode(eff, status))
    return lines, status is not None


def _doctor_model_lines(eff, status):
    """The selection source line, each entry in rank order, the note and the privacy line."""
    sel = eff.selection
    rows = {b.get("name"): b for b in (status or {}).get("backends", [])}
    ps = _lms_rows("ps")
    out = [f"models     : saved in {backends.models_path()} (version {sel['version']}, "
           f"spread {sel['spread']}, vision {sel['vision']})"]
    out += [f"  {i}. {_doctor_entry(e, rows.get(e['name']), ps)}"
            for i, e in enumerate(sel["entries"], 1)]
    if eff.note:
        out.append(f"  note: {eff.note}")
    offsite = [e["name"] for e in sel["entries"]
               if e["enabled"] and e.get("engine") and e["location"] != "local"]
    if offsite:
        out.append(f"  ⚠ file contents of calls routed to {', '.join(offsite)} leave this "
                   "machine (an LM Link peer, or a location IgorLM cannot confirm)")
    return out


def _doctor_entry(entry, row, ps_rows):
    """One entry: name/label, identifier, location, presence, health, budget and its source,
    fast method, autoload, enabled."""
    engine = entry.get("engine")
    name = entry["name"] + (f" ({entry['label']})" if entry.get("label") else "")
    if engine is None:
        return f"{name} — MISSING from backends.toml, not admitted"
    parts = [f"{name} — {engine['model']}",
             _DOCTOR_WHERE.get(entry["location"].split(":", 1)[0], "unknown location"),
             _doctor_presence(engine["model"], ps_rows)]
    if entry["enabled"]:
        if row is None:
            parts.append("not in the balancer (igorlmctl reload)")
        else:
            parts.append("healthy" if row.get("healthy") else "cooling down")
    budget, source = engine["context_budget"], "configured"
    if row is not None:
        budget, source = row.get("context_budget", budget), row.get("budget_source", source)
    parts += [f"ctx {budget:,} ({source})", f"fast: {backends.fast_method(engine) or 'none'}"]
    if entry["autoload"]:
        parts.append("autoload")
    parts.append("enabled" if entry["enabled"] else "disabled")
    return " · ".join(parts)


def _doctor_presence(model, ps_rows):
    """Whether this host's LM Studio (`lms ps`, local or LM Link rows) lists `model` loaded."""
    if ps_rows is None:
        return "presence unknown (lms ps failed)"
    found = any(isinstance(r, dict) and model in (r.get("identifier"), r.get("modelKey"))
                for r in ps_rows)
    return "loaded" if found else "not loaded"


def _doctor_saved_mode(eff, status):
    """The saved view's mode line, with the balancer checks of Task 2.4: an older balancer
    (no selection_source), one behind the file, a degraded reload, a missing policy id."""
    spread = eff.selection["spread"] if eff is not None else "?"
    mline = (f"mode       : ordered:{spread} — the model list in IgorLM Settings "
             f"(fast→ordered-fast, smart→ordered)")
    if status is None:
        return mline
    if "selection_source" not in status:
        return mline + (f"  ⚠ the running balancer is older than this IgorLM: every call "
                        f"gets 400 unknown model 'ordered' — restart {BALANCER_UNIT}")
    version = eff.selection["version"] if eff is not None else None
    if status.get("selection_source") != "saved" or status.get("selection_version") != version:
        mline += (f"  ⚠ the balancer runs selection version {status.get('selection_version')} "
                  f"({status.get('selection_source')}); the file is version {version} — run "
                  f"igorlmctl reload")
    if status.get("degraded"):
        mline += f"  ⚠ the balancer's last reload was partial: {status['degraded']}"
    derivable = backends.policies_for(eff.engines, eff.routing_selection) if eff else {}
    missing = [p for p in ("ordered", "ordered-fast")
               if p in derivable and p not in status.get("policies", {})]
    if missing:
        mline += f"  ⚠ balancer lacks policy id(s) {', '.join(missing)} — run igorlmctl reload"
    return mline + _doctor_fast_warning(status.get("backends", []))


def _doctor_chat():
    """(ok, line) for the autoload model. A saved selection with no autoload entry has
    nothing for IgorLM to load, so it is not a reason to repair (FR-9); nor is a bench
    session, which restores the chat model when it ends (FR-C15)."""
    hold = _bench_session_hold()
    if hold is not None:
        return True, (f"chat       : swapped out — {lmstudio_jobs.bench_line(hold)}; the "
                      "session puts the chat model back when it ends")
    held = _load_hold_text()
    if held is not None:
        model, ok = _chat_model(), _chat_model_loaded()
        state = f"READY — {model} loaded locally" if ok else f"NOT LOADED — {model}"
        return True, f"chat       : {state} ({held}; IgorLM loads nothing until it ends)"
    if not _chat_load_applies():
        return True, ("chat       : none — no enabled model has autoload in Settings, so "
                      "IgorLM loads no chat model")
    model, ok = _chat_model(), _chat_model_loaded()
    return ok, (f"chat       : READY — {model} loaded locally" if ok
                else f"chat       : NOT LOADED — {model}")


def _doctor_slot_lines(slot):
    """doctor's vision lines for a slot other than "auto": nothing is resolved or kicked."""
    if slot == "off":
        return ["vision     : OFF — turned off in IgorLM Settings"]
    rows = _lms_rows("ps")
    if any(_is_settled_instance(r, slot) for r in rows or ()):
        return [f"vision     : READY — {slot} (IgorLM Settings) loaded in LM Studio"]
    why = "lms ps failed" if rows is None else "not loaded in LM Studio"
    return [f"vision     : NOT LOADED — {slot} (IgorLM Settings; {why}); IgorLM never "
            "loads it: load it in LM Studio or set vision to auto"]


def _bind_doctor_line() -> str:
    """doctor's `bind` line (feature_settings_peer_guard FR-5). The http daemon knows its own
    bind and reports it without probing. Every other process (`server.py --doctor`, a stdio
    server) cannot see the daemon's bind, so it tries a TCP connect to the daemon's port on
    this machine's primary LAN address (loopback.PROBE_TIMEOUT_S) and reports what answered."""
    if _TRANSPORT == "http" and _BIND_HOST is not None:
        return loopback.bind_line(_BIND_HOST, False)
    try:
        port = urllib.parse.urlsplit(_model_select.daemon_base()).port
    except ValueError as exc:                  # IGORLM_DAEMON_PORT is digits, out of range
        return loopback.bind_unknown_line(f"{exc}: {os.environ.get('IGORLM_DAEMON_PORT')}")
    lan = loopback.primary_lan_ipv4()
    reached = lan is not None and loopback.port_answers(lan, port)
    return loopback.bind_line(None, reached, lan=lan, port=port)


def _doctor_lmstudio():
    """(LM Studio's API answers, doctor's `lm studio` line)."""
    try:
        with _open_local(LMSTUDIO + "/models", 4) as r:
            ids = [m.get("id") for m in json.load(r).get("data", [])]
        return True, _lmstudio_doctor_line(True, len(ids), "")
    except Exception as e:
        return False, _lmstudio_doctor_line(False, 0, type(e).__name__)


def _doctor_after_repair_lines(vision, stack):
    """The CLI doctor's `after repair:` lines (bug_dashboard_followups FR-B1, FR-B4), rendered
    after the repairs in this process: the LM Studio, chat and balancer lines when the stack
    resolution ran (`stack`), the vision lines when the vision resolution ran (`vision`)."""
    lines = []
    if stack:
        lines.append(_doctor_lmstudio()[1])
        lines.append(_doctor_chat()[1])
        lines.append(_doctor_balancer_status()[1])
    if vision:
        lines += _doctor_vision_lines(False)
    return lines


def _doctor_fix_lines(needed):
    """doctor's stack repair line: none when nothing `needed` one; skipped while a bench
    session holds LM Studio (its restore heals the stack, feature_igorlm_bench FR-C15);
    the resolution in progress; else one background resolution kicked."""
    if _bench_session_hold() is not None:
        return ["             fix: skipped — a benchmark session holds LM Studio; it "
                "restores the stack when it ends"]
    if not needed:
        return []
    st = dict(_stack_state)
    if st["state"] in ("starting", "reaping", "starting-server",
                       "loading-chat", "starting-balancer"):
        return [f"             fix: stack resolution {st['state']}: {st['detail']}"]
    # force_launch: a doctor repair is one deliberate LM Studio launch attempt even inside
    # the launcher's backoff (FR-A6, EC-19).
    return [f"             fix: stack resolution {_kick_stack_resolution(force_launch=True)} "
            "(background — run doctor again for progress)"]


@_tool()
@_tracked(early_row=False)
def doctor(fix: bool = True) -> str:
    """Check IgorLM's own requirements (balancer, LM Studio, vision model) and — by
    default — repair what it can: LM Studio is started when it is down (one attempt, even
    while backing off), the chat model is loaded before vision takes any GPU, and the
    vision model is auto-downloaded and auto-loaded with settings that fit current GPU
    memory. Repairs run in the background; call again to see progress. Pass fix=false for
    a read-only report."""
    if backends.selection_source() == "saved":
        lines, bal_up = _doctor_saved_head()
    else:
        lines, bal_up = _doctor_migrated_head()
    footer, fnote = capacity.mode_setting(LEDGER_DIR).read()
    lines.append(f"footer     : {footer} — {capacity.MODE_HELP[footer]}; counts only "
                 f"(igorlmctl footer)" + (f"  {fnote}" if fnote else ""))
    lms_up, lms_line = _doctor_lmstudio()
    lines.append(lms_line)
    lines += _lmstudio_role_doctor_lines()          # FR-K2/K3: shared, or a configured table
    lines += _keeper_doctor_lines()                 # FR-K16: the keeper, where it may run
    chat_ok, chat_line = _doctor_chat()
    orph = _orphan_engines()
    if orph:
        chat_line += f"  ⚠ {len(orph)} ORPHANED engine(s) holding VRAM: {orph}"
    lines.append(chat_line)
    if fix:
        lines += _doctor_fix_lines(bool(orph) or not (chat_ok and bal_up and lms_up))
    lines += _doctor_vision_lines(fix)
    lines += _doctor_profile_lines()
    # The LM Studio setup checklist's last result, read from its summary file: doctor points
    # at `igorlmctl setup` and probes nothing for it (feature_lmstudio_setup_assistant 2.4).
    lines.append(setup_check.doctor_line())
    # feature_lmstudio_management FR-15, EC-6: a live maintenance hold, or a stale one (named
    # once, then removed).
    lines += lmstudio_jobs.hold_doctor_lines(LEDGER_DIR, time.time())
    lines += _doctor_clew_lines()
    # How Claude Code is wired, and in plugin mode a stale heartbeat or duplicate hooks (FR-10).
    lines += integration.doctor_lines()
    try:
        os.makedirs(LEDGER_DIR, exist_ok=True)
        ok = os.access(LEDGER_DIR, os.W_OK)
        lines.append(f"ledger     : {'writable' if ok else 'NOT WRITABLE'} ({LEDGER_DIR})")
    except OSError as e:
        lines.append(f"ledger     : ERROR {e}")
    lines.append(_bind_doctor_line())
    lines.append(CREDIT)                         # the author credit, last line (D-8)
    return "\n".join(lines)


def _cli_repair_stack(out):
    """The CLI doctor's synchronous chat-stack repair, when anything needs it. True if it ran."""
    if not (_orphan_engines() or (_chat_load_applies() and not _chat_model_loaded())
            or not _url_ok(LMSTUDIO + "/models") or not _url_ok(_balancer_status_url())):
        return False
    print("resolving chat stack (server/model/balancer, may take minutes)...", file=out,
          flush=True)
    state = _resolve_stack(force_launch=True)      # a deliberate repair (FR-A6)
    print(f"stack: {state} — {_stack_state['detail']}", file=out, flush=True)
    return True


def _cli_repair_vision(out):
    """The CLI doctor's synchronous vision resolution, when vision is auto and not loaded.
    True if it ran."""
    loaded, _ = _vision_probe() if _vision_auto(_vision_slot()) else (True, None)
    if loaded and not (_vision_auto(_vision_slot())
                       and _placement_in_force()[0] == _placement.CPU):
        return False
    print(f"resolving {VISION_MODEL} (download/load may take minutes)...", file=out, flush=True)
    state = _resolve_vision(load=True)
    print(f"resolution: {state} — {_vision_state['detail']}", file=out, flush=True)
    return True


def _cli_doctor(fix, out=None):
    """`server.py --doctor` (`igorlmctl doctor`): the read-only report, then with `fix` the
    synchronous repairs and an `after repair:` block re-rendered once they are done
    (bug_dashboard_followups Defect B). The report is flushed before any repair, so in a
    merged stdout+stderr pipe it precedes the resolvers' stderr progress lines; with `fix`
    it is headed `(before repair)`. The CLI is not a tool call: no footer."""
    out = out or sys.stdout
    report = doctor.__wrapped__(fix=False)
    print(f"doctor (before repair):\n{report}" if fix else report, file=out, flush=True)
    if not fix:
        return
    stack = _cli_repair_stack(out)
    vision = _cli_repair_vision(out)
    if stack or vision:
        lines = _doctor_after_repair_lines(vision=vision, stack=stack)
        print("after repair:\n" + "\n".join(lines), file=out, flush=True)


def _savings_windows():
    """(today, week, alltime) as [calls, tokens] pairs from the ledger — 'today'
    is since local midnight, 'week' a rolling 7 days, failed calls excluded. The count is
    ledger_stats.savings_windows, shared with `igorlmctl savings` and the
    performance report, so every surface reports the same numbers (D-7)."""
    return ledger_stats.savings_windows(ledger_stats.read_rows(LEDGER), time.time())


@_tool()
@_tracked(early_row=False)
def cost_report(days: int = 30) -> str:
    """What Claude usage actually COST and how much of it IgorLM offset, in USD.
    Claude's side is measured from its own transcripts (cache-aware, per model); the
    offset is the ledger's avoided tokens times the re-read amplification MEASURED on
    this host; IgorLM's own energy cost is subtracted. On a subscription the figures
    are labelled API-equivalent value, never savings. Rates come from
    ~/.config/igorlm/pricing.toml and the report states the date they were captured.
    days=0 for all time. The first run indexes the whole transcript history (a minute
    or two on a large one); later runs read only new bytes."""
    try:
        return _cost.report(days=days or None)
    except _cost.PricingError as e:
        return f"IGORLM ERROR: pricing config unusable — {e}"
    except Exception as e:
        return _err(e, tool="cost_report")


@_tool()
@_tracked(early_row=False)
def savings_report() -> str:
    """Report measured token savings from the IgorLM ledger: calls per tool, MB
    processed locally, and estimated Claude tokens kept out of context — with
    today / last-7-days / all-time summaries (signed — calls that returned more
    than they read count against the total)."""
    if not os.path.exists(LEDGER):
        return "No IgorLM calls recorded yet."
    per, n, failed, kinds = {}, 0, 0, {}
    for line in open(LEDGER):
        try:
            e = json.loads(line)
        except Exception:
            continue
        # Rows predating 2026-08-31 have no "ok" key; those are all successes.
        if e.get("ok", True) is False:
            failed += 1
            kinds[e.get("kind", "?")] = kinds.get(e.get("kind", "?"), 0) + 1
            continue
        n += 1
        t = per.setdefault(e["tool"], [0, 0, 0])
        t[0] += 1
        t[1] += e.get("source_bytes", 0)
        t[2] += e.get("est_claude_tokens_avoided", 0)
    rows = [f"  {k:16} {v[0]:>5} calls  {v[1]/1e6:>8.2f} MB processed  "
            f"~{v[2]:>10,} Claude tokens avoided" for k, v in
            sorted(per.items(), key=lambda x: -x[1][2])]
    today, week, alltime = _savings_windows()
    total = n + failed
    rate = (100.0 * failed / total) if total else 0.0
    top = ", ".join(f"{k} x{v}" for k, v in sorted(kinds.items(), key=lambda x: -x[1])[:3])
    reliability = (f"\n  {'failed':16} {failed:>5} calls  "
                   f"({rate:.1f}% of {total})" + (f"  [{top}]" if top else ""))
    return (f"IgorLM ledger — {n} calls\n" + "\n".join(rows) + reliability
            + f"\n  {'today':16} {today[0]:>5} calls  {'':>8}           ~{today[1]:>10,} tokens avoided"
            + f"\n  {'last 7 days':16} {week[0]:>5} calls  {'':>8}           ~{week[1]:>10,} tokens avoided"
            + f"\n  {'ALL-TIME':16} {alltime[0]:>5} calls  {'':>8}           ~{alltime[1]:>10,} tokens avoided")


def _setup_ports():
    """The setup actions' ports (feature_lmstudio_setup_assistant Phase 3), late-bound like
    the runner below: the healer's one launcher with force=True (setup adds no second one),
    the gated _lms, the live "IgorLM manages LM Studio here" gate, the state dir and S14's
    Verify now: the catalog install job's start in its verify-only mode, which never
    downloads (read-only outside the http daemon). The daemon's Settings route and
    `igorlmctl setup --fix` (through local_ports()) both use these."""
    return setup_actions.Ports(
        ensure_lmstudio=lambda: _ensure_lmstudio(force=True),
        lms=lambda *args, timeout: _lms(*args, timeout=timeout),
        applies=lambda: _lmstudio_applies_here(),
        state_dir=briefing_log.state_dir,
        install=lambda entry_id: _CATALOG_JOBS.start(entry_id, verify_only=True),
        lifecycle_refusal=lambda action: _lifecycle_refusal(action))


def _power_ports():
    """The dashboard's Unload / Quit LM Studio ports (feature_dashboard Phase 7), late-bound
    like the setup ports: the gated _lms (the wake gate applies), its gate rc, LM Studio's
    installs, the "IgorLM manages LM Studio here" gate, a 1 s API probe, and the vision
    engine's stop."""
    return lmstudio_power.Ports(
        lms=lambda *args, timeout: _lms(*args, timeout=timeout), gate_rc=LMS_GATE_RC,
        found=lambda: _lmstudio_found(), applies=lambda: _lmstudio_applies_here(),
        api_up=lambda: _url_ok(LMSTUDIO + "/models", timeout=1),
        stop_own_vision=lambda: _stop_own_vision(),
        lifecycle_refusal=lambda action: _lifecycle_refusal(action),
        owned=lambda rows: _owned_if_shared(rows),
        on_freed=lambda: _mark_freed(),
        unload_refusal=lambda ident: _unload_refusal(ident),
        journal_kept=lambda ident, why: _journal_kept(ident, why))


def _bench_session_x():
    """The live bench session's X (its identifier) while its job is not finished, or None."""
    job = lmstudio_jobs.read_record(LEDGER_DIR) or {}
    session = job.get("session") if job.get("state") in lmstudio_jobs.NON_TERMINAL else None
    return session.get("identifier") if isinstance(session, dict) else None


def _owned_identifiers(ps_rows):
    """FR-K10, the ONE answer to "which instances are IgorLM's": the autoload chat
    identifier, the vision instances `ps_rows` lists on this machine and the live bench
    session's X (lmstudio_owner.owned_identifiers). Power's unload reads it now; the bench
    session and the keeper (Phases 3-4) read it too."""
    return _owner.owned_identifiers(_chat_model(), _local_vision_ids(ps_rows), _bench_session_x())


def _owned_if_shared(ps_rows):
    """Power's `owned` port: the owned identifiers in the shared role, None (every local row,
    today's Free until needed) in the own role."""
    if _lmstudio_role().name != _owner.SHARED:
        return None
    return _owned_identifiers(ps_rows)


# ---- the model keeper (feature_shared_lmstudio_keeper Phase 3) -----------------------------------
# The pure half (rules, state, the user hold, the lines) and the driver are igorlm/keeper.py;
# this is the wiring: the facts it reads, the one load path it acts through, the journal.
def _keeper_eligibility():
    """(eligible, why, role name, owner) for the keeper on this host now (keeper.eligible over
    the role and the [lmstudio] table's keeper setting and validity)."""
    role, cfg = _lmstudio_role(), _owner.read_config()
    ok, why = _keeper.eligible(role.name, cfg.keeper, cfg.problems)
    return ok, why, role.name, role.owner


def _mark_freed():
    """Power's on_freed port: "Free until needed" ran, so the keeper stands down until the
    chat model is needed again (FR-K15). Only where a keeper may run: an own host without
    the opt-in gets no new file."""
    if _keeper_wanted():
        _keeper.mark_freed(LEDGER_DIR, time.time())


def _keeper_wanted():
    """RT-K6: the keeper thread starts with the daemon only where it may run (a shared host,
    or an own host with keeper = "on"); a config change or the url switch needs a restart."""
    return _keeper_eligibility()[0]


def _keeper_load_text(model, ctx, par):
    """The exact `lms load` the keeper would run for `model` (doctor, the Ready gate's dry
    check), from configuration only: the keyed or plain argv (_plain_spec), or, for a catalog
    identity, its catalog load named (that argv needs `lms ls` to spell out)."""
    ident = _catalog_identity(model)
    if ident is not None:
        return (f"the catalog load of {ident[0]['id']} as {ident[1]} (its pinned context and "
                "parallel)")
    return "lms " + " ".join(_plain_spec(model, ctx, par, keyed=_autoload_load_keys(model)).argv)


def _keeper_target():
    """The chat instance the keeper keeps: the autoload identifier at the context and parallel
    its load uses (a catalog identity's pins, else the healer's _chat_load_settings), or None
    when no chat model is configured for autoload."""
    engine = _autoload_engine()
    model = (engine or {}).get("model")
    if not model:
        return None
    ident = _catalog_identity(model)
    if ident is not None:
        pins = ident[0]["load"]
        ctx, par = pins["context_length"], pins["parallel"]
    else:
        ctx, par = _chat_load_settings(engine)
    return _keeper.Target(model, ctx, par, _keeper_load_text(model, ctx, par),
                          protected=_is_protected(model))


def _keeper_hold():
    """The keeper's hold fact as (text, end or None), or None: a load hold (_load_hold), the
    healer's GPU hold-off after an out-of-memory load (FR-B4: a keeper load then would fail
    at once and spend one of the hour's attempts), or a management job past waiting-idle
    (lmstudio_jobs.disturbing; its end is unknown). The end becomes the keeper lease's
    hold_until (Phase 7's M1)."""
    held = _load_hold()
    if held is not None:
        return held
    left, why = _chat_hold_left()
    if left:
        return f"{why} ({int(left) + 1} s left)", time.time() + left
    if lmstudio_jobs.disturbing(lmstudio_jobs.read_record(LEDGER_DIR)):
        return "an LM Studio management job is running", None
    return None


# The keeper lease's Writer in this process (feature_shared_lmstudio_keeper Phase 8): set by
# _start_keeper where [lmstudio.lease] is configured and the keeper runs; None elsewhere, where
# the handshake is read from the files (keeper_lease.file_handshake).
_KEEPER_LEASE = None


def _lease_handshake(lease, record=False, tick=None):
    """(live, why not) of the keeper lease's handshake (FR-K26): the keeper's own Writer in
    this process (its claim and last write), else the lease and ack files. One ack read.
    Only the keeper's own tick (`record`) lets the Writer count the answer as that tick's
    acknowledgement; a bench begin or the setup route only reads it. `tick`: the keeper
    check's clock, on which the Writer judges the lease that check publishes (L-K8b); the
    ack's age is judged on time.time()."""
    now = time.time()
    writer = _KEEPER_LEASE
    if writer is not None:
        return writer.handshake(now, record=record, tick=tick)
    if _keeper_unwired():
        return False, keeper_lease.UNWIRED
    path = keeper_lease.lease_path(lease, os.environ, hostprocs.me())
    return keeper_lease.file_handshake(lease, path, hostprocs.me(), now)


def _keeper_unwired():
    """True when this process runs the keeper thread without a lease Writer (gate L4: the
    [lmstudio.lease] table was added after the daemon started). Its handshake is then never
    live: the lease files on disk are not this keeper's."""
    return _KEEPER_LEASE is None and _KEEPER.running()


def _partner_reads(cfg, run):
    """(active refs, unreadable partners) of conflicting_units with [lmstudio.lease] (gate
    N1): every unit asked once; a partner whose is-active answer is unreadable counts as
    active, and it is named so undeferred() fails it closed. A non-partner that cannot be
    read stays not active, as without the lease."""
    active, unreadable = [], set()
    for ref in cfg.conflicting_units:
        argv = _owner.unit_active_argv(ref)
        if argv is None:
            continue
        state = _owner.unit_state(run(argv)[1])
        if state is None and ref in cfg.lease.partners:
            unreadable.add(ref)
        if state or ref in unreadable:
            active.append(ref)
    return active, unreadable


def _conflicting_now(keeper=False, tick=None):
    """THE conflicting predicate (FR-K26; the keeper, bench begin's FR-K19 and setup's S18 all
    ask it): (the first active [lmstudio] conflicting_units unit that does not defer, why), or
    None (lmstudio_owner.undeferred). Units are asked read-only (`systemctl is-active` through
    the launcher seam, 5 s each). Without [lmstudio.lease] it is first_active, asking exactly
    what first_active asks, and no ack is read (NFR-K9); with it, every unit is asked and the
    handshake is read once, only when a lease partner is active. A partner whose state
    cannot be read fails closed: active and not deferring (_partner_reads). `keeper`: the
    keeper's tick asks, so a live handshake read here acknowledges that tick (and a tick that
    reads none publishes unacknowledged: its claim times out after ack_ttl_s). `tick`: that
    check's clock (_lease_handshake)."""
    cfg = _owner.read_config()

    def run(argv):                      # the read-only is-active query, bounded
        return _launcher_cmd(argv, 5)
    if cfg.lease is None:
        ref = _owner.first_active(cfg.conflicting_units, run)
        return _owner.undeferred([ref] if ref else [], cfg, None)
    active, unreadable = _partner_reads(cfg, run)
    partner = any(ref in cfg.lease.partners and ref not in unreadable for ref in active)
    handshake = _lease_handshake(cfg.lease, record=keeper, tick=tick) if partner else None
    return _owner.undeferred(active, cfg, handshake, unreadable)


def _conflicting_ref():
    """The ref alone of _conflicting_now() (bench begin's FR-K19 fact), or None."""
    found = _conflicting_now()
    return found[0] if found else None


KEEPER_REST_TIMEOUT_S = 5               # FR-K36: one bounded GET per shared-role tick


def _keeper_rest_doc():
    """The keeper's REST read where another system owns LM Studio (FR-K36): GET
    <LM Studio>/api/v1/models (KEEPER_REST_TIMEOUT_S, no proxy, size-capped), the document, or
    None when it failed (the verdict is then unknown: a stand-down, never an `lms` fallback,
    EC-K21)."""
    try:
        return _model_select.get_json(catalog_jobs.api_base(LMSTUDIO) + "/api/v1/models",
                                      KEEPER_REST_TIMEOUT_S)
    except (OSError, ValueError):
        return None


def _gpu_readings():
    """(memory.used MiB, compute-apps) from one nvidia-smi query each (5 s each); (None, None)
    without nvidia-smi, a None for a query that failed. The keeper's other-VRAM fact and the
    bench session's room (FR-K18) read them."""
    smi = lmstudio_locate._find_nvidia_smi(os.environ)
    if smi is None:
        return None, None
    rc, out = _lmstudio.run_cmd([smi, *lmstudio_power.VRAM_QUERY], lmstudio_power.VRAM_TIMEOUT_S)
    used = lmstudio_power.parse_vram_used(out) if rc == 0 else None
    rc, out = _lmstudio.run_cmd([smi, *bench_probe.COMPUTE_APPS_QUERY],
                                lmstudio_power.VRAM_TIMEOUT_S)
    return used, (bench_probe.parse_compute_apps(out) if rc == 0 else None)


def _other_vram_mib():
    """Task 3.4: MiB of GPU memory in use by what is not LM Studio (keeper.other_vram_mib over
    _gpu_readings()), or None without nvidia-smi."""
    return _keeper.other_vram_mib(*_gpu_readings())


def _keeper_load(reload, recheck, before_retry=None):
    """The keeper's load port: the healer's ONE load path (_load_chat, under the GPU placement
    lock, `recheck` inside it), unpublished (C1 of the Phase 3 gate: the keeper's load never
    shows as the resolver's progress or failure). (ok, why it failed); keeper.Skip from
    `recheck` or the lock propagates. `before_retry` (only with a keeper lease) refreshes the
    `loading` lease before the load path's one retry."""
    with _unpublished() as note:
        ok = _load_chat(recheck=recheck, unload_first=reload, before_retry=before_retry)
    return ok, "" if ok else (note["detail"] or "the chat load failed")


def _keeper_state_path():
    return os.path.join(LEDGER_DIR, _keeper.STATE_FILE)


def _keeper_ports():
    """The keeper's ports, late-bound (a test's stub of a server function is seen)."""
    return _keeper.Ports(
        eligibility=lambda: _keeper_eligibility(), target=lambda: _keeper_target(),
        api_up=lambda: _url_ok(LMSTUDIO + "/models"),
        owner_state=lambda owner: _owner_state(owner), hold=lambda: _keeper_hold(),
        resolving=lambda: bool(_stack_thread and _stack_thread.is_alive()),
        conflicting=lambda now: _conflicting_now(keeper=True, tick=now),
        ps_rows=lambda: _lms_rows("ps"),
        other_vram=lambda: _other_vram_mib(), freed=lambda: _keeper.is_freed(LEDGER_DIR),
        clear_freed=lambda: _keeper.clear_freed(LEDGER_DIR),
        load=lambda reload, recheck, **kw: _keeper_load(reload, recheck, **kw),
        state_path=lambda: _keeper_state_path(),
        log=lambda line: print(line, file=sys.stderr, flush=True),
        rest_doc=lambda: _keeper_rest_doc())


_KEEPER = _keeper.Driver(_keeper_ports())


def _keeper_lease_writer():
    """The keeper lease's writer for `[lmstudio.lease]` (feature_shared_lmstudio_keeper
    Phase 7), at keeper_lease.lease_path() for this user; None without the sub-table (or with
    an invalid [lmstudio] table): then no lease is written and no ack read (NFR-K9)."""
    cfg = _owner.read_config().lease
    if cfg is None:
        return None
    path = keeper_lease.lease_path(cfg, os.environ, hostprocs.me())
    return keeper_lease.Writer(cfg, path, _KEEPER.ports.log,
                               window=lambda now: keeper_lease.window_until(LEDGER_DIR, now),
                               uid=hostprocs.me())


def _start_keeper():
    """Start the keeper thread when this host wants one (keeper.eligible, as _keeper_wanted).
    True when started. The boot decision is journaled either way: the Driver's start record
    says "keeper started ...", and a host it may not run on says why not
    (bug_keeper_tick_not_recorded). With `[lmstudio.lease]`, the Driver publishes the keeper
    lease through its `lease` port, wired here; a keeper that is not wanted writes one
    `released` lease instead (keeper_lease.startup_release, FR-K25)."""
    global _KEEPER_LEASE
    ok, why, _role, _owner = _keeper_eligibility()
    writer = _keeper_lease_writer()
    if writer is not None:
        keeper_lease.startup_release(writer, wanted=ok, why=why, now=time.time())
    if not ok:
        _KEEPER.ports.log(f"igorlm: keeper not started: {why}")
        return False
    if writer is not None:
        _KEEPER.ports = _KEEPER.ports._replace(lease=writer.at)
        _KEEPER_LEASE = writer          # the handshake reads this Writer's claim (FR-K26)
    return _KEEPER.start()


def _keeper_lease_now(cfg, now):
    """(the keeper lease's view, its path) from the lease and ack files and, where this
    process runs the keeper, its Writer's last write error (keeper_lease.lease_view, FR-K33).
    Files only: no command, no HTTP."""
    path = keeper_lease.lease_path(cfg, os.environ, hostprocs.me())
    error = _KEEPER_LEASE.error if _KEEPER_LEASE is not None else ""
    if _keeper_unwired():
        error = keeper_lease.UNWIRED
    ack, _why = keeper_lease.read_ack(cfg.ack_file, hostprocs.me(), now)
    return keeper_lease.lease_view(keeper_lease.read_lease(path, hostprocs.me()), ack, cfg, now,
                                   error), path


def _keeper_lease_line(cfg, now):
    """The status lines' keeper lease line (FR-K33), "" without [lmstudio.lease]."""
    if cfg.lease is None:
        return ""
    return keeper_lease.lease_line(*_keeper_lease_now(cfg.lease, now))


def _keeper_window_lines(now):
    """The maintenance window's line (Phase 6's text, keeper.window_status) while one is open
    or coming, for doctor and Home; none otherwise."""
    text = _keeper.window_status(LEDGER_DIR, now)
    return [f"{_keeper.WINDOW_LABEL} {text}"] if text else []


def _keeper_lines(preview, always=False, running=None, window=True):
    """The keeper lines (keeper.status_lines), with the keeper lease's line where
    [lmstudio.lease] is configured (FR-K33) and, with `window`, the maintenance window's (the
    status route carries the window in its own field). doctor and Home get no keeper lines
    where the keeper cannot run and no [lmstudio] table is written (an own host prints
    nothing, as before); `always` (the explicit `igorlmctl lmstudio keeper` route) gets the
    off line there too, worded by keeper.eligible. `preview` computes the load text when no
    tick recorded it (doctor and the status route; Home reads files only: the state, lease,
    ack and window files). Whether a keeper runs is `running` (the daemon's own thread, for
    its route) or else the state file's start record checked against the process it names
    (keeper.keeper_alive: doctor in its own process, Home), never inferred from eligibility."""
    now = time.time()
    windows = _keeper_window_lines(now) if window else []
    ok, why, role, owner = _keeper_eligibility()
    cfg = _owner.read_config()
    if not ok and not always and not cfg.present:
        return windows
    state = _keeper.read_state(_keeper_state_path())
    alive = running if running is not None else _keeper.keeper_alive(state)
    load = state.get("load") or ""
    if ok and not load and preview:
        load = getattr(_keeper_target(), "load", "")
    return _keeper.status_lines(state, role=role, owner=owner, eligible=ok, why=why,
                                now=now, load=load, alive=alive,
                                lease=_keeper_lease_line(cfg, now)) + windows


def _setup_owner_facts():
    """Setup's S17/S18 fact (keeper.setup_fact, FR-K16): the role with the cgroup read even
    beside a configured owner (S17 compares the two, as `igorlmctl lmstudio role` does), the
    owner unit's ActiveState only where another system owns LM Studio (read only, bounded),
    the keeper's eligibility and its state file's last tick, and the first active
    conflicting_units unit (read only; none asked when the table names none). Runs no `lms`."""
    cfg = _owner.read_config()
    role = _owner.host_role(_lmstudio_applies_here(), cfg, _detected_owner, always_detect=True)
    ok, why = _keeper.eligible(role.name, cfg.keeper, cfg.problems)
    unit_state = _owner_state(role.owner) if _owner.foreign_owned(role) else None
    state = _keeper.read_state(_keeper_state_path())
    now = time.time()
    lease = None
    if cfg.lease is not None:
        lease = keeper_lease.view_fact(_keeper_lease_now(cfg.lease, now)[0], cfg.lease)
    return _keeper.setup_fact(role, cfg, owner_state=unit_state, eligible=ok, why=why,
                              state=state, conflicting=_conflicting_ref(), now=now,
                              alive=_keeper.keeper_alive(state), lease=lease)


def _keeper_doctor_lines():
    """doctor's keeper lines (FR-K16), the load text computed when no tick recorded it."""
    return _keeper_lines(preview=True)


def _keeper_home():
    """Home's "keeper" block: {"lines"} or None (FR-K16). Files only: no command, no HTTP."""
    lines = _keeper_lines(preview=False)
    return {"lines": lines} if lines else None


def _keeper_status():
    """GET /settings/api/lmstudio/keeper: the lines, the live hold's text, the thread. The
    explicit command always says something: the off line even where doctor and Home stay
    quiet (an own or view-only host without an [lmstudio] table). This daemon's own thread
    is the authority on whether a keeper runs, so the lines agree with `running`."""
    running = _KEEPER.running()
    return {"lines": _keeper_lines(preview=True, always=True, running=running, window=False),
            "hold": _load_hold_text(), "running": running,
            "window": _keeper.window_status(LEDGER_DIR, time.time())}


def _keeper_act(body):
    """POST /settings/api/lmstudio/keeper {"action": "now" | "hold" | "release" | "window" |
    "window-close", "seconds", "reason", "at"}: `igorlmctl lmstudio keeper --now | hold |
    release | window` (FR-K13, FR-K15, FR-K31)."""
    action = body.get("action") if isinstance(body, dict) else None
    log = _KEEPER.ports.log
    if action == "window":
        return _keeper.window_open(LEDGER_DIR, time.time(), body, log)
    if action == "window-close":
        return _keeper.window_close(LEDGER_DIR, time.time(), log)
    if action == "hold":
        return _keeper.user_hold(LEDGER_DIR, time.time(), body.get("seconds"),
                                 body.get("reason", ""))
    if action == "release":
        return _keeper.user_release(LEDGER_DIR)
    if action == "now":
        if not _KEEPER.running():
            return 409, {"error": f"no keeper runs in this daemon: {_keeper_eligibility()[1]}"}
        _KEEPER.run_now()
        return 200, {"text": "the keeper checks now; one load may pass its backoff and cap"}
    return 400, {"error": 'action must be "now", "hold", "release", "window" or "window-close"'}


def _models_in_use():
    """The models IgorLM serves now, for the profile block: the chat autoload model (None
    without one) with its catalog entry by the one identity (_catalog_identity), and
    VISION_MODEL while the vision slot is "auto" (an explicit or off slot is the user's own
    choice, EC-7). Reads configuration and the catalog only: no `lms`, no subprocess."""
    engine = _autoload_engine()
    model = (engine or {}).get("model") or None
    found = _catalog_identity(model) if model else None
    return {"chat": model, "chat_entry": found[0]["id"] if found else None,
            "vision": VISION_MODEL if _vision_auto(_vision_slot()) else None}


_warm_thread = None


def _read_profile_facts():
    """The warm thread's work: the GPU first, then LM Studio's facts, each on its own, so a
    failing LM Studio read never stops the GPU read; a failure is logged, never raised."""
    for what, read in (("GPU", lambda: _SETTINGS.panel.accelerator()),
                       ("LM Studio", lambda: _SETTINGS.panel.host())):
        try:
            read()
        except Exception as e:          # a worker thread: say why, never die silently
            print(f"igorlm: reading the {what} facts for the profiles failed: "
                  f"{type(e).__name__}: {e}", file=sys.stderr)


def _warm_profile_facts():
    """Read the GPU and LM Studio's facts once in the background (the panel caches them), so
    the profile blocks never wait for nvidia-smi (NFR-2). One read at a time."""
    global _warm_thread
    with _placement_lock:
        if not (_warm_thread and _warm_thread.is_alive()):
            _warm_thread = threading.Thread(target=_read_profile_facts, daemon=True,
                                            name="igorlm-profile-facts")
            _warm_thread.start()


def _profile_machine():
    """The GPU for the profile block from the panel's cache; a miss starts the read."""
    acc = _machine_accelerator(build=False)
    if acc is None:
        _warm_profile_facts()
    return acc


def _profile_host():
    """OS, GPU and LM Studio's selected runtime from the panel's cache (the runtime is part of
    the approved combination); a miss starts the read and answers None meanwhile."""
    host = _SETTINGS.panel.host(build=False)
    age = _SETTINGS.panel.host_age()
    if host is None or age is None or age > catalog_panel.FACTS_TTL_S:
        _warm_profile_facts()
    return host


def _profile_ports(machine=_profile_machine, host=_profile_host):
    """The model profiles' ports (feature_model_profiles Phase 4): the GPU, the "IgorLM
    manages LM Studio here" gate, the placement record, the models in use, the reconcile kick
    (FR-14), the state dir the overrides live in, the host facts with LM Studio's runtime and
    the CPU vision engine's standing host-RAM refusal (bug_vision_cpu_host_ram FR-8)."""
    return profiles_api.Ports(
        machine=machine, applies=lambda: _lmstudio_applies_here(),
        placement=lambda: _placement.state_block(_placement_record()),
        in_use=_models_in_use, changed=lambda _entry: _kick_reconcile(),
        state_dir=lambda: LEDGER_DIR, host=host, vision_ram=_vision_ram_block)


def _doctor_profile_lines():
    """doctor's profile lines (Task 4.4): doctor may read the GPU and LM Studio's facts now
    (it probes anyway)."""
    return profiles_api.doctor_lines(profiles_api.block(_profile_ports(
        machine=lambda: _machine_accelerator(), host=lambda: _SETTINGS.panel.host())))


# The Settings routes (feature_lmstudio_multi_engine Task 4.2): discovery runs `lms` only
# through the gated _lms (late-bound, so the wake gate and LMS_BIN apply as they do elsewhere).
# The catalog gate's "IgorLM manages LM Studio here" half is _lmstudio_applies_here (FR-10).
# The setup actions get the ports above and the launch preview (Phase 3, Task 3.4).
# The dashboard's ports (feature_dashboard Task 2.2): its one report job runner, made on first
# use for this process's boot id (a stdio session never touches the job file), and systemd as
# the service-control seam the restart route uses (dashboard_api.SYSTEMD; NFR-5). Phase 7:
# Unload and Quit LM Studio over _power_ports() (lmstudio_power).
# feature_lmstudio_model_catalog Phase 3 (slice 3a): the catalog's install job. Its ports run
# no `lms` and take no GPU lock: the gate is FR-10 over _lmstudio_applies_here and a plain HTTP
# probe of LMSTUDIO's base URL, the one URL the job POSTs to and polls. Built read-only here
# (this module is imported by stdio servers, --doctor and tests too); the http branch below
# enables it and resumes a persisted job once.
_CATALOG_JOBS = catalog_jobs.Runner(
    gate=catalog_jobs.lmstudio_gate(lambda: _lmstudio_applies_here()),
    base_url=lambda: catalog_jobs.api_base(LMSTUDIO))
_POWER = lmstudio_power.Power(_power_ports())


def _lmstudio_inflight():
    """Calls in flight on every engine whose URL is this machine's LM Studio (a loopback URL),
    LM Link models served through it included (feature_lmstudio_management FR-17), from the
    balancer's /status. 0 when nothing listens there (no balancer: no call runs through it);
    None when it answered but the count could not be read (not known is not idle, FR-8)."""
    try:
        engines = backends.effective(mode=backends.MIGRATION_DEFAULT_MODE).engines
        local = {e["name"] for e in engines if _lmstudio.is_loopback_url(e["url"])}
        with _open_local(_balancer_status_url(), 3) as r:
            rows = json.load(r).get("backends") or []
        return sum(int(row.get("inflight") or 0) for row in rows if row.get("name") in local)
    except urllib.error.URLError as e:
        return 0 if isinstance(e.reason, ConnectionRefusedError) else None
    except (backends.ConfigError, OSError, ValueError, AttributeError, TypeError):
        return None


_HEALER_BUSY = ("starting", "reaping", "starting-server", "loading-chat", "starting-balancer")


def _lmstudio_busy_snapshot():
    """lmstudio_busy's snapshot (feature_lmstudio_management Task 2.1): the balancer's
    in-flight calls to this LM Studio, `lms ps` (gated: nothing while LM Studio is down), the
    catalog's install job, the own vision engine, and the healer's launch or load."""
    job = _CATALOG_JOBS.job() or {}
    return {"inflight_local": _lmstudio_inflight(), "ps_rows": _lms_rows("ps"),
            "catalog_job_running": job.get("state") in catalog_jobs.NON_TERMINAL,
            "vision_busy": _vision_lane.busy(),
            "healer_loading": _stack_state.get("state") in _HEALER_BUSY
            or _launch_in_progress(), "lmstudio_running": _lmstudio_running()}


def _reply_ok(reply):
    """lmstudio_power's (status, body) reply as (ok, text)."""
    status, body = reply
    return status == 200, str(body.get("text") or body.get("error") or "")


def _job_checks():
    """The management job's verify checks (FR-16): the API answers and the healer's chat
    model is loaded (lmstudio_jobs.api_checks)."""
    chat = (_autoload_engine() or {}).get("model") or ""
    checks = lmstudio_jobs.api_checks(catalog_jobs.api_base(LMSTUDIO), chat,
                                      _model_select.get_json)()
    return checks if chat else checks[:1]


# ---- the bench session's ports (feature_igorlm_bench Phase C2, FR-C10..FR-C14) ----------------
def _bench_entry(entry_id):
    """(entry, identifier) of the visible catalog entry `entry_id` on this host, or (None, "")."""
    return _catalog_identity(entry_id=entry_id) or (None, "")


def _bench_chat_load():
    """(context, parallel) the healer loads the autoload model with: a catalog identifier's
    pins, else _chat_load_settings() (what _load_spec would pass)."""
    engine = _autoload_engine()
    ident = _catalog_identity(engine["model"]) if engine and engine.get("model") else None
    if ident is not None:
        return ident[0]["load"]["context_length"], ident[0]["load"]["parallel"]
    return _chat_load_settings(engine)


def _engine_models(apps):
    """{pid: the --model path} of each LM Studio engine process in `apps` (compute-apps),
    read from its command line (hostprocs.cmdline); a process that is gone or unreadable is
    left out."""
    models = {}
    for p in apps.processes if apps is not None else ():
        if bench_probe.process_role(p.name) != bench_probe.ENGINE:
            continue
        argv = hostprocs.cmdline(p.pid)
        if argv is None:
            continue
        path = bench_session.model_arg(argv)
        if path:
            models[p.pid] = path
    return models


def _bench_instance_rows(ps, identifier):
    """The [bench_session.Leaving] row of the local instance `identifier` when `ps` (raw
    `lms ps` rows) lists it on this machine, else []: the chat a swap unloads, or X itself for
    the host row's M1 credit when X is already loaded."""
    raw = {r.get("identifier"): r for r in ps or () if _variants.is_local(r)}
    row = raw.get(identifier)
    return [] if row is None else [bench_session.Leaving(identifier, row.get("path"),
                                                         _mib(row.get("sizeBytes")))]


def _bench_room(ps, chat):
    """FR-K18: bench_session.vram_room() beside what stays loaded when the session unloads the
    chat instance `chat` (when `ps` lists it here), from the card's total memory and one
    _gpu_readings(); None when they are not known."""
    rows = bench_session.instances(ps)
    if rows is None:
        return None
    leaving = _bench_instance_rows(ps, chat)
    total = (_machine_accelerator(build=False) or {}).get("vram_mib")
    used, apps = _gpu_readings()
    return bench_session.vram_room(total, used, apps, _engine_models(apps), leaving,
                                   [r["identifier"] for r in rows if r["identifier"] != chat])


def _bench_need(entry):
    """What the room check sizes `entry` by (user decision 2026-11-26): its footprint measured
    in this host's newest bench run of it (the bench CLI's run store), else its declared
    requires.min_vram_mib (bench_session.measured_need)."""
    from igorlm import bench_run                # lazy: the bench run machinery's imports
    store = bench_run.RunStore(briefing_log.state_dir())
    return bench_session.measured_need(
        entry, store.runs_of_model(bench_session.entry_files(entry)))


_PROC = "/proc"                  # the host-memory facts' source (begin reads only /proc, NFR-5)


def _bench_host_need(entry):
    """What a bench run of `entry` adds to host RAM (bug_bench_host_ram_and_dead_session
    FR-10): measured in this host's newest valid run of it, else the estimate. The run is
    assumed to start the stage's CPU vision engine (begin cannot see the run's tools)."""
    from igorlm import bench_run                # lazy: the bench run machinery's imports
    store = bench_run.RunStore(briefing_log.state_dir())
    return bench_session.host_need(entry, store.runs_of_model(bench_session.entry_files(entry)))


def _bench_engine_mib(ps, identifier, engines):
    """The MiB the engine of the local instance `identifier` (when `ps` lists it) gives back
    when it is unloaded (FR-8): RssAnon + RssShmem of the llama-server in `engines`
    (bench_probe.engine_processes' {pid: (--model path, MiB)}) whose --model is its file; 0
    when it is not loaded here. When several engines run that file (another instance of it),
    only the largest is counted: the others are not this instance's, and over-crediting would
    admit a run that does not fit (gate M1-1). Pure over its arguments."""
    instance = _bench_instance_rows(ps, identifier)
    if not instance:
        return 0
    return max((rss or 0 for path, rss in engines.values()
                if any(bench_session.same_file(path or "", row.path) for row in instance)),
               default=0)


def _bench_host_facts(entry, ps, chat, host_check, proc=_PROC, identifier=None):
    """Facts' host fields (FR-8): /proc/meminfo and /proc/pressure/memory as texts, what the
    swap's unload of the chat instance frees, what X's own engine already holds when X (the
    instance `identifier`) is loaded here (M1, EC-8), and the run's host need; nothing for an
    unknown entry. /proc is walked for the engines once (L7). Only files under /proc and the
    run store are read: LM Studio is never asked (NFR-5)."""
    if entry is None:
        return {}
    engines = bench_probe.engine_processes(proc)
    freed = _bench_engine_mib(ps, chat, engines)
    if not identifier:
        loaded = 0
    else:
        loaded = freed if identifier == chat else _bench_engine_mib(ps, identifier, engines)
    return {"meminfo": bench_probe.read_text(os.path.join(proc, "meminfo")),
            "psi": bench_probe.read_text(os.path.join(proc, "pressure", "memory")),
            "freed_mib": freed, "loaded_mib": loaded,
            "host_need": _bench_host_need(entry),
            "host_check": host_check}


def _mib(size_bytes):
    """Bytes as whole MiB, or None for a value that is not a byte count."""
    if isinstance(size_bytes, bool) or not isinstance(size_bytes, int):
        return None
    return size_bytes // lmstudio_locate.MIB


def _bench_window_facts(max_s=0.0):
    """FR-K32's facts: the protected set, the maintenance window (open or coming), now, and
    the session's maximum (0 before the size is known: the window must then be open now)."""
    now = time.time()
    return {"protected": _owner.protected_ids(_protected_listed(), _lmstudio_role(),
                                              _chat_model()),
            "window": lmstudio_jobs.window_span(LEDGER_DIR, now), "now": now,
            "max_s": float(max_s or 0.0)}


def _bench_facts(entry_id, rows, host_check=True, proc=_PROC, max_s=0.0):
    """bench_session.Facts for entry `entry_id` now; `rows(cmd)` reads `lms ps`. In the shared
    role (feature_shared_lmstudio_keeper FR-K17/K18) the facts say so and carry the room X
    has beside what stays and what X is sized by (_bench_need); an active conflicting_units
    unit is named (FR-K19: none is asked without the [lmstudio] table). Both roles carry the
    host-memory facts (_bench_host_facts over `proc`, /proc; `host_check` False: OD-6's
    override)."""
    entry, identifier = _bench_entry(entry_id)
    ps = rows("ps")
    files_why, vram = "", (catalog.FITS, "")
    if entry is not None:
        models_dir = catalog_jobs.default_models_dir()
        cache = catalog.read_hash_cache(briefing_log.state_dir())
        if not catalog.files_verified(entry, models_dir, cache):
            files_why = catalog.files_refusal(entry, models_dir, cache)
        vram = catalog.vram_verdict(entry, _machine_accelerator(build=False) or {})
    shared = _lmstudio_role().name == _owner.SHARED
    chat = _chat_model()
    return bench_session.Facts(
        entry=entry, identifier=identifier, ps_rows=ps, chat=chat,
        chat_load=_bench_chat_load(), vision_ids=tuple(_local_vision_ids(ps)),
        hold=lmstudio_jobs.active_hold(LEDGER_DIR, time.time())
        or lmstudio_jobs.active_user_hold(LEDGER_DIR, time.time()), files_why=files_why,
        vram=vram, entry_id=entry_id, shared=shared,
        room=_bench_room(ps, chat) if shared and entry is not None else None,
        conflicting=_conflicting_ref(),
        need=_bench_need(entry) if shared and entry is not None else None,
        **_bench_host_facts(entry, ps, chat, host_check, proc, identifier),
        **_bench_window_facts(max_s))


def _bench_precheck(entry_id, rows=None, host_check=True, proc=_PROC, max_s=0.0):
    """(Verdict, identifier): FR-C14 over the facts now, before anything is unloaded (the
    route's begin; _bench_prepare asks again once LM Studio is idle). `rows(cmd)` reads
    `lms ps`/`lms ls` (default _lms_rows); `host_check` False skips the host row (OD-6);
    `proc` is where the host-memory facts are read (a test's fixture tree)."""
    facts = _bench_facts(entry_id, _lms_rows if rows is None else rows, host_check, proc, max_s)
    return bench_session.refusal(facts), facts.identifier


def _bench_pin_files(entry, identifier, home):
    """The two files a catalog load of `entry` may write (catalog.pin_files), or () when it
    pins no K/V field or LM Studio's home is not known."""
    if entry is None or not home:
        return ()
    try:
        config = catalog.load_plan(entry, identifier, catalog.LMS_CAPS).config
    except ValueError:
        return ()
    return catalog.pin_files(home, config, briefing_log.state_dir()) if config else ()


def _bench_files(entry, identifier):
    """({label: path} FR-C13's snapshot reads, [the paths the swap may write]): IgorLM's
    config and state files, LM Studio's guarded files, and the per-model defaults files (and
    their one-time backups) of X and of the autoload model. A file that is turned off (no
    models.json under an explicit engine config) is left out."""
    state = briefing_log.state_dir()
    files = {"backends.toml": os.environ.get("IGORLM_BACKENDS") or backends.DEFAULT_PATH,
             "models.json": backends.models_path(),
             "model-overrides.json": model_profiles.overrides_path(),
             "routing mode": routing_mode.STATE_FILE,
             "catalog candidates": os.path.join(state, catalog.CANDIDATES_FILE),
             "lmstudio-hold.json": os.path.join(LEDGER_DIR, lmstudio_jobs.HOLD_FILE)}
    try:
        home = lmstudio_locate.locate_lmstudio()["home"]
    except NotImplementedError:
        home = None
    if home:
        files.update({
            "LM Studio backend preferences": os.path.join(home, ".internal",
                                                          _lmstudio.BACKEND_PREFS),
            "LM Studio backend preferences (v2)": os.path.join(
                home, ".internal", _lmstudio.BACKEND_PREFS_V2),
            "LM Studio server config": os.path.join(home, lmstudio_settings.SERVER_CONFIG),
            "LM Studio settings.json": os.path.join(home, lmstudio_settings.SETTINGS_FILE)})
    chat = _catalog_identity(_chat_model()) if _chat_model() else None
    writes = [*_bench_pin_files(entry, identifier, home),
              *_bench_pin_files(*(chat or (None, "")), home)]
    files.update({f"written by a catalog load: {path}": path for path in writes})
    return {k: v for k, v in files.items() if v}, list(dict.fromkeys(writes))


def _vision_word():
    """The vision placement word the snapshot compares (the placement record's target)."""
    return (_placement_record() or {}).get("target") or "unknown"


def _bench_prepare(session, job_id):
    """SessionPorts.prepare: FR-C14 again (LM Studio is idle now), then the snapshot, the
    loaded chat instance and copies of the files the swap may write, under
    <state>/bench-session/<job id>/. Changes nothing in LM Studio."""
    facts = _bench_facts(session["entry"], _lms_rows, session.get("host_check") is not False,
                         max_s=session.get("max_s") or 0.0)
    verdict = bench_session.refusal(facts)
    if verdict.kind != bench_session.SWAP:
        return None, verdict.reason
    if facts.hold is None:          # no live hold: an expired file is stale, never snapshotted
        lmstudio_jobs.release_hold(LEDGER_DIR)
    return _bench_session_state(facts, job_id)


def _bench_owned(identifier, ps_rows):
    """FR-K10's owned identifiers for a session whose X is `identifier`: the chat, the vision
    instances `ps_rows` lists here, and X (lmstudio_owner.owned_identifiers)."""
    return _owner.owned_identifiers(_chat_model(), _local_vision_ids(ps_rows), identifier)


def _session_owned(session, ps_rows):
    """The owned identifiers a session's restore and verification use, only when its
    snapshot was taken in the shared role (it carries "foreign"): a session is judged by the
    role it began in. None (every local instance, FR-C12 as built) otherwise."""
    if not bench_session.began_shared(session):
        return None
    return _bench_owned(session.get("identifier"), ps_rows)


def _bench_session_state(facts, job_id):
    """The prepared session state after FR-C14 said SWAP: the snapshot (in the shared role it
    marks the foreign instances, FR-K17), the loaded chat instance and copies of the files
    the swap may write, under <state>/bench-session/<job id>/. Changes nothing in LM Studio.
    Returns (state, "") or (None, why the files could not be saved)."""
    sessions = os.path.join(LEDGER_DIR, bench_session.SESSION_DIR)
    bench_session.remove_finished(sessions)
    files, writes = _bench_files(facts.entry, facts.identifier)
    owned = _bench_owned(facts.identifier, facts.ps_rows) if facts.shared else None
    before = bench_session.snapshot(files, facts.ps_rows, _vision_word(), owned=owned)
    loaded = {r["identifier"] for r in before["instances"] or ()}
    folder = os.path.join(sessions, job_id)
    try:
        saved = bench_session.save_files(writes, folder)
    except OSError as e:
        shutil.rmtree(folder, ignore_errors=True)
        return None, f"the files the session may change could not be saved: {e.strerror or e}"
    return {"files": files, "before": before, "saved": saved, "folder": folder,
            "chat": facts.chat if facts.chat in loaded else None}, ""


def _bench_unload_chat(session):
    """SessionPorts.unload_chat: the local chat instance, when one was loaded."""
    if not session.get("chat"):
        return True, "no chat model was loaded"
    why = _unload_refusal(session["chat"])   # L1: a refusal names the kept model, not an unload
    if why:
        _journal_kept(session["chat"], why)
        return False, why
    done, failed = _lms_unload_each([session["chat"]])
    return (True, f"unloaded {done[0]}") if done else (False, f"lms unload failed for "
                                                              f"{failed[0]}")


def _bench_load(session):
    """SessionPorts.load: entry X through the healer's one catalog load path (NFR-C4), then
    the check that it is loaded here at its pins (FR-C10)."""
    entry, identifier = _bench_entry(session["entry"])
    if entry is None:
        return False, f"{session['entry']} is no longer a chat entry of this machine's catalog"
    spec = _catalog_load_spec(entry, identifier, _lms_rows)
    why = _spec_refusal(spec)
    if why:
        return False, why
    rc, out = _lms(*spec.argv, timeout=900)
    if rc != 0:
        return False, f"lms load failed (rc={rc}): {out.strip()[-300:]}"
    why = bench_session.pin_mismatch(_lms_rows("ps"), identifier, entry)
    return (False, why) if why else (True, spec.detail)


def _bench_restore(session, rows=None):
    """SessionPorts.restore, FR-C12 steps 1-2 (files first, as built): put every saved file
    back, so even an unreadable `lms ps` or a failed unload leaves the files as they were,
    then unload X and every local instance that is new or changed since the snapshot. Only
    a whole restore marks the files as back (a retry puts them back again; a repeat after
    success puts nothing back). An instance _unload_refusal refuses (the chat model another
    system reloaded during a shared session) is kept and named, not a failed unload that would
    retry (bug_free_until_needed_unloads_shared_chat OD-3). `rows(cmd)` reads `lms ps`
    (default _lms_rows)."""
    problems = [f"not put back: {p}" for p in bench_session.put_back_once(session)]
    ps = (_lms_rows if rows is None else rows)("ps")
    if ps is None:
        return False, "; ".join([bench_session.PS_UNKNOWN, *problems])
    unload = bench_session.to_unload(session["before"], ps, owned=_session_owned(session, ps))
    kept = {i: why for i in unload if (why := _unload_refusal(i))}   # kept, never a failure
    for ident, why in kept.items():
        _journal_kept(ident, why)
    # (_lms_unload_each asks again for the rest: the runner's own guard, kept on every path)
    done, failed = _lms_unload_each([i for i in unload if i not in kept])
    if failed:
        problems.insert(0, f"lms unload failed for {', '.join(failed)}")
    if problems:
        return False, "; ".join(problems)
    bench_session.mark_put_back(session)          # only a whole restore ends the retries
    return True, "; ".join([f"unloaded {', '.join(done) or 'nothing'}", *kept.values(),
                            f"{len(session.get('saved') or ())} file(s) put back"])


def _bench_now(session):
    """A snapshot of the session's files and instances now, marked as its "before" was. An
    owned instance _unload_refusal refuses (the chat model another system loaded during a
    shared session, which restore keeps) is marked foreign: a contention note, never a failed
    verification (bug_free_until_needed_unloads_shared_chat OD-3)."""
    ps = _lms_rows("ps")
    owned = _session_owned(session, ps)
    if owned is not None:
        owned = frozenset(i for i in owned if not _unload_refusal(i))
    return bench_session.snapshot(session["files"], ps, _vision_word(), owned=owned)


def _bench_diffs(session):
    """SessionPorts.diffs: diff_live(before, a snapshot of the same files now)."""
    return bench_session.diff_live(session["before"], _bench_now(session))


def _bench_contention(session):
    """SessionPorts.contention (FR-K17): the foreign instances that changed during a shared
    role session; [] for an own-role session (its snapshot marks nothing foreign)."""
    if not bench_session.began_shared(session):
        return []
    return bench_session.contention(session["before"], _bench_now(session))


def _lmstudio_jit():
    """LM Studio's Just-in-Time loading setting here (lmstudio_settings), or None when its
    home or the setting cannot be read."""
    try:
        home = lmstudio_locate.locate_lmstudio()["home"]
    except NotImplementedError:
        return None
    if not home:
        return None
    return lmstudio_settings.read_config(home, lmstudio_settings.CONFIRMED_KEYS)[0].get("jit")


def _bench_others():
    """Service's others port (FR-K20): {"chat", "jit"} where a session on this SHARED host
    unloads the chat instance other callers use; None in the own role or with no chat model."""
    chat = _chat_model()
    if not chat or _lmstudio_role().name != _owner.SHARED:
        return None
    return {"chat": chat, "jit": _lmstudio_jit()}


def _bench_session_ports():
    """The bench session's ports, late-bound like the job's other ports."""
    return lmstudio_jobs.SessionPorts(
        prepare=lambda session, job_id: _bench_prepare(session, job_id),
        unload_chat=lambda session: _bench_unload_chat(session),
        load=lambda session: _bench_load(session),
        restore=lambda session: _bench_restore(session),
        diffs=lambda session: _bench_diffs(session),
        kick=lambda: _kick_after_save(),
        contention=lambda session: _bench_contention(session))


def _lmstudio_job_ports():
    """The LM Studio management job's ports (feature_lmstudio_management Phase 2), late-bound
    like the setup ports (the launcher is chosen once, here). Long verbs run in a transient
    unit of the service manager where there is one (D-M9: a systemd user unit on Linux, a
    supervised run on Windows), in a process tree of the daemon's elsewhere; the restart
    sequence quits through the dashboard's Power, launches through the healer and kicks its
    stack resolution."""
    launcher = (lmstudio_jobs.TransientLauncher() if service_control.unsupported_reason() is None
                else lmstudio_jobs.LocalLauncher())
    return lmstudio_jobs.Ports(
        state_dir=lambda: LEDGER_DIR, snapshot=lambda: _lmstudio_busy_snapshot(),
        wake_gate_on=lambda: os.environ.get("IGORLM_LMS_WAKE_GATE", "1") != "0",
        applies=lambda: _lmstudio_applies_here(),
        lms=lambda *args, timeout: _lms(*args, timeout=timeout), lms_bin=lambda: LMS_BIN,
        launcher=launcher,
        restart=lmstudio_jobs.RestartPorts(
            running=lambda: _lmstudio_running(), quit=lambda: _reply_ok(_POWER.quit()),
            unload=lambda: _reply_ok(_POWER.unload()),
            launch=lambda: _ensure_lmstudio(force=True),
            kick=lambda: _kick_stack_resolution(), checks=lambda: _job_checks()),
        session=_bench_session_ports(),
        lifecycle_refusal=lambda action: _lifecycle_refusal(action),
        lms_gate=lambda: _long_lms_refusal())


# feature_lmstudio_management Phase 2: the one LM Studio management job slot. Built here and
# resumed once by the http branch below; no route starts a job yet (Phases 3-4 add them).
# feature_igorlm_bench Phase C2: the bench session route runs its sessions in the same slot.
_LMSTUDIO_JOBS = lmstudio_jobs.Runner(_lmstudio_job_ports())
_BENCH_SESSIONS = bench_session.Service(_LMSTUDIO_JOBS,
                                        precheck=lambda entry_id, host_check=True, max_s=0.0:
                                        _bench_precheck(entry_id, host_check=host_check,
                                                        max_s=max_s),
                                        others=lambda: _bench_others(),
                                        log=lambda line: print(line, file=sys.stderr, flush=True))
_SETTINGS = settings_page.register(
    server, runner=lambda *args: _lms(*args, timeout=30),
    applies=lambda: _lmstudio_applies_here(), actions=_setup_ports(),
    launch_preview=lambda: _launch_preview(),
    jobs=lambda boot_id: perf_job.Runner(dashboard_state.report_path(), boot_id),
    control=dashboard_api.SYSTEMD, power=_POWER,
    catalog_jobs=_CATALOG_JOBS, identity=_catalog_identity,
    stack_state=lambda: dict(_stack_state), on_autoload_change=_kick_after_save,
    autoload=lambda: _chat_model() or None, profiles=lambda _panel: _profile_ports(),
    bench=_BENCH_SESSIONS, benching=_bench_session_hold,
    keeper=_keeper.Routes(home=lambda: _keeper_home(), status=lambda: _keeper_status(),
                          act=lambda body: _keeper_act(body)),
    owner=lambda: _setup_owner_facts())


# ---- the http daemon's run and its bounded exit (bug_daemon_slow_stop H2, Tasks 2.1, 2.2) ----
def _stop_own_at_exit() -> None:
    """Stop the CPU vision engine this daemon tracks, busy or not: the daemon is going away
    (EC-2). Not under _own_lock, which a start can hold for seconds; Cleanup bounds the call."""
    pid = _own["pid"]
    if pid:
        _stop_own(pid)


def _shutdown_cleanup() -> shutdown.Cleanup:
    """The best-effort steps of an exit (FR-7): the history-scan child (Phase 6 L4), a running
    clew build (NFR-6 of the clew-build plan, which atexit never met on SIGTERM), and the own
    vision engine. Under its service manager the unit's stop reaches them too (systemd's
    cgroup kill; the supervisor's Job Object on Windows); a daemon run by hand has only this."""
    # a short join, so both scan children (scheduled and on-demand) are killed within budget
    return shutdown.Cleanup((("history scan", functools.partial(history_scan.stop, timeout=0.1)),
                             ("clew build", _build_stop_at_exit),
                             ("vision engine", _stop_own_at_exit),
                             ("model keeper", _KEEPER.stop)))


def _serve_http(host: str, port: int) -> None:
    """Serve MCP over stateless streamable HTTP, as server.run("streamable-http", ...) does
    (the same app from mcp's public streamable_http_app, the same uvicorn settings), on a
    uvicorn server whose exit after a stop signal (SIGTERM; CTRL_BREAK on Windows:
    shutdown.stop_signals()) is bounded (shutdown.BoundedServer, NFR-1)."""
    import anyio
    import uvicorn
    app = server.streamable_http_app(stateless_http=True, host=host)
    config = uvicorn.Config(app, host=host, port=port,
                            log_level=server.settings.log_level.lower(),
                            timeout_graceful_shutdown=shutdown.GRACE_S)
    bounded = shutdown.BoundedServer(config, _shutdown_cleanup(),
                                     shutdown.hard_seconds(os.environ))
    anyio.run(bounded.serve)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="IgorLM MCP server")
    ap.add_argument("--transport", choices=["stdio", "http"], default="stdio",
                    help="stdio: spawned per-session by the client. http: one "
                         "persistent daemon shared by every Claude session.")
    ap.add_argument("--host", default="127.0.0.1",
                    help="http: the address to bind; only 127.0.0.1, localhost or ::1 "
                         "unless --allow-remote-bind is given (stdio and --doctor ignore it)")
    ap.add_argument("--port", type=int, default=1236)
    ap.add_argument("--allow-remote-bind", action="store_true",
                    help="http: let --host be any other address. The MCP tools have no "
                         "authentication, so anyone who can reach it can use them "
                         "(Settings still refuses requests from other machines)")
    ap.add_argument("--doctor", action="store_true",
                    help="check requirements, fix synchronously (may download GBs), "
                         "print a report, exit")
    ap.add_argument("--no-fix", action="store_true",
                    help="with --doctor: report only, change nothing")
    a = ap.parse_args()
    if a.transport == "http" and not a.doctor:
        # feature_settings_peer_guard FR-6/FR-7: before any thread starts or socket binds.
        # ap.error exits 2, which the unit's RestartPreventExitStatus does not restart.
        _bind_refusal = loopback.bind_problem(a.host)
        if _bind_refusal and not a.allow_remote_bind:
            ap.error(_bind_refusal)
        if _bind_refusal:
            print(loopback.remote_bind_warning(a.host), file=sys.stderr, flush=True)
        _BIND_HOST = a.host
    _TRANSPORT = a.transport            # FR-7: the shared http daemon refuses relative paths
    _FOOTER_ENABLED = not a.doctor      # a serving process composes the capacity footer
    if a.doctor:
        _cli_doctor(not a.no_fix)
        sys.exit(0)
    if a.transport == "http":
        # Resolve requirements shortly after boot: download-only (cheap disk, no
        # VRAM/RAM held); the first describe_image call triggers the actual load.
        # Delay lets LM Studio finish coming up after login; _boot_vision_resolution then
        # retries a failed listing rather than mistake it for a missing copy. Daemon
        # thread: its retries (up to 300 s) must never hold up a daemon shutdown.
        if os.environ.get("IGORLM_AUTORESOLVE", "1") != "0":
            boot = threading.Timer(30, _boot_vision_resolution)
            boot.daemon = True
            boot.start()
        # The catalog's install job (Task 3.1): this process may run it; a job a previous
        # daemon left unfinished is taken over once, whatever IGORLM_AUTORESOLVE says. A
        # daemon thread: a long verify never holds up a shutdown (D-C5).
        _CATALOG_JOBS.enable()
        threading.Thread(target=_CATALOG_JOBS.resume, name="catalog-resume",
                         daemon=True).start()
        # feature_lmstudio_management EC-5: an LM Studio job a previous daemon left unfinished
        # is resumed, re-attached to, or finished from its record, once.
        threading.Thread(target=_LMSTUDIO_JOBS.resume, name="lmstudio-job-resume",
                         daemon=True).start()
        # feature_model_profiles Task 3.4: the reaper's 60 s tick also reconciles a vision
        # placement changed with igorlmctl profile, so it runs from boot.
        _start_reaper()
        # feature_shared_lmstudio_keeper Phase 3: the model keeper, on a shared host or where
        # [lmstudio] keeper = "on" (RT-K6: never on an own host by default).
        _start_keeper()
        # feature_dashboard FR-9: the history scan, checked 120 s after start and hourly. It
        # runs in a child process (NFR-1); IGORLM_HISTORY_SCAN=0 switches it off.
        history_scan.start()
        _serve_http(a.host, a.port)
    else:
        server.run("stdio")
