"""Engine configuration — the ONE place engine identity lives.

backends.toml declares N named engines (`[engine.<name>]`, at most 16; `local` and `remote`
are the legacy names the five routing modes know, and `local` is optional). Everything
downstream — the balancer's backends, its policy ids, which routing modes are available —
is derived from this file, so adding a machine is configuration, never a code change.

The user's ordered selection (feature_lmstudio_multi_engine) lives beside it in
`models.json` (IGORLM_MODELS_FILE, else ~/.local/state/igorlm/models.json). One
resolver, effective(), answers "which engines, in which order, and from where": `saved`
when models.json exists (an unusable file gives the fail-closed selection, [engine.local]
alone, never its .bak), else `migrated` (backends.toml + the routing mode, computed by
migrate_mode() and never written). selection_source() decides between the two with one
os.stat. policies_for() is the one routing authority over either view, and
input_budget() the one per-call input-budget rule. Nothing here writes a file except
first_config(), the installer's first backends.toml (`python3 -m igorlm.backends
first-config ...`), which never overwrites one.

It is also the one place that decides whether an engine may serve FAST (reasoning
suppressed) work, and how (feature_fast_overflow_remote):

  reasoning-effort    the runtime honours reasoning_effort="none"
                      (suppresses_reasoning = true, the default)
  assistant-prefill   it does not (LM Link strips the field in transit), but the model
                      family stops reasoning when the request ends with an assistant
                      message holding its own empty think block. Declared per engine:
                          suppression = "assistant-prefill"
                          suppression_prefill = "<think>\\n\\n</think>\\n\\n"
                      The balancer appends that message after routing (suppressed_payload).

fast_method() names an engine's method, can_suppress() adds the per-request eligibility
of a prefill engine, and every "may this engine serve fast work" decision reads them.
"""
import argparse
import collections
import hashlib
import http.client
import json
import os
import re
import sys
import tomllib
import urllib.parse
import urllib.request

from igorlm.hostos import files as hostfiles

DEFAULT_PATH = os.path.expanduser("~/.config/igorlm/backends.toml")
# The legacy engine names the five routing modes route between (routing_mode reads this
# tuple). Any other valid name is accepted too (FR-1); order is significant: local first.
VALID_NAMES = ("local", "remote")
MAX_ENGINES = 16                            # in backends.toml and in a selection (NFR-6)
_NAME = re.compile(r"[a-z0-9][a-z0-9_-]*")  # FR-1, matched with fullmatch (no trailing \n)
PREFILL = "assistant-prefill"
SUPPRESSION_METHODS = (PREFILL,)            # the values `suppression` accepts in v1
# D-2, decided by IT-02 (2026-10-14, the remote engine's qwen3.6-35b-a3b via LM Link): with
# the empty-think prefill appended, LM Studio still parsed tool calls on clew_explore's turn
# 1 (two `search` calls, finish tool_calls) and turn 2 (after an assistant tool_calls echo
# and a tool result: one `dossier` call), and the tools-withheld final turn answered cleanly;
# reasoning_tokens 0 and no raw <tool_call> text in all three, twice. So a request carrying
# `tools` may use a prefill engine. False would keep tools requests on reasoning-effort
# engines (and make `remote-only` + clew_explore refuse loudly).
TOOLS_ON_PREFILL = True


class ConfigError(Exception):
    """Bad or absent engine configuration. Always names the fix."""


def _positive_int(raw, field, name, path):
    """Cast `raw` to a positive int, or raise ConfigError naming the file and key.

    Every value that reaches the balancer must be a real number: a TOML string like
    "big" must never silently become a truthy-but-wrong int, and 0 or a negative count
    must never silently pass as though it were meaningful (NFR-4 — loud failure, no
    silent wrong behavior).
    """
    try:
        value = int(raw)
    except (TypeError, ValueError):
        raise ConfigError(f"[engine.{name}] in {path}: {field} must be a number, "
                          f"got {raw!r}")
    if value <= 0:
        raise ConfigError(f"[engine.{name}] {field} must be > 0, got {value}")
    return value


def _fast_keys(e, name, path):
    """(suppresses_reasoning, extra keys) for one engine table. The extra keys are
    `suppression` and `suppression_prefill`, present ONLY when configured, so every config
    without them loads into exactly the dict it always did (NFR-1). Every bad combination
    is a ConfigError naming the key and the fix (NFR-4)."""
    where = f"[engine.{name}] in {path}"
    suppresses = e.get("suppresses_reasoning", True)
    if not isinstance(suppresses, bool):
        # A1.3: a backend that ignores reasoning_effort must never serve a "fast"
        # policy. bool("false") is True, so silently coercing a quoted string here
        # would invert the user's intent instead of rejecting it — reject instead.
        raise ConfigError(f"{where}: suppresses_reasoning must be a TOML boolean (true or "
                          f"false, unquoted), got {suppresses!r}")
    method, prefill = e.get("suppression"), e.get("suppression_prefill")
    if method is None:
        if prefill is not None:
            raise ConfigError(f"{where}: suppression_prefill is set without its method — add "
                              f'suppression = "{PREFILL}", or remove suppression_prefill')
        return suppresses, {}
    if method not in SUPPRESSION_METHODS:
        raise ConfigError(f"{where}: suppression must be one of "
                          f"{list(SUPPRESSION_METHODS)}, got {method!r}")
    if not isinstance(prefill, str) or not prefill:
        raise ConfigError(f'{where}: suppression = "{method}" needs suppression_prefill, a '
                          f"non-empty string (the assistant message the balancer appends), "
                          f"got {prefill!r}")
    if e.get("suppresses_reasoning") is True:
        raise ConfigError(f"{where}: suppresses_reasoning = true and suppression = "
                          f'"{method}" are two fast methods — remove one (keep '
                          f"suppresses_reasoning only if this runtime honours "
                          f"reasoning_effort)")
    return False, {"suppression": method, "suppression_prefill": prefill}


def load(path=None):
    """backends.toml's engines as dicts, `local` first and the others in file order (FR-1):
    1 to MAX_ENGINES valid, unreserved names, each with a positive context_budget. Every
    problem is a ConfigError naming the key and the fix. A duplicate (url, model) is NOT
    refused here (D10); duplicate_identities() reports it."""
    path = config_path(path)
    doc = read_doc(path)
    section = doc.get("engine") or {}
    if not isinstance(section, dict):
        raise ConfigError(f"engine in {path} must be [engine.<name>] tables, got {section!r}")
    _check_names(section, path)
    # `local` first, then the others in TOML table order (tomllib keeps file order). An
    # empty (falsy) table is skipped, as it always was.
    out = [_engine(name, section[name], path)
           for name in sorted(section, key=lambda n: n != "local") if section[name]]
    if not out:
        raise ConfigError(f"{path} declares no [engine.<name>] table; at least one engine is "
                          f"required (run install.sh, or see docs/backends.example.toml)")
    return out


def config_path(path=None):
    """backends.toml's path: `path`, else IGORLM_BACKENDS, else DEFAULT_PATH."""
    return path or os.environ.get("IGORLM_BACKENDS") or DEFAULT_PATH


def read_doc(path):
    """The parsed TOML document at `path` (load() and lmstudio_owner.read_config() read the one
    file through here), or ConfigError naming the file and the fix."""
    if not os.path.isfile(path):
        raise ConfigError(f"no engine config at {path} — run the installer (./install.sh; "
                          f"install.cmd on Windows) to write one "
                          f"(it probes the local LM Studio), or copy the example from "
                          f"docs/backends.example.toml")
    with open(path, "rb") as f:
        try:
            return tomllib.load(f)
        except (tomllib.TOMLDecodeError, UnicodeDecodeError) as exc:
            raise ConfigError(f"{path} is not valid TOML: {exc}") from exc


def _engine(name, e, path):
    """The engine dict of one [engine.<name>] table, or ConfigError naming the key."""
    if not isinstance(e, dict):
        raise ConfigError(f"[engine.{name}] in {path} must be a table, got {e!r}")
    for key in ("url", "model", "context_budget"):
        if key not in e:
            raise ConfigError(f"[engine.{name}] in {path} is missing '{key}'")
    budget = _positive_int(e["context_budget"], "context_budget", name, path)
    limit = _positive_int(e.get("parallel", 1), "parallel", name, path)
    suppresses, fast_keys = _fast_keys(e, name, path)
    return {"name": name, "url": str(e["url"]).rstrip("/"),
            "model": str(e["model"]), "context_budget": budget,
            "limit": limit,
            "suppresses_reasoning": suppresses, **fast_keys,
            **_label(e, name, path), **_load_keys(e, name, path)}


_LMS_KEY = re.compile(r"[A-Za-z0-9][A-Za-z0-9._/-]{0,127}(@[A-Za-z0-9._-]{1,32})?")  # an lms key
GPU_WORDS = ("max", "off")


def _gpu_value(raw, where):
    """`gpu` as `lms load --gpu` takes it: "max", "off", or a ratio 0-1 written without
    trailing zeros (catalog's --gpu format), or ConfigError naming the key."""
    if raw in GPU_WORDS:
        return raw
    if isinstance(raw, (int, float)) and not isinstance(raw, bool) and 0 <= raw <= 1:
        return f"{raw:g}"
    raise ConfigError(f'{where}: gpu must be "max", "off" or a number from 0 to 1, got {raw!r}')


def _load_keys(e, name, path):
    """feature_shared_lmstudio_keeper FR-K7: `model_key` (the LM Studio model key the healer
    loads under the engine's `model` identifier) and `gpu`, present ONLY when configured, so a
    config without them loads into exactly the dict it always did (NFR-K7). `gpu` applies to
    that keyed load, so it needs `model_key`."""
    where = f"[engine.{name}] in {path}"
    out = {}
    if "model_key" in e:
        key = e["model_key"]
        if not isinstance(key, str) or not _LMS_KEY.fullmatch(key):
            raise ConfigError(f"{where}: model_key must be an LM Studio model key (letters, "
                              f"digits, '.', '_', '-', '/', an optional @quant), got {key!r}")
        out["model_key"] = key
    if "gpu" in e:
        if "model_key" not in out:
            raise ConfigError(f"{where}: gpu applies to the keyed load only; add model_key "
                              f"(the LM Studio model key), or remove gpu")
        out["gpu"] = _gpu_value(e["gpu"], where)
    return out


def name_problem(name):
    """Why `name` cannot name an engine (FR-1, FR-15), "" when it can: it must match
    [a-z0-9][a-z0-9_-]* and must not be a policy id's shape (`ordered`, `balanced*`,
    `engine-*`). The one name rule for backends.toml and models.json alike."""
    if not isinstance(name, str) or not _NAME.fullmatch(name):
        return (f"must match [a-z0-9][a-z0-9_-]* (lowercase ASCII letters, digits, '_', '-'), "
                f"got {name!r}")
    if name == "ordered" or name.startswith(("balanced", "engine-")):
        return (f"{name!r} is reserved: ordered, balanced* and engine-* are policy ids — "
                f"rename the engine")
    return ""


def _check_names(section, path):
    """ConfigError for an invalid or reserved engine name, or more than MAX_ENGINES."""
    for name in section:
        problem = name_problem(name)
        if problem:
            raise ConfigError(f"[engine.{name}] in {path}: the engine name {problem}")
    count = sum(1 for e in section.values() if e)  # empty tables are skipped, not counted
    if count > MAX_ENGINES:
        raise ConfigError(f"{path} declares {count} engines; at most {MAX_ENGINES} "
                          f"[engine.<name>] tables are supported")


def duplicate_identities(engines):
    """[(first name, duplicate name, url, model), ...] for every engine whose (url, model)
    an earlier engine already has: one LM Studio instance admitted twice (FR-15). Pure.
    load() does NOT refuse this (D10: a backends.toml that loaded at d665c05 loads the same
    until the first save, NFR-1); Phase 4's validate() refuses it on a models.json save and
    doctor may warn. An unusable models.json (resolved entries that collide) fails closed."""
    seen, out = {}, []
    for e in engines:
        key = (e["url"], e["model"])
        if key in seen:
            out.append((seen[key], e["name"], e["url"], e["model"]))
        else:
            seen[key] = e["name"]
    return out


def identity_problem(engines):
    """Why `engines` are not distinct, "" when they are; names the first colliding pair."""
    dups = duplicate_identities(engines)
    if not dups:
        return ""
    first, dup, url, model = dups[0]
    return (f"engines {first!r} and {dup!r} have the same url and model "
            f"({url}, {model}); each engine must be a distinct instance")


def _label(e, name, path):
    """{"label": ...} when the engine table names one (D-5, feature_performance_report),
    else {}: a config without it loads into exactly the dict it always did (NFR-1). Only a
    non-empty string is a label; anything else is refused, naming the section."""
    if "label" not in e:
        return {}
    label = e["label"]
    if not isinstance(label, str) or not label.strip():
        raise ConfigError(f"[engine.{name}] in {path}: label must be a non-empty string "
                          f"(how reports name this engine), got {label!r}")
    return {"label": label}


def display_name(engine):
    """How reports name an engine: its `label`, else "<name> engine"."""
    return engine.get("label") or f"{engine['name']} engine"


def fast_method(engine):
    """How `engine` serves fast (reasoning="none") work: "assistant-prefill" when it
    declares that suppression, else "reasoning-effort" when its runtime honours
    reasoning_effort, else None (it can serve smart work only). A missing
    suppresses_reasoning counts as True, load()'s own default, so name-only dicts
    (routing_mode.available() passing [{"name": "local"}]) stay fast-capable."""
    if engine.get("suppression") == PREFILL:
        return PREFILL
    return "reasoning-effort" if engine.get("suppresses_reasoning", True) else None


def suppress_refusal(engine, request=None):
    """Why `engine` cannot serve `request` with reasoning suppressed; "" when it can.

    A reasoning-effort engine can serve every request. A prefill engine can serve one it
    can append its assistant message to: one with messages whose last is not already an
    assistant turn (appending a second would rewrite the client's own continuation), and
    a tools request only per TOOLS_ON_PREFILL (D-2). `request` None asks the engine-level
    question, as the policy table does. Pure: no I/O, safe under the balancer's lock."""
    method = fast_method(engine)
    if method is None:
        return ("its runtime ignores reasoning_effort (suppresses_reasoning = false) and it "
                "declares no suppression method")
    if method != PREFILL or request is None:
        return ""
    return _prefill_refusal(request)


def _prefill_refusal(request):
    """Why an assistant-prefill engine cannot append its message to `request`; "" when it
    can (suppress_refusal's request-level half)."""
    messages = request.get("messages")
    if not isinstance(messages, list) or not messages:
        return "an assistant-prefill engine needs the request's messages to append to"
    last = messages[-1]
    if not isinstance(last, dict) or last.get("role") == "assistant":
        return ("the request already ends with an assistant message, and an "
                "assistant-prefill engine cannot append its own")
    if request.get("tools") and not TOOLS_ON_PREFILL:
        return "tools requests are not sent to an assistant-prefill engine (D-2)"
    return ""


def can_suppress(engine, request=None):
    """True when `engine` can serve `request` (or, given none, any request) with reasoning
    suppressed. The ONE fast-capability predicate: policies_for() reads it per engine, the
    balancer's admission per request (suppress_refusal says why not)."""
    return not suppress_refusal(engine, request)


def suppressed_payload(payload, engine):
    """The body to forward for a FAST request routed to `engine`: for an assistant-prefill
    engine a NEW dict whose messages end with one extra {"role": "assistant", "content":
    <suppression_prefill>}; for any other engine `payload` itself, unchanged."""
    if fast_method(engine) != PREFILL:
        return payload
    out = dict(payload)
    out["messages"] = list(payload["messages"]) + [
        {"role": "assistant", "content": engine["suppression_prefill"]}]
    return out


def _spec(route, pin=None, prefer=None):
    """A legacy policy spec: exactly {"route", "reasoning", "pin", "prefer"} (RT-1)."""
    return {"route": route, "reasoning": None, "pin": pin, "prefer": prefer}


def _order_spec(selection):
    """The spec of an ordered list (`ordered`, its saved-view aliases and the migrated
    `balanced` of a config with no `local`): the spread as its route, plus `order` (the
    enabled entries' names in rank order) and `scope` (the names it may admit to)."""
    names = [e["name"] for e in _live_entries(selection)]
    return dict(_spec(selection["spread"]), order=names, scope=list(names))


def _add(pol, smart_id, spec, scope):
    """Add `smart_id` and, when some engine in its `scope` has a fast method, its `-fast`
    twin (A1.3): for a pin that is the one engine (today's pinned rule), for a multi-engine
    scope ANY member, because admission already filters a fast request per engine."""
    pol[smart_id] = spec
    if any(can_suppress(e) for e in scope):
        fast = {k: list(v) if isinstance(v, list) else v for k, v in spec.items()}
        fast["reasoning"] = "none"
        pol[f"{smart_id}-fast"] = fast


def policies_for(engines, selection=None):
    """The policy table — the ONE routing authority (FR-5).

    With no `selection` (the migrated view, and every caller before a save) it is derived
    from the configured engine names and whether each can serve fast work (A1.3: an engine
    that ignores reasoning_effort, and declares no other suppression method, never serves a
    "fast" policy). A fast (reasoning="none") twin is offered only when it is satisfiable:

      - pinned (local-fast, remote-fast, engine-<name>-fast): only if THAT engine has a
        fast method.
      - unpinned (balanced-fast, balanced-remote-fast, balanced-rr-fast): if AT LEAST
        ONE configured engine has one — the balancer's admission control already
        excludes an engine that cannot suppress a request from an unpinned fast request,
        so it just degrades to whichever engine can serve it.

    For a local/remote config that is exactly today's table (same ids, keys, values and
    order; nothing added, H2-3). Other names: `local*` and today's `balanced*` when `local`
    exists, else `balanced*` is the migrate_mode() order spec (H2-4); `remote*` when
    `remote` exists; `balanced-remote*`/`balanced-rr*` only when both do; and
    `engine-<name>[-fast]` pins once three or more engines are configured. Smart policies
    (reasoning=None) are never affected.

    With a `selection` (the saved view; see Effective.routing_selection): `ordered` /
    `ordered-fast` over its enabled entries, the legacy unpinned ids aliasing them, and
    pins (`local`, `remote`, `engine-<name>` with three or more entries) only for enabled
    entries. A selection with no enabled entry derives no id at all.

    A missing suppresses_reasoning counts as True (load()'s default), so name-only callers
    (routing_mode.available() passing [{"name": "local"}]) keep working; `limit` is read
    only for a config with no `local`, which always comes from load().
    """
    if selection is not None:
        return _saved_policies(selection)
    by = {e["name"]: e for e in engines}
    pol = {}
    if "local" in by:
        _add(pol, "local", _spec("pin", pin="local"), [by["local"]])
        _add(pol, "balanced", _spec("least-busy", prefer="local"), engines)
    else:
        _add(pol, "balanced", _order_spec(migrate_mode(engines, MIGRATION_DEFAULT_MODE)),
             engines)
    if "remote" in by:
        _add(pol, "remote", _spec("pin", pin="remote"), [by["remote"]])
        if "local" in by:
            _add(pol, "balanced-remote", _spec("least-busy", prefer="remote"), engines)
            _add(pol, "balanced-rr", _spec("round-robin"), engines)
    if len(engines) >= 3:
        for e in engines:
            _add(pol, f"engine-{e['name']}", _spec("pin", pin=e["name"]), [e])
    return pol


# Every unpinned legacy id; in the saved view each one is the `ordered` list (FR-5).
_UNPINNED_ALIASES = ("balanced", "balanced-remote", "balanced-rr")


def _saved_policies(selection):
    """policies_for()'s saved view: `ordered`, its aliases and the enabled entries' pins."""
    live = _live_entries(selection)
    if not live:
        return {}
    pol = {}
    scope = [e["engine"] for e in live]
    for policy_id in ("ordered",) + _UNPINNED_ALIASES:
        _add(pol, policy_id, _order_spec(selection), scope)
    for e in live:
        if e["name"] in VALID_NAMES:
            _add(pol, e["name"], _spec("pin", pin=e["name"]), [e["engine"]])
    if len(selection["entries"]) >= 3:
        for e in live:
            _add(pol, f"engine-{e['name']}", _spec("pin", pin=e["name"]), [e["engine"]])
    return pol


def disabled_names(selection):
    """The names of a selection's entries the user disabled, in rank order ([] for none).
    Kept apart from policies_for() so its return stays a plain policy table; the balancer
    names Settings in its 400 for a pin to one of these (FR-5)."""
    if selection is None:
        return []
    return [e["name"] for e in selection["entries"] if not e["enabled"]]


def _live_entries(selection):
    """A selection's admittable entries in rank order: enabled, and resolved to an engine
    (a reference whose TOML engine is gone is shown as missing and never admitted)."""
    return [e for e in selection["entries"] if e["enabled"] and e.get("engine")]


# ---- the selection: models.json, its migration, and the one resolver -------------------
#
# models.json (schema 1): {schema, version, connection: {url?}, spread, vision, entries}.
# An entry is a TOML REFERENCE {name, enabled, autoload, location[, label]}, whose url,
# model, parallel, context_budget and fast keys are read live from backends.toml, or a
# DISCOVERED entry {name, model, enabled, parallel, context_budget, autoload, location[,
# url, label, suppresses_reasoning, suppression, suppression_prefill]} (Task 1.5: its
# context_budget is required; there is no "unknown budget"). A RESOLVED selection is the
# same dict with every entry carrying `engine`: a load()-shaped engine dict (a COPY: the
# balancer rewrites its BACKENDS' context_budget in place) or None for a missing reference.
# The fail-closed selection (an unusable file) also carries `fail_closed: True`, in memory
# only, and its version is "corrupt:<sha256 of the bytes>" ("corrupt:unreadable" when the
# file could not be read at all: there are no bytes to hash).
SELECTION_SCHEMA = 1
DEFAULT_MODELS_PATH = "~/.local/state/igorlm/models.json"
SPREADS = ("fill-first", "least-busy", "round-robin")
MIGRATION_DEFAULT_MODE = "local-first"       # routing_mode.DEFAULT (pinned by T-5)
LABEL_MAX = 64
_TOP_KEYS = {"schema", "version", "connection", "spread", "vision", "entries"}
_REF_KEYS = {"name", "enabled", "autoload", "location", "label"}
_DISCOVERED_KEYS = _REF_KEYS | {"model", "url", "parallel", "context_budget",
                                "suppresses_reasoning", "suppression", "suppression_prefill"}
_LOCATION = re.compile(r"local|unknown|link:[!-~]{1,64}")   # printable ASCII device ids
# mode -> (rank order of the legacy names, the enabled names (None: all), spread (None:
# fill-first when every engine has parallel = 1, else least-busy)). Architectural Analysis,
# "Routing-mode migration".
_MIGRATION = {
    "local-first": (("local", "remote"), None, None),
    "remote-first": (("remote", "local"), None, None),
    "balanced": (("local", "remote"), None, "round-robin"),
    "local-only": (("local", "remote"), ("local",), None),
    "remote-only": (("remote", "local"), ("remote",), None),
}


class Effective(collections.namedtuple("Effective", "engines selection source note")):
    """effective()'s answer. `engines`: what the balancer admits to, in rank order (the
    migrated view: load()'s dicts unchanged, in load() order, because the legacy tables do
    not depend on the mode; the saved view: the enabled, resolved entries). `selection`:
    the resolved selection (migrated: migrate_mode()'s prefill). `source`: "saved" |
    "migrated". `note`: a sentence for doctor/Settings, or None."""
    __slots__ = ()

    @property
    def routing_selection(self):
        """The selection to route and size with: itself when saved, None when migrated.
        policies_for() and input_budget() apply today's rules to None (NFR-1), so a caller
        that passes this can never route the migrated view through `ordered`."""
        return self.selection if self.source == "saved" else None

    @property
    def enabled_engines(self):
        """The engines IgorLM would send work to, in rank order: the enabled, resolved
        entries of `selection`, a copy of each engine dict. The saved view: equal to
        `engines`. The migrated view: only the engines the routing mode leaves enabled
        (`engines` there is every load() engine, whatever the mode). The one site of that
        rule for the setup checklist (feature_lmstudio_setup_assistant FR-S11)."""
        return [dict(e["engine"]) for e in _live_entries(self.selection)]


def models_path(backends_path=None):
    """Where the selection lives: IGORLM_MODELS_FILE, else the default path — except that
    an explicit engine config (IGORLM_BACKENDS, or a `backends_path` argument naming a
    file other than DEFAULT_PATH) with no IGORLM_MODELS_FILE turns the file off (None), so
    a test that points at its own engine config never meets the user's selection."""
    explicit = os.environ.get("IGORLM_MODELS_FILE")
    if explicit:
        return explicit
    if os.environ.get("IGORLM_BACKENDS") or _other_config(backends_path):
        return None
    return os.path.expanduser(DEFAULT_MODELS_PATH)


def _other_config(backends_path):
    """True when `backends_path` names a config other than DEFAULT_PATH (realpaths
    compared): passing the default config, however spelled, never hides the user's
    selection (FR-16's disable-wins would otherwise be lost, N1)."""
    return bool(backends_path) and (os.path.realpath(backends_path)
                                    != os.path.realpath(DEFAULT_PATH))


def selection_source(backends_path=None):
    """"saved" when models.json exists, else "migrated": one os.stat and no parse (H2-6), so
    a caller that needs only the source never reads a file it does not need today. A stat
    that fails for any reason but absence counts as saved: the reader then fails closed."""
    path = models_path(backends_path)
    if path is None:
        return "migrated"
    try:
        os.stat(path)
    except (FileNotFoundError, NotADirectoryError):
        return "migrated"
    except OSError:
        return "saved"
    return "saved"


def stored_selection(path=None):
    """(stored selection, note) from models.json, read-only and with no TOML read, so the
    enabled-name set is known even while backends.toml is broken (disable wins, Task 2.4).
    (None, None) when there is no file. An unusable file (unreadable, not JSON, failed
    validation, a newer schema) gives the fail-closed selection and a note naming the file
    and its .bak, which is never read (H2-5). Never writes, never renames."""
    stored, note, _raw = _read_stored(path or models_path())
    return stored, note


def _read_stored(path):
    """stored_selection()'s (stored, note, raw bytes or None)."""
    if path is None:
        return None, None, None
    try:
        with open(path, "rb") as f:
            raw = f.read()
    except (FileNotFoundError, NotADirectoryError):
        return None, None, None
    except OSError as exc:
        return (*_fail_closed(path, None, f"unreadable: {exc.strerror or exc}"), None)
    try:
        doc = json.loads(raw, object_pairs_hook=_unique_keys)
    except ValueError as exc:                     # JSONDecodeError, UnicodeDecodeError, dup key
        return (*_fail_closed(path, raw, f"not valid JSON: {exc}"), raw)
    problem = selection_problem(doc)
    if problem:
        return (*_fail_closed(path, raw, problem), raw)
    return doc, None, raw


def _unique_keys(pairs):
    """json object_pairs_hook: a duplicate key is refused, never silently last-one-wins."""
    out = {}
    for key, value in pairs:
        if key in out:
            raise ValueError(f"duplicate key {key!r}")
        out[key] = value
    return out


def _fail_closed(path, raw, reason):
    """(the fail-closed stored selection, its note) for an unusable models.json:
    [engine.local] alone (enabled, autoload as migrated, location local), fill-first,
    vision auto, version corrupt:<sha256 of the bytes> (a repair compares against the
    bytes it saw). Privacy over availability: nothing else is enabled, and .bak — the
    PREVIOUS file, which may enable an entry the user just disabled — is never read."""
    bak = f"{path}.bak"
    restore = (f"a {bak} exists, which IgorLM never reads: restore it by hand if it is "
               f"what you want" if os.path.exists(bak) else "there is no .bak to restore")
    note = (f"{path} is unusable ({reason}); IgorLM uses [engine.local] alone until the "
            f"file is repaired or removed — {restore}")
    digest = hashlib.sha256(raw).hexdigest() if raw is not None else "unreadable"
    stored = {"schema": SELECTION_SCHEMA, "version": f"corrupt:{digest}", "connection": {},
              "spread": "fill-first", "vision": "auto", "fail_closed": True,
              "entries": [{"name": "local", "enabled": True, "autoload": True,
                           "location": "local"}]}
    return stored, note


def selection_problem(doc):
    """Why `doc` is not a usable schema-1 selection, "" when it is. Structure, names (FR-1's
    rule, unique), entry kinds and their budgets; no TOML is read. Save-time rules that need
    discovery or the stored file (FR-15's privacy and autoload rules) are validate()'s."""
    if not isinstance(doc, dict):
        return "not a JSON object"
    schema = doc.get("schema")
    if not _is_int(schema):
        return f"schema must be an integer, got {schema!r}"
    if schema > SELECTION_SCHEMA:
        return (f"schema {schema} is newer than this IgorLM reads ({SELECTION_SCHEMA}); "
                f"upgrade IgorLM")
    if schema != SELECTION_SCHEMA:
        return f"schema must be {SELECTION_SCHEMA}, got {schema}"
    keys = set(doc)
    if keys != _TOP_KEYS:
        return (f"keys must be {sorted(_TOP_KEYS)}: missing {sorted(_TOP_KEYS - keys)}, "
                f"unknown {sorted(keys - _TOP_KEYS)}")
    return _settings_problem(doc) or _entries_problem(doc["entries"])


def _settings_problem(doc):
    """selection_problem()'s checks of version, connection, spread and vision."""
    if not _is_int(doc["version"]) or doc["version"] < 0:
        return f"version must be an integer >= 0, got {doc['version']!r}"
    if doc["spread"] not in SPREADS:
        return f"spread must be one of {list(SPREADS)}, got {doc['spread']!r}"
    if not _printable(doc["vision"]):
        return f"vision must be \"auto\", \"off\" or a model identifier, got {doc['vision']!r}"
    return _connection_problem(doc["connection"])


def _connection_problem(conn):
    """connection is {} or {"url": <a bare http(s)://host:port>}."""
    if not isinstance(conn, dict) or set(conn) - {"url"}:
        return f"connection must be {{}} or {{\"url\": ...}}, got {conn!r}"
    problem = url_problem(conn["url"]) if "url" in conn else ""
    return f"connection.url {problem}" if problem else ""


def _printable(value, limit=None):
    """A non-empty printable string, at most `limit` characters when given."""
    return (isinstance(value, str) and value != "" and value.isprintable()
            and (limit is None or len(value) <= limit))


def _entries_problem(entries):
    """entries: a list of at most MAX_ENGINES valid entries with unique names."""
    if not isinstance(entries, list):
        return f"entries must be a list, got {entries!r}"
    if len(entries) > MAX_ENGINES:
        return f"{len(entries)} entries; a selection holds at most {MAX_ENGINES}"
    for i, e in enumerate(entries):
        problem = _entry_problem(e)
        if problem:
            return f"entries[{i}]: {problem}"
    return _uniqueness_problem(entries)


def _uniqueness_problem(entries):
    """Names are unique across both entry kinds (FR-15); at most one entry autoloads."""
    names = [e["name"] for e in entries]
    dup = sorted({n for n in names if names.count(n) > 1})
    if dup:
        return f"entry names must be unique, got {dup} more than once"
    if sum(e["autoload"] for e in entries) > 1:
        return "at most one entry may have autoload"
    return ""


def _entry_problem(e):
    """One entry: a valid name, the keys of its kind, boolean flags, location, label."""
    if not isinstance(e, dict):
        return f"must be an object, got {e!r}"
    problem = name_problem(e.get("name"))
    if problem:
        return f"name {problem}"
    discovered = "model" in e
    unknown = set(e) - (_DISCOVERED_KEYS if discovered else _REF_KEYS)
    if unknown:
        return f"unknown key(s) {sorted(unknown)}"
    for key in ("enabled", "autoload"):
        if not isinstance(e.get(key), bool):
            return f"{key} must be true or false, got {e.get(key)!r}"
    return _display_problem(e) or (_discovered_problem(e) if discovered else "")


def _display_problem(e):
    """An entry's location (display, privacy and autoload only, never admission) and label."""
    location = e.get("location")
    if not isinstance(location, str) or not _LOCATION.fullmatch(location):
        return f"location must be \"local\", \"unknown\" or \"link:<device>\", got {location!r}"
    if "label" in e and not _printable(e["label"], LABEL_MAX):
        return f"label must be 1-{LABEL_MAX} printable characters, got {e['label']!r}"
    return ""


def _discovered_problem(e):
    """A discovered entry's own engine fields (Task 1.5: context_budget is required)."""
    if not isinstance(e["model"], str) or not e["model"].strip():
        return f"model must be a non-empty string, got {e['model']!r}"
    if "url" in e and url_problem(e["url"]):
        return f"url {url_problem(e['url'])}"
    for key in ("parallel", "context_budget"):
        if not _is_int(e.get(key)) or e[key] <= 0:     # JSON is typed: no "2", no 1.9
            return f"{key} must be a positive integer, got {e.get(key)!r}"
    try:
        _fast_keys(e, e["name"], "models.json")
    except ConfigError as exc:
        return str(exc)
    return ""


def url_problem(url):
    """Why `url` is not a bare http(s)://host:port (no userinfo, path, query or fragment;
    the form engine URLs use, the balancer appends /v1/...), "" when it is."""
    try:
        parts = urllib.parse.urlsplit(url) if isinstance(url, str) else None
        port = parts.port if parts else None
    except ValueError as exc:
        return f"is not a URL ({exc}): {url!r}"
    if (parts is None or parts.scheme not in ("http", "https") or not parts.hostname
            or port is None or "@" in parts.netloc or url != f"{parts.scheme}://{parts.netloc}"):
        return (f"must be a bare http(s)://host:port with no user, path, query or fragment, "
                f"got {url!r}")
    return ""


def _is_int(value):
    """A real JSON integer (bool is an int subclass in Python, and is not one)."""
    return isinstance(value, int) and not isinstance(value, bool)


def resolve_selection(stored, engines):
    """The resolved selection: `stored` with each entry carrying `engine`. A TOML reference
    takes a copy of its backends.toml engine (None when that engine is gone: shown as
    missing, never admitted, except that the fail-closed selection simply drops a missing
    `local`). A discovered entry builds its own; its url defaults to the connection URL,
    else the first TOML engine's. Pure: `engines` is load()'s list."""
    by = {e["name"]: e for e in engines}
    default_url = stored["connection"].get("url") or (engines[0]["url"] if engines else None)
    entries = []
    for e in stored["entries"]:
        if "model" in e:
            engine = _discovered_engine(e, default_url)
        else:
            engine = dict(by[e["name"]]) if e["name"] in by else None
        if engine is None and stored.get("fail_closed"):
            continue
        entries.append(dict(e, engine=engine))
    return dict(stored, connection=dict(stored["connection"]), entries=entries)


def _discovered_engine(e, default_url):
    """The load()-shaped engine dict of a discovered entry (already validated)."""
    suppresses, fast_keys = _fast_keys(e, e["name"], "models.json")
    out = {"name": e["name"], "url": str(e.get("url") or default_url or "").rstrip("/"),
           "model": e["model"],
           "context_budget": _positive_int(e["context_budget"], "context_budget", e["name"],
                                           "models.json"),
           "limit": _positive_int(e["parallel"], "parallel", e["name"], "models.json"),
           "suppresses_reasoning": suppresses, **fast_keys}
    if "label" in e:
        out["label"] = e["label"]
    return out


def migrate_mode(engines, mode):
    """Today's config + routing mode as a selection (FR-3; the migration table): the order,
    the enabled subset and the spread each legacy mode means. Used to prefill Settings and
    to define the `ordered` specs a first save produces; the daemon keeps today's
    mode-driven routing until then. An unknown or absent mode is local-first
    (routing_mode.read_mode's default). A config with any name other than local/remote
    takes TOML order (load()'s), local-first semantics, everything enabled. The spread is
    fill-first when every engine has parallel = 1 (with every limit at 1 the two spreads
    admit identically), else least-busy; `balanced` keeps round-robin. `autoload` goes to
    `local` only, location `local` to `local` and `unknown` to the others. Pure."""
    by = {e["name"]: e for e in engines}
    order, enabled, spread = _migration_plan(list(by), mode)
    if spread is None:
        spread = "fill-first" if all(e.get("limit", 1) == 1 for e in engines) else "least-busy"
    entries = [{"name": n, "enabled": n in enabled, "autoload": n == "local",
                "location": "local" if n == "local" else "unknown", "engine": dict(by[n])}
               for n in order]
    return {"schema": SELECTION_SCHEMA, "version": 0, "connection": {}, "spread": spread,
            "vision": "auto", "entries": entries}


def _migration_plan(names, mode):
    """(rank order, enabled names, spread or None for the limit rule) for `mode` over the
    configured `names`: the migration table for a local/remote config, else TOML order with
    everything enabled (local-first semantics)."""
    if not set(names) <= set(VALID_NAMES):
        return names, set(names), None
    legacy_order, enabled, spread = _MIGRATION.get(mode) or _MIGRATION[MIGRATION_DEFAULT_MODE]
    order = [n for n in legacy_order if n in names]
    return order, set(enabled or order), spread


def effective(path=None, mode=None):
    """The one resolver (Task 1.1): Effective(engines, selection, source, note).

    The source comes first, from selection_source(). Migrated: load(path) and
    migrate_mode() of `mode` (default: routing_mode.read_mode()); a backends.toml
    ConfigError propagates exactly as load()'s does today. Saved: models.json, read-only
    and validated; an unusable file (including a resolved one whose entries collide on
    (url, model)) is the fail-closed selection; TOML references resolve from load(path),
    whose ConfigError propagates too (each process keeps its own last good result). An
    explicit `path` to a config other than DEFAULT_PATH, with no IGORLM_MODELS_FILE, is
    the migrated view (models_path()).
    Never writes, never calls statefile.open_state."""
    if selection_source(path) == "saved":
        mpath = models_path(path)
        stored, note, raw = _read_stored(mpath)
        if stored is not None:
            return _saved(load(path), stored, note, mpath, raw)
        # Removed between the stat and the read (a reset): the migrated view.
    engines = load(path)
    note = None
    if mode is None:
        from igorlm import routing_mode          # lazy: routing_mode imports this module
        mode, note = routing_mode.read_mode()
    return Effective(engines, migrate_mode(engines, mode), "migrated", note or None)


def _saved(engines, stored, note, mpath, raw):
    """effective()'s saved branch over load()'s `engines`."""
    sel = resolve_selection(stored, engines)
    clash = identity_problem([e["engine"] for e in sel["entries"] if e["engine"]])
    if clash:
        stored, note = _fail_closed(mpath, raw, clash)
        sel = resolve_selection(stored, engines)
    missing = [e["name"] for e in sel["entries"] if e["engine"] is None]
    if missing:
        gone = (f"{mpath}: {missing} name engines backends.toml no longer declares; they "
                f"are shown as missing and not admitted")
        note = f"{note}; {gone}" if note else gone
    return Effective([dict(e["engine"]) for e in _live_entries(sel)], sel, "saved", note)


# ---- budgets -----------------------------------------------------------------------------
def effective_budget(configured, live):
    """Admission's budget for one engine (A1.6, FR-7): min(configured, live), or the
    configured budget when there is no live reading (not loaded, or not reported)."""
    return min(configured, int(live)) if live else configured


def work_kind(model_key):
    """"smart" for the smart key, "fast" for every other key — the mapping
    _resolve_policy's pol.get(model_key, pol["fast"]) applies (H2-10)."""
    return "smart" if model_key == "smart" else "fast"


def input_budget(selection, model_key, live_rows):
    """The per-call input budget in raw tokens — the ONE rule (FR-18; D1, D1a, D6). Pure.

    `selection` None is the migrated branch, today's expression: the smallest
    context_budget over `live_rows` (the balancer's /status `backends` rows) with
    limit > 0; None when there are none. `model_key` is ignored there.

    With a selection (the saved view; only the balancer evaluates this): the candidates are
    its enabled entries in rank order, for fast work (work_kind) only those that can
    suppress reasoning. A candidate is AVAILABLE when its row (same name and model) exists,
    is healthy, is not marked model_unavailable and has limit > 0; the answer is the first
    available candidate's min(configured, row) budget. No available candidate, or no rows
    at all: the first candidate's configured budget (D1's base). No candidate: None."""
    if selection is None:
        budgets = [r["context_budget"] for r in live_rows or () if r.get("limit", 0) > 0]
        return min(budgets) if budgets else None
    return _saved_budget(selection, work_kind(model_key) == "fast", live_rows)


def _saved_budget(selection, fast, live_rows):
    """input_budget()'s saved branch (Task 3.4 steps 1-5)."""
    candidates = [e["engine"] for e in _live_entries(selection)
                  if not fast or can_suppress(e["engine"])]
    if not candidates:
        return None
    rows = {(r.get("name"), r.get("model")): r for r in live_rows or ()}
    for engine in candidates:
        row = rows.get((engine["name"], engine["model"]))
        if row and _row_available(row):
            return effective_budget(engine["context_budget"], row["context_budget"])
    return candidates[0]["context_budget"]


def _row_available(row):
    """A /status row the balancer could admit to right now (Task 3.4 step 3); a row without
    `model_unavailable` (a stub, an older balancer) counts as unmarked."""
    return (bool(row.get("healthy")) and row.get("model_unavailable") is not True
            and row.get("limit", 0) > 0)


_TOML_HEADER = """\
# IgorLM engine configuration.
# See docs/backends.example.toml for a documented template.

"""

_TOML_ENGINE = """\
[engine.{name}]
url = {url!r}
model = {model!r}
context_budget = {context_budget}
parallel = {limit}
suppresses_reasoning = {suppresses_reasoning}

"""


# TOML's basic-string escape table; _toml_basic \u-escapes the other control characters.
_TOML_ESCAPES = {'"': '\\"', "\\": "\\\\", "\b": "\\b", "\t": "\\t", "\n": "\\n",
                 "\f": "\\f", "\r": "\\r"}


def _toml_basic(s):
    """`s` as a TOML BASIC string (double-quoted, with escapes), which tomllib reads back
    exactly. Not repr(): a Python repr in single quotes is a TOML LITERAL string, where
    backslash-n stays two characters, so a prefill's newlines would not survive. TOML
    forbids raw control characters (and DEL) in a basic string, so they are \\u-escaped;
    every other character, non-ASCII included, is written as itself."""
    out = []
    for ch in s:
        if ch in _TOML_ESCAPES:
            out.append(_TOML_ESCAPES[ch])
        elif ord(ch) < 0x20 or ord(ch) == 0x7F:
            out.append(f"\\u{ord(ch):04X}")
        else:
            out.append(ch)
    return '"' + "".join(out) + '"'


def render_toml(engines):
    """Hand-rolled TOML text for `engines` (tomllib reads only — no stdlib writer). The
    suppression keys and the label are written only for an engine that has them."""
    out = _TOML_HEADER
    for e in engines:
        block = _TOML_ENGINE.format(
            name=e["name"], url=e["url"], model=e["model"],
            context_budget=e["context_budget"], limit=e["limit"],
            suppresses_reasoning=("true" if e["suppresses_reasoning"] else "false"))
        if "suppression" in e:
            block = (block.rstrip("\n") + f"\nsuppression = {_toml_basic(e['suppression'])}\n"
                     f"suppression_prefill = {_toml_basic(e['suppression_prefill'])}\n\n")
        if "label" in e:
            block = block.rstrip("\n") + f"\nlabel = {_toml_basic(e['label'])}\n\n"
        out += block
    return out


# ---- the installer's first engine config (Task 5.3, D11 "Never guess"; D4 FR-12) ---------
LMSTUDIO_URL = "http://127.0.0.1:1234"
PROBE_TIMEOUT_S = 5
PROBE_ANSWERED = (
    "backends.probe_local: LM Studio answered at {url}, but /api/v0/models does not say which "
    "device runs each model (an LM Link peer's model can be listed beside this machine's), "
    "so the probe picks no model from it: IgorLM never guesses. Choose your models in "
    "Settings (igorlmctl settings, http://127.0.0.1:1236/settings) or with igorlmctl "
    "models, where discovery knows each model's location.")

# The B/D contract (bug_release_install_fresh_findings FR-12): install.sh step 5 maps these
# exit codes to its ok, todo and bad lines. Never change them without changing install.sh.
FIRST_CONFIG_ANSWERED = 0        # written; LM Studio answered with a JSON listing
FIRST_CONFIG_ERROR = 1           # nothing written
FIRST_CONFIG_UNREACHABLE = 3     # written; LM Studio did not answer (yet)
LOCAL_COPY_VALUES = ("yes", "no", "unknown")   # install.sh step 4's `lms ls` fact
_LOCAL_COPY_SAID = {"yes": "; {model} is on this machine",
                    "no": "; {model} is not on this machine yet",
                    "unknown": ""}
# An LM Studio model key as install.sh passes it: printable ASCII, no space, and none of
# the three characters TOML quoting would have to escape (", ', \).
_MODEL_KEY = re.compile(r"[!#-&(-\[\]-~]{1,256}")
# The largest --context accepted: above any model's context today, and it stops a typo in
# IGORLM_CHAT_CTX (extra zeros) from writing an absurd budget.
CONTEXT_MAX = 1 << 24
# LM Studio is on loopback: never route the probe through http_proxy / HTTP_PROXY (a proxy
# that cannot reach 127.0.0.1 would turn an answer into "did not answer"), as every other
# loopback call in IgorLM already does.
_NO_PROXY = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def lmstudio_answers(url):
    """True when `url`/api/v0/models answers with JSON (any JSON: the rows are never read,
    D11). Unreachable, not HTTP or not JSON is False. It ignores proxy settings, never
    raises, never runs `lms` (it runs outside the daemon's wake gate) and never spawns a
    process."""
    try:
        with _NO_PROXY.open(f"{url}/api/v0/models", timeout=PROBE_TIMEOUT_S) as resp:
            json.load(resp)
    except (OSError, ValueError, RecursionError, http.client.HTTPException):
        return False
    return True


def probe_local(url=LMSTUDIO_URL, out=None):
    """The old install.sh step 5 probe of LM Studio's /api/v0/models: always None (D11).

    The listing's rows carry no device field, so it can never show where a model runs. When
    LM Studio answers, the probe says so on `out` (default: stderr) and points at Settings;
    unreachable is a quiet None. first_config() replaces it in install.sh step 5 (FR-12); it
    stays for an installer that still calls it.
    """
    if lmstudio_answers(url):
        print(PROBE_ANSWERED.format(url=url), file=out if out is not None else sys.stderr)
    return None


def _shown(path):
    """`path` as the one output line shows it: as is, or escaped when it holds a control
    character (a newline would break "one line")."""
    return path if isinstance(path, str) and path.isprintable() else repr(path)


def _first_config_problem(path, chat_model, context, local_copy, url):
    """Why these first-config arguments cannot be written, "" when they can."""
    if not (isinstance(path, str) and path and path.isprintable()):
        return "PATH must be a non-empty path with no control characters"
    if not (isinstance(chat_model, str) and _MODEL_KEY.fullmatch(chat_model)):
        return (f"--chat-model must be an LM Studio model key (1 to 256 printable characters, "
                f"no space or quote or backslash), got {chat_model!r}")
    if (isinstance(context, bool) or not isinstance(context, int)
            or not 0 < context <= CONTEXT_MAX):
        return (f"--context must be a whole number of tokens from 1 to {CONTEXT_MAX}, "
                f"got {context!r}")
    if local_copy not in LOCAL_COPY_VALUES:
        return f"--local-copy must be one of {', '.join(LOCAL_COPY_VALUES)}, got {local_copy!r}"
    problem = url_problem(url)
    return f"--url {problem}" if problem else ""


def _check_reads_back(path, engine):
    """ConfigError unless `path` loads (load()) as exactly `engine`'s url, model and
    context: the written file must work as written."""
    loaded = load(path)
    got = [(e["name"], e["url"], e["model"], e["context_budget"]) for e in loaded]
    want = [(engine["name"], engine["url"], engine["model"], engine["context_budget"])]
    if got != want:
        raise ConfigError(f"the rendered config reads back as {got!r}, not {want!r}")


def _write_new(path, engine):
    """Write render_toml([engine]) to `path` atomically, only when `path` does not exist.

    The text goes to a temp file in the same directory, is checked by _check_reads_back,
    and is published with os.link, which refuses any existing name (a dangling symlink
    included, never followed), so a concurrent writer is never overwritten either. The temp
    name is always removed. The file keeps mkstemp's mode 0600 (it holds only this user's
    engine list, and widening it could defeat a strict umask). FileExistsError when `path`
    exists; OSError or ConfigError when it cannot be written.
    """
    if os.path.lexists(path):
        raise FileExistsError(f"{path} exists")
    folder = os.path.dirname(os.path.abspath(path))
    try:
        os.makedirs(folder, exist_ok=True)
    except FileExistsError:                 # a file where the folder should be
        raise NotADirectoryError(f"{folder} is not a directory") from None
    fd, tmp = hostfiles.create_temp(folder, prefix=".backends-", suffix=".toml.tmp")
    try:
        with os.fdopen(fd, "w") as f:
            f.write(render_toml([engine]))
            f.flush()
            os.fsync(f.fileno())
        _check_reads_back(tmp, engine)
        os.link(tmp, path)
    finally:
        os.unlink(tmp)


def first_config(path, chat_model, context, local_copy, url=LMSTUDIO_URL):
    """install.sh step 5 (FR-12): write the first backends.toml and say what was written.

    The file has one engine, [engine.local] at `url`, naming `chat_model` and `context` (the
    approved model and context, or IGORLM_CHAT_MODEL / IGORLM_CHAT_CTX), never a model
    read from LM Studio's listing, so an LM Link row never becomes an engine (DEC-5).
    `local_copy` is install.sh step 4's `lms ls` fact ("yes", "no" or "unknown"); it only
    changes the line. `path` is never overwritten.

    Returns (exit code, one line): FIRST_CONFIG_ANSWERED (0) when written and LM Studio
    answered, FIRST_CONFIG_UNREACHABLE (3) when written and it did not, FIRST_CONFIG_ERROR
    (1) when nothing was written. It never raises and never spawns a process.
    """
    shown = _shown(path)
    problem = _first_config_problem(path, chat_model, context, local_copy, url)
    if problem:
        return FIRST_CONFIG_ERROR, f"nothing written to {shown}: {problem}"
    engine = {"name": "local", "url": url, "model": chat_model, "context_budget": context,
              "limit": 1, "suppresses_reasoning": True}
    try:
        _write_new(path, engine)
    except FileExistsError:
        return (FIRST_CONFIG_ERROR,
                f"nothing written to {shown}: it already exists, and it is never overwritten")
    except (OSError, ConfigError) as exc:
        return FIRST_CONFIG_ERROR, f"nothing written to {shown}: {exc}"
    what = f"wrote {shown}: [engine.local] {url}, model {chat_model}, context {context}"
    if lmstudio_answers(url):
        said = _LOCAL_COPY_SAID[local_copy].format(model=chat_model)
        return FIRST_CONFIG_ANSWERED, f"{what}; LM Studio answered at {url}{said}"
    return (FIRST_CONFIG_UNREACHABLE,
            f"{what}; LM Studio did not answer at {url}, and IgorLM uses this file once "
            f"LM Studio runs")


class _OneLineParser(argparse.ArgumentParser):
    """argparse that reports a usage error as one line on stdout and exit 1 (the B/D
    contract has no exit 2). Built with add_help=False: a --help that exits 0 would read as
    "written"."""

    def error(self, message):
        print(f"nothing written: {_shown(message)}")
        sys.exit(FIRST_CONFIG_ERROR)


def main(argv=None):
    """`python3 -m igorlm.backends first-config PATH --chat-model M --context N
    --local-copy yes|no|unknown [--url URL]`: first_config()'s line on stdout, its exit
    code returned. Stdlib only, so the installer runs it on the system python3."""
    parser = _OneLineParser(prog="python3 -m igorlm.backends", add_help=False)
    commands = parser.add_subparsers(dest="command", required=True)
    first = commands.add_parser("first-config", add_help=False)
    first.add_argument("path")
    first.add_argument("--chat-model", required=True)
    first.add_argument("--context", required=True, type=int)
    first.add_argument("--local-copy", required=True, choices=LOCAL_COPY_VALUES)
    first.add_argument("--url", default=LMSTUDIO_URL)
    args = parser.parse_args(argv)
    code, line = first_config(args.path, args.chat_model, args.context, args.local_copy,
                              url=args.url)
    print(line)
    return code


if __name__ == "__main__":
    from igorlm.hostos import terminal as hostterminal
    hostterminal.utf8_streams()
    sys.exit(main())
