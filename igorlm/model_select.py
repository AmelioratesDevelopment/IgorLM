"""The Settings writer (feature_lmstudio_multi_engine Task 4.1): discovery, validation, the one
save path, and the `igorlmctl models` CLI. Stdlib only (NFR-2): the CLI runs on the system
python3, and the daemon's Settings API (settings_page.py) calls the same functions.

  discover()     what LM Studio offers: `lms ps --json` / `lms ls --json` through an INJECTED
                 runner (the daemon passes its gated server._lms; this module never spawns a
                 process) merged with /api/v0/models and /v1/models, cached 5 s. `lms` rows
                 describe THIS host, so they set a location only for a URL that passes
                 is_this_host() (lmstudio.this_host); every other row is "unknown".
  validate()     FR-15 / FR-16 at save time: the one site the API and the CLI share.
  save()         the only writer of models.json: CAS on `version` under statefile.state_lock
                 (Busy when the lock is not held, Stale on a mismatch), an atomic write, then
                 _commit(). The only place an unusable file is repaired (H2-5).
  reset()        moves models.json to its .bak (the migrated view again), then _commit().
  _commit()      posts the balancer's /admin/reload after the lock is released and reads the
                 acknowledgement (D5): a save is reported applied only once the balancer runs
                 it. balancer_base() is the one address every caller reloads (round 3 F3).
  main()         `python3 -m igorlm.model_select ...`; discovery comes from the daemon's
                 GET /settings/api/state, so the CLI never runs `lms` (FR-13).
"""
import collections
import contextlib
import copy
import http.client
import json
import os
import re
import socket
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

if __package__ in (None, ""):          # run as a file: make `igorlm` importable
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from igorlm import backends  # noqa: E402
from igorlm import catalog  # noqa: E402
from igorlm import lmstudio as _lmstudio  # noqa: E402
from igorlm import statefile  # noqa: E402
from igorlm.hostos import files as hostfiles  # noqa: E402
from igorlm.hostos import net as hostnet  # noqa: E402

DISCOVERY_TTL_S = 5.0                  # NFR-6: discovery is cached this long
HTTP_TIMEOUT_S = 3.0                   # one LM Studio listing / the connection test
STATUS_TIMEOUT_S = 3.0                 # the compatibility pre-check's GET /status
HEALTH_TIMEOUT_S = 1.0                 # the state API's live health (display only)
RELOAD_TIMEOUT_S = 15.0                # the balancer's acknowledgement (it probes new engines)
DAEMON_TIMEOUT_S = 5.0                 # the CLI's GET /settings/api/state
LOCK_TIMEOUT_S = statefile.LOCK_TIMEOUT_S
LISTING_MAX_BYTES = 8 * 1024 * 1024    # one JSON answer (LM Studio, the balancer, the daemon)
DEFAULT_BALANCER_PORT = 1235
DEFAULT_DAEMON_PORT = 1236
DEFAULT_LMSTUDIO = "http://127.0.0.1:1234/v1"   # server.LMSTUDIO's default (IGORLM_LMSTUDIO)
MODELS_FILE_MODE = 0o600
SLUG_MAX = 48
PRIVACY_WARNING = "file contents of calls routed here leave this machine"
QWEN3_PREFILL = "<think>\n\n</think>\n\n"       # Qwen3's empty think block (backends docstring)
BADGES = {"local": "this machine", "unknown": "unknown"}     # "link:<device>" -> LM Link peer
STOPPED_NOTE = ("{what}; igorlm-balancer is not running, so the balancer loads it when it "
                "starts")
OLDER_BALANCER = ("the running balancer is older than this IgorLM; restart "
                  "igorlm-balancer (`systemctl --user restart igorlm-balancer`)")
_FAST_KEYS = ("suppresses_reasoning", "suppression", "suppression_prefill")
_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))   # never via a proxy


class SelectError(Exception):
    """A save or reset that wrote nothing. The message names the fix."""


class Busy(SelectError):
    """state_lock was not held (another writer for LOCK_TIMEOUT_S, or no writable directory):
    statefile says the caller must not save. The API answers 503, the CLI exits non-zero."""


class Stale(SelectError):
    """The file's version is not the one the caller read: someone saved in between (EC-14)."""

    def __init__(self, current_version):
        self.current_version = current_version
        super().__init__(f"the model list changed since it was read (it is now version "
                         f"{current_version!r}); reload it and try again")


class Refused(SelectError):
    """The compatibility pre-check (round 3 F2): a reachable balancer too old to reload."""


class Outcome(collections.namedtuple("Outcome", "status version message")):
    """What a save or reset achieved. `status`: "applied" (the balancer acknowledged it),
    "pending" (written; the balancer is stopped and loads it when it starts, D9(b)) or
    "not-applied" (written; the running balancer does not run it yet, `message` says why)."""
    __slots__ = ()

    @property
    def ok(self):
        return self.status != "not-applied"


Validation = collections.namedtuple("Validation", "doc errors warnings")


# ---- addresses ------------------------------------------------------------------------------
def _port(var, default):
    raw = os.environ.get(var, "")
    return int(raw) if raw.isdigit() else default


def balancer_base():
    """The balancer every writer reloads (round 3 F3/F11): IGORLM_BALANCER without its /v1
    suffix (the URL the daemon routes through, stripped as server._fetch_status strips it),
    else http://127.0.0.1:<IGORLM_BALANCER_PORT or 1235>."""
    explicit = os.environ.get("IGORLM_BALANCER")
    if explicit:
        return explicit.rsplit("/v1", 1)[0].rstrip("/")
    return f"http://127.0.0.1:{_port('IGORLM_BALANCER_PORT', DEFAULT_BALANCER_PORT)}"


def daemon_base():
    """The daemon: http://127.0.0.1:<IGORLM_DAEMON_PORT or 1236> (the gates' variable)."""
    return f"http://127.0.0.1:{_port('IGORLM_DAEMON_PORT', DEFAULT_DAEMON_PORT)}"


# The dashboard page's panels, in order (feature_dashboard U-2: Home, Performance, then the four
# Settings tabs): the URL hashes (/settings#home) and the panels `igorlmctl settings` and
# `dashboard` accept. settings_page.PANELS shows them in this order, less its AWAITING_FRAGMENTS
# until the dashboard's page phase ships those fragments (test_settings_tabs T-28).
# Listed here because this stdlib CLI cannot import the starlette page module.
SETTINGS_PANELS = ("home", "performance", "models", "catalog", "lmstudio", "about")
# The TUI's tabs (settings_client.PANELS), a subset of the page's: Home and Performance are on
# the dashboard only until the TUI gets them in their own plan (feature_dashboard U-7).
TUI_PANELS = ("models", "catalog", "lmstudio", "about")


def settings_url(panel=None):
    """The Settings page's URL on the daemon, deep-linked to `panel` (/settings#<panel>, FR-13).

    Raises:
        SelectError: `panel` is not one of SETTINGS_PANELS.
    """
    if panel is None:
        return daemon_base() + "/settings"
    if panel not in SETTINGS_PANELS:
        raise SelectError(f"no Settings panel {panel!r}: one of {', '.join(SETTINGS_PANELS)}")
    return f"{daemon_base()}/settings#{panel}"


def is_this_host(url, lmstudio=None):
    """True when `url` names this machine's LM Studio: lmstudio.this_host, the ONE predicate
    (feature_shared_lmstudio_keeper FR-K1): a loopback host, or the host of `lmstudio`
    (default: an explicitly set IGORLM_LMSTUDIO). Only then may `lms` rows, which describe
    this host, set an entry's location. H2-13's implicit "[engine.local].url is this host"
    rule was dropped (OD-K5): a docker-bridge URL is this host only through IGORLM_LMSTUDIO,
    or the loopback shim in front of it."""
    return _lmstudio.this_host(url, lmstudio)


def _lmstudio_base():
    return os.environ.get("IGORLM_LMSTUDIO", DEFAULT_LMSTUDIO).rsplit("/v1", 1)[0].rstrip("/")


# ---- discovery ------------------------------------------------------------------------------
def slugify(identifier):
    """A valid, unreserved entry name from an LM Studio identifier (FR-1, H2-14)."""
    s = re.sub(r"[^a-z0-9_-]+", "-", str(identifier).lower()).strip("-_")
    s = re.sub(r"-{2,}", "-", s)[:SLUG_MAX].strip("-_") or "model"
    if backends.name_problem(s):
        s = ("m-" + s)[:SLUG_MAX].strip("-_")
    return s


def _unique(base, taken):
    """`base`, or `base-<n>` for the first n >= 2 not in `taken` (collisions resolved at
    discovery, never at save, H2-14)."""
    if base not in taken:
        return base
    n = 2
    while f"{base[:SLUG_MAX - 4]}-{n}" in taken:
        n += 1
    return f"{base[:SLUG_MAX - 4]}-{n}"


def unique_name(identifier, taken):
    """The slug of `identifier`, made unique against the names in `taken` (H2-14): the name
    a new entry for it gets (the catalog's Add to my list)."""
    return _unique(slugify(identifier), taken)


def _location(device):
    return f"link:{device}" if device else "local"


def _pos_int(value):
    return value if isinstance(value, int) and not isinstance(value, bool) and value > 0 else None


def _is_llm(row):
    return isinstance(row, dict) and row.get("type", "llm") in ("llm", "vlm")


def _row(model, url, **facts):
    base = {"name": None, "model": model, "model_key": None, "url": url, "location": "unknown",
            "vision": None, "context_length": None, "parallel": None, "status": None,
            "loaded": None}
    base.update(facts)
    return base


def _lms_merge(rows, url, ps, ls):
    """`lms ps` instances and `lms ls` downloads of THIS host: (rows by model, devices)."""
    devices = {}
    for r in ps or ():
        if not _is_llm(r) or not isinstance(r.get("identifier"), str):
            continue
        key, dev = r.get("modelKey"), r.get("deviceIdentifier")
        devices.setdefault(key, set()).add(dev or "local")
        rows[r["identifier"]] = _row(
            r["identifier"], url, model_key=key, location=_location(dev),
            vision=bool(r.get("vision")), context_length=_pos_int(r.get("contextLength")),
            parallel=_pos_int(r.get("parallel")), status=r.get("status"), loaded=True)
    vision = {}
    for r in ls or ():
        if not _is_llm(r) or not isinstance(r.get("modelKey"), str):
            continue
        devices.setdefault(r["modelKey"], set()).add(r.get("deviceIdentifier") or "local")
        vision[r["modelKey"]] = vision.get(r["modelKey"]) or bool(r.get("vision"))
    for key, seen in vision.items():
        if key in rows:
            continue
        devs = devices[key]
        where = _location(None if devs == {"local"} else next(iter(devs))) \
            if len(devs) == 1 else "unknown"
        rows[key] = _row(key, url, model_key=key, location=where, vision=seen, loaded=False)
    return devices


def _http_merge(rows, url, api, v1):
    """/api/v0/models rows (keyed by model key) and /v1/models ids: context and vision for
    known rows, and "unknown"-location rows for the rest."""
    for r in api or ():
        if not isinstance(r, dict) or not isinstance(r.get("id"), str) \
                or str(r.get("type", "llm")).startswith("embedding"):
            continue
        loaded = r.get("state") == "loaded"
        known = rows.get(r["id"])
        if known is None:
            rows[r["id"]] = known = _row(r["id"], url, loaded=loaded)
        if known["context_length"] is None and loaded:
            known["context_length"] = _pos_int(r.get("loaded_context_length"))
        if r.get("type") == "vlm":
            known["vision"] = True
    for ident in v1 or ():
        if isinstance(ident, str) and ident not in rows and "embed" not in ident:
            rows[ident] = _row(ident, url)


def _named(result, taken=()):
    """A copy of `result` whose rows carry unique, valid names that avoid `taken`."""
    out = copy.deepcopy(result)
    used = set(taken)
    for row in out["rows"]:
        row["name"] = _unique(slugify(row["model"]), used)
        used.add(row["name"])
    return out


Listings = collections.namedtuple("Listings", "ps ls api v1", defaults=(None, None, None, None))
Listings.__doc__ = ("LM Studio's listings as read (None: not read): `ps`/`ls` the rows of `lms "
                    "ps/ls --json`, `api` /api/v0/models rows, `v1` /v1/models ids.")


def merge_discovery(url, this_host, listings, taken=()):
    """Discovery from listings already read (pure). The `lms` rows are used only when
    `this_host` (H2-13). Rows are never enabled (FR-16). `devices` maps a model key to the
    devices that hold it, as proven by `lms`; `model_keys` lists every key seen (the bare-key
    rule, FR-15)."""
    ps, ls, api, v1 = listings
    rows, devices = {}, {}
    lms = bool(this_host) and (ps is not None or ls is not None)
    if lms:
        devices = _lms_merge(rows, url, ps, ls)
    _http_merge(rows, url, api, v1)
    keys = set(devices) | {r["id"] for r in api or () if isinstance(r, dict)
                           and isinstance(r.get("id"), str)}
    result = {"url": url, "this_host": bool(this_host), "lms": lms,
              "http": api is not None or v1 is not None, "rows": list(rows.values()),
              "devices": {k: sorted(v) for k, v in devices.items() if isinstance(k, str)},
              "model_keys": sorted(k for k in keys if isinstance(k, str)), "errors": []}
    return _named(result, taken)


def _refuse_if_down(url):
    """Raise the URLError of a refused connection when `url` is a loopback port that accepts
    none (hostnet.loopback_down, the host layer's one answer to "is this local service
    down"). Any other address is left to the request."""
    if hostnet.loopback_down(url):
        raise urllib.error.URLError(hostnet.refusal())


def get_json(url, timeout=HTTP_TIMEOUT_S):
    """GET `url` as JSON, never via a proxy and at most LISTING_MAX_BYTES (the catalog panel's
    /api/v1/models read). Raises OSError or ValueError on any failure, as _get_json does."""
    return _get_json(url, timeout)


def _get_json(url, timeout=HTTP_TIMEOUT_S):
    """GET `url` as JSON, at most LISTING_MAX_BYTES. Every failure is an OSError or a
    ValueError: a service that does not speak HTTP (http.client.HTTPException, which urllib
    does not wrap) is an error answer, never a crash. A loopback port nothing listens on is
    refused at once (_refuse_if_down), not after the two seconds Windows takes over it."""
    _refuse_if_down(url)
    try:
        with _OPENER.open(urllib.request.Request(url), timeout=timeout) as r:
            raw = r.read(LISTING_MAX_BYTES + 1)
    except http.client.HTTPException as exc:
        raise OSError(f"not an HTTP answer ({type(exc).__name__}: {exc})") from exc
    if len(raw) > LISTING_MAX_BYTES:
        raise ValueError(f"the answer is over {LISTING_MAX_BYTES} bytes")
    return json.loads(raw)


def _lms_rows(runner, cmd, errors):
    """`lms <cmd> --json` through the injected runner; None (and an error) when it did not
    run (the daemon's closed gate answers LMS_GATE_RC) or did not print a JSON list."""
    rc, out = runner(cmd, "--json")
    if rc != 0:
        errors.append(f"lms {cmd}: {str(out).strip()[:200]}")
        return None
    try:
        rows = json.loads(out[out.index("["):out.rindex("]") + 1])
    except ValueError:
        errors.append(f"lms {cmd}: no JSON list in its output")
        return None
    return rows if isinstance(rows, list) else None


def lms_rows(runner, cmd):
    """`lms <cmd> --json` rows through the injected runner, None when it did not run or
    printed no JSON list (a fresh read: the catalog's Load now route)."""
    return _lms_rows(runner, cmd, [])


def _http_listing(http, url, key, errors):
    try:
        data = http(url)
    except (OSError, ValueError) as exc:
        errors.append(f"{url}: {exc}")
        return None
    rows = data.get(key) if isinstance(data, dict) else None
    return rows if isinstance(rows, list) else None


_cache = {}
_cache_lock = threading.Lock()
_flights = {}                          # url -> the lock one discovery of that URL runs under


def _cached(url):
    with _cache_lock:
        hit = _cache.get(url)
    return hit[1] if hit and hit[0] > time.monotonic() else None


def discover(url, runner, http=None, taken=()):
    """What the LM Studio at `url` offers (Task 4.1), cached DISCOVERY_TTL_S per URL and
    single-flight: concurrent misses wait for one run, so a burst of state reads runs `lms`
    once. `runner` is called as runner("ps", "--json") -> (rc, output): the daemon's gated
    server._lms."""
    hit = _cached(url)
    if hit is None:
        with _cache_lock:
            flight = _flights.setdefault(url, threading.Lock())
        with flight:
            hit = _cached(url)
            if hit is None:
                hit = _discover_now(url, runner, http)
                seed_discovery(url, hit)
    return _named(hit, taken)


def _discover_now(url, runner, http):
    """discover()'s uncached run."""
    this_host = is_this_host(url)
    errors = []
    ps = ls = None
    if this_host:
        ps, ls = _lms_rows(runner, "ps", errors), _lms_rows(runner, "ls", errors)
    get = http or _get_json
    api = _http_listing(get, url + "/api/v0/models", "data", errors)
    v1 = _http_listing(get, url + "/v1/models", "data", errors)
    v1 = [r.get("id") for r in v1 if isinstance(r, dict)] if v1 is not None else None
    result = merge_discovery(url, this_host, Listings(ps, ls, api, v1))
    result["errors"] = errors
    # The RAW `lms ps --json` rows of this same read (None: not read or failed), for the
    # catalog's residency reader (catalog.instance_view) and FR-17's predicate, which never
    # take the merged rows above (feature_lmstudio_model_catalog, identity centralization).
    result["lms_ps"] = ps
    return result


def seed_discovery(url, result, ttl=None):
    """Put `result` in the discovery cache for `url` (the public setter: T-23 pre-seeds it)."""
    with _cache_lock:
        _cache[url] = (time.monotonic() + (DISCOVERY_TTL_S if ttl is None else ttl),
                       copy.deepcopy(result))


def clear_discovery():
    """Empty the discovery cache (the next discover() lists again)."""
    with _cache_lock:
        _cache.clear()


# ---- the current selection ---------------------------------------------------------------
def models_path():
    """models.json's path, or SelectError when the file is turned off (IGORLM_BACKENDS set
    with no IGORLM_MODELS_FILE: a test config never meets, or writes, a real selection)."""
    path = backends.models_path()
    if not path:
        raise SelectError("the model list is off: IGORLM_BACKENDS is set without "
                          "IGORLM_MODELS_FILE")
    return path


def _bare(sel):
    """A selection as the page and the CLI edit it: no version, no resolved `engine`."""
    return {"connection": dict(sel.get("connection") or {}), "spread": sel.get("spread"),
            "vision": sel.get("vision"),
            "entries": [{k: v for k, v in e.items() if k != "engine"}
                        for e in sel.get("entries", [])]}


def current_version(path):
    """The CAS version of the file at `path`: 0 when absent, "corrupt:<sha256>" when unusable
    (the token the state API serves, H2-5), else its `version`."""
    stored, _note = backends.stored_selection(path)
    return 0 if stored is None else stored["version"]


def editable(path=None):
    """(selection, version, source, note): the saved selection, or the migrated prefill (version
    0) that a first save turns into models.json. A broken backends.toml in the migrated view
    gives an empty list and the error as the note."""
    mpath = path or backends.models_path()
    stored, note = backends.stored_selection(mpath) if mpath else (None, None)
    if stored is not None:
        return _bare(stored), stored["version"], "saved", note
    try:
        eff = backends.effective()
    except backends.ConfigError as exc:
        return {"connection": {}, "spread": "fill-first", "vision": "auto",
                "entries": []}, 0, "migrated", str(exc)
    return _bare(eff.selection), 0, "migrated", eff.note


def engines_or_note():
    """(backends.toml's engines, None) or ([], the ConfigError's text)."""
    try:
        return backends.load(), None
    except backends.ConfigError as exc:
        return [], str(exc)


def enabled_engines_or_note():
    """(backends.effective()'s enabled engines, in rank order, None) or ([], the
    ConfigError's text): the engines the setup checklist asks (FR-S11)."""
    try:
        return backends.effective().enabled_engines, None
    except backends.ConfigError as exc:
        return [], str(exc)


def discovery_url(doc, engines):
    """Where discovery lists models: the connection URL, else the first TOML engine's URL (a
    discovered entry's default url, backends.resolve_selection), else LMSTUDIO's."""
    return ((doc.get("connection") or {}).get("url")
            or (engines[0]["url"] if engines else None) or _lmstudio_base())


# ---- validation (FR-15, FR-16) ------------------------------------------------------------
class _Context:
    """What validate() and build_state() compare against: discovery rows, the stored (or
    migrated) selection and backends.toml's engines, and (feature_lmstudio_model_catalog
    Tasks 3.5, 3.6) the daemon's catalog port: `counts_as_local(identifier) -> (bool, why)`,
    FR-17's predicate, and `pins(identifier) -> the catalog entry's load pins or None`. Without
    a port (the CLI, tests, pre-catalog paths) everything behaves as before."""

    def __init__(self, discovered, stored, engines, catalog_port=None):
        self.catalog = catalog_port
        disc = discovered or {}
        self.rows = [r for r in disc.get("rows") or () if isinstance(r, dict)]
        self.lms = bool(disc.get("lms"))
        self.known = discovered is not None and bool(disc.get("lms") or disc.get("http"))
        self.devices = disc.get("devices") or {}
        self.model_keys = set(disc.get("model_keys") or ())
        self.engines = list(engines or ())
        self.by_engine = {e["name"]: e for e in self.engines}
        stored_entries = [e for e in (stored or {}).get("entries", []) if isinstance(e, dict)]
        self.stored = stored or {}
        self.by_name = {e.get("name"): e for e in stored_entries}
        self.by_identity = {(e.get("url"), e.get("model")): e for e in stored_entries
                            if "model" in e}
        conn = (stored or {}).get("connection") or {}
        self.default_url = conn.get("url") or (self.engines[0]["url"] if self.engines else None)

    def here(self, url):
        return is_this_host(url)

    def row_for(self, model, url):
        """The discovery row of the instance (model, url): same model, and the same URL or
        two URLs that both name this host."""
        for r in self.rows:
            if r.get("model") == model and (r.get("url") == url
                                            or (self.here(r.get("url")) and self.here(url))):
                return r
        return None

    def identity(self, e):
        """(url, model) of an entry: its own for a discovered entry, its engine's for a
        TOML reference (None, None when backends.toml does not declare it)."""
        if "model" in e:
            return e.get("url"), e.get("model")
        eng = self.by_engine.get(e.get("name")) or {}
        return eng.get("url"), eng.get("model")

    def prior(self, e):
        """The stored entry this one continues (same instance), or None for a new one."""
        if "model" not in e:
            old = self.by_name.get(e.get("name"))
            return old if old is not None and "model" not in old else None
        return self.by_identity.get((e.get("url"), e.get("model")))

    def location(self, e, prior):
        """Discovery's known location (it always wins, a peer's `link:<device>` included),
        else FR-17's catalog predicate (a verified, not-yet-loaded catalog identifier of this
        host counts as "local"; its ONE call site), else the stored one (H2-15), else
        "unknown"; "local" only for a URL that is this host (H2-13)."""
        url, model = self.identity(e)
        row = self.row_for(model, url) if model else None
        if row and row.get("location") not in (None, "unknown"):
            where = row["location"]
        elif model and self.catalog is not None and self.catalog.counts_as_local(model)[0]:
            where = "local"
        else:
            where = (prior or {}).get("location") or "unknown"
        return "unknown" if where == "local" and not self.here(url) else where

    def pins(self, model):
        """The catalog entry's load pins for `model` when it is a catalog identifier of this
        host (the daemon's port), else None."""
        return self.catalog.pins(model) if self.catalog is not None and model else None


def engine_locations(discovered, doc, engines, catalog_port=None) -> dict[str, str]:
    """{entry name: location} for every ENABLED entry of the selection `doc`: _Context's one
    location rule, exactly what the Settings badge shows for that entry (discovery's row
    first, a peer's `link:<device>` included; then the catalog port; then the stored
    location; else "unknown"). The setup checklist's engine rows carry it, so S9 knows which
    engines IgorLM reaches over LM Link (bug_setup_runtime_and_link_rules, FR-4).

    Args:
        discovered: discover()'s result, or None when discovery was not read.
        doc: the selection as editable() returns it (stored, or the migrated view).
        engines: backends.toml's engines (engines_or_note()).
        catalog_port: the daemon's catalog port (catalog_panel.Panel.location_rule), or None.
    """
    ctx = _Context(discovered, doc, engines, catalog_port)
    return {e["name"]: ctx.location(e, e) for e in doc.get("entries") or ()
            if isinstance(e, dict) and e.get("enabled")}


def default_fast_method(model_key, location):
    """FR-15's default fast method for a new entry (T-27): reasoning-effort on this machine; off
    it (LM Link drops reasoning_effort) the assistant prefill for a Qwen3-family model key,
    else None (smart work only). The one rule validate() stores and the page previews."""
    if location == "local":
        return "reasoning-effort"
    return backends.PREFILL if str(model_key).lower().startswith("qwen3") else None


def _fast_default(n, row, warnings):
    """Store default_fast_method() for a NEW entry not on this machine; warn when it is
    smart-only."""
    key = str((row or {}).get("model_key") or n["model"])
    if default_fast_method(key, n["location"]) == backends.PREFILL:
        n.update(suppresses_reasoning=False, suppression=backends.PREFILL,
                 suppression_prefill=QWEN3_PREFILL)
        return
    n["suppresses_reasoning"] = False
    warnings.append(f"{n['name']}: smart work only — LM Link drops reasoning_effort and "
                    f"{key} has no known empty-think prefill, so fast calls never go here")


def _normalize_discovered(n, ctx, prior, errors):
    """A discovered entry's budget and parallel (from discovery, else the stored entry); its
    discovery row, or None."""
    row = ctx.row_for(n.get("model"), n["url"])
    if n.get("context_budget") in (None, ""):
        n.pop("context_budget", None)
        budget = (row or {}).get("context_length") or (prior or {}).get("context_budget")
        if budget:
            n["context_budget"] = budget
        else:
            errors.append(f"{n.get('name')}: LM Studio reports no context length for "
                          f"{n.get('model')!r} (it is not loaded); enter a context budget")
    if n.get("parallel") in (None, ""):
        n["parallel"] = (row or {}).get("parallel") or (prior or {}).get("parallel") or 1
    return row


def _normalize(e, ctx, errors, warnings):
    """One submitted entry as it will be stored. Its location is decided here and never
    taken from the submission: the page cannot claim "local" for an LM Link model."""
    n = dict(e)
    if not isinstance(n.get("name"), str):
        return n
    row = None
    if "model" in n:
        n["url"] = str(n.get("url") or ctx.default_url or "").rstrip("/") or None
    prior = ctx.prior(n)
    if "model" in n:
        row = _normalize_discovered(n, ctx, prior, errors)
    n["location"] = ctx.location(n, prior)
    if "model" in n and prior is None and not any(k in e for k in _FAST_KEYS) \
            and n["location"] != "local":
        _fast_default(n, row, warnings)
    return n


def _engines_problems(doc, ctx, errors):
    """Missing TOML engines, nothing enabled, no fast-capable entry, a duplicate instance."""
    resolved = backends.resolve_selection(dict(doc, version=0), ctx.engines)["entries"]
    for e in resolved:
        if e["engine"] is None and e["enabled"]:
            errors.append(f"{e['name']}: backends.toml declares no [engine.{e['name']}]; "
                          f"disable it or add the engine")
    live = [e["engine"] for e in resolved if e["enabled"] and e["engine"]]
    if not live:
        errors.append("at least one model must be enabled")
    elif not any(backends.can_suppress(e) for e in live):
        errors.append("no enabled model can serve fast work: each one ignores reasoning_effort "
                      "and declares no suppression method — enable one that can (a model on "
                      "this machine, or a Qwen3-family LM Link model with the assistant prefill)")
    clash = backends.identity_problem([e["engine"] for e in resolved if e["engine"]])
    if clash:
        errors.append(clash)


def _entry_rules(e, ctx, errors, warnings):
    """Autoload (FR-15, H2-15), immutable names, the bare-key rule and the privacy warning."""
    name, prior = e["name"], ctx.prior(e)
    newly_flagged = e["autoload"] and not (prior or {}).get("autoload")
    newly_enabled = e["enabled"] and not (prior or {}).get("enabled")
    where = _badge(e["location"])
    if newly_flagged and not e["enabled"]:
        errors.append(f"{name}: autoload on a disabled entry — enable it or clear autoload")
    elif e["autoload"] and (newly_flagged or newly_enabled) and e["location"] != "local":
        errors.append(f"{name}: autoload is only for a model on this machine; this one is on "
                      f"{where} (an unknown location counts as LM Link)")
    if newly_enabled and e["location"] != "local":
        warnings.append(f"{name}: {PRIVACY_WARNING} (location: {where})")
    _name_rules(e, ctx, prior, errors)
    if "model" in e and prior is None:
        _bare_key_rule(e, ctx, errors)
    _catalog_pin_rule(e, ctx, errors, warnings)


def _catalog_pin_rule(e, ctx, errors, warnings):
    """Task 3.5: a catalog identifier is loaded at its pins (the healer's _load_spec), so its
    parallel must equal the pin and its budget may not exceed the pinned context; a lower
    budget is saved with a warning (it frees no VRAM). One contract with the healer."""
    pins = ctx.pins(e.get("model")) if "model" in e else None
    if not pins:
        return
    name, ctx_pin, par_pin = e["name"], pins.get("context_length"), pins.get("parallel")
    if par_pin is not None and e.get("parallel") != par_pin:
        errors.append(f"{name}: parallel {e.get('parallel')} does not match the catalog pin "
                      f"{par_pin}: the catalog loads {e['model']} with parallel {par_pin}")
    budget = e.get("context_budget")
    if isinstance(budget, int) and ctx_pin and budget > ctx_pin:
        errors.append(f"{name}: context budget {budget} is over the catalog pin {ctx_pin}: "
                      f"{e['model']} is loaded at {ctx_pin}")
    elif isinstance(budget, int) and ctx_pin and budget < ctx_pin:
        warnings.append(f"{name}: the model stays loaded at {ctx_pin}; a lower budget frees "
                        f"no VRAM")


def _name_rules(e, ctx, prior, errors):
    """Names are immutable once saved: an instance keeps its name, a name keeps its instance."""
    name, old = e["name"], ctx.by_name.get(e["name"])
    if "model" in e:
        same = ctx.by_identity.get((e.get("url"), e.get("model")))
        if same is not None and same.get("name") != name:
            errors.append(f"{name}: this model was saved as {same.get('name')!r}; names are "
                          f"immutable once saved")
            return
    if old is None:
        return
    if ("model" in old) != ("model" in e) or old.get("model") != e.get("model"):
        errors.append(f"{name}: that name is saved for another model; names are immutable "
                      f"once saved — pick another name")


def _bare_key_rule(e, ctx, errors):
    """A NEW discovered identifier equal to a bare model key must be proven to live on exactly
    one device (the rule: the device-unique instance id, never the bare key)."""
    model = e["model"]
    if model not in ctx.model_keys:
        return
    devs = ctx.devices.get(model) if ctx.lms else None
    if devs and len(devs) == 1:
        return
    count = f"{len(devs)} devices" if devs else "an unknown number of devices"
    errors.append(f"{e['name']}: {model!r} is a bare model key, offered on {count}; pick the "
                  f"device-unique instance identifier instead")


def _vision_rule(doc, ctx, errors):
    """FR-10: an explicit vision identifier must be a vision model in LM Studio's listing."""
    v = doc["vision"]
    if v in ("auto", "off") or v == ctx.stored.get("vision"):
        return
    if not ctx.known:
        errors.append(f"vision: checking {v!r} needs LM Studio's listing, which is unavailable "
                      f"(is the daemon running?); choose auto or off")
    elif not any(r.get("model") == v and r.get("vision") for r in ctx.rows):
        errors.append(f"vision: {v!r} is not a vision model in LM Studio's listing")


def _connection(conn):
    if not isinstance(conn, dict):
        return conn
    out = dict(conn)
    if isinstance(out.get("url"), str):
        out["url"] = out["url"].strip().rstrip("/")
    return out


def _shape_error(selection):
    """Why `selection` cannot even be normalized (not an object of entry objects, or over
    MAX_ENGINES entries, NFR-6), "" when it can."""
    entries = selection.get("entries") if isinstance(selection, dict) else None
    if not isinstance(entries, list) or not all(isinstance(e, dict) for e in entries):
        return "the selection must be an object whose entries are objects"
    if len(entries) > backends.MAX_ENGINES:
        return f"{len(entries)} entries; a selection holds at most {backends.MAX_ENGINES}"
    return ""


def validate(selection, discovered, stored, engines, catalog=None):
    """FR-15 / FR-16 for a submitted selection (one site: the API and the CLI). `discovered`:
    a discover() result or None (daemon or llmster down); `stored`: the saved selection, or
    the migrated prefill on a first save; `engines`: backends.toml's; `catalog`: the daemon's
    catalog port (_Context), None outside the daemon. Returns Validation(doc, errors,
    warnings): `doc` the selection as save() should store it (locations decided, budgets and
    new LM Link fast methods filled), None when there are errors."""
    shape = _shape_error(selection)
    if shape:
        return Validation(None, [shape], [])
    ctx, errors, warnings = _Context(discovered, stored, engines, catalog), [], []
    doc = {"schema": backends.SELECTION_SCHEMA,
           "connection": _connection(selection.get("connection", {})),
           "spread": selection.get("spread"), "vision": selection.get("vision"),
           "entries": [_normalize(e, ctx, errors, warnings) for e in selection["entries"]]}
    problem = "" if errors else backends.selection_problem(dict(doc, version=0))
    if errors or problem:
        return Validation(None, errors + ([problem] if problem else []), warnings)
    _engines_problems(doc, ctx, errors)
    for e in doc["entries"]:
        _entry_rules(e, ctx, errors, warnings)
    _vision_rule(doc, ctx, errors)
    return Validation(None if errors else doc, errors, warnings)


# ---- save, reset, _commit ------------------------------------------------------------------
def same_version(a, b):
    """CAS equality with JSON's types: an int (never a bool) or a "corrupt:" string."""
    if isinstance(a, bool) or isinstance(b, bool):
        return False
    return type(a) is type(b) and a == b


def _bak_version(path):
    """The version in <path>.bak (the previous save, or the file a reset moved away), else 0.
    Read for numbering only, never for routing (H2-5)."""
    try:
        with open(path + ".bak", "rb") as f:
            doc = json.loads(f.read(LISTING_MAX_BYTES))
    except (OSError, ValueError):
        return 0
    v = doc.get("version") if isinstance(doc, dict) else None
    return v if isinstance(v, int) and not isinstance(v, bool) and v >= 0 else 0


def _next_version(path, version):
    """The version a save writes: one past both the current file's and the .bak's, so a version
    a page read before a reset can never match again (no ABA across `models reset`)."""
    return max(version if isinstance(version, int) else 0, _bak_version(path)) + 1


def _precheck():
    """Round 3 F2: a REACHABLE balancer whose /status has no selection_source cannot reload, so
    the save is refused before anything is written. An unreachable one does not block: it runs
    this checkout's code when it starts."""
    try:
        status = _get_json(balancer_base() + "/status", STATUS_TIMEOUT_S)
    except (OSError, ValueError):
        return
    if isinstance(status, dict) and "selection_source" not in status:
        raise Refused(f"{OLDER_BALANCER}, then save again — nothing was written")


@contextlib.contextmanager
def _locked(path):
    """state_lock held, or Busy (statefile: a lock that yields False must not be saved under)."""
    with statefile.state_lock(path, LOCK_TIMEOUT_S) as held:
        if not held:
            raise Busy(f"another writer holds {path}.lock (or its directory is not writable); "
                       f"nothing was written — try again")
        yield


def save(selection, expected_version, path=None):
    """Write `selection` (validate()'s doc) if the file is still at `expected_version`: the one
    writer of models.json. Busy / Stale / Refused / SelectError mean nothing was written.
    Returns _commit()'s Outcome for the new version."""
    path = path or models_path()
    doc = {"schema": backends.SELECTION_SCHEMA, "version": 0,
           "connection": selection.get("connection", {}), "spread": selection.get("spread"),
           "vision": selection.get("vision"), "entries": selection.get("entries")}
    problem = backends.selection_problem(doc)
    if problem:
        raise SelectError(f"not a valid model list: {problem}")
    _precheck()
    with _locked(path):
        version = current_version(path)
        if not same_version(version, expected_version):
            raise Stale(version)
        new = _next_version(path, version)
        statefile.save_state(path, dict(doc, version=new), mode=MODELS_FILE_MODE)
    return _commit(new)


def reset(expected_version=None, path=None):
    """Back to the migrated view (FR-13 `models reset`): models.json moves to its .bak (so a
    reset can be undone by hand; .bak is never read for routing, only for numbering) and the
    balancer reloads."""
    path = path or models_path()
    _precheck()
    with _locked(path):
        if expected_version is not None and not same_version(current_version(path),
                                                              expected_version):
            raise Stale(current_version(path))
        try:
            hostfiles.replace(path, path + ".bak")
        except FileNotFoundError:
            pass
    return _commit(None, reset=True)


def _post_reload():
    """(HTTP status, body bytes) of POST <balancer>/admin/reload; raises OSError on failure."""
    req = urllib.request.Request(balancer_base() + "/admin/reload", data=b"", method="POST")
    _refuse_if_down(req.full_url)
    try:
        with _OPENER.open(req, timeout=RELOAD_TIMEOUT_S) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        with e:
            return e.code, e.read()


def _commit(version, reset=False):
    """D5: tell the balancer to reload (after state_lock is released, so a slow balancer never
    blocks another save) and read its acknowledgement. `version` is the one just written."""
    try:
        code, body = _post_reload()
    except (OSError, http.client.HTTPException) as exc:
        reason = getattr(exc, "reason", exc)
        if isinstance(reason, ConnectionRefusedError):
            return Outcome("pending", version,
                           STOPPED_NOTE.format(what="reset" if reset else "saved"))
        if isinstance(reason, (TimeoutError, socket.timeout)):
            return Outcome("not-applied", version,
                           f"written, but the balancer did not acknowledge within "
                           f"{RELOAD_TIMEOUT_S:g}s (timed out); run `igorlmctl reload`")
        return Outcome("not-applied", version, f"written, but the balancer could not be told "
                                               f"({reason}); run `igorlmctl reload`")
    return _read_ack(code, body, version, reset)


def _read_ack(code, body, version, reset):
    """The Outcome an /admin/reload answer means (Task 4.1, round 3 F2/F7)."""
    try:
        ack = json.loads(body)
    except ValueError:
        ack = None
    if not (isinstance(ack, dict) and "generation" in ack and "selection_version" in ack):
        if code == 200 or (code == 400 and b"invalid JSON body" in body):
            return Outcome("not-applied", version, f"written, but not applied: {OLDER_BALANCER} "
                                                   f"(`igorlmctl reload` cannot fix that)")
        return Outcome("not-applied", version, f"written, but the balancer answered {code} "
                                               f"({body[:120]!r}); run `igorlmctl reload`")
    if ack.get("degraded"):
        return Outcome("not-applied", version,
                       f"written, but not applied: the balancer cannot read backends.toml "
                       f"({ack['degraded']}); fix backends.toml, then run `igorlmctl reload`")
    seen = ack.get("selection_version")
    if reset:
        done = ack.get("selection_source") == "migrated"
    else:
        done = isinstance(seen, int) and not isinstance(seen, bool) and seen >= version
    if done:
        return Outcome("applied", version, f"applied: the balancer runs it now (generation "
                                           f"{ack['generation']})")
    want = "the migrated view" if reset else f"version {version}"
    return Outcome("not-applied", version, f"written, but the balancer acknowledged "
                                           f"{seen!r}, not {want}; run `igorlmctl reload`")


def reload_balancer():
    """`igorlmctl reload` (FR-13: apply a hand edit): the acknowledgement dict, or
    SelectError naming what went wrong."""
    try:
        code, body = _post_reload()
    except (OSError, http.client.HTTPException) as exc:
        raise SelectError(f"the balancer at {balancer_base()} did not answer "
                          f"({getattr(exc, 'reason', exc)}); is igorlm-balancer running?")
    try:
        ack = json.loads(body)
    except ValueError:
        ack = None
    if code != 200 or not isinstance(ack, dict) or "generation" not in ack:
        raise SelectError(f"the balancer answered {code} ({body[:120]!r}): "
                          f"{OLDER_BALANCER if code in (200, 400) else 'see its journal'}")
    return ack


# ---- the state API's JSON (FR-11) --------------------------------------------------------
def balancer_health():
    """The balancer's /status for display, or None when it does not answer."""
    try:
        status = _get_json(balancer_base() + "/status", HEALTH_TIMEOUT_S)
    except (OSError, ValueError):
        return None
    return status if isinstance(status, dict) else None


def _badge(location):
    return BADGES.get(location, "LM Link peer")


def _entry_item(e, ctx, live):
    """One selection entry as the page shows it."""
    url, model = ctx.identity(e)
    eng = e if "model" in e else ctx.by_engine.get(e["name"])
    row = ctx.row_for(model, url) if model else None
    where = ctx.location(e, e)
    status = live.get(e["name"]) or {}
    return {"name": e["name"], "kind": "discovered" if "model" in e else "toml",
            "in_selection": True, "enabled": e.get("enabled"), "autoload": e.get("autoload"),
            "label": e.get("label") or (eng or {}).get("label"), "model": model, "url": url,
            "location": where, "badge": _badge(where),
            "present": (row is not None) if ctx.known else None,
            "loaded": (row or {}).get("loaded"), "vision": (row or {}).get("vision"),
            "context_budget": (eng or {}).get("context_budget"),
            "budget_source": "saved" if "model" in e else "backends.toml",
            "live_context": status.get("context_budget"),
            "live_source": status.get("budget_source"),
            "healthy": status.get("healthy"), "rank": status.get("rank"),
            "fast_method": backends.fast_method(eng) if eng else None, "missing": eng is None}


def _candidate(row, name, ctx):
    """A discovered row not in the list (never enabled, FR-16)."""
    where = row.get("location") or "unknown"
    if where == "local" and not ctx.here(row.get("url")):
        where = "unknown"
    fast = default_fast_method(row.get("model_key") or row.get("model"), where)
    return {"name": name, "kind": "discovered", "in_selection": False, "enabled": False,
            "autoload": False, "label": None, "model": row.get("model"), "url": row.get("url"),
            "location": where, "badge": _badge(where), "present": True,
            "loaded": row.get("loaded"), "vision": row.get("vision"),
            "context_budget": row.get("context_length"),
            "budget_source": "discovery" if row.get("context_length") else None,
            "parallel": row.get("parallel"), "model_key": row.get("model_key"),
            "live_context": None, "live_source": None, "healthy": None, "rank": None,
            "fast_method": fast, "missing": False}


def _toml_candidate(eng, ctx):
    item = _entry_item({"name": eng["name"], "enabled": False, "autoload": False,
                        "location": "unknown"}, ctx, {})
    return dict(item, in_selection=False)


def _candidates(ctx, models):
    """The models not in the list: TOML engines it does not reference, then discovered rows
    no entry matches, each with a name unique against the list's (H2-14)."""
    taken = {m["name"] for m in models}
    used = {id(ctx.row_for(m["model"], m["url"])) for m in models if m["model"]}
    out = []
    for eng in ctx.engines:
        if eng["name"] not in taken:
            out.append(_toml_candidate(eng, ctx))
            used.add(id(ctx.row_for(eng["model"], eng["url"])))
            taken.add(eng["name"])
    for row in ctx.rows:
        if id(row) not in used:
            name = _unique(row.get("name") or slugify(row.get("model")), taken)
            taken.add(name)
            out.append(_candidate(row, name, ctx))
    return out


def _add_catalog_badges(models, doc, ctx, index):
    """FR-14: each row's catalog badge, decided by catalog.badge() over the row's model key
    (from discovery, else its model name) and location, and an entry's stored `catalog` id."""
    stored = {e["name"]: e.get("catalog") for e in doc["entries"]}
    for m in models:
        row = ctx.row_for(m["model"], m["url"]) if m["model"] else None
        probe = {"model_key": (row or {}).get("model_key") or m["model"],
                 "location": m["location"]}
        m["catalog"] = catalog.badge(probe, stored.get(m["name"]) if m["in_selection"] else None,
                                     index)


def build_state(current, engines, discovered, health, catalog_index=None, catalog=None):
    """GET /settings/api/state's JSON (pure; T-20). `current` is editable()'s (selection,
    version, source, note). The selection, one row per entry (location badge, presence,
    configured and live context with their sources, fast method), the models not in it, the
    vision choices (vision models only) and live health. With `catalog_index` ([(approved
    entry, verified here)], catalog_panel.badge_index) every row also gets FR-14's "catalog"
    badge; without it the rows are exactly as before. `catalog` is the daemon's catalog port
    (_Context): a verified, not-yet-loaded catalog identifier shows as on this machine."""
    doc, version, source, note = current
    ctx = _Context(discovered, doc, engines, catalog)
    live = {r.get("name"): r for r in (health or {}).get("backends") or ()}
    models = [_entry_item(e, ctx, live) for e in doc["entries"]]
    models += _candidates(ctx, models)
    if catalog_index is not None:
        _add_catalog_badges(models, doc, ctx, catalog_index)
    visions = sorted({r["model"] for r in ctx.rows if r.get("vision") and r.get("model")})
    keep = ("selection_source", "selection_version", "generation", "input_budget", "degraded")
    return {"source": source, "version": version, "note": note, "selection": doc,
            "models": models, "spreads": list(backends.SPREADS),
            "vision_choices": ["auto", "off"] + visions, "discovery": discovered,
            "health": dict({k: health.get(k) for k in keep}, reachable=True) if health
            else {"reachable": False},
            "privacy_warning": PRIVACY_WARNING, "connection_default": discovery_url(doc, engines)}


def discovery_for(doc, engines, runner):
    """discover() for the selection `doc`: its discovery URL and its names kept out of the new
    slugs."""
    return discover(discovery_url(doc, engines), runner,
                    taken=[e.get("name") for e in doc["entries"]])


def snapshot(runner, path=None, catalog_index=None, catalog_rule=None):
    """The state API's answer, as the daemon builds it: discovery through `runner` (its gated
    server._lms), the selection, the balancer's live health and, given `catalog_index`, the
    FR-14 catalog badges. `catalog_rule(discovered)` builds the catalog port from the same
    discovery read (catalog_panel.Panel.location_rule)."""
    doc, version, source, note = editable(path)
    engines, problem = engines_or_note()
    if problem and problem != note:
        note = f"{note}; {problem}" if note else problem
    found = discovery_for(doc, engines, runner)
    port = catalog_rule(found) if catalog_rule is not None else None
    return build_state((doc, version, source, note), engines, found, balancer_health(),
                       catalog_index, port)


def probe_connection(url):
    """POST /settings/api/test (advisory, EC-16): GET <url>/v1/models as {"ok", "url",
    "models" | "error"}."""
    try:
        data = _get_json(url.rstrip("/") + "/v1/models")
    except (OSError, ValueError) as exc:
        return {"ok": False, "url": url, "error": str(getattr(exc, "reason", exc))[:200]}
    rows = data.get("data") if isinstance(data, dict) else None
    return {"ok": isinstance(rows, list), "url": url,
            "models": len(rows) if isinstance(rows, list) else 0}


def summary():
    """`igorlmctl status`'s line once a selection is saved (FR-14): the first
    enabled model and how many are enabled; None in the migrated view."""
    if backends.selection_source() != "saved":
        return None
    stored, _note = backends.stored_selection()
    if stored is None:
        return None
    on = [e for e in stored["entries"] if e.get("enabled")]
    head = (on[0].get("label") or on[0]["name"]) if on else "no model enabled"
    text = f"{head} · {len(on)} enabled"
    if stored.get("fail_closed"):
        text += " (models.json unusable: [engine.local] alone)"
    return text


# ---- the CLI (FR-13) ---------------------------------------------------------------------
USAGE = """usage: python3 -m igorlm.model_select [COMMAND]   (igorlmctl models ...)
  list                      the model list, and what LM Studio offers when the daemon answers
  order NAME...             put these first, in this order
  enable NAME | disable NAME
  spread fill-first|least-busy|round-robin
  vision auto|off|IDENTIFIER
  connection URL|none       the LM Studio connection URL (http://host:port)
  reset                     remove models.json: back to backends.toml + the routing mode
  reload                    tell the balancer to re-read its files (after a hand edit)
  source | summary | url [PANEL]   (PANEL: models, catalog, lmstudio or about)
exit 0: saved and applied, or applies when the balancer starts; 1: written but not applied;
2: refused, nothing written; 3: busy or changed meanwhile, nothing written"""


class _Refusal(Exception):
    """A CLI command that cannot be applied as given (exit 2, nothing written)."""


def _daemon_state():
    """(the daemon's GET /settings/api/state, None) or (None, why it is unavailable)."""
    url = daemon_base() + "/settings/api/state"
    try:
        state = _get_json(url, DAEMON_TIMEOUT_S)
        if not isinstance(state, dict):
            raise ValueError("its answer is not a JSON object")
        return state, None
    except (OSError, ValueError) as exc:
        return None, (f"the daemon at {daemon_base()} does not answer "
                      f"({getattr(exc, 'reason', exc)})")


def _find(doc, name):
    return next((e for e in doc["entries"] if e.get("name") == name), None)


def _candidate_entry(state, why, name):
    """The entry to append for `name` from the daemon's discovery (FR-13)."""
    if state is None:
        raise _Refusal(f"{name} is not in the list; adding a model needs the daemon's discovery, "
                       f"and {why} — start it (igorlmctl start) and try again")
    cand = next((m for m in state.get("models", []) if not m.get("in_selection")
                 and name in (m.get("name"), m.get("model"))), None)
    if cand is None:
        raise _Refusal(f"{name} is neither in the list nor in LM Studio's listing "
                       f"(igorlmctl models shows both)")
    if cand["kind"] == "toml":
        return {"name": cand["name"], "enabled": True, "autoload": False}
    entry = {"name": cand["name"], "model": cand["model"], "url": cand["url"], "enabled": True,
             "autoload": False}
    if cand.get("context_budget"):
        entry["context_budget"] = cand["context_budget"]
    if cand.get("parallel"):
        entry["parallel"] = cand["parallel"]
    return entry


def _order(doc, args, _discovery):
    unknown = [n for n in args if _find(doc, n) is None]
    if not args or unknown or len(set(args)) != len(args):
        raise _Refusal(f"order takes names from the list, each once (unknown: {unknown})")
    doc["entries"] = [_find(doc, n) for n in args] + [e for e in doc["entries"]
                                                      if e.get("name") not in args]


def _toggle(on):
    def change(doc, args, discovery):
        name = _one(args)
        entry = _find(doc, name)
        if entry is not None:
            entry["enabled"] = on
        elif on:
            doc["entries"].append(_candidate_entry(*discovery, name))
        else:
            raise _Refusal(f"{name} is not in the list")
    return change


def _setter(key):
    def change(doc, args, _discovery):
        value = _one(args)
        if key == "connection":
            doc["connection"] = {} if value.lower() in ("none", "") else {"url": value}
        else:
            doc[key] = value
    return change


def _one(args):
    if len(args) != 1:
        raise _Refusal(f"this command takes one argument\n{USAGE}")
    return args[0]


# command -> change(doc, args, (daemon state, why it is missing)): edits `doc` in place or
# raises _Refusal.
_EDITS = {"order": _order, "enable": _toggle(True), "disable": _toggle(False),
          "spread": _setter("spread"), "vision": _setter("vision"),
          "connection": _setter("connection")}


def _edit(cmd, args):
    """A CLI edit: read, change, validate (with the daemon's discovery when it answers),
    save with the version read. The exit code per USAGE."""
    doc, version, _source, _note = editable()
    before = copy.deepcopy(doc)
    state, why = _daemon_state()
    try:
        _EDITS[cmd](doc, args, (state, why))
    except _Refusal as exc:
        print(f"not saved: {exc}", file=sys.stderr)
        return 2
    engines, _problem = engines_or_note()
    v = validate(doc, (state or {}).get("discovery"), before, engines)
    for w in v.warnings:
        print(f"warning: {w}")
    if v.errors:
        print("not saved:\n  " + "\n  ".join(v.errors), file=sys.stderr)
        return 2
    out = save(v.doc, version)
    print(out.message)
    return 0 if out.ok else 1


def _entry_line(i, e, m):
    mark = "x" if e.get("enabled") else " "
    model = m.get("model") or e.get("model") or ""
    flag = "  autoload" if e.get("autoload") else ""
    return (f"  {i:2}. [{mark}] {e['name']:20} {model:34} "
            f"{_badge(m.get('location') or e.get('location'))}{flag}")


def _candidate_line(m):
    ctx = f"  ctx {m['context_budget']}" if m.get("context_budget") else ""
    vision = "  vision" if m.get("vision") else ""
    return f"       {m['name']:20} {m.get('model') or '':34} {m['badge']}{ctx}{vision}"


def _list_lines(current, state, why):
    """`models list`: the list (`current`: editable()'s tuple), its knobs, and what LM Studio
    offers (`state`: the daemon's, or None and `why`)."""
    doc, version, source, note = current
    head = (f"models (saved, version {version})" if source == "saved" else
            "models (migrated: backends.toml + the routing mode; nothing saved yet)")
    items = {m["name"]: m for m in (state or {}).get("models", [])}
    lines = [head] + [_entry_line(i, e, items.get(e["name"], {}))
                      for i, e in enumerate(doc["entries"], 1)]
    lines.append(f"  spread: {doc['spread']}   vision: {doc['vision']}   connection: "
                 f"{(doc['connection'] or {}).get('url') or '(default)'}")
    if note:
        lines.append(f"  note: {note}")
    if state is None:
        return lines + [f"  discovered models are not shown: {why}"]
    cands = [m for m in state.get("models", []) if not m.get("in_selection")]
    lines.append("discovered (not in the list): " + ("none" if not cands else ""))
    return lines + [_candidate_line(m) for m in cands]


def _cmd_list(_args):
    state, why = _daemon_state()
    print("\n".join(_list_lines(editable(), state, why)))
    return 0


def _cmd_reset(_args):
    _doc, version, source, _note = editable()
    if source != "saved":
        print("nothing to reset: no model list is saved")
        return 0
    out = reset(version)
    print(out.message)
    return 0 if out.ok else 1


def _cmd_reload(_args):
    try:
        ack = reload_balancer()
    except SelectError as exc:
        print(f"reload failed: {exc}", file=sys.stderr)
        return 1
    print(f"balancer reloaded: generation {ack['generation']}, selection version "
          f"{ack.get('selection_version')} ({ack.get('selection_source')})")
    if ack.get("degraded"):
        print(f"warning: degraded — {ack['degraded']}", file=sys.stderr)
        return 1
    return 0


def _print(value):
    print(value if value is not None else "")
    return 0


def _cmd_url(args):
    """url [PANEL]: the Settings URL, deep-linked to PANEL; exit 2 on an unknown panel or more
    than one argument (nothing printed on stdout, so nothing is opened)."""
    if len(args) > 1:
        print(USAGE, file=sys.stderr)
        return 2
    try:
        return _print(settings_url(*args))
    except SelectError as exc:
        print(str(exc), file=sys.stderr)
        return 2


_COMMANDS = {
    "list": _cmd_list, "reset": _cmd_reset, "reload": _cmd_reload,
    "source": lambda _a: _print(backends.selection_source()),
    "summary": lambda _a: _print(summary()),
    "url": _cmd_url,
}


def main(argv=None):
    """The CLI. See USAGE for the commands and exit codes."""
    args = list(sys.argv[1:] if argv is None else argv)
    cmd = args.pop(0) if args else "list"
    try:
        if cmd in _EDITS:
            return _edit(cmd, args)
        if cmd in _COMMANDS:
            return _COMMANDS[cmd](args)
    except (Busy, Stale) as exc:
        print(f"not saved: {exc}", file=sys.stderr)
        return 3
    except SelectError as exc:
        print(f"not saved: {exc}", file=sys.stderr)
        return 2
    print(USAGE, file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
