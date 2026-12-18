#!/usr/bin/env python3
"""Measured Claude spend vs measured IgorLM offset, in dollars.

WHY THIS IS SHAPED THE WAY IT IS. The first hand-computed pass on the author's own
workstation (2026-09-21) found something that decides the whole design: of ~$22.4k of
Claude usage at documented API rates, **cache reads were $10.3k and cache writes $9.7k** —
fresh input was 719k tokens against 17.5 BILLION cache-read tokens. Every token that
enters a context is read back ~21x. So:

  * Pricing that ignores cache traffic is not 10% off, it is 90% off. Every figure here is
    cache-aware, with the three multipliers configurable.
  * The value of an IgorLM call is NOT "the tokens it read, once". Those tokens would have
    entered the context and then been re-read on every later turn. That amplification is
    real money — and it is MEASURED from this host's own transcripts (cache reads / cache
    writes), never a number this module invented.
  * The amplified figure was still only ~1.9% of the total. That is the honest answer, and
    reporting it honestly is the point: it says context discipline outranks file offloading,
    which is actionable, where a flattering number would not be.

Every number is derived from data on disk: Claude's own per-response `usage` blocks in its
transcripts under ~/.claude/projects (main sessions, subagents and workflows, found by
igorlm/transcripts.py), counted ONCE per API response, and IgorLM's own ledger. Nothing
is estimated except the ledger's `est_claude_tokens_avoided`, which credits every source
byte and is therefore labelled an UPPER BOUND wherever it appears.

The 2026-10 rewrite (bug_cost_accounting) exists because October 2026 was reported at an
81.8% IgorLM share when the truth was ~9%: an unpriced model was dropped, nested
transcripts were never read, duplicate per-content-block lines were summed, and one flat
cache-read multiplier priced every model. Each of those has a regression test.

Stdlib only (tomllib needs python >= 3.11), because `igorlmctl` runs it on
the system python3 as well as inside the daemon's venv.
"""
import datetime as _dt
import json
import os
import re
import shutil
import sys
import textwrap
import tomllib

# `igorlmctl cost` runs this file as a SCRIPT, where sys.path[0] is igorlm/, so the
# package import below needs the repo root on the path (the same shim as balancer.py).
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from igorlm import favicon as _favicon
from igorlm import statefile as _sf
from igorlm import transcripts as _tx

DEFAULT_PRICING_PATH = os.path.expanduser(
    os.environ.get("IGORLM_PRICING", "~/.config/igorlm/pricing.toml"))
DEFAULT_INDEX_PATH = os.path.expanduser(
    os.environ.get("IGORLM_USAGE_INDEX", "~/.local/state/igorlm/usage-index.json"))
DEFAULT_LEDGER_PATH = os.path.expanduser(
    os.environ.get("IGORLM_LEDGER", "~/.local/state/igorlm/ledger.jsonl"))
DEFAULT_ROOTS = [os.path.expanduser(
    os.environ.get("IGORLM_CLAUDE_PROJECTS", "~/.claude/projects"))]
# Claude Code's own settings: `cleanupPeriodDays` says how far back transcripts survive.
CLAUDE_SETTINGS_PATH = os.path.expanduser(
    os.environ.get("IGORLM_CLAUDE_SETTINGS", "~/.claude/settings.json"))
DEFAULT_RETENTION_DAYS = 30
_EPOCH = _dt.date(1970, 1, 1)

# Rates in USD per 1M tokens. `rates_asof` is displayed on every report so a stale table
# is visible rather than silent — these are cached values, not a live lookup. A model's
# own `cache_read` multiplier overrides the global [cache] read: fable-5-1 reads cache at
# $0.25 (0.025x) and opus-5-5 at $0.20 (0.05x), so one flat 0.10 misprices both. The order
# is the canonical colour order (slot_map), newest family member first.
DEFAULTS = {
    "billing": "subscription",          # "subscription" | "api"
    "rates_asof": "2026-10-06",
    "rates": {
        "claude-fable-5-1": {"input": 10.00, "output": 50.00, "cache_read": 0.025},
        "claude-fable-5":   {"input": 10.00, "output": 50.00},
        "claude-mythos-5-1": {"input": 10.00, "output": 50.00, "cache_read": 0.025},
        "claude-opus-5-5":  {"input": 4.00,  "output": 20.00, "cache_read": 0.05},
        "claude-opus-5":    {"input": 5.00,  "output": 25.00},
        "claude-opus-4-8":  {"input": 5.00,  "output": 25.00},
        "claude-opus-4-7":  {"input": 5.00,  "output": 25.00},
        "claude-opus-4-6":  {"input": 5.00,  "output": 25.00},
        "claude-sonnet-5-5": {"input": 2.00, "output": 10.00},
        "claude-sonnet-5":  {"input": 2.00,  "output": 10.00},
        "claude-sonnet-4-6": {"input": 3.00, "output": 15.00},
        # haiku-5-5 bills $0.50/$2.50 beyond a 100K-token prompt; that tier is not modelled
        # here. Such prompts are counted (big_prompt) and the report says so instead.
        "claude-haiku-5-5": {"input": 0.10,  "output": 0.50},
        "claude-haiku-4-5": {"input": 1.00,  "output": 5.00},
    },
    # Multipliers on that model's INPUT rate.
    "cache": {"read": 0.10, "write_5m": 1.25, "write_1h": 2.00},
    # Fast mode bills the same model at a multiple of its base rates. Assumed to apply to
    # every token class, cache included (the docs state only input/output prices).
    "speed": {"fast": 2.0},
    # What IgorLM itself costs to run: GPU draw while generating, at your power price.
    # Hardware is treated as sunk; this is marginal energy only, and it is subtracted.
    "local": {"gpu_watts": 140, "usd_per_kwh": 0.15},
}
# The offset needs SOME input rate even when the window has no priced Claude usage. Named,
# so the report can say which model it assumed instead of hiding a hardcoded rate.
FALLBACK_OFFSET_MODEL = "claude-opus-5-5"
LONG_CONTEXT_TIER_MODELS = ("claude-haiku-5-5",)
_RATE_KEYS = ("input", "output", "cache_read")
_DATE_SUFFIX = re.compile(r"-\d{8}$")
_COUNTERS = ("msgs", "input", "output", "thinking", "cache_read", "cache_1h", "cache_5m")
# Captured per response but not priced by the token table: server tool requests, fallback
# iterations, non-null fallback credits, and prompts over BIG_PROMPT_TOKENS.
_EXTRA = ("web_search", "web_fetch", "fallback_iters", "fallback_credit", "big_prompt")
# Token classes that are billed. Thinking is a subset of output, so it is not added again.
_TOKENS = ("input", "output", "cache_read", "cache_1h", "cache_5m")
# A bucket key is the JSON list of these, so a project name holding a delimiter can't collide.
_DIMS = ("model", "kind", "project", "session", "workflow", "speed", "tier", "geo")
BIG_PROMPT_TOKENS = 100_000
_NEEDLES = (b'"usage"',)
# Version of the usage index. A FUTURE bump must MIGRATE `buckets` and `seen`, never
# rebuild them: once Claude Code's cleanup deletes a transcript, the index is the only
# copy of its history. (v1 -> v2 rebuilds only because v1 held no message ids and its
# buckets were inflated x1.96, so nothing in it was worth keeping.)
INDEX_SCHEMA = 2

# Categorical palette, fixed slot order, from the data-viz reference instance. The ORDER
# is the colourblind-safety mechanism, not decoration — hues are assigned by slot and
# never cycled. Validated with the reference validator before shipping: light and dark
# both PASS (worst adjacent CVD dE 9.1 light / 8.4 dark; light carries a documented
# contrast WARN on aqua/yellow/magenta whose relief is the legend + table view, both of
# which the HTML ships). Terminals are dark far more often than not, so the terminal
# renderer uses the dark steps.
PALETTE = {
    "light": ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4",
              "#008300", "#4a3aa7", "#e34948"],
    "dark":  ["#3987e5", "#d95926", "#199e70", "#c98500", "#d55181",
              "#008300", "#9085e9", "#e66767"],
}
SURFACE = {"light": "#fcfcfb", "dark": "#1a1a19"}
INK = {"light": ("#0b0b0b", "#52514e"), "dark": ("#ffffff", "#c3c2b7")}
_RESET, _DIM = "\x1b[0m", "\x1b[2m"


def _ansi(hex_colour):
    r, g, b = (int(hex_colour[i:i + 2], 16) for i in (1, 3, 5))
    return f"\x1b[38;2;{r};{g};{b}m"


def _want_colour(explicit):
    """Colour is presentation, so it must vanish when the consumer is not a human:
    piped output stays parseable and NO_COLOR is honoured (no-color.org)."""
    if explicit is not None:
        return bool(explicit)
    if os.environ.get("NO_COLOR"):
        return False
    try:
        return sys.stdout.isatty()
    except Exception:
        return False


class PricingError(Exception):
    """Unusable pricing configuration. Always names the offending key."""


# ---- configuration ---------------------------------------------------------------

def load_pricing(path=None):
    """DEFAULTS with the operator's file merged over it, validated. A missing file is fine
    (defaults); a malformed one is refused loudly rather than silently mispricing. A file
    written before per-model `cache_read` and `[speed]` existed loads unchanged."""
    path = path or DEFAULT_PRICING_PATH
    p = {"billing": DEFAULTS["billing"], "rates_asof": DEFAULTS["rates_asof"],
         "rates": {k: dict(v) for k, v in DEFAULTS["rates"].items()},
         "cache": dict(DEFAULTS["cache"]), "speed": dict(DEFAULTS["speed"]),
         "local": dict(DEFAULTS["local"])}
    if os.path.isfile(path):
        _merge_pricing_file(p, _read_toml(path), path)
    _validate_pricing(p, path)
    return p


def _read_toml(path):
    try:
        with open(path, "rb") as f:
            return tomllib.load(f)
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError) as e:
        raise PricingError(f"{path} is not valid TOML: {e}")


def _num(key, value, path):
    """A pricing value as float, or PricingError naming the key (never a bare ValueError)."""
    try:
        return float(value)
    except (TypeError, ValueError):
        raise PricingError(f"{key} must be a number, got {value!r} (in {path})")


def _merge_rates(rates, table, path):
    for model, r in table.items():
        if not isinstance(r, dict):
            raise PricingError(f"rates.{model} must be a table (in {path})")
        rates.setdefault(model, {}).update(
            {k: _num(f"rates.{model}.{k}", v, path) for k, v in r.items() if k in _RATE_KEYS})


def _merge_pricing_file(p, doc, path):
    p["billing"] = str(doc.get("billing", p["billing"]))
    p["rates_asof"] = str(doc.get("rates_asof", p["rates_asof"]))
    _merge_rates(p["rates"], doc.get("rates") or {}, path)
    for section in ("cache", "speed", "local"):
        known = {k: v for k, v in (doc.get(section) or {}).items() if k in p[section]}
        p[section].update({k: _num(f"{section}.{k}", v, path) for k, v in known.items()})


def _validate_rates(rates, path):
    for model, r in rates.items():
        for k in ("input", "output"):
            if k not in r:
                raise PricingError(f"rates.{model}.{k} is missing: a rate needs both input "
                                   f"and output (in {path})")
        for k, v in r.items():
            if v < 0:
                raise PricingError(f"rates.{model}.{k} must be >= 0 (in {path})")


def _validate_pricing(p, path):
    if p["billing"] not in ("subscription", "api"):
        raise PricingError(f"billing must be \"subscription\" or \"api\", got "
                           f"{p['billing']!r} (in {path})")
    _validate_rates(p["rates"], path)
    for section in ("cache", "speed", "local"):
        for k, v in p[section].items():
            if v < 0:
                raise PricingError(f"{section}.{k} must be >= 0 (in {path})")


# ---- windows ---------------------------------------------------------------------

def _cutoff(days):
    """ISO date string; rows on or after it are in the window. days=1 means today only.
    Local dates on purpose — it must agree with savings_report's notion of 'today'."""
    if not days:
        return None
    return (_dt.date.today() - _dt.timedelta(days=int(days) - 1)).isoformat()


def _day_of_iso(ts):
    """Local date of a transcript timestamp; None when unparseable (such rows land in an
    'unknown' bucket and are counted only in all-time totals, never in a window)."""
    if not ts:
        return None
    try:
        d = _dt.datetime.fromisoformat(str(ts).replace("Z", "+00:00"))
    except ValueError:
        return None
    if d.tzinfo is not None:
        d = d.astimezone()
    return d.date().isoformat()


# ---- Claude's own usage ----------------------------------------------------------
# Claude Code writes ONE API response as several transcript lines (one per content block),
# all sharing `message.id`. Input and cache fields repeat on every line; output_tokens grows
# line by line, and 62% of output sits on the LATER lines, so neither "sum every line" (the
# v1 bug, x1.96) nor "first line wins" is right. A response is held as the file's pending
# run until a line with a different id closes it, then credited ONCE at its max output.
# Credited ids go into a global seen-set (8-byte blake2b of the id, kept per day), so a
# resumed session replaying old responses into a new file, or a rescan, never counts twice.

def _blank():
    return {k: 0 for k in _COUNTERS + _EXTRA}


def _n(d, key):
    """A token count from a usage block: absent, null or not an integer is 0. One
    malformed row must not abort the scan (it would, before the save, on every run)."""
    v = d.get(key)
    return v if isinstance(v, int) else 0


def _sub(d, key):
    """A nested usage table, or {} when absent or of the wrong type."""
    v = d.get(key)
    return v if isinstance(v, dict) else {}


def _text(d, key):
    v = d.get(key)
    return str(v) if v else ""


def _tokens(u):
    """The billed token classes of one usage block (or one fallback iteration)."""
    cc = _sub(u, "cache_creation")
    # An older transcript has no 1h/5m split; attribute it to 5m, the cheaper multiplier,
    # so an unknown never inflates the bill.
    c5m = _n(cc, "ephemeral_5m_input_tokens") if cc else _n(u, "cache_creation_input_tokens")
    return {"input": _n(u, "input_tokens"), "output": _n(u, "output_tokens"),
            "cache_read": _n(u, "cache_read_input_tokens"),
            "cache_1h": _n(cc, "ephemeral_1h_input_tokens"), "cache_5m": c5m}


def _counters(u):
    c = _tokens(u)
    tools = _sub(u, "server_tool_use")
    c["thinking"] = _n(_sub(u, "output_tokens_details"), "thinking_tokens")
    c["web_search"] = _n(tools, "web_search_requests")
    c["web_fetch"] = _n(tools, "web_fetch_requests")
    c["fallback_credit"] = 0 if u.get("fallback_credit") is None else 1
    return c


def _iterations(u):
    """A refusal-fallback row's iterations, each billed at its own model. Only a row with
    two or more is split; a single iteration is just the top-level usage again."""
    its = u.get("iterations")
    if not isinstance(its, list) or len(its) < 2:
        return []
    return [{"model": _text(it, "model"), "c": _tokens(it)} for it in its
            if isinstance(it, dict)]


def _usage_block(row):
    """(message, usage) of a row that carries billable usage, else None. Claude Code's
    <synthetic> API-error rows carry zero tokens and are ignored entirely."""
    msg = row.get("message")
    u = msg.get("usage") if isinstance(msg, dict) else None
    if not isinstance(u, dict) or msg.get("model") == "<synthetic>":
        return None
    return msg, u


def _record(row, msg, u):
    """One transcript line as a response record (the shape persisted as `pending`)."""
    key = msg.get("id") or row.get("requestId")
    return {"h": _sf.id_hash(key) if key else None,
            "day": _day_of_iso(row.get("timestamp")) or "unknown",
            "model": _text(msg, "model") or "unknown", "speed": _text(u, "speed"),
            "tier": _text(u, "service_tier"), "geo": _text(u, "inference_geo"),
            "c": _counters(u), "iters": _iterations(u)}


def _continues(pend, rec):
    """True when this line is another line of the response the file is in the middle of."""
    return bool(pend) and rec["h"] is not None and pend["h"] == rec["h"]


def _merge_run(pend, rec):
    """Fold another line of the same response into its pending record: every counter at
    its max (output only grows), fast if ANY line said fast, the first tier/geo seen, and
    iterations from the max-output line. Day and model stay those of the first line."""
    if rec["c"]["output"] >= pend["c"]["output"]:
        pend["iters"] = rec["iters"]
    for k, v in rec["c"].items():
        pend["c"][k] = max(pend["c"].get(k, 0), v)
    if rec["speed"] == "fast" or not pend["speed"]:
        pend["speed"] = rec["speed"] or pend["speed"]
    pend["tier"] = pend["tier"] or rec["tier"]
    pend["geo"] = pend["geo"] or rec["geo"]


def _add(bucket, counters):
    """Sparse add: zero counters are never stored."""
    for k, v in counters.items():
        if v:
            bucket[k] = bucket.get(k, 0) + v


def _bucket_key(model, entry, rec):
    return json.dumps([model, entry.get("kind", ""), entry.get("project", ""),
                       entry.get("session", ""), entry.get("workflow", ""),
                       rec["speed"] or "standard", rec["tier"], rec["geo"]],
                      separators=(",", ":"))


def _post(buckets, entry, rec):
    """Add one response to a {day: {bucket key: counters}} store; returns the key of the
    bucket that got the message. A fallback row bills each declined iteration at its own
    model (fallback_iters there); the served model gets the top-level usage and msgs."""
    day = buckets.setdefault(rec["day"], {})
    model = rec["model"]
    if len(rec["iters"]) >= 2:
        for it in rec["iters"][:-1]:
            k = _bucket_key(it["model"] or rec["model"], entry, rec)
            _add(day.setdefault(k, {}), dict(it["c"], fallback_iters=1))
        model = rec["iters"][-1]["model"] or rec["model"]
    c = rec["c"]
    prompt = c["input"] + c["cache_read"] + c["cache_1h"] + c["cache_5m"]
    key = _bucket_key(model, entry, rec)
    _add(day.setdefault(key, {}),
         dict(c, msgs=1, big_prompt=1 if prompt > BIG_PROMPT_TOKENS else 0))
    return key


def _note_day(entry, day):
    """Earliest usage day in a live file: the seen-set prune horizon (see _prune_seen)."""
    if day != "unknown" and (not entry.get("min_day") or day < entry["min_day"]):
        entry["min_day"] = day


class _UsageConsumer:
    """The cost scanner's callbacks for transcripts.scan: one credit per API response.

    Per file, the response being read is held in `entry["pending"]` (persisted in the
    index) until a different id closes it, the file is deleted, or it is truncated. Rows
    with neither message.id nor requestId are credited line by line."""

    def __init__(self, idx):
        self.buckets = idx["buckets"]
        self.seen = _sf.SeenSet.unpack(idx["seen"])
        self.credited = {}          # this pass only: h -> [path, day, key, output, thinking]
        self.stats = {"usage_lines": 0, "responses": 0, "dup_lines": 0, "cross_file_dups": 0}

    def on_row(self, tf, entry, row):
        block = _usage_block(row)
        if block is None:
            return
        self.stats["usage_lines"] += 1
        rec = _record(row, *block)
        _note_day(entry, rec["day"])
        if _continues(entry.get("pending"), rec):
            _merge_run(entry["pending"], rec)
            self.stats["dup_lines"] += 1
            return
        self.close(tf.path, entry)
        if rec["h"] is None:
            self.credit(tf.path, entry, rec)
        elif rec["h"] in self.seen:
            self.repeat(tf.path, rec)
        else:
            entry["pending"] = rec

    def on_gone(self, path, entry):
        self.close(path, entry)

    def on_reset(self, tf, entry):
        self.close(tf.path, entry)

    def close(self, path, entry):
        pend, entry["pending"] = entry.get("pending"), None
        if pend:
            self.credit(path, entry, pend)

    def credit(self, path, entry, rec):
        h = rec["h"]
        if h is not None and h in self.seen:
            self.repeat(path, rec)
            return
        key = _post(self.buckets, entry, rec)
        if h is not None:
            self.seen.mark(h, rec["day"])
            self.credited[h] = [path, rec["day"], key, rec["c"]["output"], rec["c"]["thinking"]]
        self.stats["responses"] += 1

    def repeat(self, path, rec):
        """A line of a response that is already credited. A replay with a LATER day moves
        the seen entry there, so pruning by the old day cannot readmit it (EC-6). Within
        this pass, any growth in output/thinking goes to the bucket first credited (EC-5);
        across a scan boundary there is no bucket reference, so it is dropped as a dup."""
        h = rec["h"]
        self.stats["dup_lines"] += 1
        self.seen.mark(h, rec["day"])
        prior = self.credited.get(h)
        if prior is None or prior[0] != path:
            self.stats["cross_file_dups"] += 1
        if prior is None:
            return
        grow = {"output": max(0, rec["c"]["output"] - prior[3]),
                "thinking": max(0, rec["c"]["thinking"] - prior[4])}
        _add(self.buckets[prior[1]][prior[2]], grow)
        prior[3] += grow["output"]
        prior[4] += grow["thinking"]

    def packed_seen(self):
        return self.seen.pack()


def _prune_seen(seen, files):
    """Forget seen ids older than the earliest usage day of any LIVE transcript. A replay
    needs a live source file and keeps the original timestamp, so nothing older can come
    back. With no live transcripts there is no horizon, so nothing is pruned (EC-24)."""
    return seen.prune(min((e["min_day"] for e in files.values() if e.get("min_day")),
                          default=None))


# ---- the usage index -------------------------------------------------------------

def _retention_days(settings_path=None):
    """Claude Code's transcript retention in days, from `cleanupPeriodDays` in its settings.

    A positive int reaching back no earlier than 1970 is used as is. A positive int beyond
    that (999999 is a common "keep forever") means NO deletion horizon and returns None.
    Anything else (non-int, bool, float, string, <= 0, no such key, a missing or malformed
    file) means Claude Code's own default (30).
    Limits: only this one file is read (IGORLM_CLAUDE_SETTINGS, else
    ~/.claude/settings.json; not settings.local.json or managed settings), and a
    retention raised AFTER deletions happened under-flags the months they emptied."""
    try:
        with open(settings_path or CLAUDE_SETTINGS_PATH) as f:
            doc = json.load(f)
    except (OSError, ValueError):
        return DEFAULT_RETENTION_DAYS
    if not isinstance(doc, dict) or "cleanupPeriodDays" not in doc:
        return DEFAULT_RETENTION_DAYS
    return _sane_days(doc["cleanupPeriodDays"])


def _sane_days(value):
    """A cleanupPeriodDays value as days: the value itself, None for "no deletion horizon"
    (a positive int too large for date arithmetic, which used to overflow and fail every
    scan), or the 30-day default for anything that is not a positive int."""
    # ASSUMPTION: Claude Code ignores an invalid cleanupPeriodDays and applies its 30-day
    # default, so transcripts are still deleted after 30 days. Not verified against its
    # source; if it is wrong, those hosts over-flag partial months (shares hidden, never
    # overstated).
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        return DEFAULT_RETENTION_DAYS
    return value if value <= (_dt.date.today() - _EPOCH).days else None


def _coverage_start(settings_path=None, earliest=None):
    """The first day the index can be complete from, fixed at its first build.

    With a deletion horizon, Claude Code has already deleted every transcript older than
    it, so coverage starts at today minus the retention: a month that starts earlier has
    truncated spend (and complete ledger figures, i.e. an overstated share). With NO
    horizon, coverage starts at `earliest`, the first usage day the build observed (today
    if none): anything older is not there to count. This can over-flag the first month,
    which only hides a share; it never presents a truncated month as complete."""
    days = _retention_days(settings_path)
    if days is None:
        return earliest or _dt.date.today().isoformat()
    return (_dt.date.today() - _dt.timedelta(days=days)).isoformat()


def _fresh_index(roots):
    return {"schema": INDEX_SCHEMA, "roots": list(roots), "files": {}, "buckets": {},
            "seen": {}, "stats": {}}


def _parsed(raw):
    try:
        return json.loads(raw)
    except ValueError:
        return None


# Opening, corruption recovery, schema upgrade and the newer-schema guard are statefile's;
# this spec gives them the usage index's label, schema and required tables.
_INDEX_SPEC = _sf.StateSpec(label="usage index", schema=INDEX_SCHEMA,
                            tables=("files", "buckets", "seen"), fresh=_fresh_index)


def _heal(idx):
    """Drop cursor entries that a pre-v2 cost.py wrote, so those files are re-read.

    Until the daemon restarts it runs the old code, which can scan this index:
    it gives a file it sees first a v1 entry (offset at EOF plus a "days" table), which
    v2 would then skip forever, and its main-only glob drops subagent and workflow
    entries. Only old code writes an entry with "days" or without "kind"; re-reading from
    0 is exact because the seen-set dedupes everything already credited."""
    stale = [p for p, e in idx["files"].items()
             if not isinstance(e, dict) or "days" in e or "kind" not in e]
    for p in stale:
        del idx["files"][p]
    if not stale:
        return None
    return (f"usage index was touched by an older IgorLM process ({len(stale)} file(s) "
            "re-read); restart the igorlm daemon")


def _load_index(path, roots):
    """(index, warnings, writable): statefile.open_state plus the repairs a current index
    may need.

    An index built for OTHER roots is not used at all: scanning other roots would credit
    the first set's files as deleted and prune their seen ids, so scanning the first set
    again would count everything twice. That run uses a fresh in-memory index instead."""
    idx, warning, writable = _sf.open_state(path, _INDEX_SPEC, roots)
    warnings = [warning] if warning else []
    if not _sf.same_roots(idx.get("roots"), roots):
        warnings.append(f"usage index {path} was built for {idx['roots']}; {list(roots)} is "
                        "scanned in memory only (not saved). Point IGORLM_USAGE_INDEX at "
                        "a separate file for those roots")
        return _fresh_index(roots), warnings, False
    healed = _heal(idx)
    return idx, warnings + ([healed] if healed else []), writable


def _provisional(idx, seen):
    """Buckets for each file's still-open response, counted once per id and only if no
    file has credited it yet. They are included in totals now and credited for real when
    the response closes (FR-9)."""
    prov, done = {}, set()
    for entry in idx["files"].values():
        rec = entry.get("pending")
        if rec and rec["h"] not in seen and rec["h"] not in done:
            done.add(rec["h"])
            _post(prov, entry, rec)
    return prov


def _walk(idx, roots):
    """One incremental pass of the usage consumer over the transcripts, folded into idx.
    Returns (seen-set, walk stats incl. how many seen ids were pruned)."""
    consumer = _UsageConsumer(idx)
    walk = _tx.scan(idx["files"], roots, needles=_NEEDLES, on_row=consumer.on_row,
                    on_gone=consumer.on_gone, on_reset=consumer.on_reset)
    walk["pruned"] = _prune_seen(consumer.seen, idx["files"])
    idx["seen"], idx["roots"] = consumer.packed_seen(), roots
    for k, v in consumer.stats.items():
        idx["stats"][k] = idx["stats"].get(k, 0) + v
    return consumer.seen, walk


def _try_save(index_path, idx):
    """Save, or the warning to show when the state dir refuses it. A read-only state dir
    must not break reporting: the figures still come from this run's in-memory index."""
    try:
        _sf.save_state(index_path, idx)
    except OSError as e:
        return f"usage index not saved ({e}); figures are from this run only"
    return None


def _ensure_coverage(idx):
    """Store coverage_from the first time this index is built (after its first walk, so
    the earliest observed day is known); True when it was added. Once stored it never
    moves: it records what had already been deleted at that moment."""
    if "coverage_from" in idx:
        return False
    days = [d for d in idx["buckets"] if d != "unknown"]
    days += [e["min_day"] for e in idx["files"].values() if e.get("min_day")]
    idx["coverage_from"] = _coverage_start(earliest=min(days, default=None))
    return True


def _persist(index_path, idx, held, wanted):
    """Save when wanted and the lock is held; the warnings to show, if any."""
    if not held:
        return ["usage index lock not acquired (another scan is running, or the state dir "
                "is not writable); this run is not saved"]
    saved = _try_save(index_path, idx) if wanted else None
    return [saved] if saved else []


def _scan_index(roots=None, index_path=None, lock_timeout=_sf.LOCK_TIMEOUT_S):
    """Lock, load, walk every transcript incrementally, save. Returns the scan the
    aggregators read: {"idx", "provisional", "stats"}.

    The index is written only when the pass changed something (so `.bak` holds the
    previous distinct version), and only while the lock is held: after `lock_timeout`
    seconds behind another scanner this run reports from memory instead of waiting.
    In `stats`, files/files_read/bytes_read/rows/parse_errors/gone/resets/unrecognized/
    pruned describe THIS pass; usage_lines/responses/dup_lines/cross_file_dups are
    cumulative over the index's life; index_warning joins every warning of this run."""
    roots = list(roots or DEFAULT_ROOTS)
    index_path = index_path or DEFAULT_INDEX_PATH
    with _sf.state_lock(index_path, lock_timeout) as held:
        idx, warnings, writable = _load_index(index_path, roots)
        seen, walk = _walk(idx, roots)
        added = _ensure_coverage(idx)
        changed = added or any(walk[k] for k in ("files_read", "gone", "resets", "pruned"))
        warnings += _persist(index_path, idx, held, writable and changed)
    stats = dict(walk, **idx["stats"], index_warning="; ".join(warnings) or None)
    return {"idx": idx, "provisional": _provisional(idx, seen), "stats": stats}


# ---- the full rebuild (feature_performance_report, Phase 2) ------------------------
_PKG_DIR = os.path.dirname(os.path.abspath(__file__))
# The modules whose code decides what the usage index holds: a change to either makes the
# next performance run rebuild it (its fingerprint, recorded in `rebuilt`, no longer matches).
USAGE_CODE = [os.path.join(_PKG_DIR, n) for n in ("transcripts.py", "cost.py")]


def usage_fingerprint():
    """The usage index's code fingerprint (statefile.code_fingerprint over USAGE_CODE)."""
    return _sf.code_fingerprint(USAGE_CODE)


def _fresh_walk(roots):
    idx = _fresh_index(roots)
    _seen, walk = _walk(idx, roots)
    _ensure_coverage(idx)
    return idx, walk


def _keep_coverage(fresh, old):
    """coverage_from records what had already been deleted at the FIRST build, which a cold
    build cannot see: a rebuild keeps the old index's value; the fresh one applies only when
    there is no old index. (Not the later of the two: once the index holds days older than
    today - retention, the rebuild keeps them, and a later coverage would hide their shares.)"""
    if old and old.get("coverage_from"):
        fresh["coverage_from"] = old["coverage_from"]


def rebuild_usage_index(roots=None, index_path=None, reason="forced",
                        lock_timeout=_sf.REBUILD_LOCK_S):
    """Rebuild the usage index from scratch (statefile.rebuild_state): days before the
    retention horizon are kept from the old index, coverage_from keeps the old index's
    value (the fresh one only when there is no old index), and the old file is kept as
    `.pre-rebuild.bak`. Returns {"status", "scan" (the scan the
    aggregators read, or None when busy/refused), "notes", "warnings", "rebuilt"}."""
    roots = list(roots or DEFAULT_ROOTS)
    index_path = index_path or DEFAULT_INDEX_PATH
    job = {"build": _fresh_walk, "table": "buckets", "adjust": _keep_coverage,
           "horizon": _sf.retention_horizon(_retention_days()), "reason": reason,
           "empty": not _tx.discover(roots), "fingerprint": usage_fingerprint()}
    out = _sf.rebuild_state(index_path, _INDEX_SPEC, roots, job, lock_timeout)
    idx, scan = out["state"], None
    if idx is not None:
        warning = "; ".join(out["warnings"]) or None
        stats = dict(out["walk"], **idx["stats"], index_warning=warning)
        scan = {"idx": idx, "stats": stats,
                "provisional": _provisional(idx, _sf.SeenSet.unpack(idx["seen"]))}
    return {"status": out["status"], "scan": scan, "notes": out["notes"],
            "warnings": out["warnings"], "rebuilt": (idx or {}).get("rebuilt")}


# ---- aggregation -----------------------------------------------------------------

def _iter_buckets(scan):
    for store in (scan["idx"]["buckets"], scan["provisional"]):
        for day, per_key in store.items():
            for key, c in per_key.items():
                yield day, key, c


def _summarize(grouped):
    """{bucket key: counters} -> the usage shape price_claude and the views read."""
    models, by_kind, by_project, groups = {}, {}, {}, []
    for key, c in grouped.items():
        dims = dict(zip(_DIMS, json.loads(key)))
        groups.append(dict(_blank(), **c, **dims))
        for store, name in ((models, dims["model"]), (by_kind, dims["kind"]),
                            (by_project, dims["project"])):
            _add(store.setdefault(name, _blank()), c)
    return {"models": models, "groups": groups, "by_kind": by_kind, "by_project": by_project}


def scan_claude_usage(roots=None, index_path=None, days=None, _scan=None):
    """Token totals from Claude Code's transcripts: main sessions, subagents and
    workflows, one count per API response.

    INCREMENTAL: transcripts are append-only, so the index remembers each file's size and
    how far it was read, and a rescan reads only the new tail. Totals live in GLOBAL
    per-day buckets (model, kind, project, session, workflow, speed, tier, geo), so any
    window can be computed later and a transcript deleted by Claude Code's cleanup keeps
    its history. Returns per-model counters (`models`), dimensioned `groups`, `by_kind`,
    `by_project`, the transcript count (`files`), the days with data, and scan `stats`.
    """
    scan = _scan or _scan_index(roots, index_path)
    cut, grouped, days_seen = _cutoff(days), {}, set()
    for day, key, c in _iter_buckets(scan):
        if cut and (day == "unknown" or day < cut):
            continue
        days_seen.add(day)
        _add(grouped.setdefault(key, {}), c)
    usage = _summarize(grouped)
    found = sum(scan["stats"]["files"].values())
    has_history = bool(scan["idx"]["buckets"] or scan["provisional"])
    usage.update(files=found, days=sorted(days_seen), transcripts_found=found > 0 or has_history,
                 window_days=days, stats=scan["stats"],
                 coverage_from=scan["idx"].get("coverage_from"))
    return usage


def reread_factor(usage):
    """How many times the average cached token is read back — MEASURED, not assumed.
    0.0 when nothing was ever cached, which callers treat as 'no amplification'."""
    reads = sum(c["cache_read"] for c in usage["models"].values())
    writes = sum(c["cache_1h"] + c["cache_5m"] for c in usage["models"].values())
    return (reads / writes) if writes else 0.0


def _rate(model, pricing):
    """(rate, canonical id) for a model id: the exact id first, then the id without a
    trailing -YYYYMMDD (claude-haiku-4-5-20251001 is claude-haiku-4-5). (None, model)
    when neither has a rate, so an unpriced model keeps its raw id in the report."""
    rates = pricing["rates"]
    if model in rates:
        return rates[model], model
    base = _DATE_SUFFIX.sub("", model)
    if base in rates:
        return rates[base], base
    return None, model


def _read_mult(rate, pricing):
    """That model's own cache-read multiplier, else the global [cache] read."""
    return rate.get("cache_read", pricing["cache"]["read"])


def _usd_of(c, rate, pricing, speed=None):
    """USD for one counter block at one rate. Fast mode multiplies every token class."""
    cache = pricing["cache"]
    mult = pricing["speed"]["fast"] if speed == "fast" else 1.0
    return mult * (c["input"] * rate["input"]
                   + c["output"] * rate["output"]
                   + c["cache_read"] * rate["input"] * _read_mult(rate, pricing)
                   + c["cache_5m"] * rate["input"] * cache["write_5m"]
                   + c["cache_1h"] * rate["input"] * cache["write_1h"]) / 1e6


def _bump(d, key, value):
    d[key] = d.get(key, 0) + value


def _price_groups(usage):
    """The rows to price: the scanner's dimensioned groups when present, otherwise one
    standard-speed row per model (the shape monthly() and older callers pass)."""
    groups = usage.get("groups")
    if groups is not None:
        return groups
    return [dict(c, model=m) for m, c in usage["models"].items()]


def price_claude(usage, pricing):
    """USD per model, per session kind and per project, plus the total. A model with no
    configured rate is NOT counted as free: its token volume is returned in `unpriced`,
    with `unpriced_share` (fraction of all tokens), so the report can say so. Web searches
    bill per request, which a token table cannot price; they come back as a count."""
    out = {"per_model": {}, "per_kind": {}, "per_project": {}, "unpriced": {}, "total": 0.0}
    tokens_all = web = 0
    for g in _price_groups(usage):
        toks = sum(g.get(k, 0) for k in _TOKENS)
        tokens_all += toks
        web += g.get("web_search", 0)
        rate, canon = _rate(g["model"], pricing)
        if rate is None:
            if toks:
                _bump(out["unpriced"], canon, toks)
            continue
        usd = _usd_of(g, rate, pricing, g.get("speed"))
        _bump(out["per_model"], canon, usd)
        if g.get("kind"):
            _bump(out["per_kind"], g["kind"], usd)
        if g.get("project"):
            _bump(out["per_project"], g["project"], usd)
        out["total"] += usd
    out["unpriced_share"] = (sum(out["unpriced"].values()) / tokens_all) if tokens_all else 0.0
    out["unpriced_web_searches"] = web
    return out


def _offset_basis(priced, factor, pricing):
    """Which rate the offset is priced at, and how far to trust it. Shared by report_data
    and monthly so the two can never disagree again.

    The model is whichever PRICED model did the most spending (using the cheapest, or a
    hardcoded one, would be a thumb on the scale). A token that enters context is written
    to cache once and read back `factor` times, so avoiding it avoids
    write_1h + factor x THAT model's read multiplier; with nothing cached the floor is one
    read. When some usage had no rate, the dominant priced model may not be the real one,
    so a caveat names the model actually used."""
    dominant = max(priced["per_model"], key=priced["per_model"].get, default=None)
    model = dominant or FALLBACK_OFFSET_MODEL
    rate, _ = _rate(model, pricing)
    amp = (pricing["cache"]["write_1h"] + factor * _read_mult(rate, pricing)) if factor else 1.0
    caveat = None
    if priced["unpriced"]:
        names = ", ".join(sorted(priced["unpriced"]))
        caveat = (f"{priced['unpriced_share'] * 100:.1f}% of tokens are on models with no rate "
                  f"({names}): Claude spend is understated, and the offset is priced at "
                  f"{model} without them, so it is incomplete too.")
    return {"model": model, "basis": "dominant" if dominant else "fallback",
            "in_rate": rate["input"], "amplification": amp, "caveat": caveat}


# ---- IgorLM's own ledger --------------------------------------------------------

def _ledger_rows(path):
    """Each parsed ledger row (a JSON object); blank and unparseable lines are skipped."""
    if not os.path.isfile(path):
        return
    with open(path, errors="replace") as f:
        for line in f:
            if not line.strip():
                continue
            row = _parsed(line)
            if isinstance(row, dict):
                yield row


def ledger_totals(path=None, days=None):
    """IgorLM's own ledger summed over the window: calls, failures, avoided tokens."""
    cut, t = _cutoff(days), {k: 0 for k in
                             ("calls", "failed", "avoided", "local_in", "local_out",
                              "bytes", "ms")}
    for e in _ledger_rows(path or DEFAULT_LEDGER_PATH):
        if cut:
            ts = e.get("ts")
            if not ts or _dt.date.fromtimestamp(ts).isoformat() < cut:
                continue
        if e.get("ok", True) is False:
            t["failed"] += 1
            continue
        t["calls"] += 1
        t["avoided"] += e.get("est_claude_tokens_avoided") or 0
        t["local_in"] += e.get("prompt_tokens") or 0
        t["local_out"] += e.get("completion_tokens") or 0
        t["bytes"] += e.get("source_bytes") or 0
        t["ms"] += e.get("ms") or 0
    return t


# ---- the report ------------------------------------------------------------------

def report_data(days=30, roots=None, index_path=None, ledger_path=None, pricing_path=None,
                _scan=None, _pricing=None):
    """Every figure the views show, for one window. `_scan`/`_pricing` let a renderer
    reuse one scan and one pricing load across report_data and monthly."""
    pricing = _pricing or load_pricing(pricing_path)
    usage = scan_claude_usage(days=days, _scan=_scan or _scan_index(roots, index_path))
    led = ledger_totals(path=ledger_path, days=days)
    priced = price_claude(usage, pricing)
    factor = reread_factor(usage)
    basis = _offset_basis(priced, factor, pricing)
    offset_usd = led["avoided"] * basis["in_rate"] * basis["amplification"] / 1e6
    gpu_hours = led["ms"] / 3_600_000
    igorlm_usd = _gpu_usd(led["ms"], pricing)
    d = {
        "window_days": days, "billing": pricing["billing"],
        "rates_asof": pricing["rates_asof"], "transcripts_found": usage["transcripts_found"],
        "claude_usd": priced["total"], "per_model": priced["per_model"],
        "unpriced": priced["unpriced"], "usage": usage["models"],
        "per_kind": priced["per_kind"], "scan_stats": usage["stats"],
        "unpriced_share": priced["unpriced_share"],
        "unpriced_web_searches": priced["unpriced_web_searches"],
        "reread_factor": factor, "amplification": basis["amplification"],
        "offset_model": basis["model"], "offset_basis": basis["basis"],
        "offset_caveat": basis["caveat"], "offset_usd": offset_usd,
        "igorlm_usd": igorlm_usd, "net_usd": offset_usd - igorlm_usd,
        "offset_pct": (offset_usd / priced["total"] * 100) if priced["total"] else 0.0,
        "ledger": led, "gpu_hours": gpu_hours,
    }
    d["per_project"] = _top(priced["per_project"], 10)
    # A window that starts before the index's coverage has truncated spend (see _month_row).
    cov, cut = usage["coverage_from"], _cutoff(days)
    d.update(coverage_from=cov, partial=bool(cov) and (cut is None or cut < cov))
    d["effectiveness"] = _effectiveness(days, roots, index_path, ledger_path)
    d["warnings"], d["caveats"] = _caveats(d)
    return d


def _effectiveness(days, roots, index_path, ledger_path):
    """The Effectiveness section's data. Its index sits beside the usage index (or at
    IGORLM_EFF_INDEX); this path never cold-builds it and never lets it break the cost
    report: any failure comes back as an "error" status, which _notes turns into a caveat."""
    try:
        from igorlm import effectiveness as _eff      # lazy: it imports cost lazily too
        return _eff.report_data(days=days, roots=roots, ledger_path=ledger_path,
                                index_path=_eff.index_path_for(None, index_path),
                                allow_cold=False)
    except Exception as e:                              # the cost figures must still render
        return {"index": {"status": "error", "warnings": [f"{type(e).__name__}: {e}"]}}


def _top(values, n):
    """The n largest entries, with the rest folded into "other"."""
    ranked = sorted(values.items(), key=lambda kv: -kv[1])
    out = dict(ranked[:n])
    if len(ranked) > n:
        out["other"] = sum(v for _, v in ranked[n:])
    return out


def _caveats(d):
    """(warnings, notes): the honesty copy, written once and printed by BOTH views.

    Warnings are everything the figures could NOT account for: unpriced models, unpriced
    web searches, transcripts of an unknown shape, an unmodelled long-context tier, an
    index problem. Each used to be shown in one view or neither; a quantity the report
    cannot price must be visible wherever the report is read. Notes say how to read it."""
    return _warnings(d), _notes(d)


def _warnings(d):
    st, out = d["scan_stats"], []
    if st.get("index_warning"):
        out.append(st["index_warning"])
    for m, toks in sorted(d["unpriced"].items(), key=lambda kv: -kv[1]):
        out.append(f"{m}: {toks:,} tokens unpriced (no rate — excluded, not free)")
    if d["offset_caveat"]:
        out.append(d["offset_caveat"])
    if d["unpriced_web_searches"]:
        out.append(f"{d['unpriced_web_searches']:,} web searches are not priced (they bill "
                   "per request, not per token)")
    n = st.get("unrecognized", 0)
    if n:
        out.append(f"{n} .jsonl under session directories matched no known transcript shape "
                   f"and {'is' if n == 1 else 'are'} not counted: Claude Code's layout may "
                   "have changed")
    return out + _long_context_warnings(d["usage"])


def _long_context_warnings(models):
    """EC-18: prompts over 100K tokens on a model whose long-context tier is not priced."""
    return [f"{c['big_prompt']:,} {m} requests had prompts over 100K tokens, which bill at a "
            "long-context rate not modelled here: their cost is understated"
            for m, c in sorted(models.items())
            if _DATE_SUFFIX.sub("", m) in LONG_CONTEXT_TIER_MODELS and c.get("big_prompt")]


def _effectiveness_notes(d):
    """The caveat that names an Effectiveness failure (FR-13), if there was one. It names
    the error only: `--build` is the remedy for a missing index ("not built"), and from
    2026-10-16 it crashed exactly like the scan this caveat reported."""
    info = (d.get("effectiveness") or {}).get("index") or {}
    if info.get("status") != "error":
        return []
    why = "; ".join(info.get("warnings") or ["unknown error"])
    return [f"Effectiveness section unavailable: {why}."]


def _notes(d):
    out = []
    if not d["transcripts_found"]:
        out.append("No Claude transcripts were found, so Claude-side spend is unknown and the "
                   "share cannot be computed.")
    if d["billing"] == "subscription":
        out.append("You are on a subscription, so these are API-EQUIVALENT VALUE — what the "
                   "usage would have cost at API rates, not money off a bill.")
    out += ["Claude spend is measured from its own transcripts (main sessions, subagents and "
            "workflows), one count per API response, per model and cache-aware; cache "
            "traffic is most of it.",
            f"Rates are a cached table (as of {d['rates_asof']}) — verify against live "
            "pricing before quoting the dollars.",
            "The avoided figure is an UPPER BOUND estimate (digest credits all source bytes): "
            "it multiplies the ledger's estimated avoided tokens by the re-read factor "
            f"measured here ({d['reread_factor']:.1f}×), at {d['offset_model']} rates.",
            "IgorLM's own GPU energy is already subtracted from Net.",
            "Claude Code deletes transcripts after 30 days by default. The index keeps what "
            "it has seen, but usage deleted before the index first saw it cannot be rebuilt."]
    out += _effectiveness_notes(d)
    if d["offset_basis"] == "fallback" and d["ledger"]["calls"]:
        out.append(f"No priced Claude usage in this window, so the offset assumes "
                   f"{d['offset_model']} rates.")
    return out


def _gpu_usd(ms, pricing):
    """What IgorLM's own generation cost in GPU energy: hours x watts x power price."""
    local = pricing["local"]
    return ms / 3_600_000 * (local["gpu_watts"] / 1000.0) * local["usd_per_kwh"]


def _ledger_by_month(path=None):
    """{"YYYY-MM": {"calls", "avoided", "ms"}} from the ledger; failed calls are skipped."""
    led = {}
    for row in _ledger_rows(path or DEFAULT_LEDGER_PATH):
        if not row.get("ts"):
            continue
        m = led.setdefault(_dt.date.fromtimestamp(row["ts"]).isoformat()[:7],
                           {"calls": 0, "avoided": 0, "ms": 0})
        if row.get("ok", True) is False:
            continue
        m["calls"] += 1
        m["avoided"] += row.get("est_claude_tokens_avoided") or 0
        m["ms"] += row.get("ms") or 0
    return led


def _month_row(month, grouped, led, pricing, coverage_from=None):
    """One month's figures. A month that starts before the index's coverage is PARTIAL:
    Claude Code had deleted part of its transcripts before tracking began, so its spend is
    truncated while its ledger side is complete, and its share would be overstated. Its
    share is therefore None (shown as —); the measured offset is still reported."""
    usage = _summarize(grouped)
    priced = price_claude(usage, pricing)
    factor = reread_factor(usage)
    basis = _offset_basis(priced, factor, pricing)
    led = led or {"calls": 0, "avoided": 0, "ms": 0}
    ms_usd = _gpu_usd(led["ms"], pricing)
    offset = (led["avoided"] * basis["in_rate"] * basis["amplification"] / 1e6
              if led["calls"] else None)
    partial = bool(coverage_from) and f"{month}-01" < coverage_from
    return {
        "month": month, "claude_usd": priced["total"],
        "per_model": priced["per_model"], "per_kind": priced["per_kind"],
        "unpriced": priced["unpriced"], "offset_model": basis["model"], "offset_usd": offset,
        "igorlm_usd": ms_usd if led["calls"] else None,
        "net_usd": (offset - ms_usd) if offset is not None else None,
        "calls": led["calls"], "avoided": led["avoided"], "reread_factor": factor,
        "partial": partial, "share_pct": _month_share(offset, priced["total"], partial),
    }


def _month_share(offset, total, partial):
    """The offset as % of spend; None when either is missing or zero, or when the month is
    partial (its spend is truncated, so the share would be overstated)."""
    if partial or not (offset and total):
        return None
    return offset / total * 100


def monthly(roots=None, index_path=None, ledger_path=None, pricing_path=None,
            _scan=None, _pricing=None):
    """Per-month rollup: what Claude cost, and what IgorLM kept off that bill.

    Free of a rescan — the transcript index already stores per-day buckets, so months are
    a pure regroup. Each month's amplification uses THAT month's own re-read factor, not a
    global one, because the factor moves with how you worked that month.

    `partial` marks a month that starts before the index's `coverage_from`; its share is
    None (see _month_row). `offset_usd` is None for a month with no IgorLM calls at all.
    That distinction is the point: before 2026-08 the tool did not exist, and rendering
    that as "$0.00 saved" would report the absence of a measurement as a measurement of
    zero. A month that DID make calls and avoided nothing is a real 0.0.
    """
    pricing = _pricing or load_pricing(pricing_path)
    scan = _scan or _scan_index(roots, index_path)
    per_month = {}
    for day, key, c in _iter_buckets(scan):
        if day != "unknown":
            _add(per_month.setdefault(day[:7], {}).setdefault(key, {}), c)
    led = _ledger_by_month(ledger_path)
    cov = scan["idx"].get("coverage_from")
    return [_month_row(month, per_month.get(month, {}), led.get(month), pricing, cov)
            for month in sorted(set(per_month) | set(led))]


def _stacked_bar(parts, max_total, width, colour=False, mode="dark", slots=None):
    """A stacked bar in text: one run of blocks per part, in fixed slot order. A non-zero
    part is never rendered as nothing — it gets the thin left edge — because a bar that
    vanishes reads as absence."""
    total = sum(v for v in parts if v)
    if max_total <= 0:
        return ""
    slots = slots if slots is not None else list(range(len(parts)))
    cells = int(round(total / max_total * width)) if total > 0 else 0
    if total > 0 and cells == 0:
        edge = "\u258f"
        pad = " " * max(0, width - 1)
        return ((_ansi(PALETTE[mode][slots[0] % 8]) + edge + _RESET) if colour else edge) + pad
    segs, used = [], 0
    for i, v in enumerate(parts):
        if not v:
            continue
        n = int(round(v / total * cells)) if total else 0
        if v > 0 and n == 0:
            n = 1
        n = min(n, max(0, cells - used))
        if n == 0 and used >= cells:
            segs.append((i, "\u258f"))          # thin edge: present but sub-cell
            continue
        used += n
        segs.append((i, "\u2588" * n))
    body = "".join((_ansi(PALETTE[mode][slots[i] % 8]) + t + _RESET) if colour else t
                   for i, t in segs)
    pad = " " * max(0, width - used - sum(1 for _, t in segs if t == "\u258f"))
    return body + pad


def _usd(x):
    return f"${x:,.2f}"


def _wrap(text, width, indent="  "):
    """A warning as lines no wider than `width`, continuation lines indented under it."""
    return textwrap.wrap(text, width=width, initial_indent=indent,
                         subsequent_indent=indent + "  ", break_on_hyphens=False)


def _render_inputs(days, roots, index_path, ledger_path, pricing_path):
    """(report_data, monthly, pricing) from ONE scan and ONE pricing load."""
    pricing = load_pricing(pricing_path)
    scan = _scan_index(roots, index_path)
    common = {"ledger_path": ledger_path, "_scan": scan, "_pricing": pricing}
    # roots/index_path ride along so the Effectiveness section reads the same state dir.
    data = report_data(days=days, roots=roots, index_path=index_path, **common)
    return data, monthly(**common), pricing


def _dimmer(col):
    return (lambda text: _DIM + text + _RESET) if col else (lambda text: text)


def _usage_lines(d, pricing, col, width):
    """The "Claude usage" block: the total, the top models with bars, the per-kind split."""
    if not d["transcripts_found"]:
        return ["  ⚠ no Claude transcripts found — Claude-side spend is UNKNOWN, so the",
                "    offset share cannot be computed. Ledger figures only below."]
    L = [f"  {'Claude usage':<22}{'':<33}{_usd(d['claude_usd']):>18}"]
    ranked = sorted(d["per_model"].items(), key=lambda kv: -kv[1])[:6]
    top = ranked[0][1] if ranked else 0
    tslots = slot_map([m for m, _ in ranked], pricing)
    for m, usd in ranked:
        pct = (usd / d["claude_usd"] * 100) if d["claude_usd"] else 0
        bar = _stacked_bar([usd], top, 28, colour=col, slots=[tslots[m]])
        L.append(f"    {m[:20]:<20} {bar} {pct:>4.0f}%  {_usd(usd):>13}")
    if d["per_kind"]:
        split = " · ".join(f"{k} {_usd(d['per_kind'].get(k, 0.0))}" for k in _tx.TRANSCRIPT_KINDS)
        L += _wrap(f"{'by kind':<20} {split}", width, indent="    ")
    return L


def _month_tail(m):
    if m["offset_usd"] is None:
        # The tool did not exist yet. "$0.00" would be a claim; "—" is the truth.
        return f"{'—':>10}        "
    pct = f"{m['share_pct']:>5.1f}%" if m["share_pct"] else "     —"
    return f"{_usd(m['offset_usd']):>10}  {pct}"


def _partial_note(coverage_from):
    """The footnote for a month (or window) that starts before the index's coverage."""
    return (f"* partial: transcripts before {coverage_from} had been deleted by Claude Code "
            "before tracking began, so spend is incomplete and the share is not shown")


def _month_line(m, worst, col):
    bar = _stacked_bar([m["claude_usd"], m["offset_usd"] or 0], worst, 34, colour=col,
                       mode="dark")
    mark = "*" if m["partial"] else " "
    return f"    {m['month']}{mark} {bar} {_usd(m['claude_usd']):>12}  {_month_tail(m)}"


def _month_lines(months, col, avoided_label):
    """Per-month stacked bars: actual spend plus what IgorLM avoided. A partial month is
    marked * and its share shown as — (see _month_row)."""
    if not months:
        return []
    dim = _dimmer(col)
    # The label fills the rows' month and bar columns (4 + 7 + 1 + 1 + 34 + 1 = 48 with its two
    # leading spaces), so the two column labels end where every row's figures end (T-25).
    L = ["", dim(f"  {'per month   cost without IgorLM':<46}{'actual':>12}  {avoided_label:>10}")]
    worst = max((m["claude_usd"] + (m["offset_usd"] or 0)) for m in months) or 1
    L += [_month_line(m, worst, col) for m in months]
    if any(m["offset_usd"] is None for m in months):
        L.append(dim("    — = before IgorLM was installed (not a measurement of zero)"))
    return L


def _head_lines(d, days, width):
    """The title rule, then everything the figures could NOT account for."""
    noun = "API-equivalent value" if d["billing"] == "subscription" else "real dollars"
    span = f"last {days} days" if days else "all time"
    head = f"── IgorLM cost ── {span} · {noun} · rates as of {d['rates_asof']} "
    L = [head + "─" * max(0, width - len(head))]
    for w in d["warnings"]:
        L += _wrap("⚠ " + w, width)
    return L


def _partial_lines(d, months, dim, width):
    """The partial-history footnote, when the window or any month starts before coverage."""
    if not (d["partial"] or any(m["partial"] for m in months)):
        return []
    return [dim(x) for x in _wrap(_partial_note(d["coverage_from"]), width, indent="    ")]


def _offset_lines(d, dim):
    """Offset, IgorLM's own cost and net. A partial window shows its share as —*."""
    known = d["transcripts_found"] and d["claude_usd"]
    share = "  —*" if d["partial"] else f"{d['offset_pct']:>4.1f}%" if known else "   —"
    return ["", f"  {'IgorLM offset':<22}{'':<28}{share}  {_usd(d['offset_usd']):>18}",
            dim(f"  {'IgorLM cost':<22}{'':<33}{_usd(d['igorlm_usd']):>18}"),
            f"  {'net':<22}{'':<33}{_usd(d['net_usd']):>18}",
            dim("  offset is an upper bound — the ledger credits every source byte as avoided")]


def _footer_lines(d, dim, width):
    """The re-read finding, the call counts, then the same notes the HTML carries (the
    cost_report MCP tool returns this text, so the notes must be here too)."""
    L = []
    if d["transcripts_found"]:
        L += ["", f"  context re-read {d['reread_factor']:.1f}×" + dim(
            " — each cached token is read back that many times (measured here)")]
        if d["reread_factor"] > 5:
            L += ["  → your spend is dominated by re-reading your own context, not by",
                  "    reading files: shorter sessions and earlier compaction outrank",
                  "    further offloading."]
    led = d["ledger"]
    L += [dim(f"  calls {led['calls']:,} ok · {led['failed']:,} failed"), ""]
    for note in d["caveats"]:
        L += [dim(x) for x in _wrap("· " + note, width)]
    return L


def _effectiveness_unavailable(d, e):
    """One line and one caveat in place of an Effectiveness section that failed to render."""
    why = f"{type(e).__name__}: {e}"
    d.setdefault("caveats", []).append(f"Effectiveness section unavailable: {why}.")
    return why


def _effectiveness_lines(d, col, width):
    """The Effectiveness section (igorlm/effectiveness.py renders it). A failure there
    costs this report one line, never the report (FR-13)."""
    try:
        from igorlm import effectiveness as _eff
        return [""] + _eff.terminal_lines(d.get("effectiveness") or {}, width=width,
                                          colour=col)
    except Exception as e:                              # the cost figures must still render
        why = _effectiveness_unavailable(d, e)
        return ["", f"── IgorLM effectiveness ── unavailable: {why} "[:width]]


def report(days=30, roots=None, index_path=None, ledger_path=None, pricing_path=None,
           color=None, width=100):
    """The human view. Columns are fixed and every line is capped at `width`, because the
    previous free-flowing text wrapped mid-number in a narrow dialog and was unreadable."""
    d, months, pricing = _render_inputs(days, roots, index_path, ledger_path, pricing_path)
    col = _want_colour(color)
    dim = _dimmer(col)
    avoided = "avoided" if d["billing"] == "subscription" else "saved"
    L = _head_lines(d, days, width) + _usage_lines(d, pricing, col, width)
    L += _offset_lines(d, dim) + _month_lines(months, col, avoided)
    L += _partial_lines(d, months, dim, width) + _effectiveness_lines(d, col, width)
    L += _footer_lines(d, dim, width)
    return "\n".join(line.rstrip() for line in L)


# ---- HTML view -------------------------------------------------------------------
# Self-contained on purpose: no CDN, no webfont, no framework. It is opened from the
# dashboard on a workstation that may be offline, and a chart that needs the network to render is
# a chart that sometimes does not render. Colours are declared once as CSS custom
# properties and referenced by ROLE below, so the light/dark pair swaps in one place.
_CSS = """
  .viz-root { color-scheme: light;
    --surface-1: %(l_surface)s; --surface-2: #f3f2ef;
    --text-primary: %(l_ink)s; --text-secondary: %(l_ink2)s;
    --grid: #e4e3df;
    --series-1: %(l1)s; --series-2: %(l2)s; --series-3: %(l3)s;
    --series-4: %(l4)s; --series-5: %(l5)s; --series-6: %(l6)s; }
  @media (prefers-color-scheme: dark) {
    :root:where(:not([data-theme="light"])) .viz-root { color-scheme: dark;
      --surface-1: %(d_surface)s; --surface-2: #232321;
      --text-primary: %(d_ink)s; --text-secondary: %(d_ink2)s;
      --grid: #343431;
      --series-1: %(d1)s; --series-2: %(d2)s; --series-3: %(d3)s;
      --series-4: %(d4)s; --series-5: %(d5)s; --series-6: %(d6)s; } }
  :root[data-theme="dark"] .viz-root { color-scheme: dark;
    --surface-1: %(d_surface)s; --surface-2: #232321;
    --text-primary: %(d_ink)s; --text-secondary: %(d_ink2)s;
    --grid: #343431;
    --series-1: %(d1)s; --series-2: %(d2)s; --series-3: %(d3)s;
    --series-4: %(d4)s; --series-5: %(d5)s; --series-6: %(d6)s; }
  * { box-sizing: border-box; }
  body { margin: 0; background: var(--surface-1); }
  .viz-root { background: var(--surface-1); color: var(--text-primary);
    font: 14px/1.5 ui-sans-serif, system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
    padding: 28px 16px 48px; max-width: 980px; margin: 0 auto; }
  h1 { font-size: 20px; font-weight: 600; margin: 0 0 4px; letter-spacing: -0.01em; }
  .sub { color: var(--text-secondary); font-size: 13px; margin: 0 0 24px; }
  h2 { font-size: 13px; font-weight: 600; text-transform: uppercase;
       letter-spacing: 0.06em; color: var(--text-secondary);
       margin: 32px 0 12px; }
  .kpis { display: grid; gap: 12px; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); }
  .kpi { background: var(--surface-2); border-radius: 10px; padding: 14px 16px; }
  .kpi .label { color: var(--text-secondary); font-size: 12px; }
  .kpi .value { font-size: 26px; font-weight: 600; letter-spacing: -0.02em;
                margin-top: 2px; font-variant-numeric: tabular-nums; }
  .kpi .note { color: var(--text-secondary); font-size: 11px; margin-top: 2px; }
  .legend { display: flex; flex-wrap: wrap; gap: 6px 18px; margin: 10px 0 0;
            color: var(--text-secondary); font-size: 12px; }
  .legend span { display: inline-flex; align-items: center; gap: 6px; }
  .legend i { width: 10px; height: 10px; border-radius: 3px; display: inline-block; }
  svg { display: block; width: 100%%; height: auto; overflow: visible; }
  svg text { font: 12px/1 ui-sans-serif, system-ui, sans-serif; fill: var(--text-secondary);
             font-variant-numeric: tabular-nums; }
  svg text.val { fill: var(--text-primary); }
  table { border-collapse: collapse; width: 100%%; font-size: 13px; margin-top: 8px;
          font-variant-numeric: tabular-nums; }
  th, td { text-align: right; padding: 7px 10px; border-bottom: 1px solid var(--grid); }
  th:first-child, td:first-child { text-align: left; }
  th { color: var(--text-secondary); font-weight: 600; font-size: 12px; }
  .caveats { color: var(--text-secondary); font-size: 12px; margin-top: 28px;
             border-top: 1px solid var(--grid); padding-top: 14px; }
  .caveats li { margin: 4px 0; }
  .warn { margin: 0 0 20px; padding: 10px 14px 10px 30px; border-radius: 10px;
          background: var(--surface-2); border-left: 3px solid var(--series-2);
          font-size: 13px; }
  .warn li { margin: 3px 0; }
  .foot { color: var(--text-secondary); font-size: 12px; margin: 8px 0 0; }
  #tip { position: fixed; pointer-events: none; opacity: 0; transition: opacity .1s;
         background: var(--text-primary); color: var(--surface-1); font-size: 12px;
         padding: 5px 8px; border-radius: 6px; white-space: nowrap; z-index: 9; }
  @media (max-width: 560px) { .viz-root { padding: 20px 16px 40px; } h1 { font-size: 18px; } }
"""


def slot_map(models, pricing):
    """{model: palette slot} — stable AND collision-free.

    Colour must follow the entity, not its rank: ranking by spend moves with the window,
    and repainting the survivors misleads anyone who learned which colour meant which
    model. So the order is canonical (each model's position in the configured rate table,
    unknown models after it by name), never the spend order.

    Slots are then handed out 1..N across the models actually present, which guarantees
    two co-occurring models never share a hue — a plain modulo could collide
    claude-opus-4-7 with claude-fable-5-1. The same SET of models always yields the same
    assignment; a different set may differ, which is unavoidable with more entities than
    slots and is why the tail folds into "other".
    """
    known = list(pricing["rates"])

    def canonical(m):
        return (0, known.index(m), m) if m in known else (1, 0, m)

    ordered = sorted((m for m in models if m != "other"), key=canonical)
    out = {m: i % 8 for i, m in enumerate(ordered)}
    out["other"] = min(len(ordered), 7)          # the tail bucket keeps its own slot
    return out


def _esc(x):
    """Model names and months come out of files on disk, so they are untrusted text."""
    return (str(x).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
            .replace('"', "&quot;"))


def _bar_path(x, y, w, h, r=4):
    """A bar with only its DATA END rounded; the baseline end stays square so the bar
    reads as anchored rather than floating."""
    r = max(0.0, min(r, w, h / 2))
    if r <= 0:
        return f"M{x:.1f} {y:.1f}h{w:.1f}v{h:.1f}h{-w:.1f}z"
    return (f"M{x:.1f} {y:.1f}h{w - r:.1f}a{r:.1f} {r:.1f} 0 0 1 {r:.1f} {r:.1f}"
            f"v{h - 2 * r:.1f}a{r:.1f} {r:.1f} 0 0 1 {-r:.1f} {r:.1f}h{-(w - r):.1f}z")


def _html_warnings(d):
    """The unaccounted-for list, directly under the subtitle, before any figure."""
    if not d["warnings"]:
        return ""
    return ('<ul class="warn">' + "".join(f"<li>{_esc(w)}</li>" for w in d["warnings"])
            + "</ul>")


def _html_kind_table(d):
    """Spend per session kind. A table, not a chart: three rows need no new hues."""
    if not d["per_kind"]:
        return ""
    total = sum(d["per_kind"].values()) or 1
    rows = "".join(
        f'<tr><td>{_esc(k)}</td><td>{_usd(d["per_kind"].get(k, 0.0))}</td>'
        f'<td>{d["per_kind"].get(k, 0.0) / total * 100:.1f}%</td></tr>'
        for k in _tx.TRANSCRIPT_KINDS)
    return ('<h2>Spend by session kind</h2>\n<table><thead><tr><th>Kind</th>'
            f'<th>Claude spend</th><th>Share</th></tr></thead><tbody>{rows}</tbody></table>')


def _tip_share(m):
    if m["share_pct"] is None:
        return "share not shown: partial month" if m["partial"] else "share unknown"
    return f"{m['share_pct']:.1f}% of that month"


def _share_cell(m):
    # Hoisted rather than nested in the row f-string: reusing the outer quote inside a
    # nested f-string is 3.12-only syntax, and NFR-1 allows python 3.11.
    return "—" if m["share_pct"] is None else f"{m['share_pct']:.1f}%"


def _html_month_table(months, avoided):
    """The table view: required relief for the documented light-mode contrast WARN, and
    the honest home for exact figures, including the per-kind split of each month. A
    partial month is marked * and its share shown as — (see _month_row)."""
    def kinds(m):
        return "".join(f'<td>{_usd(m["per_kind"].get(k, 0.0))}</td>' for k in _tx.TRANSCRIPT_KINDS)

    trs = "".join(
        f'<tr><td>{_esc(m["month"])}{"*" if m["partial"] else ""}</td>'
        f'<td>{_usd(m["claude_usd"])}</td>{kinds(m)}'
        f'<td>{"—" if m["offset_usd"] is None else _usd(m["offset_usd"])}</td>'
        f'<td>{_share_cell(m)}</td><td>{m["calls"]:,}</td><td>{m["reread_factor"]:.1f}×</td></tr>'
        for m in months)
    heads = "".join(f"<th>{k.capitalize()}</th>" for k in _tx.TRANSCRIPT_KINDS)
    return (f'<table><thead><tr><th>Month</th><th>Claude spend</th>{heads}'
            f'<th>{_esc(avoided)}</th><th>Share</th><th>IgorLM calls</th><th>Re-read</th>'
            f'</tr></thead><tbody>{trs}</tbody></table>')


def _html_partial_note(d, months):
    if not (d["partial"] or any(m["partial"] for m in months)):
        return ""
    return f'<p class="foot">{_esc(_partial_note(d["coverage_from"]))}.</p>'


def _effectiveness_html(d):
    """The Effectiveness section of the HTML view (igorlm/effectiveness.py renders it),
    or a one-line notice when that fails (FR-13)."""
    try:
        from igorlm import effectiveness as _eff
        return _eff.html_section(d.get("effectiveness") or {})
    except Exception as e:                              # the cost figures must still render
        why = _effectiveness_unavailable(d, e)
        return f'<h2>Effectiveness</h2>\n<p class="sub">unavailable: {_esc(why)}</p>'


def update_usage_index(roots=None, index_path=None):
    """One incremental scan of the usage index (the background history scan). Returns the
    scan's stats; see _scan_index."""
    return _scan_index(roots, index_path)["stats"]


_TIP_SCRIPT = """<script>
// Hover layer: an SVG chart is interactive by default, so every mark carries its own
// tooltip. No library, no network.
(function () {
  var tip = document.getElementById("tip");
  document.addEventListener("mouseover", function (e) {
    var t = e.target.closest("[data-tip]");
    if (!t) return;
    tip.textContent = t.getAttribute("data-tip");
    tip.style.opacity = "1";
  });
  document.addEventListener("mousemove", function (e) {
    tip.style.left = Math.min(e.clientX + 12, innerWidth - tip.offsetWidth - 8) + "px";
    tip.style.top = (e.clientY + 18) + "px";
  });
  document.addEventListener("mouseout", function (e) {
    if (e.target.closest("[data-tip]")) tip.style.opacity = "0";
  });
})();
</script>"""


def css():
    """The report's stylesheet with the palette and surface roles filled in, light and dark.
    Shared with the performance page (igorlm/perf_render.py)."""
    lp, dp = PALETTE["light"], PALETTE["dark"]
    return _CSS % {"l_surface": SURFACE["light"], "d_surface": SURFACE["dark"],
                   "l_ink": INK["light"][0], "l_ink2": INK["light"][1],
                   "d_ink": INK["dark"][0], "d_ink2": INK["dark"][1],
                   **{f"l{i+1}": lp[i] for i in range(6)},
                   **{f"d{i+1}": dp[i] for i in range(6)}}


def _html_model_share(d, pricing):
    """Model share: ONE horizontal stacked bar (part-to-whole, long category names), and
    its legend. (svg, legend div)."""
    ranked = sorted(d["per_model"].items(), key=lambda kv: -kv[1])
    if len(ranked) > 6:                       # never generate a 7th hue: fold the tail
        tail = sum(v for _, v in ranked[5:])
        ranked = ranked[:5] + [("other", tail)]
    share_total = sum(v for _, v in ranked) or 1
    _slots = slot_map([m for m, _ in ranked], pricing)
    W, H, GAP = 940, 34, 2
    x, share_segs, legend = 0.0, [], []
    # A slice too thin to see reads as an artifact, not as data. Give every non-zero
    # slice a visible floor; the legend carries the exact figure either way.
    MIN_SEG = 6.0
    for i, (m, usd) in enumerate(ranked):
        w = max(MIN_SEG + GAP, usd / share_total * W)
        last = i == len(ranked) - 1
        seg_w = max(MIN_SEG, w - GAP)
        slot = _slots[m] + 1
        share_segs.append(
            f'<path d="{_bar_path(x, 0, seg_w, H, 4 if last else 0)}" '
            f'data-seg-width="{seg_w:.2f}" '
            f'fill="var(--series-{slot})" data-tip="{_esc(m)} — {_usd(usd)} '
            f'({usd / share_total * 100:.1f}%)"/>')
        legend.append(f'<span><i style="background:var(--series-{slot})"></i>'
                      f'{_esc(m)} · {_usd(usd)}</span>')
        x += w
    share_svg = (f'<svg viewBox="0 0 {W} {H}" role="img" '
                 f'aria-label="Claude spend by model">{"".join(share_segs)}</svg>')
    return share_svg, f'<div class="legend">{"".join(legend)}</div>'


def _html_months_chart(months, avoided_label):
    """The per-month chart and its legend. (svg, legend div)."""
    GAP = 2
    # Monthly: stacked horizontal bars, ONE axis, one unit (USD). Actual spend plus
    # what IgorLM avoided = what the month would have cost. Plotting spend and offset on
    # two scales would be a dual-axis chart, which invents a relationship.
    ROW, LABEL, AXIS = 30, 62, 92
    plot = 940 - LABEL - AXIS
    worst = max([(m["claude_usd"] + (m["offset_usd"] or 0)) for m in months] or [1]) or 1
    rows, ticks = [], []
    for i, m in enumerate(months):
        y = i * ROW + 6
        a_len = m["claude_usd"] / worst * plot
        o_len = (m["offset_usd"] or 0) / worst * plot
        segs = [f'<path d="{_bar_path(LABEL, y, max(1.0, a_len - (GAP if o_len else 0)), 18, 0 if o_len else 4)}" '
                f'fill="var(--series-1)" data-tip="{_esc(m["month"])} actual spend — {_usd(m["claude_usd"])}"/>']
        if o_len:
            segs.append(
                f'<path d="{_bar_path(LABEL + a_len, y, max(1.0, o_len), 18, 4)}" '
                f'fill="var(--series-2)" data-tip="{_esc(m["month"])} avoided — '
                f'{_usd(m["offset_usd"])} ({_tip_share(m)})"/>')
        tail = "—" if m["offset_usd"] is None else _usd(m["offset_usd"])
        rows.append(
            f'<g data-month="{_esc(m["month"])}" data-bar-length="{a_len:.2f}">'
            f'<text x="0" y="{y + 13}">{_esc(m["month"])}{"*" if m["partial"] else ""}</text>'
            f'{"".join(segs)}'
            f'<text class="val" x="940" y="{y + 13}" text-anchor="end">{_esc(tail)}</text></g>')
    for frac in (0.5, 1.0):                   # hairline, recessive, never dashed
        gx = LABEL + plot * frac
        ticks.append(f'<line x1="{gx:.1f}" y1="0" x2="{gx:.1f}" y2="{len(months) * ROW}" '
                     f'stroke="var(--grid)" stroke-width="1"/>'
                     f'<text x="{gx:.1f}" y="{len(months) * ROW + 14}" text-anchor="middle">'
                     f'{_usd(worst * frac)}</text>')
    months_svg = (f'<svg viewBox="0 0 940 {len(months) * ROW + 22}" role="img" '
                  f'aria-label="Cost per month, actual spend plus what IgorLM avoided">'
                  f'{"".join(ticks)}{"".join(rows)}</svg>')

    month_legend = (f'<div class="legend"><span><i style="background:var(--series-1)"></i>'
                    f'Actual Claude spend</span><span>'
                    f'<i style="background:var(--series-2)"></i>{_esc(avoided_label)}</span>'
                    f'<span>— = before IgorLM existed (not a measured zero)</span></div>')
    return months_svg, month_legend


def render_html(days=30, roots=None, index_path=None, ledger_path=None, pricing_path=None):
    """The self-contained HTML view (inline SVG, no network): KPI tiles, spend by model and
    by session kind, the month chart and table, and the same warnings and notes as the
    terminal. Takes the same arguments as report()."""
    d, months, _pricing = _render_inputs(days, roots, index_path, ledger_path, pricing_path)
    sub = d["billing"] == "subscription"
    noun = "API-equivalent value" if sub else "real dollars"
    avoided_label = "Avoided by IgorLM" if sub else "Saved by IgorLM"
    span = f"last {days} days" if days else "all time"

    # ---- KPI row. The headline figures are numbers, not charts (a one-bar bar chart
    # would be the wrong form for a single value).
    kpis = [("Claude usage", _usd(d["claude_usd"]),
             "at API rates" if sub else "billed"),
            (avoided_label.replace(" by IgorLM", ""), _usd(d["offset_usd"]),
             "share not shown (partial history)*" if d["partial"]
             else f"{d['offset_pct']:.1f}% of Claude" if d["claude_usd"] else "share unknown"),
            ("Net", _usd(d["net_usd"]), f"after {_usd(d['igorlm_usd'])} of GPU power"),
            ("Context re-read", f"{d['reread_factor']:.1f}×", "measured on this host")]
    kpi_html = "".join(
        f'<div class="kpi"><div class="label">{_esc(l)}</div>'
        f'<div class="value">{_esc(v)}</div><div class="note">{_esc(n)}</div></div>'
        for l, v, n in kpis)

    share_svg, legend_div = _html_model_share(d, _pricing)
    months_svg, month_legend = _html_months_chart(months, avoided_label)
    table = _html_month_table(months, avoided_label.replace(" by IgorLM", ""))
    caveats = "".join(f"<li>{_esc(c)}</li>" for c in d["caveats"])

    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
{_favicon.link_tag()}<title>IgorLM cost</title>
<style>{css()}</style></head>
<body><div class="viz-root">
<h1>IgorLM cost</h1>
<p class="sub">{_esc(span)} &middot; {_esc(noun)} &middot; rates as of {_esc(d['rates_asof'])}</p>
{_html_warnings(d)}
<div class="kpis">{kpi_html}</div>
<h2>Claude spend by model</h2>
{share_svg}
{legend_div}
{_html_kind_table(d)}
<h2>Per month &mdash; actual spend plus what IgorLM avoided</h2>
{months_svg}
{month_legend}
<h2>The numbers</h2>
{table}
{_html_partial_note(d, months)}
{_effectiveness_html(d)}
<ul class="caveats">{caveats}</ul>
</div><div id="tip"></div>
{_TIP_SCRIPT}</body></html>
"""


DEFAULT_HTML_PATH = os.path.expanduser("~/.local/state/igorlm/cost-report.html")


def open_in_browser(path):
    """Hand a file to the desktop (xdg-open, else gio). Silent when there is no opener or no
    desktop: a headless host still gets the file. Shared with the performance report."""
    import subprocess
    opener = shutil.which("xdg-open") or shutil.which("gio")
    if opener:
        try:
            subprocess.Popen([opener, path] if opener.endswith("xdg-open")
                             else [opener, "open", path],
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except Exception:
            pass


def write_html(path=None, open_it=True, **kw):
    """Render to a file and (by default) hand it to the desktop. Returns the path."""
    path = path or DEFAULT_HTML_PATH
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(render_html(**kw))
    if open_it:
        open_in_browser(path)
    return path


def main(argv):
    """`igorlmctl cost` / `python3 igorlm/cost.py`: terminal report by default, or
    --json / --html [PATH]; --days N or --all picks the window. Returns the exit code."""
    days, as_json, as_html, html_path, colour, open_it = 30, False, False, None, None, True
    i = 1
    while i < len(argv):
        a = argv[i]
        if a in ("--days", "-d") and i + 1 < len(argv):
            i += 1
            days = int(argv[i])
        elif a == "--all":
            days = None
        elif a == "--json":
            as_json = True
        elif a == "--html":
            as_html = True
            if i + 1 < len(argv) and not argv[i + 1].startswith("-"):
                i += 1
                html_path = argv[i]
        elif a == "--no-open":
            open_it = False
        elif a == "--no-color":
            colour = False
        elif a == "--color":
            colour = True
        else:
            print("usage: cost.py [--days N | --all] [--json] [--html [PATH]] "
                  "[--no-open] [--color|--no-color]", file=sys.stderr)
            return 2
        i += 1
    if as_json:
        print(json.dumps(report_data(days=days), indent=2, default=str))
    elif as_html:
        path = write_html(path=html_path, open_it=open_it, days=days)
        print(f"cost report written to {path}" + ("" if open_it else " (not opened)"))
    else:
        print(report(days=days, color=colour))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
