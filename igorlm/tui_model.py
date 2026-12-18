"""The Settings TUI's pure state and reducer (feature_settings_tui Phase 2, FR-1, FR-10..FR-12).

`reduce(state, event) -> (state, [effect])` is the whole behaviour; nothing here does I/O, so
every behaviour is a plain function call in tests. Events are normalised keys (`normalise()`
turns a raw input burst into key names), API results, ticks, resizes and the view's viewport
report. Effects are `Fetch`/`Post` (run by the terminal layer's one worker thread through
settings_client), `Quit` and `Redraw`. The reducer never mutates its input state.

The GUI's shell maps onto it one to one (settings_page.html): tabs in settings_client.PANELS
order, manual activation on the rail, Models loaded once, the other three tabs re-fetched each
time they are shown. Two data sources feed the tabs: /settings/api/state (Models) and
/settings/api/catalog (Model catalog, LM Studio, About). Each source tracks its own
"IgorLM is not answering" condition and retries with backoff (D-T4 = A).

One keymap table (KEYMAP) drives both dispatch and the help overlay (FR-10); no binding needs a
modifier key except the optional Shift-Tab and Ctrl-L. Every API string is passed through
`sanitize()` here, where the state is built, so the view never sees a raw string (NFR-5).
Stdlib only (NFR-1).
"""
from __future__ import annotations

import copy
import dataclasses
import re
import textwrap
import unicodedata
from typing import Any, Callable, NamedTuple

from igorlm import settings_client as sc

TABS = sc.PANELS
TAB_IDS = tuple(ident for ident, _label in TABS)
SOURCE_OF = {"models": "state", "catalog": "catalog", "lmstudio": "catalog", "about": "catalog"}
PATHS = {"state": "/settings/api/state", "catalog": "/settings/api/catalog"}
SELECTION_PATH, TEST_PATH = "/settings/api/selection", "/settings/api/test"
BACKOFF_S = (2, 4, 8, 15)                   # D-T4: then 15 s for as long as it stays down
ZONES = {"models": ("rail", "list", "candidates", "options"), "catalog": ("rail", "cards"),
         "lmstudio": ("rail", "text"), "about": ("rail", "text")}
NOT_ANSWERING = "IgorLM is not answering"
PAGE_MARGIN = 6                             # rows that are not panel body (title, hint, ...)


# ---- events and effects ---------------------------------------------------------------------
class Key(NamedTuple):
    """A normalised key name (see normalise())."""
    name: str


class Result(NamedTuple):
    """The answer to the Fetch/Post with request id `rid`."""
    rid: int
    result: sc.Result


class Tick(NamedTuple):
    """The clock (time.monotonic() seconds): drives the retry backoff."""
    now: float


class Resize(NamedTuple):
    rows: int
    cols: int


class Viewport(NamedTuple):
    """The view's report of tab `tab`'s scroll offset and its maximum, after a frame."""
    tab: str
    offset: int
    max_offset: int


class Fetch(NamedTuple):
    rid: int
    path: str


class Post(NamedTuple):
    rid: int
    path: str
    body: dict[str, Any]


class Quit(NamedTuple):
    """Leave the TUI now."""


class Redraw(NamedTuple):
    """Repaint the whole terminal (Ctrl-L)."""


Event = Key | Result | Tick | Resize | Viewport
Effect = Fetch | Post | Quit | Redraw


# ---- state ----------------------------------------------------------------------------------
@dataclasses.dataclass
class Source:
    """One API source: its payload, and whether IgorLM answers it.

    Attributes:
        data: the last good payload (sanitized), or None.
        down: why IgorLM is not answering, or None.
        error: the last non-down error (an HTTP status or the daemon's error), or None.
        attempt: retries so far while down (indexes BACKOFF_S).
        retry_at: when the next automatic retry is due, or None.
        rid: the request in flight for this source, or None.
    """
    data: dict | None = None
    down: str | None = None
    error: str | None = None
    attempt: int = 0
    retry_at: float | None = None
    rid: int | None = None


@dataclasses.dataclass
class Overlay:
    """The help, a confirmation, or the line editor, drawn over the panel."""
    kind: str                                  # "help" | "confirm" | "editor"
    text: str = ""                             # the question, or the editor's prompt
    action: str = ""                           # what a confirmation or an editor commits
    scroll: int = 0
    value: str = ""                            # the editor's text
    cursor: int = 0
    target: str = ""                           # the entry the editor edits, by name


@dataclasses.dataclass
class Buffer:
    """The Models tab's edit buffer, as models.html's setState() builds it."""
    rows: list[dict]                           # [{"entry": selection entry, "item": model row}]
    candidates: list[dict]
    spreads: list[str]
    visions: list[str | None]
    spread: str | None
    vision: str | None
    conn: str
    conn_default: str
    dirty: bool = False
    sel: int = 0
    cand: int = 0
    opt: int = 0
    messages: list[tuple[str, str]] = dataclasses.field(default_factory=list)
    test_result: str = ""
    save_rid: int | None = None
    test_rid: int | None = None


@dataclasses.dataclass
class State:
    """Everything the view draws and the reducer changes."""
    tab: int
    rows: int
    cols: int
    now: float = 0.0
    ascii_only: bool = False
    rail: int = 0
    focus: str = "rail"
    sources: dict[str, Source] = dataclasses.field(
        default_factory=lambda: {"state": Source(), "catalog": Source()})
    buffer: Buffer | None = None
    overlay: Overlay | None = None
    pending: dict[int, str] = dataclasses.field(default_factory=dict)
    next_rid: int = 1
    scroll: dict[str, int] = dataclasses.field(default_factory=dict)
    max_scroll: dict[str, int] = dataclasses.field(default_factory=dict)
    follow: bool = True
    card: int = 0
    expanded: list[str] = dataclasses.field(default_factory=list)
    flash: str = ""


# ---- sanitize (NFR-5) ----------------------------------------------------------------------
_SEQUENCES = re.compile(r"""
    (?:\x1b\[|\x9b)[0-?]*[ -/]*[@-~]                              # CSI
  | (?:\x1b\]|\x9d)[^\x07\x1b\x9c]*(?:\x07|\x1b\\|\x9c)?          # OSC
  | (?:\x1b[PX^_]|[\x90\x98\x9e\x9f])[^\x1b\x9c]*(?:\x1b\\|\x9c)?  # DCS, SOS, PM, APC
  | \x1b[ -/]*[0-~]?                                              # any other escape
""", re.VERBOSE)
_CONTROLS = re.compile(r"[\x00-\x09\x0b-\x1f\x7f-\x9f]")
# Invisible or reordering code points (bidi overrides, zero-width, line separators, private
# use, unassigned): they would break the cell arithmetic or reorder text on a bidi terminal.
_INVISIBLE = ("Cf", "Zl", "Zp", "Cs", "Co", "Cn")


def sanitize(text: str) -> str:
    """`text` without terminal escape sequences, C0/C1 controls or invisible format
    characters. Newlines stay (the view splits on them); a tab becomes a space. The TUI's
    equivalent of the page's textContent."""
    text = _CONTROLS.sub("", _SEQUENCES.sub("", text).replace("\t", " "))
    return "".join(c for c in text if unicodedata.category(c) not in _INVISIBLE)


def sanitize_tree(obj: Any) -> Any:
    """`obj` (a JSON value) with every string, keys included, sanitize()d."""
    if isinstance(obj, dict):
        return {sanitize(str(k)): sanitize_tree(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [sanitize_tree(v) for v in obj]
    if isinstance(obj, str):
        return sanitize(obj)
    return obj


# ---- key normalisation (Task 3.2's table, pure) -------------------------------------------
_RAW_KEYS = {"\x1b[A": "up", "\x1b[B": "down", "\x1b[C": "right", "\x1b[D": "left",
             "\x1bOA": "up", "\x1bOB": "down", "\x1bOC": "right", "\x1bOD": "left",
             "\x1b[H": "home", "\x1b[F": "end", "\x1bOH": "home", "\x1bOF": "end",
             "\x1b[1~": "home", "\x1b[7~": "home", "\x1b[4~": "end", "\x1b[8~": "end",
             "\x1b[2~": "insert", "\x1b[3~": "delete", "\x1b[5~": "pgup", "\x1b[6~": "pgdn",
             "\x1b[Z": "btab"}
_SINGLE_KEYS = {"\t": "tab", "\r": "enter", "\n": "enter", "\x7f": "backspace",
                "\x08": "backspace", "\x0c": "redraw", " ": "space"}


UNKNOWN_KEY = "unknown"                     # a sequence no binding names: dropped


def _csi_end(raw: str, j: int) -> int:
    """The index after the ECMA-48 control sequence whose parameters start at raw[j]:
    parameter bytes 0x30-0x3F, intermediate bytes 0x20-0x2F, then one final byte."""
    while j < len(raw) and "\x30" <= raw[j] <= "\x3f":
        j += 1
    while j < len(raw) and "\x20" <= raw[j] <= "\x2f":
        j += 1
    return j + 1 if j < len(raw) and "\x40" <= raw[j] <= "\x7e" else j


def _escape(raw: str, i: int) -> tuple[str, int]:
    """The key an ESC at raw[i] starts, and the index after it. A whole CSI or SS3 sequence
    is always consumed, so an unknown function key or modified arrow (Ctrl-Up is
    ESC [ 1 ; 5 A) never spills its bytes as key presses."""
    nxt = raw[i + 1:i + 2]
    if nxt in ("[", "O") and i + 2 < len(raw):
        end = _csi_end(raw, i + 2) if nxt == "[" else i + 3
        return _RAW_KEYS.get(raw[i:end], UNKNOWN_KEY), end
    if nxt and nxt != "\x1b" and nxt.isprintable():
        return "alt-" + nxt, i + 2
    return "esc", i + 1


def normalise(raw: str) -> list[str]:
    """Key names for one burst of raw input: what arrived within ESCDELAY. A lone ESC is
    "esc", `ESC [ Z` is "btab" (Shift-Tab), the usual cursor sequences their names, ESC plus a
    character "alt-<c>", a control character "ctrl-<c>", and a printable character itself.
    A sequence no table names is dropped whole."""
    out, i = [], 0
    while i < len(raw):
        if raw[i] == "\x1b":
            name, i = _escape(raw, i)
            if name != UNKNOWN_KEY:
                out.append(name)
            continue
        ch, i = raw[i], i + 1
        if ch in _SINGLE_KEYS:
            out.append(_SINGLE_KEYS[ch])
        elif ord(ch) < 0x20:
            out.append("ctrl-" + chr(ord(ch) + 0x60))
        elif ch.isprintable():
            out.append(ch)
    return out


# ---- the keymap (FR-10: one table for dispatch and help) ---------------------------------
class Binding(NamedTuple):
    zone: str
    keys: tuple[str, ...]
    action: str
    help: str


KEYMAP = (
    Binding("global", ("1", "2", "3", "4"), "goto", "Show that tab"),
    Binding("global", ("tab",), "focus_next", "Move to the next part of the screen"),
    Binding("global", ("btab",), "focus_prev", "Move to the previous part"),
    Binding("global", ("?", "h"), "help", "Show or hide this help"),
    Binding("global", ("q",), "quit", "Quit (asks first if edits are unsaved)"),
    Binding("global", ("redraw",), "redraw", "Redraw the screen"),
    Binding("rail", ("up",), "rail_prev", "Previous tab"),
    Binding("rail", ("down",), "rail_next", "Next tab"),
    Binding("rail", ("home",), "rail_first", "First tab"),
    Binding("rail", ("end",), "rail_last", "Last tab"),
    Binding("rail", ("enter", "space"), "rail_show", "Show the highlighted tab"),
    Binding("down", ("r",), "retry", "Retry now"),
    Binding("empty", ("r",), "retry", "Try loading the list again"),
    Binding("catalog", ("r",), "refresh", "Refresh the catalog"),
    Binding("lmstudio", ("r",), "refresh", "Refresh the LM Studio facts"),
    Binding("about", ("r",), "refresh", "Refresh About"),
    Binding("cards", ("up",), "card_prev", "Previous entry"),
    Binding("cards", ("down",), "card_next", "Next entry"),
    Binding("cards", ("enter", "space"), "card_toggle", "Show or hide an entry's details"),
    Binding("cards", ("pgup",), "page_up", "Scroll up a page"),
    Binding("cards", ("pgdn",), "page_down", "Scroll down a page"),
    Binding("text", ("up",), "line_up", "Scroll up a line"),
    Binding("text", ("down",), "line_down", "Scroll down a line"),
    Binding("text", ("pgup",), "page_up", "Scroll up a page"),
    Binding("text", ("pgdn",), "page_down", "Scroll down a page"),
    Binding("text", ("home",), "scroll_top", "Go to the top"),
    Binding("text", ("end",), "scroll_end", "Go to the end"),
    Binding("list", ("up",), "row_prev", "Previous model"),
    Binding("list", ("down",), "row_next", "Next model"),
    Binding("candidates", ("up",), "cand_prev", "Previous offer"),
    Binding("candidates", ("down",), "cand_next", "Next offer"),
    Binding("options", ("up",), "opt_prev", "Previous option"),
    Binding("options", ("down",), "opt_next", "Next option"),
    Binding("list", ("K", "["), "move_up", "Move the model up the order"),
    Binding("list", ("J", "]"), "move_down", "Move the model down the order"),
    Binding("list", ("space",), "toggle", "Enable or disable the model"),
    Binding("list", ("c",), "context", "Enter a context budget (where LM Studio has none)"),
    Binding("candidates", ("enter", "a"), "add", "Add it to the list (disabled)"),
    Binding("options", ("left",), "opt_left", "Previous spread or vision choice"),
    Binding("options", ("right",), "opt_right", "Next spread or vision choice"),
    Binding("options", ("enter",), "opt_edit", "Edit the connection URL"),
    Binding("models", ("s",), "save", "Save the list"),
    Binding("models", ("t",), "test", "Test the LM Studio connection"),
    Binding("models", ("R", "l"), "reload", "Reload the saved list (asks first)"),
    Binding("confirm", ("y",), "yes", "Yes (the edits are lost)"),
    Binding("confirm", ("n", "esc", "enter"), "no", "No, keep the edits"),
    Binding("editor", ("enter",), "accept", "Keep the text"),
    Binding("editor", ("esc",), "cancel", "Discard the text"),
    Binding("editor", ("left", "right", "home", "end", "backspace", "delete"), "edit",
            "Edit; type to insert"),
    Binding("help", ("esc", "?", "h"), "close", "Close the help"),
    Binding("help", ("redraw",), "redraw", "Redraw the screen, help open"),
    Binding("help", ("q",), "quit", "Quit from the help"),
    Binding("help", ("up",), "help_up", "Scroll the help up"),
    Binding("help", ("down",), "help_down", "Scroll the help down"),
    Binding("help", ("pgup",), "help_page_up", "Scroll the help up a page"),
    Binding("help", ("pgdn",), "help_page_down", "Scroll the help down a page"),
)
ZONE_TITLES = {"global": "Everywhere", "rail": "The tab list", "down": "While IgorLM is down",
               "empty": "Models, before the list has loaded",
               "models": "Models tab", "list": "Models: the list",
               "candidates": "Models: what LM Studio offers", "options": "Models: options",
               "catalog": "Model catalog tab", "cards": "Model catalog: the entries",
               "lmstudio": "LM Studio tab", "about": "About tab",
               "text": "LM Studio and About: scrolling", "confirm": "A confirmation",
               "editor": "The line editor", "help": "This help"}
KEY_LABELS = {"up": "Up", "down": "Down", "left": "Left", "right": "Right", "home": "Home",
              "end": "End", "pgup": "PgUp", "pgdn": "PgDn", "enter": "Enter", "esc": "Esc",
              "tab": "Tab", "btab": "Shift-Tab", "space": "Space", "backspace": "Backspace",
              "delete": "Delete", "redraw": "Ctrl-L"}
_BINDINGS = {(b.zone, k): b for b in KEYMAP for k in b.keys}


def key_label(key: str) -> str:
    """How the help names a key."""
    return KEY_LABELS.get(key, key)


def help_lines() -> list[str]:
    """The help overlay's text, generated from KEYMAP: one heading per zone, one line per
    binding."""
    out: list[str] = []
    for zone, title in ZONE_TITLES.items():
        rows = [b for b in KEYMAP if b.zone == zone]
        if not rows:
            continue
        out.append(title)
        out.extend(f"  {', '.join(key_label(k) for k in b.keys):<18} {b.help}" for b in rows)
        out.append("")
    return out


# ---- payload accessors (H2: a payload from another version never crashes the TUI) ----
def as_dict(value: Any) -> dict:
    """`value` when it is a dict, else {}."""
    return value if isinstance(value, dict) else {}


def as_list(value: Any) -> list:
    """`value` when it is a list, else []."""
    return value if isinstance(value, list) else []


def dicts(value: Any) -> list[dict]:
    """The dict items of `value` when it is a list, else []."""
    return [v for v in as_list(value) if isinstance(v, dict)]


def as_key(value: Any) -> str | None:
    """`value` when it is a str (safe as a dict key), else None."""
    return value if isinstance(value, str) else None


def as_int(value: Any) -> int:
    """`value` when it is an int (a count), else 0."""
    return value if isinstance(value, int) and not isinstance(value, bool) else 0


# ---- the shell ----------------------------------------------------------------------------
def init(panel: str | None, rows: int, cols: int, now: float = 0.0,
         ascii_only: bool = False) -> tuple[State, list[Effect]]:
    """The first state, opened on `panel` (a TAB_IDS id; None for the first), and the fetch
    of that tab's source.

    Raises:
        ValueError: `panel` is not a TAB_IDS id (settings_tui validates it first, through
            model_select.settings_url, so the refusal is the CLI's).
    """
    tab = TAB_IDS.index(panel) if panel else 0
    s = State(tab=tab, rows=rows, cols=cols, now=now, ascii_only=ascii_only)
    return s, show(s, tab)


def active_source(s: State) -> str:
    """The source the shown tab draws from."""
    return SOURCE_OF[TAB_IDS[s.tab]]


def usable(s: State) -> bool:
    """True when the shown panel has content to move around in."""
    if TAB_IDS[s.tab] == "models":
        return s.buffer is not None
    src = s.sources["catalog"]
    return src.data is not None and src.down is None


def zones(s: State) -> tuple[str, ...]:
    """The focus zones Tab cycles through on the shown tab."""
    return ZONES[TAB_IDS[s.tab]] if usable(s) else ("rail",)


def zone_chain(s: State) -> list[str]:
    """Where a key is looked up, first match wins: an overlay alone; else the focused zone,
    the tab's own keys, the down keys while its source is down, then the global keys."""
    if s.overlay:
        return [s.overlay.kind]
    chain = [s.focus if s.focus in zones(s) else "rail", TAB_IDS[s.tab]]
    if s.sources[active_source(s)].down:
        chain.append("down")
    elif TAB_IDS[s.tab] == "models" and s.buffer is None:
        chain.append("empty")                      # no edits yet, so r cannot drop any
    return chain + ["global"]


def _rid(s: State, purpose: str) -> int:
    rid = s.next_rid
    s.next_rid += 1
    s.pending[rid] = purpose
    return rid


def fetch(s: State, source: str, purpose: str) -> Fetch:
    """A Fetch of `source` that supersedes any still in flight (its answer is then dropped)."""
    src = s.sources[source]
    if src.rid is not None:
        s.pending.pop(src.rid, None)
    src.rid = _rid(s, purpose)
    src.retry_at = None
    return Fetch(src.rid, PATHS[source])


def show(s: State, tab: int) -> list[Effect]:
    """Show tab `tab`: Models fetches once (its edits are kept), the others every time, as
    the page's load and poll hooks do."""
    s.tab = s.rail = tab
    s.follow = True
    if s.focus not in ZONES[TAB_IDS[tab]]:
        s.focus = "rail"
    if TAB_IDS[tab] != "models":
        return [fetch(s, "catalog", "catalog")]
    if s.buffer is None and s.sources["state"].rid is None:
        return [fetch(s, "state", "load")]
    return []


def retry(s: State) -> list[Effect]:
    """Ask the shown tab's source again now. With a Models buffer loaded the state is only
    probed, so the edits stay (FR-12)."""
    source = active_source(s)
    if source == "catalog":
        return [fetch(s, "catalog", "catalog")]
    return [fetch(s, "state", "probe" if s.buffer is not None else "load")]


def mark_up(src: Source) -> None:
    """`src` answered: no retry pending."""
    src.down, src.attempt, src.retry_at = None, 0, None


def mark_down(s: State, src: Source, why: str) -> None:
    """`src` is not answering: schedule its next retry on the backoff."""
    src.down = why
    src.retry_at = s.now + BACKOFF_S[min(src.attempt, len(BACKOFF_S) - 1)]
    src.attempt += 1


def apply_source(s: State, source: str, r: sc.Result) -> bool:
    """Record an answer for `source`; True when it carried a new payload."""
    src = s.sources[source]
    src.rid = None
    if r.down:
        mark_down(s, src, r.error)
        return False
    mark_up(src)
    if not r.ok:
        src.error = r.error
        return False
    src.error, src.data = None, r.data
    return True


# ---- the Models buffer (models.html's setState) --------------------------------------------
def _choices(values: Any, current: Any) -> list:
    """`values`, plus `current` when it is not one of them (models.html keeps it, EC-10)."""
    out = list(as_list(values))
    return out if current in out else out + [current]


def build_buffer(data: dict) -> Buffer:
    """The edit buffer of a state payload: the entries joined to their rows by name, the
    candidates, the options."""
    models = dicts(data.get("models"))
    items = {as_key(m.get("name")): m for m in models}
    sel = as_dict(data.get("selection"))
    rows = [{"entry": copy.deepcopy(e), "item": items.get(as_key(e.get("name"))) or {}}
            for e in dicts(sel.get("entries"))]
    return Buffer(rows=rows, candidates=[m for m in models if not m.get("in_selection")],
                  spreads=list(as_list(data.get("spreads"))),
                  visions=_choices(data.get("vision_choices"), sel.get("vision")),
                  spread=sel.get("spread"), vision=sel.get("vision"),
                  conn=str(as_dict(sel.get("connection")).get("url") or ""),
                  conn_default=str(data.get("connection_default") or ""))


# ---- the page's client-side logic (D-T5 = A: models.html re-expressed, pinned by fixtures) --
def entry_from_candidate(m: dict) -> dict:
    """models.html addCandidate(): a new, disabled entry; a discovered model also carries its
    model, url, and its context budget and parallel when it has them."""
    entry = {"name": m.get("name"), "enabled": False, "autoload": False}
    if m.get("kind") == "discovered":         # JSON.stringify drops an undefined key
        entry.update({k: m[k] for k in ("model", "url") if k in m})
        for key in ("context_budget", "parallel"):
            if m.get(key):
                entry[key] = m[key]
    return entry


def row_location(row: dict) -> str:
    """models.html's `m.location || e.location || "unknown"`."""
    return row["item"].get("location") or row["entry"].get("location") or "unknown"


def privacy_labels(rows: list[dict]) -> list[str]:
    """models.html renderPrivacy(): the enabled entries not on this machine, by label."""
    return [_text(r["entry"].get("label") or r["entry"].get("name")) for r in rows
            if r["entry"].get("enabled") and row_location(r) != "local"]


def presence(m: dict) -> str:
    """models.html presence()."""
    if m.get("present") is True:
        return "loaded" if m.get("loaded") else "downloaded"
    return "not listed" if m.get("present") is False else "presence unknown"


def needs_context(e: dict, m: dict) -> bool:
    """models.html contextCell()'s input case: a model entry with no context budget anywhere."""
    return "model" in e and not e.get("context_budget") and not m.get("context_budget")


def context_text(e: dict, m: dict) -> str:
    """models.html contextCell()'s facts: ctx, live, fast method, cooling down."""
    parts = []
    ctx = e.get("context_budget") or m.get("context_budget")
    if ctx:
        parts.append(f"ctx {ctx}" + (f" ({m['budget_source']})" if m.get("budget_source") else ""))
    if m.get("live_context"):
        parts.append(f"live {m['live_context']}"
                     + (f" ({m['live_source']})" if m.get("live_source") else ""))
    parts.append("fast: " + _text(m.get("fast_method") or "smart only"))
    if m.get("healthy") is False:
        parts.append("cooling down")
    return " | ".join(parts)


_JS_INT = re.compile(r"\s*([+-]?\d+)", re.ASCII)


def parse_int_js(text: str) -> int | None:
    """JavaScript's parseInt(text, 10): the leading integer, or None (NaN)."""
    m = _JS_INT.match(text)
    return int(m.group(1)) if m else None


def selection_body(b: Buffer) -> dict[str, Any]:
    """models.html selection(): what a save sends."""
    url = b.conn.strip()
    return {"connection": {"url": url} if url else {}, "spread": b.spread, "vision": b.vision,
            "entries": [r["entry"] for r in b.rows]}


def line_edit(value: str, cursor: int, key: str) -> tuple[str, int]:
    """The one-line editor (Task 4.2): (text, cursor) after `key`."""
    moves = {"left": max(0, cursor - 1), "right": min(len(value), cursor + 1), "home": 0,
             "end": len(value)}
    if key in moves:
        return value, moves[key]
    if key == "backspace" and cursor > 0:
        return value[:cursor - 1] + value[cursor:], cursor - 1
    if key == "delete":
        return value[:cursor] + value[cursor + 1:], cursor
    ch = " " if key == "space" else key
    if len(ch) == 1 and ch.isprintable():
        return value[:cursor] + ch + value[cursor:], cursor + 1
    return value, cursor


def as_text(v: Any) -> str:
    """A payload value as display text: None is empty, as the page's textContent shows it."""
    return "" if v is None else str(v)


_text = as_text


# ---- result handlers (one per request purpose) ---------------------------------------------
def replace_buffer(s: State, doc: dict) -> None:
    """models.html setState(): a new buffer from `doc`, keeping the cursors (clamped) and the
    last test result. An open context editor closes: its row may be gone (the budget is not
    applied, and the hint says so)."""
    old, new = s.buffer, build_buffer(doc)
    if old is not None:
        new.sel = _clamp(old.sel, 0, max(0, len(new.rows) - 1))
        new.cand = _clamp(old.cand, 0, max(0, len(new.candidates) - 1))
        new.opt, new.test_result, new.test_rid = old.opt, old.test_result, old.test_rid
    s.buffer = new
    if s.overlay is not None and s.overlay.action == "context":
        s.overlay = None
        s.flash = "The list changed, so that context budget was not applied."


def _on_load(s: State, r: sc.Result) -> list[Effect]:
    """A load answer: the buffer, replaced."""
    if apply_source(s, "state", r):
        replace_buffer(s, r.data)
    return []


def _on_probe(s: State, r: sc.Result) -> list[Effect]:
    src = s.sources["state"]
    src.rid = None
    if r.down:
        mark_down(s, src, r.error)
    else:
        mark_up(src)
    return []


def _on_catalog(s: State, r: sc.Result) -> list[Effect]:
    apply_source(s, "catalog", r)
    s.card = min(s.card, max(0, len(_entries(s)) - 1))
    return []


def _load_state(s: State, doc: Any) -> None:
    """A state payload that came with a save answer: it replaces the buffer (setState)."""
    if isinstance(doc, dict):
        src = s.sources["state"]
        mark_up(src)
        src.data, src.error = doc, None
        replace_buffer(s, doc)


Messages = list[tuple[str, str]]


def _saved_ok(s: State, d: dict) -> Messages:
    """200: the outcome (applied is OK, anything else a warning) and the warnings; setState."""
    outcome = as_dict(d.get("outcome"))
    kind = "ok" if outcome.get("status") == "applied" else "warn"
    _load_state(s, d.get("state"))
    return [(kind, _text(x)) for x in [outcome.get("message")] + as_list(d.get("warnings"))]


def _saved_invalid(s: State, d: dict) -> Messages:
    """400: the errors, and the warnings; the edits stay."""
    errors = as_list(d.get("errors")) or [d.get("error") or "refused"]
    return ([("err", _text(x)) for x in errors]
            + [("warn", _text(x)) for x in as_list(d.get("warnings"))])


def _saved_stale(s: State, d: dict) -> Messages | None:
    """409 with the current list: the error, and the buffer replaced (as the page does)."""
    if not isinstance(d.get("state"), dict):
        return None
    _load_state(s, d["state"])
    return [("err", f"{_text(d.get('error'))} This view now shows the current list.")]


SAVE_OUTCOMES: dict[int, Callable[[State, dict], Messages | None]] = {
    200: _saved_ok, 400: _saved_invalid, 409: _saved_stale}


def _save_messages(s: State, r: sc.Result) -> Messages:
    """models.html save()'s status handling, as (kind, line) messages."""
    d = as_dict(r.data)
    handler = SAVE_OUTCOMES.get(r.status)
    out = handler(s, d) if handler else None
    return out if out is not None else [("err", _text(d.get("error")) or f"HTTP {r.status}")]


def _on_save(s: State, r: sc.Result) -> list[Effect]:
    """A save answer: the messages, and on 200 or 409 the buffer replaced."""
    s.buffer.save_rid = None
    if r.down:
        mark_down(s, s.sources["state"], r.error)
        s.buffer.messages = [("err", f"IgorLM did not answer: {r.error}")]
        return []
    messages = _save_messages(s, r)
    s.buffer.messages = messages
    return []


def _on_test(s: State, r: sc.Result) -> list[Effect]:
    """A connection test answer, worded as models.html testConnection()."""
    b, d = s.buffer, as_dict(r.data)
    b.test_rid = None
    if r.down:
        mark_down(s, s.sources["state"], r.error)
        b.test_result = f"IgorLM did not answer: {r.error}"
    elif r.status != 200:
        b.test_result = _text(d.get("error")) or "refused"
    elif d.get("ok"):
        b.test_result = f"reachable: {_text(d.get('models'))} models listed"
    else:
        b.test_result = f"unreachable: {_text(d.get('error'))}"
    return []


RESULT_HANDLERS: dict[str, Callable[[State, sc.Result], list[Effect]]] = {
    "load": _on_load, "probe": _on_probe, "catalog": _on_catalog, "save": _on_save,
    "test": _on_test}


# ---- key actions (one handler per KEYMAP action) -------------------------------------------
def _clamp(value: int, low: int, high: int) -> int:
    return max(low, min(value, high))


def page_rows(s: State) -> int:
    """The rows a PgUp/PgDn moves: about the panel's height."""
    return max(1, s.rows - PAGE_MARGIN)


HELP_CHROME = 4                             # the help box's borders and its heading lines
BOX_MAX = 76
WIDE = 60                                   # from here the tab rail is a column
CREDIT_COLS = 33                            # len(credit.CREDIT): narrower, it takes 2 lines


def box_width(cols: int) -> int:
    """The width of an overlay box on a `cols`-wide terminal (the view draws it)."""
    return max(10, min(cols - 2, BOX_MAX))


def help_text(cols: int) -> list[str]:
    """help_lines() wrapped to the help box on a `cols`-wide terminal, continuation lines
    indented under the keys."""
    w = box_width(cols) - 4
    out: list[str] = []
    for line in help_lines():
        out += (textwrap.wrap(line, w, subsequent_indent=" " * 6) if len(line) > w
                else [line])
    return out


def help_room(rows: int, cols: int) -> int:
    """How many help lines the overlay shows: the panel and hint rows, less its chrome."""
    top = 1 if cols >= WIDE else 2
    credit = 1 if cols >= CREDIT_COLS else 2
    return max(1, rows - top - credit - HELP_CHROME)


def _goto(s: State, key: str) -> list[Effect]:
    return show(s, int(key) - 1)


def _focus_step(step: int) -> Callable[[State, str], list[Effect]]:
    def act(s: State, _key: str) -> list[Effect]:
        zs = zones(s)
        at = zs.index(s.focus) if s.focus in zs else 0
        s.focus = zs[(at + step) % len(zs)]
        s.follow = True
        return []
    return act


def _help(s: State, _key: str) -> list[Effect]:
    s.overlay = Overlay("help")
    return []


def _close(s: State, _key: str) -> list[Effect]:
    s.overlay = None
    return []


def _confirm(s: State, question: str, action: str) -> list[Effect]:
    s.overlay = Overlay("confirm", text=question, action=action)
    return []


def _quit(s: State, _key: str) -> list[Effect]:
    if s.buffer is not None and s.buffer.dirty:
        return _confirm(s, "Quit and lose your unsaved edits to the model list?", "quit")
    return [Quit()]


def _redraw(_s: State, _key: str) -> list[Effect]:
    return [Redraw()]


def _rail_step(step: int) -> Callable[[State, str], list[Effect]]:
    def act(s: State, _key: str) -> list[Effect]:
        s.rail = (s.rail + step) % len(TABS)       # wraps, as the GUI's tab list does
        return []
    return act


def _rail_to(index: int) -> Callable[[State, str], list[Effect]]:
    def act(s: State, _key: str) -> list[Effect]:
        s.rail = index % len(TABS)
        return []
    return act


def _rail_show(s: State, _key: str) -> list[Effect]:
    return show(s, s.rail)


def _retry(s: State, _key: str) -> list[Effect]:
    return retry(s)


def _entries(s: State) -> list[dict]:
    return dicts(as_dict(s.sources["catalog"].data).get("entries"))


def _card_step(step: int) -> Callable[[State, str], list[Effect]]:
    def act(s: State, _key: str) -> list[Effect]:
        s.card = _clamp(s.card + step, 0, max(0, len(_entries(s)) - 1))
        s.follow = True
        return []
    return act


def _card_toggle(s: State, _key: str) -> list[Effect]:
    entries = _entries(s)
    ident = entries[s.card].get("id") if s.card < len(entries) else None
    if not isinstance(ident, str):
        return []
    if ident in s.expanded:
        s.expanded.remove(ident)
    else:
        s.expanded.append(ident)
    return []


def _scroll_by(lines: int | None, page: int = 0) -> Callable[[State, str], list[Effect]]:
    """Scroll the panel: by `lines`, by `page` pages, or (lines None) to the top or the end."""
    def act(s: State, _key: str) -> list[Effect]:
        tab = TAB_IDS[s.tab]
        top = s.max_scroll.get(tab, 1 << 30)
        if lines is None:
            s.scroll[tab] = top if page > 0 else 0
        else:
            delta = lines + page * page_rows(s)
            s.scroll[tab] = _clamp(s.scroll.get(tab, 0) + delta, 0, top)
        s.follow = False
        return []
    return act


def _buffer_step(field: str, count: Callable[[Buffer], int],
                 step: int) -> Callable[[State, str], list[Effect]]:
    def act(s: State, _key: str) -> list[Effect]:
        if s.buffer is not None:
            value = getattr(s.buffer, field) + step
            setattr(s.buffer, field, _clamp(value, 0, max(0, count(s.buffer) - 1)))
            s.follow = True
        return []
    return act


OPTION_FIELDS = ("spread", "vision", "conn")


def busy(s: State) -> str:
    """Why the Models buffer cannot change now (FR-12: an edit made while a save or a reload
    is answering would be replaced unseen), or ""."""
    b, src = s.buffer, s.sources["state"]
    if b is not None and b.save_rid is not None:
        return "Wait: a save is in progress."
    if src.rid is not None and s.pending.get(src.rid) == "load":
        return "Wait: the saved list is loading."
    return ""


def _editing(act: Callable[[State, Buffer], list[Effect]],
             guard: bool = True) -> Callable[[State, str], list[Effect]]:
    """A Models action, run only when a buffer is loaded and (with `guard`) not busy()."""
    def wrapped(s: State, _key: str) -> list[Effect]:
        if s.buffer is None:
            return []
        why = busy(s) if guard else ""
        if why:
            s.flash = why
            return []
        return act(s, s.buffer)
    return wrapped


def _move(step: int) -> Callable[[State, str], list[Effect]]:
    """models.html move(): out-of-range moves are no-ops."""
    def act(s: State, b: Buffer) -> list[Effect]:
        to = b.sel + step
        if b.rows and 0 <= to < len(b.rows):
            b.rows[b.sel], b.rows[to] = b.rows[to], b.rows[b.sel]
            b.sel, b.dirty, s.follow = to, True, True
        return []
    return _editing(act)


def _toggle(s: State, b: Buffer) -> list[Effect]:
    """Space: enable or disable the selected entry."""
    if b.rows:
        e = b.rows[b.sel]["entry"]
        e["enabled"], b.dirty = not e.get("enabled"), True
    return []


def _edit(s: State, prompt: str, action: str, value: str, target: str = "") -> list[Effect]:
    s.overlay = Overlay("editor", text=prompt, action=action, value=value, cursor=len(value),
                        target=target)
    return []


def takes_budget(row: dict) -> bool:
    """True when a context budget can be entered for `row`: a model entry for which LM Studio
    reports no context length (models.html contextCell()'s input case)."""
    return "model" in row["entry"] and not row["item"].get("context_budget")


def _context(s: State, b: Buffer) -> list[Effect]:
    """c: the context-budget editor for the selected entry."""
    row = b.rows[b.sel] if b.rows else None
    if row is None or not takes_budget(row):
        s.flash = "LM Studio reports this model's context length; there is nothing to enter."
        return []
    label = _text(row["entry"].get("label") or row["entry"].get("name"))
    return _edit(s, f"Context budget for {label} (LM Studio reports none), in tokens:",
                 "context", _text(row["entry"].get("context_budget")),
                 _text(row["entry"].get("name")))


def _add(s: State, b: Buffer) -> list[Effect]:
    """a or Enter: add the selected offer to the list, disabled (addCandidate)."""
    if b.candidates:
        m = b.candidates.pop(b.cand)
        b.rows.append({"entry": entry_from_candidate(m), "item": m})
        b.cand = min(b.cand, max(0, len(b.candidates) - 1))
        b.dirty = True
    return []


def _cycle(step: int) -> Callable[[State, str], list[Effect]]:
    def act(s: State, b: Buffer) -> list[Effect]:
        field = OPTION_FIELDS[b.opt]
        if field == "conn":
            return []
        values = b.spreads if field == "spread" else b.visions
        if values:
            at = values.index(getattr(b, field)) if getattr(b, field) in values else 0
            setattr(b, field, values[(at + step) % len(values)])
            b.dirty = True
        return []
    return _editing(act)


def _opt_edit(s: State, b: Buffer) -> list[Effect]:
    """Enter on the connection: its editor."""
    if OPTION_FIELDS[b.opt] != "conn":
        s.flash = "Left and Right change this option."
        return []
    return _edit(s, f"LM Studio connection URL (empty: the default, {b.conn_default}):",
                 "conn", b.conn)


def _save(s: State, b: Buffer) -> list[Effect]:
    """s: post the buffer with its version (models.html save()); busy() refuses it first."""
    if s.sources["state"].down:
        s.flash = f"Save is disabled: {NOT_ANSWERING}."
        return []
    src = s.sources["state"]
    if src.rid is not None:                    # the save's answer brings the newer state
        s.pending.pop(src.rid, None)
        src.rid = None
    b.messages = []
    b.save_rid = _rid(s, "save")
    body = {"version": as_dict(src.data).get("version"), "selection": selection_body(b)}
    return [Post(b.save_rid, SELECTION_PATH, body)]


def _test(s: State, b: Buffer) -> list[Effect]:
    """t: the advisory connection test (models.html testConnection()); a newer test
    supersedes one still answering."""
    if s.sources["state"].down:
        b.test_result = f"{NOT_ANSWERING}."
        return []
    if b.test_rid is not None:
        s.pending.pop(b.test_rid, None)
    b.test_result = "testing..."
    b.test_rid = _rid(s, "test")
    return [Post(b.test_rid, TEST_PATH, {"url": b.conn.strip() or b.conn_default})]


def _do_reload(s: State) -> list[Effect]:
    if s.buffer is not None and s.buffer.save_rid is not None:
        s.flash = "A save is in progress; reload when it has answered."
        return []
    if s.buffer is not None:
        s.buffer.messages = []
    return [fetch(s, "state", "load")]


def _reload(s: State, _key: str) -> list[Effect]:
    if s.buffer is not None and s.buffer.dirty:
        return _confirm(s, "Discard your unsaved edits and reload the saved list?", "reload")
    return _do_reload(s)


CONFIRMED: dict[str, Callable[[State], list[Effect]]] = {
    "quit": lambda s: [Quit()], "reload": _do_reload}


def _yes(s: State, _key: str) -> list[Effect]:
    action = s.overlay.action
    s.overlay = None
    return CONFIRMED[action](s)


def _accept_context(s: State, ov: Overlay) -> bool:
    """The budget, as parseInt and n > 0 take it, on the entry named `ov.target`; False when
    that entry is gone or no longer takes one."""
    row = next((r for r in s.buffer.rows if r["entry"].get("name") == ov.target), None)
    if row is None or not takes_budget(row):
        s.flash = "That model is no longer in the list, so nothing changed."
        return False
    n = parse_int_js(ov.value)
    if n is not None and n > 0:
        row["entry"]["context_budget"] = n
    else:
        row["entry"].pop("context_budget", None)
    return True


def _accept_conn(s: State, ov: Overlay) -> bool:
    s.buffer.conn = ov.value
    return True


ACCEPTED: dict[str, Callable[[State, Overlay], bool]] = {
    "context": _accept_context, "conn": _accept_conn}


def _accept(s: State, _key: str) -> list[Effect]:
    """Enter in the editor: apply the text, and mark the buffer edited."""
    ov, s.overlay = s.overlay, None
    if s.buffer is None:
        return []
    why = busy(s)
    if why:
        s.flash = why
    elif ACCEPTED[ov.action](s, ov):
        s.buffer.dirty = True
    return []


def _type(s: State, key: str) -> list[Effect]:
    ov = s.overlay
    ov.value, ov.cursor = line_edit(ov.value, ov.cursor, key)
    return []


def _help_scroll(delta: int, pages: int = 0) -> Callable[[State, str], list[Effect]]:
    def act(s: State, _key: str) -> list[Effect]:
        step = delta + pages * page_rows(s)
        top = max(0, len(help_text(s.cols)) - help_room(s.rows, s.cols))
        s.overlay.scroll = _clamp(s.overlay.scroll + step, 0, top)
        return []
    return act


ACTIONS: dict[str, Callable[[State, str], list[Effect]]] = {
    "goto": _goto, "focus_next": _focus_step(1), "focus_prev": _focus_step(-1),
    "help": _help, "close": _close, "quit": _quit, "redraw": _redraw,
    "rail_prev": _rail_step(-1), "rail_next": _rail_step(1), "rail_first": _rail_to(0),
    "rail_last": _rail_to(-1), "rail_show": _rail_show, "retry": _retry, "refresh": _retry,
    "card_prev": _card_step(-1), "card_next": _card_step(1), "card_toggle": _card_toggle,
    "page_up": _scroll_by(0, -1), "page_down": _scroll_by(0, 1),
    "line_up": _scroll_by(-1), "line_down": _scroll_by(1),
    "scroll_top": _scroll_by(None, -1), "scroll_end": _scroll_by(None, 1),
    "row_prev": _buffer_step("sel", lambda b: len(b.rows), -1),
    "row_next": _buffer_step("sel", lambda b: len(b.rows), 1),
    "cand_prev": _buffer_step("cand", lambda b: len(b.candidates), -1),
    "cand_next": _buffer_step("cand", lambda b: len(b.candidates), 1),
    "opt_prev": _buffer_step("opt", lambda b: len(OPTION_FIELDS), -1),
    "opt_next": _buffer_step("opt", lambda b: len(OPTION_FIELDS), 1),
    "help_up": _help_scroll(-1), "help_down": _help_scroll(1),
    "help_page_up": _help_scroll(0, -1), "help_page_down": _help_scroll(0, 1),
    "move_up": _move(-1), "move_down": _move(1), "toggle": _editing(_toggle),
    "context": _editing(_context), "add": _editing(_add), "opt_left": _cycle(-1),
    "opt_right": _cycle(1), "opt_edit": _editing(_opt_edit), "save": _editing(_save),
    "test": _editing(_test, guard=False), "reload": _reload, "yes": _yes, "no": _close,
    "accept": _accept, "cancel": _close, "edit": _type,
}


# ---- the reducer --------------------------------------------------------------------------
def _on_key(s: State, ev: Key) -> list[Effect]:
    s.flash = ""
    for zone in zone_chain(s):
        b = _BINDINGS.get((zone, ev.name))
        if b:
            return ACTIONS[b.action](s, ev.name)
    if s.overlay is not None and s.overlay.kind == "editor":
        return _type(s, ev.name)                   # any other key types into the editor
    return []


def _on_result(s: State, ev: Result) -> list[Effect]:
    purpose = s.pending.pop(ev.rid, None)
    if purpose is None:                        # superseded or already answered (EC-09)
        return []
    r = ev.result
    clean = r._replace(data=sanitize_tree(r.data), error=sanitize(r.error))
    return RESULT_HANDLERS[purpose](s, clean)


def _on_tick(s: State, ev: Tick) -> list[Effect]:
    s.now = ev.now
    src = s.sources[active_source(s)]
    if src.down and src.rid is None and src.retry_at is not None and ev.now >= src.retry_at:
        return retry(s)
    return []


def _on_resize(s: State, ev: Resize) -> list[Effect]:
    s.rows, s.cols = ev.rows, ev.cols
    return []


def _on_viewport(s: State, ev: Viewport) -> list[Effect]:
    if ev.tab == TAB_IDS[s.tab]:                 # a report for a tab since left is stale
        s.scroll[ev.tab], s.max_scroll[ev.tab] = ev.offset, ev.max_offset
    return []


EVENT_HANDLERS: dict[type, Callable[[State, Any], list[Effect]]] = {
    Key: _on_key, Result: _on_result, Tick: _on_tick, Resize: _on_resize,
    Viewport: _on_viewport}


def reduce(state: State, event: Event) -> tuple[State, list[Effect]]:
    """(the next state, the effects to run) for one event. `state` is not modified."""
    s = copy.deepcopy(state)
    return s, EVENT_HANDLERS[type(event)](s, event)
