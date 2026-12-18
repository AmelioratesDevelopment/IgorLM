"""The Settings TUI's pure frame renderer (feature_settings_tui Phase 2, FR-2, FR-6..FR-9,
NFR-3).

`frame(state)` turns a tui_model.State into plain text: exactly `rows` lines, each exactly
`cols` terminal cells wide, plus where the cursor and the highlighted spans are. Every frame
comes out of `compose()`, which reserves the author credit's line (two when the terminal is
narrower than the credit) before anything else is placed, so no screen can lose it (FR-2): the
tabs, the help, the dialogs, the daemon-down screen and the too-small screen alike.

Layout: a title line, the tab rail on the left (a numbered row on top under 60 columns, as the
page's narrow layout), the panel, a hint line, then the credit. Frames are ASCII apart from
the API's own text, which is shown as is on a UTF-8 terminal and as "?" otherwise (EC-11).
Colour is never used, so no meaning depends on it and NO_COLOR holds by construction. The
display strings follow settings_panels/*.html. The view reads only the State; every API string
in it was sanitize()d by the model when the state was built (NFR-5), and every payload value
is read through a type-checking accessor, so a payload from another IgorLM version renders
as missing facts, never as a crash. Stdlib only.
"""
from __future__ import annotations

import math
import textwrap
import unicodedata
from typing import Any, Callable, NamedTuple

from igorlm import tui_model as tm
from igorlm.credit import CREDIT
from igorlm.tui_model import as_dict, as_int, as_key, as_list, dicts
from igorlm.tui_model import sanitize  # noqa: F401  (re-exported: the view's safety rule)

LICENCE = "MIT"                                # catalog_panel.LICENCE, shown while down too
MIN_ROWS, MIN_COLS = 10, 40                     # NFR-3: below this, the too-small screen
WIDE = tm.WIDE                                  # from here the rail is a column
RAIL_W = 18
TITLE = "IgorLM Settings"
HINT = "Tab: next part   1-4: tabs   ?: help   q: quit"
GLYPHS = {"ok": "ok ", "warn": "!  ", "fail": "x  ", "waiting": "...", "unknown": "?  ",
          "n/a": "-  "}
STATE_WORDS = {"ok": "ok", "warn": "warning", "fail": "needs a fix", "waiting": "waiting",
               "unknown": "not known", "n/a": "does not apply"}
LEGEND = ("ok = ok | ! = warning | x = needs a fix | ... = waiting (on an earlier check, or on "
          "IgorLM itself) | ? = not known | - = does not apply")
CATALOG_INTRO = ("Model setups tested and approved for IgorLM: the exact files (checked by "
                 "size and SHA-256), the load settings they were tested with, and where they "
                 "passed. This view is read-only for now.")
LMSTUDIO_INTRO = ("Is LM Studio installed, and can IgorLM use it. The Settings page's LM Studio "
                  "tab shows its version and how to update it, and lists its runtimes and the "
                  "versions LM Studio offers; IgorLM never installs LM Studio and never runs "
                  "anything as administrator.")
SEP = " | "                                     # the page's " · ", in ASCII
INDENT = "    "


class Frame(NamedTuple):
    """One screen.

    Attributes:
        lines: exactly rows lines, each exactly cols cells.
        cursor: (row, col) for the terminal cursor, or None to hide it.
        highlights: (row, first col, end col) spans to draw in reverse video.
        offset: the panel's scroll offset used; max_offset: its largest possible value.
    """
    lines: list[str]
    cursor: tuple[int, int] | None
    highlights: tuple[tuple[int, int, int], ...]
    offset: int
    max_offset: int


Panel = tuple[list[str], tuple[int, int] | None]    # lines, and the selection's line range


# ---- text metrics ---------------------------------------------------------------------------
def _cell(ch: str) -> int:
    if unicodedata.combining(ch):
        return 0
    return 2 if unicodedata.east_asian_width(ch) in "WF" else 1


def width(text: str) -> int:
    """`text`'s width in terminal cells (wide CJK is 2, combining marks 0)."""
    return sum(_cell(c) for c in text)


def fit(text: str, cols: int, ascii_only: bool = False) -> str:
    """`text` on one line, cut or padded to exactly `cols` cells. With `ascii_only`, every
    non-ASCII character is "?" (a terminal that is not UTF-8)."""
    text = text.replace("\n", " ")
    if ascii_only:
        text = "".join(c if ord(c) < 128 else "?" for c in text)
    out, used = [], 0
    for c in text:
        w = _cell(c)
        if used + w > cols:
            break
        out.append(c)
        used += w
    return "".join(out) + " " * (cols - used)


def wrap(text: Any, cols: int, indent: str = "") -> list[str]:
    """`text`'s paragraphs (split on newlines) wrapped to `cols`, each line prefixed."""
    room = max(1, cols - len(indent))
    out = []
    for para in _text(text).split("\n"):
        lines = textwrap.wrap(para, room, break_on_hyphens=False) if para.strip() else [""]
        out.extend(indent + line for line in lines)
    return out


_text = tm.as_text


def credit_lines(cols: int) -> list[str]:
    """The credit: one line, or wrapped when the terminal is narrower than it."""
    return [CREDIT] if cols >= len(CREDIT) else textwrap.wrap(CREDIT, max(1, cols))


def compose(body: list[str], rows: int, cols: int, ascii_only: bool = False) -> list[str]:
    """The frame: the credit reserved at the bottom first, then as much of `body` as fits
    above it, every line exactly `cols` cells. The one place frames are made (FR-2). Where the
    credit cannot fit at all, its start is kept."""
    if rows <= 0:
        return []
    credit = credit_lines(cols)[:rows]
    room = rows - len(credit)
    top = (list(body[:room]) + [""] * room)[:room]
    return [fit(line, cols, ascii_only) for line in top + credit]


# ---- shared panel pieces --------------------------------------------------------------------
def _value(v: Any) -> str:
    """A fact's value as the page's S.facts shows it: null or "" as "-"."""
    return "-" if v is None or v == "" else str(v)


def _facts(pairs: list[tuple[str, Any]], cols: int, indent: str = "") -> list[str]:
    return [line for label, v in pairs for line in wrap(f"{label}: {_value(v)}", cols, indent)]


def _down_lines(s: tm.State, src: tm.Source, cols: int) -> list[str]:
    """D-T4's not-answering screen: why, when the next retry is, and the offline tools."""
    if src.rid is not None:
        when = "Retrying now..."
    else:
        secs = max(0, math.ceil((src.retry_at or s.now) - s.now))
        when = f"Retrying in {secs} s. Press r to retry now."
    return ([tm.NOT_ANSWERING, ""] + wrap(src.down, cols) + ["", when, "",
            "Check it with:", "  igorlmctl status", "  systemctl --user status igorlm", "",
            "The model list can be edited without the daemon:", "  igorlmctl models"])


def _waiting(src: tm.Source, cols: int) -> list[str]:
    return wrap(src.error, cols) + ["", "Press r to try again."] if src.error else ["Loading..."]


# ---- Models (settings_panels/models.html) -----------------------------------------------
def _source_line(data: dict) -> str:
    if data.get("source") == "saved":
        return f"Saved model list, version {_text(data.get('version'))}."
    return "Not saved yet: this list is backends.toml and the routing mode. Saving makes it yours."


MESSAGE_MARKS = {"ok": "ok ", "warn": "! ", "err": "x "}
ROW_INDENT = " " * 8


def _row_label(row: dict) -> str:
    e, m = row["entry"], row["item"]
    return _text(e.get("label") or m.get("label") or e.get("name")) + \
        (" * autoload" if e.get("autoload") else "")


def _badges(m: dict, location: str) -> str:
    """models.html's location badge and catalogBadge()."""
    out = f"[{_text(m.get('badge') or location)}]"
    cat = as_dict(m.get("catalog"))
    return out + (f" [{_text(cat.get('badge'))}]" if cat else "")


def _model_rows(s: tm.State, cols: int) -> tuple[list[str], int | None]:
    """The ordered list, two lines a row (models.html renderList()); the selected row's first
    line index."""
    b, out, at = s.buffer, [], None
    for i, row in enumerate(b.rows):
        e, m = row["entry"], row["item"]
        chosen = s.focus == "list" and i == b.sel
        at = len(out) if chosen else at
        box = "x" if e.get("enabled") else " "
        out += wrap(f"{'>' if chosen else ' '}{i + 1:>3}. [{box}] {_row_label(row)}  "
                    f"{_badges(m, tm.row_location(row))}", cols)
        model = _text(m.get("model") or e.get("model") or "(missing from backends.toml)")
        ctx = ("context: LM Studio reports none, press c to enter one" if tm.needs_context(e, m)
               else tm.context_text(e, m))
        out += wrap(f"{model}{SEP}{tm.presence(m)}{SEP}{ctx}", cols, ROW_INDENT)
    return out, at


def _discovery_line(data: dict) -> str:
    """models.html renderCandidates()'s `how` line."""
    d = data.get("discovery")
    if not isinstance(d, dict):
        how = "Discovery is unavailable."
    else:
        errors = [_text(x) for x in as_list(d.get("errors"))]
        how = (("From lms on this machine" if d.get("lms") else
                "From LM Studio's HTTP listing (locations unknown)")
               + f" at {_text(d.get('url'))}."
               + (" Some listings failed: " + "; ".join(errors) if errors else ""))
    return how + " Nothing here is used until you add and enable it."


def _candidate_facts(m: dict) -> str:
    """A candidate's facts cells: loaded or downloaded, vision, ctx, fast method."""
    ctx = f"ctx {m['context_budget']}{SEP}" if m.get("context_budget") else ""
    return (("loaded" if m.get("loaded") else "downloaded")
            + (f"{SEP}vision" if m.get("vision") else "")
            + f"{SEP}{ctx}fast: {_text(m.get('fast_method') or 'smart only')}")


def _candidate_rows(s: tm.State, cols: int) -> tuple[list[str], int | None]:
    """What LM Studio offers (models.html renderCandidates()); the selected one's line."""
    b, out, at = s.buffer, [], None
    if not b.candidates:
        return ["  Nothing else to add."], None
    for i, m in enumerate(b.candidates):
        chosen = s.focus == "candidates" and i == b.cand
        at = len(out) if chosen else at
        out += wrap(f"{'>' if chosen else ' '}  {_text(m.get('name'))}  "
                    f"{_badges(m, _text(m.get('location')) or 'unknown')}", cols)
        out += wrap(f"{_text(m.get('model'))}{SEP}{_candidate_facts(m)}", cols, ROW_INDENT)
    return out, at


def _options(s: tm.State, cols: int) -> tuple[list[str], int | None]:
    """Spread, vision and the connection; the selected option's line."""
    b = s.buffer
    conn = b.conn or "(default) " + b.conn_default
    fields = [f"Spread: < {_text(b.spread)} >", f"Vision: < {_text(b.vision)} >",
              f"LM Studio connection: {conn}"]
    out, at = [], None
    for i, text in enumerate(fields):
        chosen = s.focus == "options" and i == b.opt
        at = len(out) if chosen else at
        out += wrap(f"{'>' if chosen else ' '} {text}", cols)
    return out + wrap(f"  Test: {b.test_result or '(t tests the connection)'}", cols), at


def _models_foot(s: tm.State, cols: int) -> list[str]:
    """The save messages (models.html's errors and result boxes) and the actions."""
    out = [line for kind, text in s.buffer.messages
           for line in wrap(MESSAGE_MARKS.get(kind, "") + text, cols)]
    why = tm.busy(s) or (f"Save is disabled: {tm.NOT_ANSWERING}."
                         if s.sources["state"].down else "")
    return out + ["s: save   t: test   R or l: reload from disk"] + wrap(why, cols)


def _privacy(s: tm.State, data: dict, cols: int) -> list[str]:
    """models.html renderPrivacy()."""
    remote = tm.privacy_labels(s.buffer.rows)
    if not remote:
        return []
    return wrap(f"! Enabled and not on this machine ({', '.join(remote)}): "
                f"{_text(data.get('privacy_warning'))}.", cols)


def _models_head(s: tm.State, data: dict, cols: int) -> list[str]:
    out = [_source_line(data)]
    if s.sources["state"].down:
        out += wrap(f"Not saved, {tm.NOT_ANSWERING} (r retries now).", cols)
    if data.get("note"):
        out += wrap("! " + _text(data["note"]), cols)
    return out + ["", "Models, in order"]


def _models(s: tm.State, cols: int) -> Panel:
    data = as_dict(s.sources["state"].data)
    out, anchor = _models_head(s, data, cols), None
    rows, at = _model_rows(s, cols)
    anchor = (len(out) + at, len(out) + at + 1) if at is not None else anchor
    out += rows + _privacy(s, data, cols) + ["", "What LM Studio offers"]
    out += wrap(_discovery_line(data), cols)
    for part in (_candidate_rows, _options):
        if part is _options:
            out += ["", "Options"]
        lines, at = part(s, cols)
        anchor = (len(out) + at, len(out) + at) if at is not None else anchor
        out += lines
    return out + [""] + _models_foot(s, cols), anchor


# ---- Model catalog (settings_panels/catalog.html) ---------------------------------------
def _pinned(v: Any) -> str:
    return "not pinned" if v is None else str(v)


def _on_off(v: Any) -> str:
    return "on" if v is True else ("off" if v is False else "not pinned")


def _size(c: dict) -> str:
    size, files = c.get("size"), as_list(c.get("files"))
    gb = f"{size / 1e9:.1f} GB" if isinstance(size, (int, float)) else "size not known"
    return f"{gb} in {len(files)} {'file' if len(files) == 1 else 'files'}"


def _needs(req: dict) -> str:
    vram, disk = req.get("min_vram_mib"), req.get("min_free_disk_mib")
    parts = [req.get("accelerator"), f"{vram} MiB GPU memory" if vram else None,
             f"{disk} MiB free disk" if disk else None]
    return ", ".join(str(p) for p in parts if p) or "not pinned"


def _runtime(run: dict) -> str:
    why = f" ({run['why']})" if run.get("why") else ""
    return f"{_text(run.get('engine'))} {_pinned(run.get('min_version'))} or later{why}"


def _pin_pairs(c: dict) -> list[tuple[str, Any]]:
    """catalog.html's pinPairs()."""
    load, src = as_dict(c.get("load")), as_dict(c.get("source"))
    kv = as_dict(load.get("kv_cache"))
    return [("Model key", c.get("model_key")),
            ("Source", f"{_text(src.get('url'))} ({_text(src.get('quantization'))})"),
            ("Size", _size(c)),
            ("Context length", _pinned(load.get("context_length"))),
            ("Parallel requests", _pinned(load.get("parallel"))),
            ("GPU offload", _pinned(load.get("gpu"))),
            ("Flash attention", _on_off(load.get("flash_attention"))),
            ("K/V cache", f"{kv['k']} / {_text(kv.get('v'))}" if kv.get("k") else "not pinned"),
            ("K/V cache on GPU", _on_off(load.get("offload_kv_cache_to_gpu"))),
            ("Runtime", _runtime(as_dict(c.get("runtime")))),
            ("Needs", _needs(as_dict(c.get("requires"))))]


def _tested(c: dict) -> list[str]:
    chips = [SEP.join(_text(x) for x in (f"{_text(t.get('os'))} + {_text(t.get('accelerator'))}",
                                         t.get("gpu"), t.get("host"), t.get("date")) if x)
             for t in dicts(c.get("tested_on"))]
    if not chips:
        return ["Tested on: No passing test record yet."]
    return ["Tested on: " + chips[0]] + ["           " + chip for chip in chips[1:]]


def _state_detail(state: dict) -> list[str]:
    out = [f"Loaded here as {state['identifier']}."] if state.get("identifier") else []
    for k, d in as_dict(state.get("diff")).items():
        out.append(f"{k}: pinned {_text(d.get('pinned'))}, loaded {_text(d.get('loaded'))}"
                   if isinstance(d, dict) else f"{k}: {_text(d)}")
    return out + [f"{_text(f.get('status'))}: {_text(f.get('path'))}"
                  for f in dicts(state.get("files"))]


def _install_line(c: dict) -> str:
    inst = as_dict(c.get("install"))
    if inst.get("enabled"):
        return "Install: not in this terminal view yet; use the Settings page"
    return "Install (disabled): " + _text(inst.get("reason"))


def _tier_lines(tier: dict, cols: int) -> list[str]:
    """catalog.html's tierRow(): a capped tier entry's tier line and measured-on caveat."""
    if not tier:
        return []
    pick = " (this machine's pick)" if tier.get("pick") else ""
    caveat = tier.get("caveat")
    return (wrap(f"Tier: {_text(tier.get('label'))}{pick}", cols, INDENT)
            + (wrap(_text(caveat), cols, INDENT) if caveat else []))


def _card_details(c: dict, cols: int) -> list[str]:
    verdict = as_dict(c.get("fit"))
    fit_line = f"On this machine: [{_text(verdict.get('verdict'))}] {_text(verdict.get('reason'))}"
    lines = wrap(c["notes"], cols, INDENT) if c.get("notes") else []
    lines += _tier_lines(as_dict(c.get("tier")), cols)
    lines += _facts(_pin_pairs(c), cols, INDENT)
    for text in _tested(c) + [fit_line.rstrip()] + _state_detail(as_dict(c.get("state"))):
        lines += wrap(text, cols, INDENT)
    return lines


def _card(s: tm.State, c: dict, selected: bool, cols: int) -> list[str]:
    open_ = c.get("id") in s.expanded
    status = "approved" if c.get("status") == "approved" else "candidate, not approved"
    head = (f"{'>' if selected else ' '} {'-' if open_ else '+'} {_text(c.get('display_name'))}"
            f"  [{status}]  [{_text(as_dict(c.get('state')).get('state'))}]")
    lines = wrap(head, cols) + (_card_details(c, cols) if open_ else [])
    return lines + wrap(_install_line(c), cols, INDENT)


def _candidates_line(k: dict) -> str:
    """catalog.html's candidatesLine()."""
    n = k.get("hidden")
    if k.get("on"):
        text = "Candidate entries (tested by no one yet, not approved) are shown."
    elif n:
        text = (f"{n} {'candidate entry is' if n == 1 else 'candidate entries are'} hidden. "
                f"To see them, write on to {_text(k.get('file'))} or set "
                f"{_text(k.get('env'))}=on.")
    else:
        text = ""
    return (text + (" " + _text(k["note"]) if k.get("note") else "")).strip()


def _catalog_head(data: dict, cols: int) -> list[str]:
    cat, actions = as_dict(data.get("catalog")), as_dict(data.get("actions"))
    out = ["Model catalog"] + wrap(CATALOG_INTRO, cols) + [""]
    problems = as_list(cat.get("problems"))
    if problems:
        out += wrap(f"The catalog file {_text(cat.get('file'))} is invalid, so it offers nothing:",
                    cols)
        out += [line for p in problems for line in wrap(p, cols, "  - ")]
    if actions and not actions.get("ok"):
        out += wrap(f"View only: {_text(actions.get('reason'))}.", cols)
    line = _candidates_line(as_dict(cat.get("candidates")))
    return out + (wrap(line, cols) if line else []) + [""]


def _catalog(s: tm.State, data: dict, cols: int) -> Panel:
    out = _catalog_head(data, cols)
    entries = dicts(data.get("entries"))
    if not entries and not as_list(as_dict(data.get("catalog")).get("problems")):
        out.append("The catalog has no entries to show.")
    anchor = None
    for i, c in enumerate(entries):
        lines = _card(s, c, s.focus == "cards" and i == s.card, cols)
        if i == s.card:
            anchor = (len(out), len(out) + len(lines) - 1)
        out += lines
    return out, anchor


# ---- LM Studio (settings_panels/lmstudio.html) ------------------------------------------
def _status_text(lm: dict) -> str:
    if lm.get("supported") is False:
        return _text(lm.get("reason"))
    if not lm.get("found"):
        return "LM Studio was not found on this machine."
    return "LM Studio is installed" + (" and running." if lm.get("running")
                                       else ", and not running now.")


def _machine_text(m: dict) -> str:
    acc = as_dict(m.get("accelerator"))
    if acc.get("kind") == "unknown":
        gpu = "GPU not known"
    else:
        vram = f"{acc['vram_mib']} MiB GPU memory" if acc.get("vram_mib") else None
        gpu = ", ".join(_text(x) for x in (acc.get("gpu"), vram) if x)
    return ", ".join(_text(x) for x in (m.get("os"), gpu) if x)


def _fix_lines(fix: dict, cols: int) -> list[str]:
    deep = INDENT + "  "
    if fix.get("kind") == "link":
        tab = _text(fix.get("href")).lstrip("#")
        where = (f" (press {tm.TAB_IDS.index(tab) + 1} for the {dict(tm.TABS)[tab]} tab)"
                 if tab in tm.TAB_IDS else "")
        return wrap(_text(fix.get("text")) + where, cols, deep)
    out = wrap(fix.get("text"), cols, deep)
    if fix.get("kind") == "act":
        out += wrap(_act_line(fix), cols, deep)
    return out


def _act_line(fix: dict) -> str:
    """The "Do this for me" line of an act fix. The TUI never runs an action itself: an
    enabled one (setup_actions.offer(): enabled True, reason None) is pointed at the
    Settings page and `igorlmctl setup --fix <action>`; a disabled one, or one in the
    older shape with no "enabled", is not available here, with its reason when it has one."""
    if fix.get("enabled") is True:
        label, action = _text(fix.get("label")).strip(), _text(fix.get("action")).strip()
        what = f" ({label})" if label else ""
        where = f", or with: igorlmctl setup --fix {action}" if action else ""
        return f"Do this for me{what}: run it from the Settings page in a browser{where}"
    reason = _text(fix.get("reason")).strip()
    return "Do this for me: not available here" + (f" ({reason})" if reason else "")


def _check_lines(c: dict, cols: int) -> list[str]:
    status = as_key(c.get("status"))
    word = STATE_WORDS.get(status, _text(status)) + ("" if c.get("blocking") else " (optional)")
    out = wrap(f"{GLYPHS.get(status, '?  ')} {_text(c.get('id'))}  {_text(c.get('title'))}: "
               f"{word}", cols)
    out += wrap(c.get("detail"), cols, INDENT + "  ")
    for e in dicts(c.get("engines")):
        out += wrap(f"{GLYPHS.get(as_key(e.get('status')), '?  ')} {_text(e.get('label'))} "
                    f"{_text(e.get('url'))} {_text(e.get('detail'))}", cols, INDENT + "  ")
    fix = as_dict(c.get("fix"))
    return out + (_fix_lines(fix, cols) if fix else [])


def _setup_lines(setup: dict, cols: int) -> list[str]:
    if not setup:
        return []
    checks, counts = dicts(setup.get("checks")), as_dict(setup.get("counts"))
    total = len(checks) - as_int(counts.get("n/a"))
    summary = (f"{as_int(counts.get('ok'))} of {total} checks ok: "
               + ("LM Studio is set up for IgorLM." if setup.get("ready")
                  else "setup is not finished yet.")
               + (f" {setup['note']}." if setup.get("note") else ""))
    out = ["Setup"] + wrap(summary, cols)
    for c in checks:
        out += _check_lines(c, cols)
    return out + wrap(LEGEND, cols) + [""]


def _lm_facts(lm: dict, actions: dict) -> list[tuple[str, Any]]:
    """lmstudio.html's facts list."""
    rt = as_dict(lm.get("runtime"))
    api = f"{_text(lm.get('api'))}: {'answering' if lm.get('api_up') else 'not answering'}"
    return [("Install kind", lm.get("kind") or ("unknown" if lm.get("found") else "none")),
            ("lms (command line)", lm.get("lms") or "not found"),
            ("LM Studio home", lm.get("home")), ("App", lm.get("app")),
            ("Models folder", lm.get("models_dir")), ("API", api),
            ("Runtime", f"{_text(rt.get('name'))} {_text(rt.get('version'))}" if rt
             else "not known"),
            ("This machine", _machine_text(as_dict(lm.get("machine")))),
            ("Catalog actions", "allowed" if actions.get("ok") else actions.get("reason"))]


def _guidance_lines(guidance: dict, cols: int) -> list[str]:
    """The install guidance, display-only (D-C14). Its lines are commands to copy, so a long
    one is cut with a trailing backslash instead of being re-flowed."""
    if not guidance:
        return []
    out = ["", "Installing LM Studio"]
    out += wrap("Copy these steps and run them yourself; IgorLM never runs them.", cols)
    room = max(4, cols - len(INDENT))
    for line in _text(guidance.get("text")).split("\n"):
        while len(line) > room:
            out.append(INDENT + line[:room - 1] + "\\")
            line = line[room - 1:]
        out.append(INDENT + line)
    return out


def _lmstudio(s: tm.State, data: dict, cols: int) -> Panel:
    lm = as_dict(data.get("lmstudio"))
    out = ["LM Studio"] + wrap(LMSTUDIO_INTRO, cols) + [""]
    out += _setup_lines(as_dict(data.get("setup")), cols)
    out += ["Details"] + wrap(_status_text(lm), cols)
    out += _facts(_lm_facts(lm, as_dict(data.get("actions"))), cols, "  ")
    return out + _guidance_lines(as_dict(lm.get("guidance")), cols), None


# ---- About (settings_panels/about.html) ----------------------------------------------------
def _about(s: tm.State, cols: int) -> Panel:
    src = s.sources["catalog"]
    out = ["About", "", CREDIT, f"Licence: {LICENCE}"]
    if src.down:
        return out + [f"Commit: {tm.NOT_ANSWERING}", f"Documentation: {tm.NOT_ANSWERING}",
                      ""] + _down_lines(s, src, cols), None
    about = as_dict(as_dict(src.data).get("about"))
    if not about:
        return out + ["Commit: ...", "Documentation: ...", ""] + _waiting(src, cols), None
    docs = as_dict(about.get("docs"))
    out += [f"Commit: {_text(about.get('commit'))}"]
    out += wrap(f'Documentation: README.md, section "{_text(docs.get("section"))}" '
                f'({_text(docs.get("file"))})', cols)
    return out, None


RENDERERS: dict[str, Callable[[tm.State, dict, int], Panel]] = {
    "catalog": _catalog, "lmstudio": _lmstudio}


def panel(s: tm.State, cols: int) -> Panel:
    """The shown tab's lines and its selection's line range."""
    tab = tm.TAB_IDS[s.tab]
    if tab == "about":
        return _about(s, cols)
    if tab == "models" and s.buffer is not None:
        return _models(s, cols)
    src = s.sources[tm.SOURCE_OF[tab]]
    if src.down:
        return _down_lines(s, src, cols), None
    if src.data is None or tab == "models":
        return _waiting(src, cols), None
    lines, anchor = RENDERERS[tab](s, src.data, cols)
    if not src.error:
        return lines, anchor
    extra = wrap(src.error, cols)
    return extra + lines, (anchor[0] + len(extra), anchor[1] + len(extra)) if anchor else None


# ---- overlays -------------------------------------------------------------------------------
_box_width = tm.box_width


def _box(lines: list[str], cols: int, height: int, ascii_only: bool) -> list[str]:
    """`lines` in a bordered box centred in `cols`, at most `height` rows tall."""
    w = _box_width(cols)
    pad = " " * ((cols - w) // 2)
    inner = [f"| {fit(line, w - 4, ascii_only)} |" for line in lines[:max(0, height - 2)]]
    edge = "+" + "-" * (w - 2) + "+"
    return [pad + row for row in [edge] + inner + [edge]]


EDITOR_KEYS = "Enter: accept    Esc: cancel"


def _editor_box(s: tm.State, cols: int, height: int) -> tuple[list[str], tuple[int, int]]:
    """The line editor's box and its cursor (row, col) inside the box. A long prompt is cut,
    never the input line or the keys line, so the text typed is always seen."""
    ov, w = s.overlay, _box_width(cols) - 4
    view_from = max(0, ov.cursor - (w - 3))
    shown = ov.value[view_from:view_from + w - 2]
    prompt = wrap(ov.text, w)[:max(0, height - 2 - 3)]
    box = _box(prompt + ["> " + shown, "", EDITOR_KEYS], cols, height, s.ascii_only)
    return box, (1 + len(prompt), 2 + ov.cursor - view_from + 2)


def _overlay_lines(s: tm.State, cols: int,
                   height: int) -> tuple[list[str], tuple[int, int] | None]:
    """The overlay's box and the editor cursor's (row, col) inside it (None when no cursor)."""
    ov, w = s.overlay, _box_width(cols) - 4
    if ov.kind == "help":
        text = tm.help_text(cols)
        room = tm.help_room(s.rows, cols)
        start = min(ov.scroll, max(0, len(text) - room))
        head = wrap("Keys (Esc closes; Up, Down, PgUp, PgDn scroll)", w)[:1] + [""]
        return _box(head + text[start:start + room], cols, height, s.ascii_only), None
    if ov.kind == "confirm":
        body = wrap(ov.text, w)[:max(1, height - 4)] + ["", "y: yes    n, Esc or Enter: no"]
        return _box(body, cols, height, s.ascii_only), None
    return _editor_box(s, cols, height)


def _place_overlay(s: tm.State, body: list[str], cols: int, top: int) -> tuple[int, int] | None:
    """Draw the overlay over `body` from row `top`; the cursor's (row, col), if any."""
    height = len(body) - top
    box, cur = _overlay_lines(s, cols, height)
    start = top + max(0, (height - len(box)) // 2)
    for i, line in enumerate(box):
        if start + i < len(body):
            body[start + i] = line
    if cur is None:
        return None
    return start + cur[0], (cols - _box_width(cols)) // 2 + cur[1]


# ---- the shell ------------------------------------------------------------------------------
def _title(s: tm.State, cols: int) -> str:
    left = TITLE + (" [unsaved edits]" if s.buffer and s.buffer.dirty else "")
    right = "?: help  q: quit"
    gap = cols - len(left) - len(right)
    return left + " " * gap + right if gap >= 2 else left


def _rail(s: tm.State) -> list[str]:
    out = []
    for i, (_ident, label) in enumerate(tm.TABS):
        mark = ">" if s.focus == "rail" and s.rail == i else " "
        out.append(f"{mark}[{i + 1} {label}]" if s.tab == i else f"{mark} {i + 1} {label}")
    return out


def _tab_row(s: tm.State, cols: int) -> str:
    full = " ".join(_rail(s))
    if len(full) <= cols:
        return full
    return " ".join(r if s.tab == i else r[:3] for i, r in enumerate(_rail(s)))


def _viewport(s: tm.State, n: int, height: int, anchor: tuple[int, int] | None) -> tuple[int, int]:
    """(offset, max offset): the stored scroll, moved just enough to show the selection when
    the view follows it."""
    top = max(0, n - height)
    off = min(max(0, s.scroll.get(tm.TAB_IDS[s.tab], 0)), top)
    if anchor and s.follow:
        first, last = anchor
        if last - off >= height:
            off = last - height + 1
        off = min(first, off)
    return min(max(0, off), top), top


class _Layout(NamedTuple):
    top: list[str]                     # title (and the tab row when narrow)
    view: list[str]                    # the panel's visible lines, rail merged in
    anchor: tuple[int, int] | None
    offset: int
    max_offset: int
    wide: bool


def _layout(s: tm.State) -> _Layout:
    rows, cols = s.rows, s.cols
    wide = cols >= WIDE
    top = [_title(s, cols)] + ([] if wide else [_tab_row(s, cols)])
    height = rows - len(top) - 1 - len(credit_lines(cols))
    pw = cols - RAIL_W - 1 if wide else cols
    content, anchor = panel(s, pw)
    off, top_off = _viewport(s, len(content), height, anchor)
    view = (content[off:off + height] + [""] * height)[:height]
    if wide:
        rail = (_rail(s) + [""] * height)[:height]
        view = [fit(r, RAIL_W) + "|" + fit(v, pw, s.ascii_only) for r, v in zip(rail, view)]
    return _Layout(top, view, anchor, off, top_off, wide)


def _highlights(s: tm.State, lay: _Layout) -> tuple[tuple[int, int, int], ...]:
    """Reverse video for the rail's cursor and the panel's selected line (never colour)."""
    out, n = [], len(lay.top)
    if lay.wide and s.focus == "rail" and s.rail < len(lay.view):
        out.append((n + s.rail, 0, RAIL_W))
    a = lay.anchor
    if a and s.focus != "rail" and lay.offset <= a[0] < lay.offset + len(lay.view):
        out.append((n + a[0] - lay.offset, RAIL_W + 1 if lay.wide else 0, s.cols))
    return tuple(out)


def _too_small(rows: int, cols: int) -> list[str]:
    return ["Terminal too small", f"IgorLM Settings needs {MIN_COLS}x{MIN_ROWS}; "
                                  f"this is {cols}x{rows}."]


def frame(s: tm.State) -> Frame:
    """The whole screen for `s` at its size."""
    if s.rows < MIN_ROWS or s.cols < MIN_COLS:
        return Frame(compose(_too_small(s.rows, s.cols), s.rows, s.cols, s.ascii_only),
                     None, (), 0, 0)
    lay = _layout(s)
    body = lay.top + lay.view + [s.flash or HINT]
    if s.overlay:
        cursor = _place_overlay(s, body, s.cols, len(lay.top))
        lights: tuple[tuple[int, int, int], ...] = ()
    else:
        cursor, lights = None, _highlights(s, lay)
    return Frame(compose(body, s.rows, s.cols, s.ascii_only), cursor, lights, lay.offset,
                 lay.max_offset)


def error_frame(rows: int, cols: int, message: str) -> list[str]:
    """A screen for a fault in the TUI itself, still through compose(), so the credit stays."""
    return compose(["IgorLM Settings hit a problem drawing this screen:", ""]
                   + wrap(sanitize(message), cols) + ["", "Press q to quit."], rows, cols)


def render(s: tm.State) -> list[str]:
    """frame(s)'s lines: what the terminal shows."""
    return frame(s).lines
