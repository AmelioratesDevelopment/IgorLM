"""The VRAM tier comparison: `igorlmctl bench tiers RUN_REF RUN_TIER...` (feature_vram_tiers
Task 5.1, FR-10, FR-14, NFR-4).

WHY THIS EXISTS. A user choosing a card asks "what do I lose on a smaller one?". The answer is
a set of stored bench runs: a 16 GB reference and one run per tier, each held to its tier's
budget on a larger card. This module lays them side by side. It adds no statistics:

  * bench_compare.compare() of the runs, the reference first, is the one statistics site
    (offsets, paired deltas and intervals, per-tool rates, speed). Its refusals are this
    report's refusals: an invalid run (bench_validity), different commits without
    `--allow commit`, a different corpus and the rest. A refused report has no rows, so an
    invalid run is never shown as a tier result.
  * Per run it adds the run's own `cap` block and its verdict line (vram_tiers), the
    relative offset (offset over the reference's, both compare's), the input window and
    S/M/L coverage of the run's recorded context (vram_tiers.coverage, the one window
    rule), the feature matrix (plan § Design Q2) and the measured-on caveat
    (vram_tiers.caveat).
  * NFR-4: every speed figure of a capped run (measured on a larger card) carries the
    best-case mark and its caveat. Quality and memory carry to a real card, so they never
    do.
  * FR-14: clew stays optional. A clew tool a run did not run reads "not run", never 0; one
    that ran in some runs only reads "not compared" in the others (compare leaves it out).
  * Host memory is the run's `sampler.host` block when the run file has one
    (bug_bench_host_ram_and_dead_session FR-9); older runs read "not recorded".

report() returns one schema-1 document (the CLI's --json); text() renders it, from the
document alone, so the text of a parsed --json is the CLI's text. Pure and stdlib only.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from igorlm import bench_compare
from igorlm import bench_corpus
from igorlm import view_policy
from igorlm import vram_tiers
from igorlm.tier_approval import CLEW_TOOLS

SCHEMA = 1
RELATIVE_DIGITS = 3
REFERENCE_TIER = 16
DASH = "—"
MARK = "†"                                   # a best-case speed figure (NFR-4)
LABEL_W, CELL_W = 22, 22                     # the text table's label and cell widths
FEATURE_LABEL_W, FEATURE_CELL_W = 34, 23
COMPARED, NOT_RUN, NOT_COMPARED = "compared", "not run", "not compared"
NOT_RECORDED = "not recorded"
NO_WINDOW = "window not recorded"
NO_TIER_LINE = "no tier: this run was measured without --tier, so it judges no tier"

LOCATE, READERS, DRAFT, COMMIT = ("locate", "digest / search / run_and_digest", "draft",
                                  "commit_message")
CLEW, VISION = "clew_digest / clew_explore", "describe_image"
FEATURES = (LOCATE, READERS, DRAFT, COMMIT, CLEW, VISION)
WINDOW_FEATURES = (LOCATE, READERS, DRAFT, COMMIT)
SPEED_LABELS = (("p50 latency", "Latency vs", "Output tok/s", "Tasks/h")
                + tuple(f"{t} p50" for t in bench_corpus.TOOLS))


# ---- reading a run ---------------------------------------------------------------------------
def _get(doc: Any, *path: str) -> Any:
    for key in path:
        doc = doc.get(key) if isinstance(doc, Mapping) else None
    return doc


def _whole(value: Any) -> int | None:
    """A positive int, or None (a bool, a float or a damaged field)."""
    return value if type(value) is int and value > 0 else None


def _cap(run: Mapping) -> dict | None:
    """The run's cap block when it names a tier, else None."""
    cap = run.get("cap")
    if not isinstance(cap, Mapping) or cap.get("tier_gb") not in vram_tiers.TIERS:
        return None
    return dict(cap)


def _ran(run: Mapping, tool: str) -> bool:
    """Did the run record any task of `tool` (and not mark it not run)?"""
    if _get(run, "not_run", tool):
        return False
    return any(isinstance(t, Mapping) and t.get("tool") == tool for t in run.get("tasks") or ())


def _relative(offset: float | None, ref_offset: float | None) -> float | None:
    if offset is None or not ref_offset:
        return None
    return round(offset / ref_offset, RELATIVE_DIGITS)


# ---- the feature matrix (plan § Design Q2) ---------------------------------------------------
def features(coverage: Mapping | None, clew_ran: bool) -> dict:
    """What each capability keeps in a window of `coverage` (vram_tiers.coverage; None when
    the run recorded no context), and whether clew was measured. Short words, one per cell."""
    if coverage is None:
        out = dict.fromkeys(WINDOW_FEATURES, NO_WINDOW)
    else:
        kb, cap = coverage["window_kb"], view_policy.LOCATE_MAX_INPUT
        out = {LOCATE: (f"full {cap // vram_tiers.KIB} KB cap"
                        if coverage["window_chars"] >= cap else f"cut above ~{kb} KB"),
               READERS: f"PARTIAL above ~{kb} KB", DRAFT: "works",
               COMMIT: f"refused above ~{kb} KB"}
    out[CLEW] = "measured" if clew_ran else NOT_RUN
    out[VISION] = "unchanged (CPU)"
    return out


# ---- one row per run -------------------------------------------------------------------------
def _measured_on(run: Mapping, cap: Mapping | None) -> dict:
    gpus = [g for g in _get(run, "hardware", "gpus") or () if isinstance(g, Mapping)]
    cls = _get(run, "hardware", "gpu_class")
    caveat = vram_tiers.caveat(cap["tier_gb"], cls) if cap else None
    return {"gpu": gpus[0].get("name") if gpus else None,
            "vram_mib": gpus[0].get("vram_mib") if gpus else None, "gpu_class": cls,
            "real_card": None if cap is None else caveat is None, "caveat": caveat}


def _quality(score: Mapping, ref_offset: float | None, comp: Mapping | None) -> dict:
    overall = (comp or {}).get("overall") or {}
    return {"offset": score.get("offset"), "relative": _relative(score.get("offset"), ref_offset),
            "delta": overall.get("delta"), "ci": overall.get("ci"),
            "verdict": overall.get("verdict"), "pass_rate": score.get("pass_rate"),
            "invented_rate": score.get("invented_rate")}


def _tool(run: Mapping, tool: str, score: Mapping, comp: Mapping | None,
          not_compared: Mapping) -> dict:
    """One tool of one run: compared (its rate, and against the reference its change), not
    run in this run, or not compared (it did not run in every run)."""
    if tool in (score.get("tools") or {}) and tool not in not_compared:
        own = score["tools"][tool]
        vs = _get(comp, "tools", tool) or {}
        return {"status": COMPARED, "rate": own.get("rate"), "delta": vs.get("delta"),
                "ci": vs.get("ci"), "verdict": vs.get("verdict")}
    if not _ran(run, tool):
        reason = _get(run, "not_run", tool) or "no task of it in this run"
        return {"status": NOT_RUN, "reason": reason}
    return {"status": NOT_COMPARED, "reason": not_compared.get(tool)}


def _speed(score: Mapping, cdoc: Mapping, comp: Mapping | None, caveat: str | None) -> dict:
    """Every speed figure of one run, and only here, beside its best-case flag and caveat
    (NFR-4). `comp` is the run's comparison (None for the reference, whose figures come from
    the first comparison compare did not leave speed out of). All None when compare left
    this run's speed out across machines."""
    omitted = comp.get("speed_omitted") if comp else None
    if omitted:
        return {"p50_ms": None, "tools_p50_ms": None, "tok_s_out_p50": None,
                "tasks_per_hour": None, "ratio": None, "ratio_ci": None, "omitted": omitted,
                "best_case": False, "caveat": caveat}
    if comp is None:
        side, src = "baseline", next((c["speed"] for c in cdoc["comparisons"]
                                      if c.get("speed")), None)
    else:
        side, src = "run", comp.get("speed")
    overall = _get(src, "overall") if side == "run" else None
    return {"p50_ms": score.get("p50_ms"),
            "tools_p50_ms": {t: b.get("p50_ms") for t, b in (score.get("tools") or {}).items()
                             if t not in cdoc["not_compared"]},
            "tok_s_out_p50": score.get("tok_s_out_p50"),
            "tasks_per_hour": _get(src, "tasks_per_hour", side),
            "ratio": _get(overall, "ratio"), "ratio_ci": _get(overall, "ci"),
            "omitted": None, "best_case": caveat is not None, "caveat": caveat}


def _tier_fields(cap: Mapping | None) -> dict:
    """The row's tier, its label, the cap block and the memory verdict line."""
    if cap is None:
        return {"tier_gb": None, "tier_label": None, "cap": None, "memory_line": NO_TIER_LINE}
    return {"tier_gb": cap["tier_gb"], "tier_label": vram_tiers.tier_label(cap["tier_gb"]),
            "cap": cap, "memory_line": vram_tiers.verdict_line(cap)}


def _row(run: Mapping, cdoc: Mapping, comp: Mapping | None, ref_offset: float | None) -> dict:
    rid = str(run.get("run_id"))
    score = cdoc["scores"].get(rid) or {}
    cap = _cap(run)
    measured = _measured_on(run, cap)
    ctx = _whole(_get(run, "profile", "settings", "context_length"))
    coverage = vram_tiers.coverage(ctx) if ctx else None
    host = _get(run, "sampler", "host")
    return {"run_id": rid, "reference": comp is None,
            "entry_id": _get(run, "model", "entry_id"), "model": _get(run, "model", "file"),
            "profile": _get(run, "profile", "id"), **_tier_fields(cap),
            "ram_peak_mib": score.get("ram_peak_mib"),
            "host_memory": dict(host) if isinstance(host, Mapping) else None,
            "measured_on": measured, "context_tokens": ctx, "coverage": coverage,
            "quality": _quality(score, ref_offset, comp),
            "tools": {t: _tool(run, t, score, comp, cdoc["not_compared"])
                      for t in _tools_shown(cdoc)},
            "speed": _speed(score, cdoc, comp, measured["caveat"]),
            "features": features(coverage, any(_ran(run, t) for t in sorted(CLEW_TOOLS)))}


def _tools_shown(cdoc: Mapping) -> list[str]:
    """Every tool compare saw, plus clew's (FR-14: shown as not run), in the corpus order."""
    seen = set(cdoc["shared"]["tools"]) | set(cdoc["not_compared"]) | CLEW_TOOLS
    return [t for t in bench_corpus.TOOLS if t in seen]


def _notes(runs: Sequence[Mapping]) -> list[str]:
    cap = _cap(runs[0]) if runs else None
    if cap and cap["tier_gb"] == REFERENCE_TIER:
        return []
    what = f"a {cap['tier_gb']} GB tier run" if cap else "a run without --tier"
    return [f"The reference {runs[0].get('run_id')} is {what}, not a {REFERENCE_TIER} GB tier "
            "run: every relative figure is against it."]


def report(runs: Sequence[Mapping], accepted_judges: Iterable[str],
           options: bench_compare.Options = bench_compare.Options()) -> dict:
    """The schema-1 tier comparison of `runs` (the first is the reference). A report that
    bench compare refuses carries the refusals and no rows."""
    cdoc = bench_compare.compare(runs, accepted_judges, options)
    doc = {"schema": SCHEMA, "reference": cdoc["baseline"], "refusals": cdoc["refusals"],
           "caveats": cdoc["caveats"], "notes": [], "rows": [], "compare": cdoc}
    if cdoc["refusals"]:
        return doc
    ref_offset = (cdoc["scores"].get(cdoc["baseline"]) or {}).get("offset")
    comps = {c["run"]: c for c in cdoc["comparisons"]}
    doc["rows"] = [_row(r, cdoc, None if i == 0 else comps.get(str(r.get("run_id"))),
                        ref_offset) for i, r in enumerate(runs)]
    doc["notes"] = _notes(runs)
    return doc


# ---- text ------------------------------------------------------------------------------------
def _letter(i: int) -> str:
    return chr(ord("A") + i)


def _line(label: str, values: Iterable[str], label_w: int = LABEL_W,
          cell_w: int = CELL_W) -> str:
    """One table line; every cell keeps at least one space before the next column."""
    return (f"{label:<{label_w}}" + "".join(f"{v:<{cell_w - 1}} " for v in values)).rstrip()


def _mib(v: Any, sign: str = "") -> str:
    return DASH if not isinstance(v, (int, float)) else f"{v:{sign},} MiB"


def _pct(v: Any, digits: int = 1) -> str:
    return DASH if v is None else f"{v * 100:.{digits}f}%"


def _num(v: Any, fmt: str) -> str:
    return DASH if v is None else fmt.format(v)


def _ci(ci: Any, scale: float = 1.0, fmt: str = "{:+.2f}") -> str:
    if not ci:
        return DASH
    return f"[{fmt.format(ci[0] * scale)}, {fmt.format(ci[1] * scale)}]"


def _card(measured: Mapping) -> str:
    gb = vram_tiers.card_gb(measured.get("gpu_class"))
    if gb is None:
        return "card not known"
    return f"{gb} GB card" + (", capped" if measured.get("real_card") is False else "")


def _header(doc: Mapping) -> list[str]:
    lines = ["bench tiers (unofficial): each run against the reference A"]
    for i, r in enumerate(doc["compare"].get("runs") or ()):
        role = "reference" if i == 0 else "tier run"
        lines.append(f"  {_letter(i)} {role:<9} {r['run_id']}  "
                     f"{r.get('entry_id') or DASH}  {r.get('model') or DASH}  {r.get('mode')} "
                     f"{r.get('target')}  corpus {r.get('corpus')} {r.get('split')}")
    return lines


def _preamble(doc: Mapping) -> list[str]:
    cdoc = doc["compare"]
    basis = cdoc.get("basis") or {}
    lines = [f"Shared tasks: {cdoc['shared']['n']} (every figure is over the tasks all runs "
             f"share) · basis: weights {basis.get('weights')}, mix {basis.get('mix')}"]
    lines += [f"Caveat: {c['message']}" for c in doc.get("caveats") or ()]
    return lines + [f"Note: {n}" for n in doc.get("notes") or ()]


def _tier_cell(row: Mapping) -> str:
    if row["tier_gb"] is None:
        return "no tier"
    return f"{row['tier_gb']} GB" + (" (reference)" if row["reference"] else "")


def _sml(row: Mapping) -> str:
    cov = row["coverage"]
    if cov is None:
        return NOT_RECORDED
    return "/".join(cov["classes"][c]["coverage"] for c in bench_corpus.SIZE_CLASSES)


def _host(row: Mapping) -> str:
    host = row["host_memory"]
    if host is None:
        return NOT_RECORDED
    peak = host.get("engine_rss_peak_mib")
    return f"engine {peak:,} MiB" if isinstance(peak, int) else "see --json"


def _memory_lines(rows: Sequence[Mapping]) -> list[str]:
    caps = [r["cap"] or {} for r in rows]
    return [_line("Footprint", (_mib(c.get("footprint_peak_mib")) if c else DASH
                                for c in caps)),
            _line("Budget", (_mib(c.get("budget_mib")) for c in caps)),
            _line("Headroom", (_mib(c.get("headroom_mib"), "+") for c in caps)),
            _line("Memory verdict", (c.get("verdict") or "no tier" for c in caps)),
            _line("RAM peak", (_mib(r["ram_peak_mib"], "+") for r in rows)),
            _line("Host RAM", (_host(r) for r in rows))]


def _summary_lines(rows: Sequence[Mapping]) -> list[str]:
    q = [r["quality"] for r in rows]
    return [_line("", (_letter(i) for i in range(len(rows)))),
            _line("Tier", (_tier_cell(r) for r in rows)),
            _line("Measured on", (_card(r["measured_on"]) for r in rows)),
            _line("Context", (_num(r["context_tokens"], "{:,}") if r["context_tokens"]
                              else NOT_RECORDED for r in rows)),
            _line("Window", (_num(_get(r, "coverage", "window_kb"), "~{:,} KB")
                             for r in rows)),
            _line("S / M / L inputs", (_sml(r) for r in rows)),
            *_memory_lines(rows),
            _line("Offset", (_num(x["offset"], "{:.1f}") for x in q)),
            _line("Relative offset", (_pct(x["relative"]) for x in q)),
            _line("Offset change vs A", (_num(x["delta"], "{:+.2f}") for x in q)),
            _line("  95% interval", (_ci(x["ci"]) for x in q)),
            _line("  verdict", (x["verdict"] or DASH for x in q)),
            _line("Pass rate", (_pct(x["pass_rate"]) for x in q)),
            _line("Invented facts", (_pct(x["invented_rate"]) for x in q))]


def _tool_names(row: Mapping) -> list[str]:
    """The row's tools in the corpus order (a parsed --json has its keys sorted)."""
    return [t for t in bench_corpus.TOOLS if t in row["tools"]]


def _tool_cell(t: Mapping, reference: bool) -> str:
    if t["status"] != COMPARED:
        return t["status"]
    rate = _pct(t.get("rate"), 0)
    if reference or t.get("delta") is None:
        return rate
    return f"{rate} {t['delta'] * 100:+.0f} {_ci(t.get('ci'), 100, '{:+.0f}').replace(' ', '')}"


def _tool_lines(rows: Sequence[Mapping]) -> list[str]:
    lines = ["", "Pass rate per tool (then the change against A in points, and its 95% "
             "interval)"]
    for tool in _tool_names(rows[0]):
        lines.append(_line(tool, (_tool_cell(r["tools"][tool], r["reference"]) for r in rows)))
    clear = [f"{_letter(i)} {tool} {r['tools'][tool]['verdict']}" for i, r in enumerate(rows)
             for tool in _tool_names(r)
             if r["tools"][tool].get("verdict") in (bench_compare.BETTER, bench_compare.WORSE)]
    lines.append("Clear differences against A: " + (", ".join(clear) if clear else "none"))
    return lines


def _marked(text: str, row: Mapping) -> str:
    """A speed figure, with the best-case mark on a capped run's (NFR-4)."""
    if row["speed"]["omitted"]:
        return "left out"
    if text == DASH or not row["speed"]["best_case"]:
        return text
    return f"{text} {MARK}"


def _speed_lines(rows: Sequence[Mapping]) -> list[str]:
    sp = [r["speed"] for r in rows]
    lines = ["", f"Speed (on the card it was measured on; {MARK} a best case, see below)",
             _line("p50 latency", (_marked(_num(s["p50_ms"] and s["p50_ms"] / 1000, "{:.1f} s"),
                                           r) for s, r in zip(sp, rows))),
             _line("Latency vs A", (_marked(_num(s["ratio"], "{:.2f}x"), r)
                                    for s, r in zip(sp, rows))),
             _line("Output tok/s", (_marked(_num(s["tok_s_out_p50"], "{:.1f}"), r)
                                    for s, r in zip(sp, rows))),
             _line("Tasks/h", (_marked(_num(s["tasks_per_hour"], "{:,.0f}"), r)
                               for s, r in zip(sp, rows)))]
    for tool in _tool_names(rows[0]):
        if all(r["tools"][tool]["status"] == COMPARED for r in rows):
            lines.append(_line(f"{tool} p50", (
                _marked(_num(_get(r, "speed", "tools_p50_ms", tool), "{:,.0f} ms"), r)
                for r in rows)))
    return lines


def _feature_lines(rows: Sequence[Mapping]) -> list[str]:
    head = _line("Feature", (_letter(i) for i in range(len(rows))), FEATURE_LABEL_W,
                 FEATURE_CELL_W)
    return ["", "What each run's window keeps (PARTIAL is IgorLM's loud cut)", head] + [
        _line(name, (r["features"][name] for r in rows), FEATURE_LABEL_W, FEATURE_CELL_W)
        for name in FEATURES]


def _footer(doc: Mapping, rows: Sequence[Mapping]) -> list[str]:
    lines = [""]
    caveats: dict[str, list[str]] = {}
    for i, r in enumerate(rows):
        if r["speed"]["best_case"]:
            caveats.setdefault(r["speed"]["caveat"], []).append(_letter(i))
        if r["speed"]["omitted"]:
            lines.append(f"{_letter(i)} speed left out: {r['speed']['omitted']}")
    lines += [f"{MARK} {', '.join(letters)}: {text}" for text, letters in caveats.items()]
    lines += [f"{_letter(i)} memory: {r['memory_line']}" for i, r in enumerate(rows)]
    footnote = doc["compare"].get("footnote")
    return lines + ([footnote] if footnote else []) + [
        "Each tool's p-value and every interval are in --json and in igorlmctl bench "
        "compare."]


def text(doc: Mapping) -> str:
    """The terminal rendering of report()'s document (or of its parsed --json)."""
    lines = _header(doc)
    if doc.get("refusals"):
        return "\n".join(lines + ["Refused:"] + [f"  {r['message']}" for r in doc["refusals"]])
    rows = doc["rows"]
    lines += _preamble(doc) + [""] + _summary_lines(rows) + _tool_lines(rows)
    lines += _speed_lines(rows) + _feature_lines(rows) + _footer(doc, rows)
    return "\n".join(lines)
