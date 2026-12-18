"""The history scan's dashboard routes (feature_dashboard Phase 6: FR-20, FR-21, FR-22).

settings_page.py owns the routes and the guard (`_denied()` first in every handler, through
its _get/_post factories); this module owns what they answer:

  GET  /settings/api/history-scan          state(): the cadence in force (with EC-30's note),
                                           its choices, Off's warning (FR-21) with Claude Code's
                                           retention, the last scan and the on-demand job. Home
                                           and Performance carry the same block as
                                           "history_scan"
  POST /settings/api/history-scan/cadence  set_cadence(): {"mode": one of
                                           scan_cadence.CHOICES}, as the mode and footer
                                           routes take; 200 with state(), 400 for anything
                                           else (nothing written)
  POST /settings/api/history-scan/run      run(): history_scan.on_demand().trigger(), which
                                           answers at once: 202 "started", 200 "already
                                           running" or 200 "off" (FR-22). The scan is a child
                                           process, never this one (NFR-1)

Every function here does file I/O, so the routes run them in a worker thread.
"""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from igorlm import history_scan
from igorlm import scan_cadence

FIELD = "mode"                  # the body field, as /mode and /footer take
Reply = tuple[int, dict]
_CHOICES = tuple({"value": v, "label": scan_cadence.LABELS[v]} for v in scan_cadence.CHOICES)


def _last_scan() -> dict[str, Any]:
    """The background scan's record (effectiveness.scan_status: a small file, never the
    index): when it last worked, when it was last tried, and its last error. effectiveness is
    imported here, on the first poll, for its one path rule; nothing here scans."""
    from igorlm import effectiveness
    status = effectiveness.scan_status()
    return {"last_scan": status.get("last_success"), "last_attempt": status.get("last_attempt"),
            "last_error": status.get("last_error")}


def state(settings_path: str | None = None) -> dict[str, Any]:
    """The history scan block: cadence, label, source, note (EC-30), default, choices, off,
    warning (None unless Off), retention_days/_source/_note (Claude Code's cleanupPeriodDays,
    read only from `settings_path`, default ~/.claude/settings.json), running, job (the last
    on-demand scan) and the last scan's times."""
    cadence = scan_cadence.read()
    off = cadence.value == scan_cadence.OFF
    kept = scan_cadence.retention(settings_path)
    runner = history_scan.on_demand()
    return dict({"cadence": cadence.value, "label": scan_cadence.LABELS[cadence.value],
                 "source": cadence.source, "note": cadence.note,
                 "default": scan_cadence.DEFAULT, "choices": [dict(c) for c in _CHOICES],
                 "off": off,
                 "warning": scan_cadence.off_warning(kept) if off else None,
                 "retention_days": kept.days, "retention_source": kept.source,
                 "retention_note": kept.note, "running": runner.running(),
                 "job": runner.snapshot()}, **_last_scan())


def set_cadence(body: Mapping) -> Reply:
    """POST /settings/api/history-scan/cadence {"mode"}: 200 and state(); 400 for a value
    that is not one of scan_cadence.CHOICES; 503 when the state file cannot be written. The
    scheduler reads it at its next check (FR-20); a scan running now finishes (EC-31)."""
    value = body.get(FIELD)
    if not isinstance(value, str) or value not in scan_cadence.CHOICES:
        return 400, {"error": f"the body must be {{\"{FIELD}\": one of "
                              f"{', '.join(scan_cadence.CHOICES)}}}"}
    try:
        scan_cadence.cadence_setting().write(value)
    except OSError as e:
        return 503, {"error": f"the history scan cadence could not be written: {e}"}
    return 200, state()


def run(_body: Mapping) -> Reply:
    """POST /settings/api/history-scan/run: 202 {"status": "started"} when a scan child
    started, 200 {"status": "already running" | "off"} otherwise; each with state()."""
    status = history_scan.on_demand().trigger()
    return (202 if status == history_scan.STARTED else 200), dict(state(), status=status)
