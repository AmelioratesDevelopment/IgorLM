#!/usr/bin/env python3
"""scan_cadence — how often the history scan runs, and how long Claude Code keeps transcripts.

feature_dashboard Phase 6 (FR-20, FR-21, EC-30). The daemon's history scan (history_scan.py)
copies what the transcripts say into the cost and effectiveness indexes before Claude Code
deletes them. How often it runs is a daemon-wide setting, kept like the others
(igorlm/setting.py):

    <state>/history-scan-every  >  IGORLM_HISTORY_SCAN_EVERY  >  "4"

with the choices "off", "1", "2", "4", "8", "12" and "24" (hours). The scheduler re-reads it
at every check, so a change needs no restart. A value that is not one of them falls back to
the next source with a note (EC-30), which the dashboard shows.

With Off nothing scans, and history older than Claude Code's `cleanupPeriodDays` is lost.
retention() reads that number from Claude Code's ~/.claude/settings.json, READ ONLY (this
module never writes it), and falls back to Claude Code's default, 30 days.

Stdlib only: the scan child, the cost views and igorlmctl import it on the system python3.
"""
from __future__ import annotations

import json
import os
from collections.abc import Mapping
from typing import NamedTuple

from igorlm import briefing_log
from igorlm import setting

OFF = "off"
CHOICES = (OFF, "1", "2", "4", "8", "12", "24")
DEFAULT = "4"                                   # effectiveness.SCAN_INTERVAL_S, in hours
ENV, FILE = "IGORLM_HISTORY_SCAN_EVERY", "history-scan-every"
LABELS = {OFF: "Off", "1": "Every hour", "2": "Every 2 hours", "4": "Every 4 hours",
          "8": "Every 8 hours", "12": "Every 12 hours", "24": "Every 24 hours"}
_HOUR_S = 3600
STALE_FLOOR_S = 86400                           # effectiveness.STALE_SCAN_S (U-8)
STALE_FACTOR = 6                                # "no scan for too long" = 6 missed scans

RETENTION_DEFAULT_DAYS = 30                     # Claude Code's own default cleanupPeriodDays
RETENTION_KEY = "cleanupPeriodDays"
FROM_SETTINGS, FROM_DEFAULT = "settings", "default"
_SETTINGS_MAX_BYTES = 1024 * 1024               # a larger settings.json is not read


class Cadence(NamedTuple):
    """The cadence in force: `value` (one of CHOICES), the `note` naming a refused value
    ("" when none), and its `source` ("state file", "environment" or "default")."""
    value: str
    note: str
    source: str


class Retention(NamedTuple):
    """How long Claude Code keeps transcripts: `days`, whether that came from its
    settings.json (FROM_SETTINGS) or is its default (FROM_DEFAULT), and a `note` naming why a
    value found there was not used ("" when none)."""
    days: int
    source: str
    note: str


def cadence_setting(state: str | None = None) -> setting.Setting:
    """The cadence as a Setting: <state>/history-scan-every (state defaults to
    ~/.local/state/igorlm under the current HOME), then IGORLM_HISTORY_SCAN_EVERY, then
    DEFAULT."""
    return setting.Setting("history scan cadence", DEFAULT, ENV,
                           os.path.join(state or briefing_log.state_dir(), FILE),
                           values=CHOICES)


def read(state: str | None = None, env: Mapping[str, str] | None = None) -> Cadence:
    """The cadence in force now, with its note and source (EC-30: garbage is the default)."""
    return Cadence(*cadence_setting(state).resolve(env))


def interval_s(value: str) -> float | None:
    """A cadence's interval in seconds, None for Off. ValueError for a value not in CHOICES."""
    if value not in CHOICES:
        raise ValueError(f"{value!r} is not one of: {', '.join(CHOICES)}")
    return None if value == OFF else float(int(value) * _HOUR_S)


def current_interval_s(state: str | None = None,
                       env: Mapping[str, str] | None = None) -> float | None:
    """The interval in force now (read at every call: no restart needed), None when Off."""
    return interval_s(read(state, env).value)


def stale_scan_s(interval: float | None) -> float:
    """How long without a scan the views call stale: STALE_FACTOR intervals, at least a day.
    Off keeps the day: a scan that is off is a scan that is not protecting history."""
    if interval is None:
        return float(STALE_FLOOR_S)
    return float(max(STALE_FLOOR_S, STALE_FACTOR * interval))


# ---- Claude Code's retention (read only) ------------------------------------------------
def claude_settings_path() -> str:
    """Claude Code's user settings, ~/.claude/settings.json under the CURRENT HOME. Only this
    file is read: a cleanupPeriodDays set in a project's settings.local.json or in managed
    settings is not seen (the user file is where a person sets it for every project)."""
    return os.path.join(os.path.expanduser("~"), ".claude", "settings.json")


def _load(path: str) -> tuple[object, str]:
    """(the parsed JSON document, "") or (None, why it could not be read). A missing file is
    (None, ""): Claude Code then uses its default, and so does this."""
    try:
        with open(path, "rb") as f:
            raw = f.read(_SETTINGS_MAX_BYTES + 1)
    except FileNotFoundError:
        return None, ""
    except OSError as e:
        return None, f"{path} unreadable ({e.strerror or type(e).__name__})"
    if len(raw) > _SETTINGS_MAX_BYTES:
        return None, f"{path} is larger than {_SETTINGS_MAX_BYTES} bytes"
    try:
        return json.loads(raw.decode("utf-8")), ""
    except (UnicodeDecodeError, ValueError) as e:
        return None, f"{path} is not JSON ({type(e).__name__})"


def retention(path: str | None = None) -> Retention:
    """Claude Code's cleanupPeriodDays from `path` (default claude_settings_path()) when it is
    a whole number of days (0 or more), else RETENTION_DEFAULT_DAYS with a note. Only reads
    the file; never raises."""
    path = path or claude_settings_path()
    doc, problem = _load(path)
    if problem:
        return Retention(RETENTION_DEFAULT_DAYS, FROM_DEFAULT, problem)
    if not isinstance(doc, dict) or RETENTION_KEY not in doc:
        note = "" if doc is None or isinstance(doc, dict) else f"{path} is not a JSON object"
        return Retention(RETENTION_DEFAULT_DAYS, FROM_DEFAULT, note)
    days = doc[RETENTION_KEY]
    if isinstance(days, bool) or not isinstance(days, int) or days < 0:
        return Retention(RETENTION_DEFAULT_DAYS, FROM_DEFAULT,
                         f"{RETENTION_KEY} {days!r} in {path} is not a whole number of days")
    return Retention(days, FROM_SETTINGS, "")


def off_warning(kept: Retention) -> str:
    """FR-21's warning while the scan is Off, naming how long Claude Code keeps transcripts."""
    days = f"{kept.days} day" + ("" if kept.days == 1 else "s")
    where = (f"its {RETENTION_KEY} in ~/.claude/settings.json" if kept.source == FROM_SETTINGS
             else f"its default {RETENTION_KEY}")
    return (f"The history scan is off. Claude Code deletes transcripts after {days} ({where}), "
            "so the cost and effectiveness history older than that is lost while the scan is "
            "off.")
