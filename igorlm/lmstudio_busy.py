"""The one rule of "may LM Studio be disturbed now" (feature_lmstudio_management Phase 2, Task
2.1, FR-14, FR-17, D-M6).

  reasons(snapshot)        one plain-language reason per thing a restart, a runtime select or
                           an update would interrupt; [] when LM Studio is idle
  quiet(samples, window)   True only when every sample over a whole window had no reason (one
                           busy sample resets it)

The snapshot is plain data, built by one port in server.py:

  inflight_local           calls in flight on every engine whose URL is this machine's LM
                           Studio (the balancer's per-engine count), LM Link models served
                           through it included: they stop during a restart too (FR-17, EC-9)
  ps_rows                  `lms ps --json` rows; a row of THIS machine (lms_variants.is_local)
                           whose status is not "idle" counts. The word LM Studio uses for a
                           loading row is unverified (Phase 0, V-4), so any status other than
                           "idle" is busy; a row with no status is not counted. An LM Link
                           peer's row never counts: it is that machine's
  catalog_job_running      the catalog's install job is not finished (EC-7)
  vision_busy              IgorLM's own vision engine is answering a call
  healer_loading           the healer is launching LM Studio or loading a model
  management_job_running   an LM Studio management job is past waiting-idle (the catalog's
                           install refusal asks this, RT-3)
  lmstudio_running         an LM Studio process is alive (or its API answers)

Not known is never idle (FR-8): `ps_rows` None while LM Studio runs, or `inflight_local` None
(the balancer answered but its count could not be read), is a reason of its own.

Two callers, one owner: lmstudio_jobs (its wait and its "Now" refusal) and
catalog_panel.install_refusal(). Pure. Stdlib only.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence

from igorlm import lms_variants

IDLE_STATUS = "idle"
CATALOG_JOB = "the catalog is downloading or checking a model"
VISION_BUSY = "IgorLM's vision engine is answering a call"
HEALER_LOADING = "IgorLM is starting LM Studio or loading a model"
MANAGEMENT_JOB = "LM Studio is being updated by IgorLM"
PS_UNKNOWN = "what LM Studio is doing could not be read (lms ps did not answer)"
INFLIGHT_UNKNOWN = "the balancer's count of running calls could not be read"


def _calls(n: object) -> str | None:
    if not isinstance(n, int) or isinstance(n, bool) or n <= 0:
        return None
    return f"{n} call{'' if n == 1 else 's'} {'is' if n == 1 else 'are'} running on this " \
           f"machine's LM Studio"


def _rows(rows: object) -> str | None:
    """One reason naming every local row that is not idle ("<id> is generating")."""
    if not isinstance(rows, Iterable) or isinstance(rows, (str, bytes, Mapping)):
        return None
    busy = []
    for row in rows:
        if not lms_variants.is_local(row):
            continue
        status = row.get("status")
        if isinstance(status, str) and status and status.lower() != IDLE_STATUS:
            busy.append(f"{row.get('identifier') or row.get('modelKey') or 'a model'} is "
                        f"{status.lower()}")
    return ", ".join(busy) or None


_FLAGS = (("catalog_job_running", CATALOG_JOB), ("vision_busy", VISION_BUSY),
          ("healer_loading", HEALER_LOADING), ("management_job_running", MANAGEMENT_JOB))


def reasons(snapshot: Mapping) -> list[str]:
    """Why LM Studio may not be disturbed now (module docstring); [] when it may."""
    found = [_calls(snapshot.get("inflight_local")), _rows(snapshot.get("ps_rows"))]
    found += [text for key, text in _FLAGS if snapshot.get(key) is True]
    if "ps_rows" in snapshot and snapshot["ps_rows"] is None and \
            snapshot.get("lmstudio_running") is True:
        found.append(PS_UNKNOWN)
    if "inflight_local" in snapshot and snapshot["inflight_local"] is None:
        found.append(INFLIGHT_UNKNOWN)
    return [r for r in found if r]


def quiet(samples: Sequence[tuple[float, Sequence[str]]], window_s: float) -> bool:
    """True when the samples, (time, reasons) oldest first, show no reason at any point of the
    last `window_s` seconds: the newest run of clear samples reaches back a whole window."""
    if not samples:
        return False
    newest = samples[-1][0]
    oldest_clear = None
    for t, why in reversed(samples):
        if why:
            break
        oldest_clear = t
    return oldest_clear is not None and newest - oldest_clear >= window_s
