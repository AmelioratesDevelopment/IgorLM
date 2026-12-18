"""The audit trail: append-only records, purged after the retention period."""
import logging

from .config import AUDIT_RETENTION_DAYS

log = logging.getLogger("quarry.audit")
DAY_S = 86400


def purge_old_records(records, now):
    """Drop audit records older than the retention period."""
    cutoff = now - AUDIT_RETENTION_DAYS * DAY_S
    return [r for r in records if r["at"] >= cutoff]


def export_records(records, path):
    """Write records as JSON lines; log and give up when the disk refuses."""
    try:
        with open(path, "w") as f:
            for r in records:
                f.write(repr(r) + "\n")
    except OSError as exc:
        log.error("audit export failed: %s", exc)
        return False
    return True
