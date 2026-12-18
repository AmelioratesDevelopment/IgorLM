"""The outcome vocabulary of both updaters (feature_release_updates FR-13, register row 3.3).

Two producers print these lines: bin/igorlmctl's do_update (git; bash, so it prints the git
lines literally, and tests/test_update_result.py pins the script's text to the constants here)
and `python -m igorlm.release` (release; through the functions below). update_job reads them
from update.log, with the exit codes both use (0 done, 2 refused, anything else failed).

    done      git "updated (was <sha>)", "already current with <up> — nothing to do";
              release "updated to <v> (was <v>)", "already current at <v>, nothing to do",
              "rolled back to <v> (was <v>)" (a rollback the user asked for)
    refused   git GIT_REFUSAL_MARK and the files it lists (code local-changes);
              release "REFUSING: <code>: <why>" (downgrade, min-version, python, state-schema,
              ...; refusal_code() reads the code), or "REFUSING: an update is running"
    failed    git "fetch FAILED: <why> — nothing changed ..."; release "FAILED: <why>" and
              "rolled back to <v>: <why>" (an activation that undid itself)

Stdlib only.
"""
from __future__ import annotations

import re

EXIT_OK, EXIT_FAILED, EXIT_REFUSED = 0, 1, 2
INDENT = "  "
REFUSED_MARK = "REFUSING:"
FAILED_MARK = "FAILED:"
# The single-flight refusal of both the dashboard (update_job) and the release updater (EC-9).
UPDATE_RUNNING = "an update is running"

# ---- the git updater's lines (bin/igorlmctl do_update prints them literally) --------------
GIT_REFUSAL_MARK = "REFUSING: you have local changes that a pull could clobber:"
GIT_REFUSAL_REASON = "you have local changes that a pull could clobber"
GIT_REFUSAL_CODE = "local-changes"
# "  fetch FAILED: <git's reason> — nothing changed, still at <sha>" (bug_update_fetch_failure)
FETCH_FAIL_MARK = "fetch FAILED:"

# ---- reading a log (update_job) ---------------------------------------------------------------
DONE_RE = re.compile(r"^  (updated \(was [0-9a-f]+\)|already current with .* nothing to do"
                     r"|updated to \S+ \(was \S+\)|already current at \S+, nothing to do"
                     r"|rolled back to \S+ \(was \S+\))$", re.MULTILINE)
_RELEASE_REFUSED_RE = re.compile(r"^  " + re.escape(REFUSED_MARK) + r" (?!" +
                                 re.escape(GIT_REFUSAL_REASON) + r")(.+)$", re.MULTILINE)
_RELEASE_FAILED_RE = re.compile(r"^  (?:" + re.escape(FAILED_MARK) + r" (.+)|(rolled back to \S+:"
                                r" .+))$", re.MULTILINE)
_CODE_RE = re.compile(r"([a-z][a-z0-9-]*): ")


def updated(new: str, old: str | None) -> str:
    """An update that activated `new` and passed its health check."""
    return f"{INDENT}updated to {new} (was {old or 'nothing'})"


def rolled_back_by_request(new: str, old: str) -> str:
    """A rollback the user asked for, now running `new` (it was on `old`)."""
    return f"{INDENT}rolled back to {new} (was {old})"


def rolled_back(old: str, why: str) -> str:
    """An activation that failed and switched itself back to `old`."""
    return f"{INDENT}rolled back to {old}: {why}"


def already_current(version: str) -> str:
    """Nothing to do."""
    return f"{INDENT}already current at {version}, nothing to do"


def refused(reason: str) -> str:
    """The run was refused before anything changed."""
    return f"{INDENT}{REFUSED_MARK} {reason}"


def failed(reason: str) -> str:
    """The run failed."""
    return f"{INDENT}{FAILED_MARK} {reason}"


def step(text: str) -> str:
    """A progress line (not an outcome)."""
    return f"{INDENT}{text}"


# ---- reading a log ------------------------------------------------------------------------------
def release_refusal(text: str) -> str | None:
    """The reason on the release updater's last "REFUSING:" line ("<code>: <why>", or the
    single-flight text), or None. Git's refusal is not one (update_job parses it)."""
    found = _RELEASE_REFUSED_RE.findall(text)
    return found[-1].strip() if found else None


def release_failure(text: str) -> str | None:
    """The release updater's last failure: the text of a "FAILED:" line, or a whole "rolled back
    to <v>: <why>" line (an automatic rollback); None when there is neither."""
    found = _RELEASE_FAILED_RE.findall(text)
    if not found:
        return None
    plain, rolled = found[-1]
    return (plain or rolled).strip()


def refusal_code(reason: str | None) -> str | None:
    """The code a refusal reason leads with ("downgrade: ..." -> "downgrade"); git's local
    changes refusal is GIT_REFUSAL_CODE; None for a reason without one."""
    if not reason:
        return None
    if reason == GIT_REFUSAL_REASON:
        return GIT_REFUSAL_CODE
    m = _CODE_RE.match(reason)
    return m.group(1) if m else None
