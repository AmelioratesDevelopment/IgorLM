"""`<app>/release-state.json`: what the updater remembers between runs (feature_release_updates
FR-6, FR-8, FR-9, NFR-10; Task 2.7).

  current / previous   the active version and the one a rollback returns to;
  history              the last HISTORY_MAX activations (at, from, to, how);
  seen                 per channel, the newest `published` of a verified manifest (anti-replay,
                       FR-6: a manifest older than this is refused);
  last_check           the last check's answer and time (the dashboard shows it).

The file is written atomically and read fail-closed: absent means a fresh state; unreadable or
malformed means unknown (None), never a guess. `reconcile` makes the file agree with the
`current` link after a crash (the link wins, NFR-3). Stdlib only.
"""
from __future__ import annotations

import dataclasses
import os
import time
from dataclasses import dataclass, field

from igorlm.hostos import files as hostfiles
from igorlm.release import atomic
from igorlm.version import SEMVER

SCHEMA = 1
HISTORY_MAX = 50
UNREADABLE_SUFFIX = ".unreadable-"


@dataclass(frozen=True)
class ReleaseState:
    """The remembered state; every field optional so a fresh install starts empty."""

    current: str | None = None
    previous: str | None = None
    history: tuple[dict, ...] = ()
    seen: dict[str, str] = field(default_factory=dict)
    last_check: dict | None = None


def _version_or_none(value: object) -> str | None:
    """`value` when it is a version string or None; ValueError otherwise."""
    if value is None or (isinstance(value, str) and SEMVER.fullmatch(value)):
        return value
    raise ValueError(f"not a version: {value!r}")


def _from_doc(doc: dict) -> ReleaseState:
    """ReleaseState from a parsed document; ValueError when a field has the wrong shape."""
    if doc.get("schema", SCHEMA) != SCHEMA:
        raise ValueError(f"schema {doc.get('schema')!r}")
    seen = doc.get("seen", {})
    if not (isinstance(seen, dict)
            and all(isinstance(k, str) and isinstance(v, str) for k, v in seen.items())):
        raise ValueError("seen")
    history = doc.get("history", [])
    if not (isinstance(history, list) and all(isinstance(h, dict) for h in history)):
        raise ValueError("history")
    last = doc.get("last_check")
    if last is not None and not isinstance(last, dict):
        raise ValueError("last_check")
    return ReleaseState(current=_version_or_none(doc.get("current")),
                        previous=_version_or_none(doc.get("previous")),
                        history=tuple(history), seen=dict(seen), last_check=last)


def load(path: str) -> ReleaseState | None:
    """The state at `path`: a fresh ReleaseState when the file is absent, None when it exists but
    cannot be trusted (unreadable, truncated, malformed, another schema)."""
    try:
        doc = atomic.read_json_object(path)
    except FileNotFoundError:
        return ReleaseState()
    if doc is None:
        return None
    try:
        return _from_doc(doc)
    except ValueError:
        return None


def save(path: str, st: ReleaseState) -> None:
    """Write `st` to `path` atomically (mode 0600)."""
    doc = dataclasses.asdict(st)
    doc["history"] = list(st.history)
    doc["schema"] = SCHEMA
    atomic.write_json(path, doc)


def now_utc() -> str:
    """The current UTC time as manifests write it (YYYY-MM-DDTHH:MM:SSZ)."""
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def record_activation(st: ReleaseState, *, new: str, old: str | None, when: str,
                      how: str) -> ReleaseState:
    """`st` after `new` became current, replacing `old` (update or rollback)."""
    entry = {"at": when, "from": old, "to": new, "how": how}
    history = (*st.history, entry)[-HISTORY_MAX:]
    return dataclasses.replace(st, current=new, previous=old, history=history)


def record_check(st: ReleaseState, ch: str, *, published: str | None, answer: str,
                 when: str) -> ReleaseState:
    """`st` after a check of channel `ch` answered `answer`; `published` (of a manifest whose
    signature verified) raises the anti-replay mark, never lowers it."""
    seen = dict(st.seen)
    if published and published > seen.get(ch, ""):
        seen[ch] = published
    return dataclasses.replace(st, seen=seen,
                               last_check={"at": when, "channel": ch, "answer": answer})


def _set_aside(path: str) -> str:
    """Move an untrusted state file out of the way (kept for a human), returning its new name."""
    aside = f"{path}{UNREADABLE_SUFFIX}{time.strftime('%Y%m%d-%H%M%S')}"
    hostfiles.replace(path, aside)
    return aside


def reconcile(path: str, link_version: str | None) -> list[str]:
    """Make the state at `path` agree with the `current` link (the link wins, NFR-3).

    A state whose `current` differs from the link is a crash between the switch and the state
    write: the link's version becomes current and the state's former current becomes previous.
    An unreadable state is set aside and rebuilt from the link alone (no previous: nothing is
    guessed). Returns what was done, one line per action."""
    actions: list[str] = []
    st = load(path)
    if st is None:
        aside = _set_aside(path)
        actions.append(f"release state was unreadable; kept as {os.path.basename(aside)} and "
                       f"rebuilt from the link (current {link_version}, no previous)")
        st = ReleaseState()
        if link_version is not None:
            save(path, dataclasses.replace(st, current=link_version))
            return actions
    if link_version is None or st.current == link_version:
        return actions
    previous = st.current if st.current is not None else st.previous
    if previous == link_version:
        previous = None
    save(path, dataclasses.replace(st, current=link_version, previous=previous))
    actions.append(f"release state said current {st.current}; the link says {link_version}: "
                   f"state corrected (previous {previous})")
    return actions
