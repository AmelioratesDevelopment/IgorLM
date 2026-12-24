"""The LM Studio tab's management cards and the runtime update check (feature_lmstudio_management
Phases 3-5, the parts Phase 0 unblocked; decisions D-P0-1, D-P0-2, D-P0-4, D-P0-5).

  parse_get_list(text)  `lms runtime get --list` as the laptop printed it on 2026-11-23 (V-1):
                        one row per runtime FAMILY, NAME / LATEST LOCAL / AVAILABLE, then LM
                        Studio's own status ("up-to-date", "update available"). "Update
                        available" is that status column (D-P0-4): IgorLM never compares
                        versions itself
  record_check(...)     M1's result kept in <state>/lmstudio-runtime-check.json with its time;
                        a failed check keeps the previous result and says "Could not check"
                        (EC-10)
  runtimes_card(...)    the Runtimes card: the installed runtimes by family (newest first), the
                        selected one, the update badge per family, and the other LM Studio
                        extensions (harmony, office-document-processor...), listed read-only
                        (D-P0-5)
  version_card(...)     the LM Studio card: the app files' version (resources/app/package.json,
                        labelled with its file), dpkg's version as the "package record" only
                        when it differs (D-P0-1), and how to update (D-P0-2): LM Studio's in-app
                        updater first, then the sudo apt line that brings the package record up
                        to date. Text only: IgorLM never runs either (D-M2)
  server_card(...)      the Server settings card from lmstudio_settings' facts
  action_card(...)      what setup_actions.manage_offer() fingerprints for M1

Only `lms runtime get --list` contacts LM Studio's servers, and only on "Check for updates"
(D-M4, NFR-1); this module builds no argv but CHECK_ARGV and runs nothing. Stdlib only.
"""
from __future__ import annotations

import json
import os
import re
from collections.abc import Mapping, Sequence
from typing import Any, NamedTuple

from igorlm import lmstudio_app
from igorlm import lmstudio_runtimes
from igorlm import statefile
from igorlm.hostos import files as hostfiles

CHECK_ARGV = ("lms", "runtime", "get", "--list")
CHECK_FILE, CHECK_MODE = "lmstudio-runtime-check.json", 0o600
ENGINE_PREFIX = "llama.cpp-"
DOWNLOAD_PAGE = "https://lmstudio.ai/download"
UPDATE_AVAILABLE, UP_TO_DATE = "update available", "up-to-date"
_COLUMNS = re.compile(r"\s{2,}")
_VERSION = re.compile(r"\d+(?:\.\d+)+(?:[+-][0-9A-Za-z.+-]+)?")
_NONE = frozenset({"-", "—", "none", "n/a"})
TAIL_MAX = 300
_KIND_TEXT = {
    lmstudio_app.LLMSTER: "headless (llmster)",
    lmstudio_app.DESKTOP_DEB: "desktop app, installed as a .deb package (owned by root)",
    lmstudio_app.DESKTOP_APPIMAGE: "desktop app, an AppImage",
    lmstudio_app.DESKTOP_SYSTEM: "desktop app, installed for every user of this machine",
    lmstudio_app.DESKTOP_OTHER: "desktop app, in a folder you own",
    lmstudio_app.UNKNOWN: "not known",
}


class Family(NamedTuple):
    """One `get --list` row: a runtime family and what LM Studio says about it.

    Attributes:
        name: The family (llama.cpp-linux-x86_64-nvidia-cuda12-avx2).
        latest_local: The newest version installed, or None.
        available: The newest version LM Studio offers, or None.
        status: LM Studio's status text, as printed.
        update: True for "update available", False for "up-to-date", None for anything else.
        engine: A llama.cpp engine (the families the Runtimes card is about).
    """
    name: str
    latest_local: str | None
    available: str | None
    status: str
    update: bool | None
    engine: bool


# ---- the update check (M1) ---------------------------------------------------------------------
def _update_flag(status: str) -> bool | None:
    text = status.lower()
    if UPDATE_AVAILABLE in text:
        return True
    if UP_TO_DATE in text or "up to date" in text:
        return False
    return None


def _version_or_none(text: str) -> str | None:
    return None if text.strip().lower() in _NONE else text.strip()


def _is_family_name(col: str) -> bool:
    """A family name: one dashed word, not the all-capitals header."""
    return " " not in col and "-" in col and col.upper() != col


def _is_version_cell(col: str) -> bool:
    return bool(_VERSION.fullmatch(col)) or col.lower() in _NONE


def _split_versions(cols: list[str]) -> tuple[list[str], list[str]]:
    """(the leading version cells, the rest: the status words)."""
    n = 0
    while n < len(cols) and _is_version_cell(cols[n]):
        n += 1
    return cols[:n], cols[n:]


def _row(line: str) -> Family | None:
    """One family row, or None. Exactly two version cells (LATEST LOCAL, AVAILABLE) are read;
    any other count is a format not seen on the laptop, so the line is not read (never a
    guess)."""
    cols = [c for c in _COLUMNS.split(line.strip()) if c]
    if len(cols) < 3 or not _is_family_name(cols[0]):
        return None
    versions, rest = _split_versions(cols[1:])
    if len(versions) != 2:
        return None
    status = " ".join(rest)
    return Family(cols[0], _version_or_none(versions[0]), _version_or_none(versions[1]),
                  status, _update_flag(status), cols[0].startswith(ENGINE_PREFIX))


def parse_get_list(text: str) -> list[Family] | None:
    """Every family row of `lms runtime get --list`, or None when no row was recognised (an
    error, or another format: never a guess). The header and any other line are skipped."""
    rows = [r for r in (_row(line) for line in (text or "").splitlines()) if r]
    return rows or None


def _path(state_dir: str) -> str:
    return os.path.join(state_dir, CHECK_FILE)


_FAMILY_KEYS = ("latest_local", "available", "status")


def _clean_family(f: Any) -> dict | None:
    """One stored family as the cards use it, or None for an entry that is not one (a hand
    edit, an older format): a bad file never breaks the page (it is read on every GET)."""
    if not isinstance(f, dict) or not isinstance(f.get("name"), str) or not f["name"]:
        return None
    out = {k: (f.get(k) if isinstance(f.get(k), str) else None) for k in _FAMILY_KEYS}
    update = f.get("update")
    return dict(out, name=f["name"], update=update if isinstance(update, bool) else None,
                engine=f["name"].startswith(ENGINE_PREFIX))


def _num(v: Any) -> float | None:
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else None


def read_check(state_dir: str) -> dict | None:
    """The last check {"ok_at", "checked_at", "families", "error"}, validated field by field,
    or None when there is none or it is not a check."""
    try:
        doc = json.loads(hostfiles.read_replaced(_path(state_dir)).decode("utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(doc, dict) or not isinstance(doc.get("families"), list):
        return None
    families = [c for c in (_clean_family(f) for f in doc["families"]) if c]
    error = doc.get("error")
    return {"ok_at": _num(doc.get("ok_at")), "checked_at": _num(doc.get("checked_at")),
            "families": families, "error": error if isinstance(error, str) else None}


def record_check(state_dir: str, rc: int, out: str, now: float) -> dict:
    """Keep one check's result. A failure, or an answer that is not the table, keeps the
    previous families and ok_at and adds "Could not check: <the output's tail>" (EC-10)."""
    rows = parse_get_list(out) if rc == 0 else None
    old = read_check(state_dir) or {"ok_at": None, "families": []}
    if rows is not None:
        doc = {"ok_at": now, "checked_at": now, "error": None,
               "families": [r._asdict() for r in rows]}
    else:
        tail = (out or "").strip()[-TAIL_MAX:] or f"rc={rc}"
        doc = {"ok_at": old.get("ok_at"), "checked_at": now,
               "families": old.get("families") or [], "error": f"Could not check: {tail}"}
    os.makedirs(state_dir, exist_ok=True)
    statefile.save_state(_path(state_dir), doc, CHECK_MODE)
    return doc


def check_text(doc: Mapping) -> str:
    """One line for the journal and the dialog's answer."""
    if doc.get("error"):
        return str(doc["error"])
    fams = doc.get("families") or ()
    updates = sum(1 for f in fams if f.get("engine") and f.get("update"))
    return (f"Checked {len(fams)} runtime families: {updates} llama.cpp "
            f"famil{'y has' if updates == 1 else 'ies have'} an update available")


# ---- the cards ---------------------------------------------------------------------------------
_GB = 1000 ** 3


def _new_family(name: str, variant: str = "") -> dict:
    return {"name": name, "variant": variant, "versions": [], "selected": None, "in_use": [],
            "size": 0, "sizes_known": True, "latest_local": None, "available": None,
            "status": None, "update": None}


def _family_rows(inv: lmstudio_runtimes.Inventory) -> dict[str, dict]:
    fams: dict[str, dict] = {}
    for row in inv.rows:
        rt = row.runtime
        f = fams.setdefault(rt.name, _new_family(rt.name, rt.variant))
        f["versions"].append(rt.version)
        if row.selected:
            f["selected"] = rt.version
        if row.in_use:
            f["in_use"].append(rt.version)
        f["sizes_known"] = f["sizes_known"] and row.size is not None
        f["size"] += row.size or 0
    return fams


def _merge_check(fams: dict[str, dict], families: Sequence[Mapping]) -> list[dict]:
    """Add the check's status to each llama.cpp family (a family only the check lists is
    offered, not installed: no versions); return the other extensions, read-only (D-P0-5)."""
    others = []
    for f in families:
        if not f.get("engine"):
            others.append({k: f.get(k) for k in ("name", *_FAMILY_KEYS, "update")})
            continue
        fams.setdefault(f["name"], _new_family(f["name"])).update(
            {k: f.get(k) for k in (*_FAMILY_KEYS, "update")})
    return others


def _display(f: dict) -> dict:
    """What the page shows as given (it counts nothing): how many older versions, the size."""
    older = max(0, len(f["versions"]) - 1)
    size = (f"{f['size'] / _GB:.1f} GB on disk" if f["sizes_known"] and f["versions"]
            else "")
    return dict(f, older_count=older, size_text=size)


def runtimes_card(inv: lmstudio_runtimes.Inventory, check: Mapping | None,
                  tested: Sequence[str] = ()) -> dict:
    """The Runtimes card's data (module docstring). Families come from the directory; a
    family only the check lists (offered, not installed) is shown with no versions. `tested`
    are the "<name> <version>" runtimes of the approved profile's pass records
    (catalog.runtime_match(...).tested): each family lists its installed versions among them
    under "tested", so the page can mark them "tested for the approved profile"; the card's
    "tested_missing" lists the tested runtimes that are not installed."""
    fams = _family_rows(inv)
    known = check or {}
    others = _merge_check(fams, known.get("families") or ())
    want = set(tested)
    for f in fams.values():
        f["tested"] = [v for v in f["versions"] if f"{f['name']} {v}" in want]
    families = [_display(f) for f in sorted(fams.values(), key=lambda f: f["name"])]
    sel = inv.selected
    have = {f"{f['name']} {v}" for f in fams.values() for v in f["versions"]}
    return {"families": families, "other_extensions": others,
            "tested_missing": [t for t in tested if t not in have],
            "selected": ({"name": sel[0], "version": sel[1],
                          "installed": inv.selected_installed} if sel else None),
            "count": len(inv.rows), "problem": inv.problem,
            "checked_at": known.get("checked_at"), "ok_at": known.get("ok_at"),
            "error": known.get("error"),
            "updates": sum(1 for f in families if f.get("update")) if check else None}


def _guidance(kind: str, version: str | None) -> list[str]:
    """How to update LM Studio for this install kind (D-P0-2). Text the user runs or follows;
    IgorLM never runs any of it."""
    restart = ("After an update, restart LM Studio to use it: Home, App Control, Quit LM "
               "Studio; IgorLM starts it again on the next call.")
    if kind == lmstudio_app.DESKTOP_DEB:
        deb = f"LM-Studio-{version or '<version>'}-x64.deb".replace("+", "-")
        return ["Update LM Studio from its in-app updater (in LM Studio: Settings, then check "
                "for updates). That is how this install has been updated.",
                "To bring the package record up to date as well, download the .deb from "
                f"{DOWNLOAD_PAGE} and run, in a terminal:", f"  sudo apt install ./{deb}",
                "IgorLM never runs either for you: this install is owned by root.", restart]
    if kind in (lmstudio_app.DESKTOP_APPIMAGE, lmstudio_app.DESKTOP_SYSTEM,
                lmstudio_app.DESKTOP_OTHER):
        return ["Update LM Studio from its in-app updater (in LM Studio: Settings, then check "
                f"for updates), or download the new version from {DOWNLOAD_PAGE}.", restart]
    if kind == lmstudio_app.LLMSTER:
        return ["A headless install (llmster) updates with:", "  lms daemon update",
                "IgorLM does not run it yet; when it does, it will ask you first."]
    return [f"LM Studio's install was not recognised. Download it from {DOWNLOAD_PAGE}; "
            "IgorLM never installs it for you."]


def version_card(kind: lmstudio_app.Kind, version: lmstudio_app.AppVersion | None,
                 package_version: str | None) -> dict:
    """The LM Studio card's data (D-P0-1, D-P0-2)."""
    app = version.version if version else None
    # D-P0-1: the package record only beside a known, different app-files version (no
    # comparison is claimed when the app's own version is not known).
    record = package_version if app and package_version and package_version != app else None
    return {"kind": kind.kind, "kind_text": _KIND_TEXT.get(kind.kind, kind.kind),
            "kind_reason": kind.reason, "path": kind.path, "app_files": app,
            "source": version.source if version else None,
            "confirmed": version.confirmed if version else False,
            "package_record": record, "guidance": _guidance(kind.kind, app),
            "download_page": DOWNLOAD_PAGE}


def server_card(server: Mapping | None) -> dict:
    """The Server settings card's data: lmstudio_settings' facts as they are."""
    s = dict(server or {})
    return {"local_network": s.get("local_network"), "listen": s.get("listen") or [],
            "jit": s.get("jit"), "jit_ttl_s": s.get("jit_ttl_s"), "source": s.get("source"),
            "problem": s.get("problem"),
            "where": "LM Studio's Developer tab, Server Settings"}


def action_card(lms: str | None, gate: str | None, check: Mapping | None) -> dict:
    """What setup_actions.manage_offer() needs for M1: the lms path the dialog names, why no
    action can run here (view-only, lms missing) or None, and the last check's time (a newer
    check makes an open confirmation stale)."""
    return {"lms": lms, "gate": gate,
            "seen": {"checked_at": (check or {}).get("checked_at")}}


def check_argv(lms: str | None) -> list[str]:
    """M1's argv as the dialog shows it (the lms path the daemon runs)."""
    return [lms or CHECK_ARGV[0], *CHECK_ARGV[1:]]


def kind_facts(installs: Sequence[Mapping], system: str) -> tuple[
        lmstudio_app.Kind, lmstudio_app.AppVersion | None, str | None]:
    """(Kind, AppVersion or None, dpkg's version or None) for this machine's install (the
    I/O: one stat and, for a root-owned folder, dpkg's files, both remembered)."""
    facts = lmstudio_app.facts_for(installs, system)
    kind = lmstudio_app.install_kind(facts)
    return (kind, lmstudio_app.app_version(kind, system=system),
            lmstudio_app.dpkg_version(facts.package))
