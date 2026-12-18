"""The one owner of "is this LM Studio row model X" (bug_vision_two_variants, FR-10).

LM Studio names a model key's variants `key@<quant>` once a key has two of them on disk: on
2026-11-18 the laptop's `lms ls` listed `qwen3-vl-4b-instruct@q4_k_m` and
`qwen3-vl-4b-instruct@q8_0` and no local bare-key row at all (V-1), so every bare-key `==`
saw no copy. With one variant the bare key is used. Every rule here accepts both.

Pure and stdlib-only: catalog's `installer-pins` imports it on system python3 (NFR-1).
"""
from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from typing import Any, NamedTuple

# An LM Link row's path starts with the peer's device hash and a colon (V-1:
# `a1b2c3d4e5f60718293a4b5c6d7e8f90:lmstudio-community/...`). A drive letter is not one.
_DEVICE_PREFIX = re.compile(r"^[0-9A-Fa-f]{16,}:")


def split_key(key: str | None) -> tuple[str, str | None]:
    """(base, quant or None) of a model key, split on the LAST '@' so a publisher prefix
    (`qwen/qwen3.8-27b@q4_k_m`) stays in the base. The quant is lowercased."""
    text = key if isinstance(key, str) else ""
    base, sep, quant = text.rpartition("@")
    if not sep:
        return text, None
    return base, quant.lower()


def with_quant(key: str, quant: str | None) -> str:
    """`key` (a model key or a download URL) with its `@quant` suffix set to `quant`;
    unchanged when `quant` is empty."""
    if not quant:
        return key
    return f"{split_key(key)[0]}@{quant.lower()}"


def same_model(key: str | None, want: str) -> bool:
    """True iff model key `key` names `want`: the bare key or any `want@<quant>` variant.
    When `want` itself carries a quant, only that variant does (case-insensitive on the
    quant). Prefix-similar keys (`want-abliterated`) never match."""
    if not isinstance(key, str) or not key or not want:
        return False
    base, quant = split_key(key)
    want_base, want_quant = split_key(want)
    if want_quant is not None:
        return base == want_base and quant == want_quant
    return base == want


def is_local(row: object) -> bool:
    """True iff `row` is an `lms` row of THIS machine (LM Link rows carry the peer's hash in
    deviceIdentifier)."""
    return isinstance(row, Mapping) and not row.get("deviceIdentifier")


def row_quant(row: Mapping) -> str | None:
    """The lowercased quant of an `lms` row: its key's `@` suffix, else quantization.name."""
    _base, quant = split_key(row.get("modelKey"))
    if quant:
        return quant
    quantization = row.get("quantization")
    name = quantization.get("name") if isinstance(quantization, Mapping) else None
    return name.lower() if isinstance(name, str) and name else None


def variants(rows: Iterable | None, want: str, local_only: bool = False) -> list[dict]:
    """The `lms ls` / `lms ps` rows whose modelKey names `want` (same_model), in listing
    order; only this machine's rows when `local_only`."""
    return [r for r in rows or () if isinstance(r, Mapping)
            and same_model(r.get("modelKey"), want) and (is_local(r) or not local_only)]


def local_variants(rows: Iterable | None, want: str) -> list[dict]:
    """This machine's rows of model `want`, any variant (FR-1, FR-5)."""
    return variants(rows, want, local_only=True)


def choose(candidates: Iterable[Mapping], prefer_quant: str | None) -> Mapping | None:
    """The first candidate whose quant is `prefer_quant` (case-insensitive), else the first
    candidate (D-1: another variant on disk is used rather than downloading the pinned one),
    else None."""
    cands = list(candidates)
    want = prefer_quant.lower() if isinstance(prefer_quant, str) and prefer_quant else None
    if want is not None:
        for row in cands:
            if row_quant(row) == want:
                return row
    return cands[0] if cands else None


def pick_variant(rows: Iterable | None, want: str, prefer_quant: str | None) -> Mapping | None:
    """This machine's row of model `want` to use: the pinned quant when it is on disk, else
    another local variant (D-1), else None. Its modelKey is the `lms load` target."""
    return choose(local_variants(rows, want), prefer_quant)


def is_pinned_variant(key: str | None, want: str, quant: str | None) -> bool:
    """True iff `key` is `want` itself (one variant on disk: the pinned file decides) or
    `want@<quant>`; with no pinned `quant`, any variant of `want` (FR-8)."""
    if not same_model(key, want):
        return False
    _base, suffix = split_key(key)
    return suffix is None or not quant or suffix == quant.lower()


def weights_relpath(row: Mapping) -> str | None:
    """A row's weights file relative to the models folder: its path minus an LM Link
    `devicehash:` prefix; None when the row names no file."""
    path = row.get("path") if isinstance(row, Mapping) else None
    if not isinstance(path, str) or not path:
        return None
    return _DEVICE_PREFIX.sub("", path, count=1) or None


# ---- the one chat verdict (feature_shared_lmstudio_keeper FR-K9) --------------------------------
CHAT_OK, CHAT_ABSENT, CHAT_DRIFT, CHAT_UNKNOWN = "ok", "absent", "drift", "unknown"


class ChatVerdict(NamedTuple):
    """chat_instance_verdict()'s answer.

    Attributes:
        state: CHAT_OK, CHAT_ABSENT, CHAT_DRIFT or CHAT_UNKNOWN.
        detail: what differs ("context 98304, not 172032"), why it is absent or unknown; "" ok.
        row: this machine's row of the identifier, None when absent or unknown.
    """
    state: str
    detail: str
    row: Mapping[str, Any] | None


def _pin_diffs(row: Mapping, ctx: int | None, par: int | None) -> list[str]:
    """What differs between `row` and the wanted context / parallel; a wanted None or a field
    the row does not report is not checked."""
    checks = (("context", "contextLength", ctx), ("parallel", "parallel", par))
    return [f"{label} {row.get(field)}, not {want}" for label, field, want in checks
            if want is not None and row.get(field) is not None and row.get(field) != want]


def chat_instance_verdict(rows: Iterable | None, identifier: str, ctx: int | None,
                          par: int | None) -> ChatVerdict:
    """Is `identifier` loaded on THIS machine (is_local: an LM Link peer's row never counts) at
    context `ctx` and parallel `par`? `rows` are raw `lms ps --json` rows, None when the read
    failed (unknown, never "absent"). `ctx`/`par` None, or a row without `parallel` (some
    llmster builds), mean "not checked", never drift. The keeper, doctor and the bench
    session's checks all ask this one verdict. Pure."""
    if rows is None:
        return ChatVerdict(CHAT_UNKNOWN, "lms ps could not be read", None)
    row = next((r for r in rows if is_local(r) and r.get("identifier") == identifier), None)
    if row is None:
        return ChatVerdict(CHAT_ABSENT, f"{identifier} is not loaded on this machine", None)
    diffs = _pin_diffs(row, ctx, par)
    if diffs:
        return ChatVerdict(CHAT_DRIFT, "; ".join(diffs), row)
    return ChatVerdict(CHAT_OK, "", row)
