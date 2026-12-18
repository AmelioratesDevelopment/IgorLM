"""The release manifest: its schema, a strict parser and the one version comparison
(feature_release_updates FR-3, FR-10, Task 1.3).

`manifest.json` is the small object the maintainer signs; it binds the archive by sha256 and size
(D-A9). The parser refuses rather than guesses: an unknown `schema`, a missing or mistyped field,
or a malformed value each raise ManifestError with a typed `reason` ("json", "schema", "missing",
"type", "value") and the dotted `field`. Unknown extra fields are ignored, so a later release may
add fields without breaking older clients; a change older clients must not misread bumps
`schema`.

Versions are `MAJOR.MINOR.PATCH` integers with no pre-release part (a pilot build is told apart by
its channel); `compare` is the only place versions are ordered.

Stdlib only.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import datetime
from typing import Any
from urllib.parse import urljoin

from igorlm.version import SEMVER as _SEMVER

SCHEMA = 1
PRODUCT = "igorlm"
_PYTHON = re.compile(r"3\.(0|[1-9]\d*)")
_CHANNEL = re.compile(r"[a-z0-9][a-z0-9-]{0,31}")
_SHA256 = re.compile(r"[0-9a-f]{64}")
_ARCHIVE_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
PUBLISHED_FORMAT = "%Y-%m-%dT%H:%M:%SZ"


class ManifestError(ValueError):
    """A manifest the client must not act on. `reason` is one of json/schema/missing/type/value;
    `field` names the offending field (dotted for nested ones) when there is one."""

    def __init__(self, reason: str, field: str | None, detail: str) -> None:
        self.reason, self.field = reason, field
        super().__init__(f"manifest {reason}" + (f" ({field})" if field else "") + f": {detail}")


@dataclass(frozen=True)
class Archive:
    """The archive a manifest binds: its file name, URL (relative to the manifest's URL or
    absolute), sha256 (lowercase hex) and size in bytes."""

    name: str
    url: str
    sha256: str
    size: int


@dataclass(frozen=True)
class Manifest:
    """A parsed, validated manifest.json (schema 1)."""

    schema: int
    product: str
    channel: str
    version: str
    published: str
    min_version: str
    requires_python: str
    state_schema: int
    notes: str
    archive: Archive

    def to_dict(self) -> dict[str, Any]:
        """The manifest as the JSON object it was parsed from (known fields only)."""
        d = {k: getattr(self, k) for k in ("schema", "product", "channel", "version", "published",
                                           "min_version", "requires_python", "state_schema",
                                           "notes")}
        d["archive"] = {"name": self.archive.name, "url": self.archive.url,
                        "sha256": self.archive.sha256, "size": self.archive.size}
        return d


def parse_version(text: str) -> tuple[int, int, int]:
    """`MAJOR.MINOR.PATCH` as integers; ValueError for anything else (no leading zeros, no
    prefix, no suffix)."""
    m = _SEMVER.fullmatch(text) if isinstance(text, str) else None
    if m is None:
        raise ValueError(f"not a MAJOR.MINOR.PATCH version: {text!r}")
    major, minor, patch = (int(g) for g in m.groups())
    return major, minor, patch


def compare(a: str, b: str) -> int:
    """-1, 0 or 1 as version `a` is lower than, equal to or higher than `b`."""
    va, vb = parse_version(a), parse_version(b)
    return (va > vb) - (va < vb)


def python_ok(requires: str, version_info: tuple[int, ...]) -> bool:
    """Whether an interpreter `version_info` meets `requires_python` ("3.11" means >= 3.11)."""
    m = _PYTHON.fullmatch(requires)
    if m is None:
        raise ValueError(f"not a 3.MINOR requirement: {requires!r}")
    return tuple(version_info[:2]) >= (3, int(m.group(1)))


def archive_url(manifest_url: str, archive: Archive) -> str:
    """The archive's absolute URL: `archive.url` resolved against the manifest's own URL."""
    return urljoin(manifest_url, archive.url)


def _take(doc: dict, key: str, kind: type, prefix: str = "") -> Any:
    """doc[key] if present and exactly of `kind` (a bool is not an int), else ManifestError."""
    name = prefix + key
    if key not in doc:
        raise ManifestError("missing", name, "required field is absent")
    value = doc[key]
    if type(value) is not kind:
        raise ManifestError("type", name, f"expected {kind.__name__}, got {type(value).__name__}")
    return value


def _check(ok: bool, field: str, detail: str) -> None:
    """Raise a "value" ManifestError for `field` unless `ok`."""
    if not ok:
        raise ManifestError("value", field, detail)


def _is_version(text: str) -> bool:
    """Whether `text` is MAJOR.MINOR.PATCH."""
    return _SEMVER.fullmatch(text) is not None


def _is_published(text: str) -> bool:
    """Whether `text` is exactly a UTC YYYY-MM-DDTHH:MM:SSZ time (zero-padded: the anti-replay
    check of FR-6 compares these strings)."""
    try:
        return datetime.strptime(text, PUBLISHED_FORMAT).strftime(PUBLISHED_FORMAT) == text
    except ValueError:
        return False


def _parse_archive(doc: dict) -> Archive:
    """The validated `archive` object of a manifest."""
    raw = _take(doc, "archive", dict)
    name = _take(raw, "name", str, "archive.")
    url = _take(raw, "url", str, "archive.")
    sha = _take(raw, "sha256", str, "archive.")
    size = _take(raw, "size", int, "archive.")
    _check(_ARCHIVE_NAME.fullmatch(name) is not None, "archive.name",
           f"not a plain file name: {name!r}")
    _check(bool(url) and not any(c.isspace() for c in url), "archive.url", f"not a URL: {url!r}")
    _check(_SHA256.fullmatch(sha) is not None, "archive.sha256", "not 64 lowercase hex digits")
    _check(size > 0, "archive.size", f"not a positive size: {size}")
    return Archive(name=name, url=url, sha256=sha, size=size)


def _load_object(data: bytes) -> dict:
    """The JSON object in `data`; a "json" ManifestError when it is not UTF-8 JSON or not an
    object."""
    try:
        doc = json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as e:
        raise ManifestError("json", None, f"not UTF-8 JSON: {e}") from e
    if not isinstance(doc, dict):
        raise ManifestError("json", None, "not a JSON object")
    return doc


def parse(data: bytes) -> Manifest:
    """The validated Manifest in `data` (the signed bytes); ManifestError when it is not one."""
    doc = _load_object(data)
    schema = doc.get("schema")
    if type(schema) is not int or schema != SCHEMA:
        raise ManifestError("schema", "schema",
                            f"this client reads schema {SCHEMA}, got {schema!r}")
    fields = {k: _take(doc, k, str) for k in ("product", "channel", "version", "published",
                                               "min_version", "requires_python", "notes")}
    state_schema = _take(doc, "state_schema", int)
    _check(_CHANNEL.fullmatch(fields["channel"]) is not None, "channel", "not a channel name")
    for key in ("version", "min_version"):
        _check(_is_version(fields[key]), key, f"not MAJOR.MINOR.PATCH: {fields[key]!r}")
    _check(_PYTHON.fullmatch(fields["requires_python"]) is not None, "requires_python",
           f"not 3.MINOR: {fields['requires_python']!r}")
    _check(_is_published(fields["published"]), "published",
           f"not YYYY-MM-DDTHH:MM:SSZ: {fields['published']!r}")
    _check(state_schema >= 0, "state_schema", f"negative: {state_schema}")
    return Manifest(schema=schema, state_schema=state_schema, archive=_parse_archive(doc), **fields)


def dumps(m: Manifest) -> bytes:
    """The canonical bytes of `m` (sorted keys, UTF-8, trailing newline): what is signed."""
    return (json.dumps(m.to_dict(), indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode()
