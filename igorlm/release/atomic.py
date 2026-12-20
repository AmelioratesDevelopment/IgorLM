"""Atomic writes and fail-closed reads for the release client's own files (feature_release_updates
NFR-10): release-state.json, release-channel.json and release-token.

A write goes to a unique temporary file in the same directory (created with the final mode, so a
private file is never briefly readable), is fsynced, then replaces the target. A reader sees the
old file or the new one, never a mix. A read that cannot parse is "unknown" (None), never a guess.

The two steps that differ by system go through igorlm/hostos/files.py: the temporary file
(create_temp: a directory that refuses it is an error at once, where tempfile.mkstemp hangs on
Windows), the permission bits (private) and the replace (replace: on Windows a reader that holds
the target open for a moment is waited out instead of failing the write). The release client is
one implementation for every OS (D-A2). Stdlib only.
"""
from __future__ import annotations

import contextlib
import json
import os
from typing import Any

from igorlm.hostos import files as hostfiles


def write_bytes(path: str, data: bytes, mode: int = 0o600) -> None:
    """Replace `path` with `data` atomically; the file has permission bits `mode` (POSIX)."""
    directory = os.path.dirname(path) or "."
    os.makedirs(directory, exist_ok=True)
    fd, tmp = hostfiles.create_temp(directory, prefix=os.path.basename(path) + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as f:
            hostfiles.private(f.fileno(), mode)
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        hostfiles.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp)
        raise


def write_json(path: str, doc: Any, mode: int = 0o600) -> None:
    """Replace `path` with `doc` as indented, key-sorted JSON, atomically."""
    write_bytes(path, (json.dumps(doc, indent=2, sort_keys=True) + "\n").encode("utf-8"), mode)


def read_json_object(path: str) -> dict | None:
    """The JSON object in `path`; None when it cannot be read, is not UTF-8 JSON or is not an
    object. A missing file raises FileNotFoundError, so callers can tell "absent" from
    "unreadable"."""
    try:
        with open(path, "rb") as f:
            raw = f.read()
    except FileNotFoundError:
        raise
    except OSError:
        return None
    try:
        doc = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        return None
    return doc if isinstance(doc, dict) else None
