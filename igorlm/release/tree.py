"""Facts about one release tree on disk: its RELEASE.json and whether it is complete
(feature_release_updates FR-2, NFR-3).

A version directory is complete when its RELEASE.json reads as a release and its venv has an
interpreter: only then may `current` point at it. igorlm/version.py reports the version facts
everyone sees; this module reads the fields the updater needs too (state_schema, the channel
defaults, requires_python). Stdlib only.
"""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass

from igorlm.release import atomic
from igorlm.version import RELEASE_FILE, SEMVER

VENV_DIR = ".venv"
# The read-only channel token `release.py build --embed-token-file` ships inside the archive
# (feature_release_updates FR-5, pre-beta decision 1). Never in git (.gitignore; build refuses
# a tracked or present copy); owner-only on disk once installed.
EMBEDDED_TOKEN = "igorlm/release/channel-token"
TOKEN_MODE = 0o600


@dataclass(frozen=True)
class ReleaseInfo:
    """The fields of a release tree's RELEASE.json the client uses."""

    version: str
    commit: str
    state_schema: int
    requires_python: str
    channel: str | None
    channel_source: str | None
    channel_url: str | None


def _str_or_none(value: object) -> str | None:
    return value if isinstance(value, str) and value else None


def read_info(root: str) -> ReleaseInfo | None:
    """`root`'s RELEASE.json as ReleaseInfo; None when it is absent, unreadable or malformed."""
    try:
        doc = atomic.read_json_object(os.path.join(root, RELEASE_FILE))
    except FileNotFoundError:
        return None
    if doc is None:
        return None
    version, schema = doc.get("version"), doc.get("state_schema")
    if not (isinstance(version, str) and SEMVER.fullmatch(version)):
        return None
    if type(schema) is not int or schema < 0:
        return None
    return ReleaseInfo(version=version, commit=_str_or_none(doc.get("commit")) or "unknown",
                       state_schema=schema,
                       requires_python=_str_or_none(doc.get("requires_python")) or "3.11",
                       channel=_str_or_none(doc.get("channel")),
                       channel_source=_str_or_none(doc.get("channel_source")),
                       channel_url=_str_or_none(doc.get("channel_url")))


def embedded_token_path(root: str) -> str:
    """Where a release tree at `root` holds its built-in channel token (it may be absent)."""
    return os.path.join(root, *EMBEDDED_TOKEN.split("/"))


def secure_embedded_token(root: str) -> None:
    """Make `root`'s built-in channel token owner-only (POSIX; on Windows the per-user profile
    directory is what protects it). Absent, or a link: nothing to do."""
    path = embedded_token_path(root)
    if os.path.isfile(path) and not os.path.islink(path):
        os.chmod(path, TOKEN_MODE)


def venv_python(root: str, system: str | None = None) -> str:
    """The interpreter of `root`'s own venv (Scripts\\python.exe on Windows)."""
    windows = (system or sys.platform).lower().startswith("win")
    if windows:
        return os.path.join(root, VENV_DIR, "Scripts", "python.exe")
    return os.path.join(root, VENV_DIR, "bin", "python")


def is_complete(root: str) -> bool:
    """Whether `root` is a release tree `current` may point at: a readable RELEASE.json and a
    venv interpreter."""
    return read_info(root) is not None and os.path.isfile(venv_python(root))


def why_incomplete(root: str) -> str:
    """A plain reason `root` is not complete ("" when it is)."""
    if not os.path.isdir(root):
        return f"{root} does not exist"
    if read_info(root) is None:
        return f"{root} has no readable {RELEASE_FILE}"
    if not os.path.isfile(venv_python(root)):
        return f"{root} has no venv interpreter ({venv_python(root)})"
    return ""
