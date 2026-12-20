"""LM Studio's server settings, read-only: "Serve on Local Network", "Just-in-Time Model
Loading" and the JIT TTL (feature_lmstudio_management Phase 1, Task 1.5, FR-19). The one reader
the setup checklist's S8/S10 and the Server settings card share. IgorLM never writes these
settings (D-M8: writes wait for a laptop spike).

What is read, and how sure it is:
  * <home>/.internal/http-server-config.json holds both toggles (the 2026-11-18 laptop spike saw
    the file change on each one). Phase 0 V-2 (laptop, 2026-11-23) printed it with JIT on and
    Serve on Local Network off: "justInTimeModelLoading": true, "networkInterface": "127.0.0.1",
    "port": 1234, "autoStartOnLaunch": true. Only keys in CONFIRMED_KEYS are read:
    justInTimeModelLoading is the JIT toggle. networkInterface's value with Serve on Local
    Network ON was not observed, so it is not read; S8 stays on the listener (below).
  * "Serve on Local Network" moved LM Studio's listener from 127.0.0.1:1234 to 0.0.0.0:1234 on
    the laptop (`ss -ltn` before and after). That is recorded, so where the key is not
    confirmed, S8 is answered by the address LM Studio's server listens on
    (igorlm.hostos.net.listeners(): the system's own table of listening sockets, read-only,
    on Linux and on Windows), for the port of LM Studio's API address.
  * <home>/settings.json's jitModelTTL.ttlSeconds (3600 on the laptop) was logged by a grep one
    level below the top, under a parent key the grep did not show: it is looked up at any depth.

WINDOWS (measured 2026-12-19, LM Studio 0.3.39): .internal\\http-server-config.json is the
same file with the same keys ("justInTimeModelLoading": true, "networkInterface":
"127.0.0.1", "port": 1234). That version keeps its settings.json under %APPDATA%\\LM Studio,
not in LM Studio's home, so the JIT TTL is not known there; whether LM Studio 0.4 keeps it in
its home on Windows, as it does on Linux, was not available to measure.

Pure over JSON values, with small read-only file reads and one read of the system's listening
sockets. No connection is made, no `lms`. Stdlib only.
"""
from __future__ import annotations

import ipaddress
import json
import os
import urllib.parse
from collections.abc import Mapping
from typing import Any, NamedTuple

from igorlm.hostos import net as hostnet

SERVER_CONFIG = os.path.join(".internal", "http-server-config.json")
SETTINGS_FILE = "settings.json"
SOURCE_CONFIG, SOURCE_LISTENER = "config", "listener"
# The keys Phase 0 confirmed in http-server-config.json: setting -> a path of keys to a JSON
# boolean (V-2, 2026-11-23). "local_network" is absent on purpose: its on-value was not seen.
CONFIRMED_KEYS: Mapping[str, tuple[str, ...]] = {"jit": ("justInTimeModelLoading",)}
_TTL_KEY, _TTL_FIELD = "jitModelTTL", "ttlSeconds"
_MAX_DEPTH = 6


class ServerSettings(NamedTuple):
    """server_settings()'s answer. A value is None when it is not known.

    Attributes:
        local_network: "Serve on Local Network" is on (the server listens beyond this machine).
        jit: "Just-in-Time Model Loading" is on.
        jit_ttl_s: The JIT TTL in seconds (settings.json).
        listen: The addresses LM Studio's server listens on ("127.0.0.1:1234"), when read.
        source: Where local_network came from: SOURCE_CONFIG, SOURCE_LISTENER or "".
        problem: Why something is not known, else None.
    """
    local_network: bool | None
    jit: bool | None
    jit_ttl_s: int | None
    listen: tuple[str, ...]
    source: str
    problem: str | None

    def as_facts(self) -> dict:
        """Plain data for the facts dict (setup_check reads it)."""
        return dict(self._asdict(), listen=list(self.listen))


# ---- the listener (recorded fact) --------------------------------------------------------------
def read_listeners(port: int) -> list[str] | None:
    """The "address:port" of every socket listening on `port` on this machine
    (hostos.net.listeners), or None when the system's table could not be read. Read-only."""
    return hostnet.listeners(port)


def _is_loopback(address: str) -> bool:
    host = address.rsplit(":", 1)[0].strip("[]")
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return False
    mapped = getattr(ip, "ipv4_mapped", None)
    return ip.is_loopback or bool(mapped and mapped.is_loopback)


def api_port(api: str | None) -> int | None:
    """The port of LM Studio's API address ("http://127.0.0.1:1234" -> 1234), or None."""
    if not api:
        return None
    try:
        return urllib.parse.urlsplit(api).port
    except ValueError:
        return None


# ---- the files ----------------------------------------------------------------------------------
def _read(path: str) -> tuple[Any, str | None]:
    """(JSON value, None), or (None, why) when missing, unreadable or not JSON."""
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f), None
    except FileNotFoundError:
        return None, f"{path} does not exist (LM Studio writes it once its server settings change)"
    except (OSError, ValueError) as e:
        return None, f"{path} could not be read: {e}"


def _at(doc: Any, keys: tuple[str, ...]) -> bool | None:
    for k in keys:
        if not isinstance(doc, dict):
            return None
        doc = doc.get(k)
    return doc if isinstance(doc, bool) else None


def read_config(home: str, keys: Mapping[str, tuple[str, ...]]) -> tuple[dict, str | None]:
    """({name: bool or None} for each name in `keys`, problem) from http-server-config.json,
    reading only the key paths in `keys`; problem names the missing ones, else None."""
    path = os.path.join(home, SERVER_CONFIG)
    doc, problem = _read(path)
    if problem:
        return {}, problem
    values = {name: _at(doc, path_) for name, path_ in keys.items()}
    if not keys:
        present = ", ".join(sorted(doc)) if isinstance(doc, dict) else type(doc).__name__
        return {}, (f"the keys of {path} are not confirmed, so IgorLM does not interpret "
                    f"them; keys present: {present or 'none'}")
    missing = [n for n in keys if values.get(n) is None]
    return values, (f"{path} has no readable {' or '.join(missing)} setting" if missing else None)


def _find_ttl(doc: Any, depth: int = 0) -> int | None:
    if not isinstance(doc, dict) or depth > _MAX_DEPTH:
        return None
    ttl = doc.get(_TTL_KEY)
    if isinstance(ttl, dict) and isinstance(ttl.get(_TTL_FIELD), int) and \
            not isinstance(ttl.get(_TTL_FIELD), bool):
        return ttl[_TTL_FIELD]
    for value in doc.values():
        found = _find_ttl(value, depth + 1)
        if found is not None:
            return found
    return None


def jit_ttl(home: str) -> int | None:
    """settings.json's jitModelTTL.ttlSeconds at any depth, or None."""
    doc, _problem = _read(os.path.join(home, SETTINGS_FILE))
    return _find_ttl(doc)


# ---- the answer ---------------------------------------------------------------------------------
def _from_listener(listen: list[str] | None, port: int | None) -> tuple[bool | None, str | None]:
    if port is None:
        return None, "LM Studio's API address is not known"
    if listen is None:
        return None, "the listening sockets could not be read on this machine"
    if not listen:
        return None, f"LM Studio's server is not listening on port {port}"
    return not all(_is_loopback(a) for a in listen), None


def server_settings(home: str | None, api: str | None, *,
                    keys: Mapping[str, tuple[str, ...]] = CONFIRMED_KEYS,
                    listen: list[str] | None = None) -> ServerSettings:
    """LM Studio's server settings (module docstring). `listen` is the listener addresses
    when the caller has them; None reads the system's listening sockets for the API's
    port. Never raises."""
    port = api_port(api)
    if listen is None and port is not None:
        listen = read_listeners(port)
    if not home:
        lan, why = _from_listener(listen, port)
        return ServerSettings(lan, None, None, tuple(listen or ()),
                              SOURCE_LISTENER if lan is not None else "",
                              "LM Studio's home is not known" + (f"; {why}" if why else ""))
    values, problem = read_config(home, keys)
    lan, source = values.get("local_network"), SOURCE_CONFIG
    if lan is None:
        lan, why = _from_listener(listen, port)
        source = SOURCE_LISTENER if lan is not None else ""
        problem = "; ".join(p for p in (problem, why) if p) or None
    return ServerSettings(lan, values.get("jit"), jit_ttl(home), tuple(listen or ()), source,
                          problem)
