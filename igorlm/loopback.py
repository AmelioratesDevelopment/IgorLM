"""Every locality rule IgorLM applies, in one place (feature_settings_peer_guard NFR-1).

  BIND_NAMES          the three names the daemon may bind without --allow-remote-bind, and
                      the Settings Host allow-list: exactly the strings for which mcp turns on
                      its /mcp DNS-rebinding protection (matched exactly, case-sensitively)
  FORWARDING_HEADERS  the request headers Settings refuses outright (FR-3): uvicorn has already
                      rewritten the peer from X-Forwarded-For before the app sees the request,
                      so the app cannot ignore them, only refuse them
  is_loopback_peer    FR-2: is a connection's peer address this machine?
  primary_lan_ipv4    the address this machine's default route leaves from, or None
  port_answers        does a TCP connect to host:port succeed (doctor's CLI probe)?
  bind_line           FR-5: doctor's `bind` line, from the daemon's bind or the CLI's probe
  bind_unknown_line   the same line when the CLI cannot tell which port to probe
  bind_problem        FR-6: why the daemon must not bind a --host, or None for BIND_NAMES
  remote_bind_warning FR-7: the startup warning when --allow-remote-bind permits one

Standard library only; nothing here binds a port. Every check fails closed (NFR-2): a value
that cannot be parsed is not loopback.
"""
import ipaddress
import socket

BIND_NAMES = ("127.0.0.1", "localhost", "::1")
FORWARDING_HEADERS = ("x-forwarded-for", "forwarded", "x-real-ip")
TUNNEL_HINT = "ssh -L 1236:127.0.0.1:1236 <this host>"
PROBE_TIMEOUT_S = 0.25                 # doctor's CLI probe: a refused port answers at once
_BIND_COLUMN = "bind       : "        # doctor's `name       : value` layout
_EXPOSED = ("Settings refuses requests that do not come from this machine, but the MCP tools "
            "have no authentication and answer anyone who can reach that address")
# TEST-NET-1 (RFC 5737) and the discard port: connecting a UDP socket there only asks the
# kernel which source address its route would use. No packet is sent.
_ROUTE_PROBE = ("192.0.2.1", 9)


def _address(text: object) -> ipaddress.IPv4Address | ipaddress.IPv6Address | None:
    """The IP literal `text` names (an IPv6 one may carry a %zone), else None."""
    if not isinstance(text, str) or not text:
        return None
    if ":" in text:
        text = text.split("%", 1)[0]               # fe80::1%eth0: the zone is not the address
    try:
        addr = ipaddress.ip_address(text)
    except ValueError:
        return None
    if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped is not None:
        # ::ffff:127.0.0.1 is 127.0.0.1 arriving on a dual-stack socket. Python 3.12's
        # is_loopback says False for it, so the mapped address is judged instead.
        return addr.ipv4_mapped
    return addr


def is_loopback_peer(host: object) -> bool:
    """FR-2: True when `host`, a connection's peer address, is this machine: an IPv4 address
    in 127.0.0.0/8, ::1, or ::ffff:127.x.y.z. Everything else is False and never raises: None,
    "", a name ("localhost", "testclient"), host:port, a bracketed literal, 0.0.0.0, ::, and
    link-local or other non-loopback addresses."""
    addr = _address(host)
    return addr is not None and addr.is_loopback


def primary_lan_ipv4() -> str | None:
    """The IPv4 address this machine's default route leaves from, or None when there is no
    such route or the address is loopback or unspecified."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(_ROUTE_PROBE)
            text = s.getsockname()[0]
    except OSError:
        return None
    addr = _address(text)
    if addr is None or addr.is_loopback or addr.is_unspecified:
        return None
    return text


def _shown(host: str | None) -> str:
    """`host` as a message shows it: an empty or missing one as ""."""
    return host or '""'


def port_answers(host: str, port: int, timeout: float = PROBE_TIMEOUT_S) -> bool:
    """True when a TCP connection to host:port is accepted within `timeout`; the connection is
    closed at once and nothing is sent."""
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def bind_line(bind_host: str | None, lan_reachable: bool, *, lan: str | None = None,
              port: int | None = None) -> str:
    """FR-5: doctor's one `bind` line.

    In the daemon, `bind_host` is its own --host: OK for one of BIND_NAMES, else WARN (only
    --allow-remote-bind lets the daemon start on anything else, FR-7). In the CLI, which cannot
    see the daemon's bind, `bind_host` is None and `lan_reachable` says whether the daemon's
    `port` answered on the primary LAN address `lan`: WARN when it did, else OK, with a note
    that only that one address was checked."""
    fix = f"Restart it without --allow-remote-bind; from another machine use {TUNNEL_HINT}"
    if bind_host is not None:
        if bind_host in BIND_NAMES:
            return f"{_BIND_COLUMN}OK — the daemon listens on {bind_host} only (loopback)"
        return (f"{_BIND_COLUMN}WARN — the daemon listens on {_shown(bind_host)}, not "
                f"127.0.0.1, localhost or ::1 (started with --allow-remote-bind): {_EXPOSED}. "
                f"{fix}")
    if lan is None and not lan_reachable:
        return (f"{_BIND_COLUMN}OK — this machine has no primary LAN address to probe (the CLI "
                "checks the primary LAN address only)")
    where = "the primary LAN address" + (f" {lan}" if lan else "")
    where += f":{port}" if lan and port is not None else ""
    if lan_reachable:
        return (f"{_BIND_COLUMN}WARN — something answers on {where}, so it is reachable from "
                "the network: an IgorLM daemon there was started with --allow-remote-bind, or "
                f"another program holds that port. {_EXPOSED}. {fix}")
    return (f"{_BIND_COLUMN}OK — the daemon does not answer on {where} (the CLI checked the "
            "primary LAN address only)")


def bind_unknown_line(reason: str) -> str:
    """doctor's `bind` line when the daemon port cannot be read (`reason` says why): WARN,
    since nothing was probed and exposure is unknown."""
    return (f"{_BIND_COLUMN}WARN — cannot read the daemon port ({reason}), so nothing was "
            "probed; check IGORLM_DAEMON_PORT")


def bind_problem(host: str | None) -> str | None:
    """FR-6: None when the daemon may bind `host` without --allow-remote-bind (exactly one of
    BIND_NAMES), else the one-line refusal. Any other bind, loopback or not, turns off mcp's
    /mcp DNS-rebinding protection, so 127.0.0.2 and LOCALHOST are refused too."""
    if host in BIND_NAMES:
        return None
    return (f"--host {_shown(host)} is not 127.0.0.1, localhost or ::1. IgorLM serves its "
            "tools without authentication, so it binds only those (any other address, even "
            "another loopback one, also turns off the /mcp DNS-rebinding protection). From "
            f"another machine, use an SSH tunnel: {TUNNEL_HINT}. To bind {_shown(host)} anyway, "
            "pass --allow-remote-bind.")


def remote_bind_warning(host: str) -> str:
    """FR-7: the one stderr line (it reaches the journal) of a daemon that --allow-remote-bind
    let bind `host`."""
    return (f"igorlm: WARNING: --allow-remote-bind: listening on {_shown(host)}. The MCP "
            "tools have no authentication: anyone who can reach this address can use them. "
            "Settings still refuses requests that do not come from this machine.")
