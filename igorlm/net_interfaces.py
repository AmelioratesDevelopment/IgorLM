"""This machine's network interfaces, read-only, for setup's S8 (feature_shared_lmstudio_keeper
FR-K21, Task 5.1): which address belongs to which interface, and which interfaces are bridges
that only this machine's containers or virtual machines sit on.

Why: an LM Studio another system owns may bind to a bridge address (the docker bridge, so its
containers reach it). Such a server is reachable from this machine and its containers only,
which S8 calls ok; any other non-loopback address keeps S8's privacy warning.

read_interfaces() returns plain data, one entry per interface:

  {name: {"bridge": bool, "external": bool, "networks": ["172.17.0.0/16", "fd00::/64", ...]}}

  bridge     /sys/class/net/<name>/bridge exists.
  external   a physical device is under it: the interface has a `device` link itself, or one of
             its lower devices does (lower_<name> links: a bond, a VLAN, a bridge port), at any
             depth. A bridge with a physical port is a LAN bridge: its address is the LAN's.
  networks   its IPv4 networks from /proc/net/route (connected routes only: no gateway, not
             the default route) and its IPv6 networks from /proc/net/if_inet6 (address and
             prefix length). A listening address lies in its interface's network, because a
             server can only bind an address of this machine.

Linux only: off Linux /sys/class/net does not exist and read_interfaces() returns None, so S8
keeps today's answer. Nothing is written and no command runs. Stdlib only.
"""
from __future__ import annotations

import ipaddress
import os
import socket
import struct

SYS_NET = "/sys/class/net"
PROC_NET = "/proc/net"
ROUTE_FILE = "route"
INET6_FILE = "if_inet6"
LOWER_PREFIX = "lower_"
MAX_DEPTH = 8                     # stacked devices (bridge > bond > VLAN > NIC) are shallow
_ROUTE_FIELDS = 8                 # Iface Destination Gateway Flags RefCnt Use Metric Mask
_INET6_FIELDS = 6                 # address ifindex prefix scope flags name


def _hex_ipv4(text: str) -> str:
    """/proc/net/route's hex word (host byte order) as a dotted IPv4 address."""
    return socket.inet_ntoa(struct.pack("=I", int(text, 16)))


def parse_route(text: str) -> dict[str, list[str]]:
    """{interface: [IPv4 network, ...]} from /proc/net/route text: the connected routes (no
    gateway), never the default route. An odd row is skipped. Pure."""
    found: dict[str, list[str]] = {}
    for line in text.splitlines()[1:]:
        fields = line.split()
        if len(fields) < _ROUTE_FIELDS:
            continue
        name, dest, gateway, mask = fields[0], fields[1], fields[2], fields[7]
        try:
            if int(gateway, 16) != 0 or int(mask, 16) == 0:
                continue
            net = ipaddress.ip_network(f"{_hex_ipv4(dest)}/{_hex_ipv4(mask)}", strict=False)
        except (ValueError, struct.error):
            continue
        found.setdefault(name, []).append(str(net))
    return found


def parse_if_inet6(text: str) -> dict[str, list[str]]:
    """{interface: [IPv6 network, ...]} from /proc/net/if_inet6 text (each address with its
    prefix length). An odd row is skipped. Pure."""
    found: dict[str, list[str]] = {}
    for line in text.splitlines():
        fields = line.split()
        if len(fields) < _INET6_FIELDS:
            continue
        try:
            addr = ipaddress.IPv6Address(bytes.fromhex(fields[0]))
            net = ipaddress.ip_network(f"{addr}/{int(fields[2], 16)}", strict=False)
        except ValueError:
            continue
        found.setdefault(fields[5], []).append(str(net))
    return found


def _read(path: str) -> str:
    """A small kernel table's text, or "" when it cannot be read."""
    try:
        with open(path, encoding="ascii", errors="replace") as f:
            return f.read()
    except OSError:
        return ""


def _entries(path: str) -> list[str]:
    """The sorted names in directory `path`, or [] when it cannot be listed."""
    try:
        return sorted(os.listdir(path))
    except OSError:
        return []


def _external(sys_net: str, name: str, depth: int = 0) -> bool:
    """True when a physical device is `name` or sits under it (lower_* links, any depth)."""
    if depth > MAX_DEPTH:
        return False
    here = os.path.join(sys_net, name)
    if os.path.lexists(os.path.join(here, "device")):
        return True
    lowers = [e[len(LOWER_PREFIX):] for e in _entries(here) if e.startswith(LOWER_PREFIX)]
    return any(_external(sys_net, lower, depth + 1) for lower in lowers)


def _bridge_external(sys_net: str, name: str) -> bool:
    """A bridge is external when any of its ports (brif) is, or when it has a lower device
    that is (some kernels list the ports only as lower_* links)."""
    ports = _entries(os.path.join(sys_net, name, "brif"))
    return _external(sys_net, name) or any(_external(sys_net, p) for p in ports)


def read_interfaces(sys_net: str = SYS_NET, proc_net: str = PROC_NET) -> dict[str, dict] | None:
    """Every interface's bridge flag, external flag and networks (module docstring), or None
    when `sys_net` cannot be listed (off Linux). Read-only; an unreadable route table is no
    networks, never an exception."""
    try:
        names = sorted(os.listdir(sys_net))
    except OSError:
        return None
    v4 = parse_route(_read(os.path.join(proc_net, ROUTE_FILE)))
    v6 = parse_if_inet6(_read(os.path.join(proc_net, INET6_FILE)))
    out: dict[str, dict] = {}
    for name in names:
        bridge = os.path.isdir(os.path.join(sys_net, name, "bridge"))
        external = _bridge_external(sys_net, name) if bridge else _external(sys_net, name)
        out[name] = {"bridge": bridge, "external": external,
                     "networks": v4.get(name, []) + v6.get(name, [])}
    return out
