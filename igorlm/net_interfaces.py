"""This machine's network interfaces, read-only, for setup's S8 (feature_shared_lmstudio_keeper
FR-K21, Task 5.1): which address belongs to which interface, and which interfaces are bridges
that only this machine's containers or virtual machines sit on.

Why: an LM Studio another system owns may bind to a bridge address (the docker bridge, so its
containers reach it; on Windows a Hyper-V switch's host address, so WSL reaches it). Such a
server is reachable from this machine and its containers only, which S8 calls ok; any other
non-loopback address keeps S8's privacy warning.

read_interfaces() returns plain data, one entry per interface:

  {name: {"bridge": bool, "external": bool, "networks": ["172.17.0.0/16", "fd00::/64", ...]}}

  bridge     the interface is a virtual switch this machine itself sits on.
  external   a physical device is under it. A bridge with a physical port is a LAN bridge:
             its address is the LAN's.
  networks   its IP networks. A listening address lies in its interface's network, because a
             server can only bind an address of this machine.

Where each fact comes from on Linux (/sys/class/net, /proc/net) and on Windows (the IP Helper
API and the Hyper-V switch driver's own list), and what happens to a doubt (it is never
"host-only"), is igorlm.hostos.net's: this module holds no OS rule of its own. None means the
interfaces could not be read, and S8 then keeps its warning. Nothing is written and no command
runs. Stdlib only.
"""
from __future__ import annotations

from igorlm.hostos import net as hostnet


def read_interfaces() -> dict[str, dict] | None:
    """Every interface's bridge flag, external flag and networks (module docstring), or None
    when they could not be read. Read-only."""
    return hostnet.interfaces()
