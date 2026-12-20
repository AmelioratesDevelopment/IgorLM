"""This machine's network, read-only: who listens on a TCP port, which interfaces it has, and
whether a loopback port answers. What /proc/net and /sys/class/net give IgorLM on Linux, with
the same answers from the Windows IP Helper API.

  listeners(port)      the "address:port" of every TCP socket listening on `port`
                       ("127.0.0.1:1234", "[::]:1234"), [] when nothing listens there, None
                       when the system's table could not be read (never a guess)
  interfaces()         {name: {"bridge": bool, "external": bool, "networks": [...]}} for
                       every interface, or None when they could not be read
  port_open(port)      whether something accepts a connection on this machine's loopback
                       `port`, answered within a bounded time on both systems
  loopback_port(url)   (host, port) when `url` names a port of this machine's loopback,
                       else None
  loopback_down(url)   port_open() for a URL: True when `url` names a loopback port that
                       accepts no connection; False for every other address (not probed)
  refusal()            the error a request to such a port ends in, for a caller to raise

Interfaces. `networks` are the interface's own IP networks ("172.17.0.0/16", "fd00::/64"): a
server can only listen on an address of this machine, so a listening address lies in the
network of the interface it belongs to. `bridge` marks a virtual switch this machine itself
sits on, and `external` says a physical device is under the interface. A bridge that is not
external reaches only this machine's own containers and virtual machines; every other
non-loopback interface is the network. Whenever a fact that could clear an interface is
missing, it reads as external (or as no bridge): a doubt is never "host-only".

  Linux    listeners: /proc/net/tcp and tcp6. interfaces: /sys/class/net (`bridge`, the
           `device` link of a physical device, `lower_*` and `brif` links at any depth),
           /proc/net/route (connected routes) and /proc/net/if_inet6.
  Windows  listeners: GetExtendedTcpTable. interfaces: GetAdaptersAddresses (names, addresses
           with their prefix length, gateways). A bridge is a Hyper-V virtual switch's host
           adapter ("vEthernet (WSL)", "vEthernet (Default Switch)"): the switch driver's own
           list of them (the registry's vmsmp NicList). It is external when anything says the
           switch reaches a network: a hardware interface among the switch's adapters or
           under it in the interface stack (GetIfStackTable, GetIfEntry2), a default gateway,
           or DHCP on the adapter. Measured on a Windows 11 machine with the Default Switch
           and WSL's two switches, all internal. A switch bound to a physical card (Hyper-V's
           "External" kind) was NOT available to measure: the rules above are what keeps its
           adapter from reading as host-only.

The Linux readers take their files as arguments and their parsers are pure, so both are
tested on either system over text and trees a test writes.

Probing a port. Linux refuses a connection to a closed loopback port in a tenth of a
millisecond; Windows takes two seconds over it. port_open() gives up after PROBE_TIMEOUT_S, so
"is it up" costs the same small time on both. A request to a local service that may be down
(LM Studio, the balancer, the daemon) asks loopback_down() first and, when it is, raises
refusal() instead of waiting for the system's own: the same ConnectionRefusedError, with the
same words on both systems, that the caller already handles. A service that is up accepts
the probe's connection in well under a millisecond, and then answers the request as before;
an address that is not this machine's loopback is never probed.

One wait for a burst. A page that asks a dead service four things in a row would still wait
out four probes on Windows. So a probe that had to WAIT for its "no" (it took half its
timeout or more: the system did not refuse at once) is remembered by loopback_down() for
DOWN_MEMO_S, and the next questions about that port inside that time are answered from it.
A refusal that came at once (every closed port on Linux) is never remembered, so nothing
changes there; a port that answers clears what was remembered; and a caller that polls for
a service to come up asks with fresh=True, which never reads the memory.

Stdlib only (ctypes and winreg on Windows). Nothing is written and no command runs.
"""
import errno
import ipaddress
import os
import socket
import struct
import sys
import time
import urllib.parse

from igorlm.hostos import WINDOWS

PROBE_TIMEOUT_S = 0.25
LOOPBACK = "127.0.0.1"
LOOPBACK_HOSTS = (LOOPBACK, "localhost", "::1")
REFUSED = "Connection refused"
DOWN_MEMO_S = 0.3                 # how long a slow "no" stands for the same port
_DEFAULT_PORTS = {"http": 80, "https": 443}
_slow_down = {}                   # (host, port) -> the monotonic time its slow "no" lapses
PROC_TCP = ("/proc/net/tcp", "/proc/net/tcp6")
SYS_NET = "/sys/class/net"
PROC_NET = "/proc/net"
ROUTE_FILE = "route"
INET6_FILE = "if_inet6"
LOWER_PREFIX = "lower_"
MAX_DEPTH = 8                     # stacked devices (bridge > bond > VLAN > NIC) are shallow
_LISTEN_STATE = "0A"              # /proc/net/tcp's st column for a listening socket
_ROUTE_FIELDS = 8                 # Iface Destination Gateway Flags RefCnt Use Metric Mask
_INET6_FIELDS = 6                 # address ifindex prefix scope flags name


def port_open(port, host=LOOPBACK, timeout=PROBE_TIMEOUT_S):
    """Whether a TCP connection to `host`:`port` (default: this machine's loopback) is
    accepted within `timeout` seconds. A refusal, a timeout and an unusable port are all
    False. The connection is closed at once; nothing is sent."""
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except (OSError, OverflowError, TypeError, ValueError):
        return False


def loopback_port(url):
    """(host, port) when `url` names a port on this machine's loopback (LOOPBACK_HOSTS; the
    scheme's own port when the URL gives none), else None: another host, or text that names
    no host and port."""
    try:
        parts = urllib.parse.urlsplit(url)
        host = parts.hostname
        port = parts.port or _DEFAULT_PORTS.get(parts.scheme)
    except (AttributeError, TypeError, ValueError):
        return None
    return (host, port) if host in LOOPBACK_HOSTS and port else None


def loopback_down(url, timeout=PROBE_TIMEOUT_S, fresh=False):
    """Whether `url` names a loopback port (loopback_port) that accepts no connection within
    `timeout`. False for any other address: those are not probed, and the request itself
    gives their answer. A "no" the probe had to wait for stands for DOWN_MEMO_S (module
    docstring, "One wait for a burst"); `fresh` probes regardless, for a caller that waits
    for the service to come up."""
    where = loopback_port(url)
    if where is None:
        return False
    began = time.monotonic()
    if not fresh and _slow_down.get(where, 0.0) > began:
        return True
    host, port = where
    if port_open(port, host, timeout):
        _slow_down.pop(where, None)
        return False
    ended = time.monotonic()
    if ended - began >= timeout / 2:
        _slow_down[where] = ended + DOWN_MEMO_S
    return True


def refusal():
    """The error of a connection nothing accepted: ConnectionRefusedError with this
    system's ECONNREFUSED number and the words REFUSED, as Linux words its own."""
    return ConnectionRefusedError(errno.ECONNREFUSED, REFUSED)


def _listen_text(address, port):
    """One listener as text: "127.0.0.1:1234", "[::1]:1234"."""
    host = f"[{address}]" if address.version == 6 else str(address)
    return f"{host}:{port}"


# ---- the Linux tables: pure parsers, and readers over the files given --------------------------
def _hex_address(text):
    """/proc/net/tcp's hex address (IPv4: one host-order word; IPv6: four) as an address."""
    try:
        raw = bytes.fromhex(text)
    except ValueError:
        return None
    flip = (lambda b: b[::-1]) if sys.byteorder == "little" else (lambda b: b)
    if len(raw) == 4:
        return ipaddress.IPv4Address(flip(raw))
    if len(raw) == 16:
        return ipaddress.IPv6Address(b"".join(flip(raw[i:i + 4]) for i in range(0, 16, 4)))
    return None


def parse_listeners(text, port):
    """The "address:port" of every LISTEN row on `port` in /proc/net/tcp{,6} text. Pure."""
    found = []
    for line in text.splitlines()[1:]:
        fields = line.split()
        if len(fields) < 4 or fields[3] != _LISTEN_STATE:
            continue
        addr, _sep, hex_port = fields[1].partition(":")
        try:
            if int(hex_port, 16) != port:
                continue
        except ValueError:
            continue
        host = _hex_address(addr)
        if host is not None:
            found.append(_listen_text(host, port))
    return found


def proc_listeners(port, files=PROC_TCP):
    """parse_listeners() over the kernel's tables `files`, or None when none could be read."""
    found, read_any = [], False
    for path in files:
        try:
            with open(path, encoding="ascii", errors="replace") as f:
                text = f.read()
        except OSError:
            continue
        read_any = True
        found += parse_listeners(text, port)
    return found if read_any else None


def _hex_ipv4(text):
    """/proc/net/route's hex word (host byte order) as a dotted IPv4 address."""
    return socket.inet_ntoa(struct.pack("=I", int(text, 16)))


def parse_route(text):
    """{interface: [IPv4 network, ...]} from /proc/net/route text: the connected routes (no
    gateway), never the default route. An odd row is skipped. Pure."""
    found = {}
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


def parse_if_inet6(text):
    """{interface: [IPv6 network, ...]} from /proc/net/if_inet6 text (each address with its
    prefix length). An odd row is skipped. Pure."""
    found = {}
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


def _read(path):
    """A small kernel table's text, or "" when it cannot be read."""
    try:
        with open(path, encoding="ascii", errors="replace") as f:
            return f.read()
    except OSError:
        return ""


def _entries(path):
    """The sorted names in directory `path`, or [] when it cannot be listed."""
    try:
        return sorted(os.listdir(path))
    except OSError:
        return []


def _external(sys_net, name, depth=0):
    """True when a physical device is `name` or sits under it (lower_* links, any depth)."""
    if depth > MAX_DEPTH:
        return False
    here = os.path.join(sys_net, name)
    if os.path.lexists(os.path.join(here, "device")):
        return True
    lowers = [e[len(LOWER_PREFIX):] for e in _entries(here) if e.startswith(LOWER_PREFIX)]
    return any(_external(sys_net, lower, depth + 1) for lower in lowers)


def _bridge_external(sys_net, name):
    """A bridge is external when any of its ports (brif) is, or when it has a lower device
    that is (some kernels list the ports only as lower_* links)."""
    ports = _entries(os.path.join(sys_net, name, "brif"))
    return _external(sys_net, name) or any(_external(sys_net, p) for p in ports)


def sysfs_interfaces(sys_net=SYS_NET, proc_net=PROC_NET):
    """interfaces() over a /sys/class/net tree and a /proc/net directory, or None when
    `sys_net` cannot be listed. An unreadable route table is no networks, never an
    exception."""
    try:
        names = sorted(os.listdir(sys_net))
    except OSError:
        return None
    v4 = parse_route(_read(os.path.join(proc_net, ROUTE_FILE)))
    v6 = parse_if_inet6(_read(os.path.join(proc_net, INET6_FILE)))
    out = {}
    for name in names:
        bridge = os.path.isdir(os.path.join(sys_net, name, "bridge"))
        external = _bridge_external(sys_net, name) if bridge else _external(sys_net, name)
        out[name] = {"bridge": bridge, "external": external,
                     "networks": v4.get(name, []) + v6.get(name, [])}
    return out


if WINDOWS:
    import ctypes
    import uuid
    import winreg
    from ctypes import wintypes

    _iphlp = ctypes.WinDLL("iphlpapi")

    _AF_INET, _AF_INET6 = 2, 23
    _LISTENERS_WITH_PID = 3              # TCP_TABLE_OWNER_PID_LISTENER (the IPv6 table has no
    #                                      plainer class)
    _TOO_SMALL = (111, 122)              # ERROR_BUFFER_OVERFLOW, ERROR_INSUFFICIENT_BUFFER
    _TRIES = 4                           # a table can grow between the size call and the read
    _GAA_FLAGS = 0x2 | 0x4 | 0x8 | 0x80  # no anycast, multicast or DNS lists; with gateways
    _DHCP_ENABLED = 0x4                  # IP_ADAPTER_ADDRESSES.Flags
    _HARDWARE = 0x1                      # MIB_IF_ROW2's HardwareInterface bit
    _HOST_NIC = 1                        # NicList's NicType of a switch's own host adapter
    # The Hyper-V switch driver's list of the adapters plugged into its switches.
    _NIC_LIST = r"SYSTEM\CurrentControlSet\Services\vmsmp\parameters\NicList"
    _DEVICE_PREFIX = "\\Device\\"

    class _Tcp4Row(ctypes.Structure):    # MIB_TCPROW_OWNER_PID
        _fields_ = [("state", wintypes.DWORD), ("local_addr", ctypes.c_ubyte * 4),
                    ("local_port", wintypes.DWORD), ("remote_addr", wintypes.DWORD),
                    ("remote_port", wintypes.DWORD), ("pid", wintypes.DWORD)]

    class _Tcp6Row(ctypes.Structure):    # MIB_TCP6ROW_OWNER_PID
        _fields_ = [("local_addr", ctypes.c_ubyte * 16), ("local_scope", wintypes.DWORD),
                    ("local_port", wintypes.DWORD), ("remote_addr", ctypes.c_ubyte * 16),
                    ("remote_scope", wintypes.DWORD), ("remote_port", wintypes.DWORD),
                    ("state", wintypes.DWORD), ("pid", wintypes.DWORD)]

    class _SocketAddress(ctypes.Structure):
        _fields_ = [("sockaddr", ctypes.c_void_p), ("length", ctypes.c_int)]

    class _Unicast(ctypes.Structure):    # IP_ADAPTER_UNICAST_ADDRESS_LH
        pass

    _Unicast._fields_ = [
        ("length", wintypes.ULONG), ("flags", wintypes.DWORD),
        ("next", ctypes.POINTER(_Unicast)), ("address", _SocketAddress),
        ("prefix_origin", ctypes.c_int), ("suffix_origin", ctypes.c_int),
        ("dad_state", ctypes.c_int), ("valid_lifetime", wintypes.ULONG),
        ("preferred_lifetime", wintypes.ULONG), ("lease_lifetime", wintypes.ULONG),
        ("prefix_length", ctypes.c_ubyte)]

    class _Adapter(ctypes.Structure):    # IP_ADAPTER_ADDRESSES_LH, as far as its gateways
        pass

    _Adapter._fields_ = [
        ("length", wintypes.ULONG), ("index", wintypes.DWORD),
        ("next", ctypes.POINTER(_Adapter)), ("name", ctypes.c_char_p),
        ("unicast", ctypes.POINTER(_Unicast)), ("anycast", ctypes.c_void_p),
        ("multicast", ctypes.c_void_p), ("dns", ctypes.c_void_p),
        ("dns_suffix", ctypes.c_wchar_p), ("description", ctypes.c_wchar_p),
        ("friendly_name", ctypes.c_wchar_p), ("physical_address", ctypes.c_ubyte * 8),
        ("physical_address_length", wintypes.ULONG), ("flags", wintypes.ULONG),
        ("mtu", wintypes.ULONG), ("if_type", wintypes.ULONG), ("oper_status", ctypes.c_int),
        ("ipv6_index", wintypes.DWORD), ("zone_indices", wintypes.ULONG * 16),
        ("prefix", ctypes.c_void_p), ("transmit_speed", ctypes.c_ulonglong),
        ("receive_speed", ctypes.c_ulonglong), ("wins", ctypes.c_void_p),
        ("gateway", ctypes.c_void_p)]

    class _IfRow(ctypes.Structure):      # MIB_IF_ROW2, whole: GetIfEntry2 fills all of it
        _fields_ = [
            ("luid", ctypes.c_ulonglong), ("index", wintypes.ULONG),
            ("guid", ctypes.c_ubyte * 16), ("alias", wintypes.WCHAR * 257),
            ("description", wintypes.WCHAR * 257), ("physical_address_length", wintypes.ULONG),
            ("physical_address", ctypes.c_ubyte * 32),
            ("permanent_physical_address", ctypes.c_ubyte * 32), ("mtu", wintypes.ULONG),
            ("type", wintypes.ULONG), ("tunnel_type", ctypes.c_int),
            ("media_type", ctypes.c_int), ("physical_medium_type", ctypes.c_int),
            ("access_type", ctypes.c_int), ("direction_type", ctypes.c_int),
            ("flags", ctypes.c_ubyte), ("oper_status", ctypes.c_int),
            ("admin_status", ctypes.c_int), ("media_connect_state", ctypes.c_int),
            ("network_guid", ctypes.c_ubyte * 16), ("connection_type", ctypes.c_int),
            ("counters", ctypes.c_ulonglong * 20)]

    class _StackRow(ctypes.Structure):   # MIB_IFSTACK_ROW
        _fields_ = [("higher", wintypes.ULONG), ("lower", wintypes.ULONG)]

    _iphlp.GetExtendedTcpTable.argtypes = (
        ctypes.c_void_p, ctypes.POINTER(wintypes.DWORD), wintypes.BOOL, wintypes.ULONG,
        ctypes.c_int, wintypes.ULONG)
    _iphlp.GetExtendedTcpTable.restype = wintypes.DWORD
    _iphlp.GetAdaptersAddresses.argtypes = (
        wintypes.ULONG, wintypes.ULONG, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.POINTER(wintypes.ULONG))
    _iphlp.GetAdaptersAddresses.restype = wintypes.ULONG
    _iphlp.GetIfEntry2.argtypes = (ctypes.POINTER(_IfRow),)
    _iphlp.GetIfEntry2.restype = wintypes.DWORD
    _iphlp.GetIfStackTable.argtypes = (ctypes.POINTER(ctypes.c_void_p),)
    _iphlp.GetIfStackTable.restype = wintypes.DWORD
    _iphlp.FreeMibTable.argtypes = (ctypes.c_void_p,)
    _iphlp.FreeMibTable.restype = None
    _iphlp.ConvertInterfaceGuidToLuid.argtypes = (ctypes.c_void_p,
                                                  ctypes.POINTER(ctypes.c_ulonglong))
    _iphlp.ConvertInterfaceGuidToLuid.restype = wintypes.DWORD

    def _sized(call):
        """The buffer a "tell me the size, then fill it" call fills, or None when it fails.
        `call(buffer or None, size reference)` returns the system's error code."""
        size = wintypes.ULONG(0)
        code = call(None, ctypes.byref(size))
        for _ in range(_TRIES):
            if code not in _TOO_SMALL or not size.value:
                break
            buf = ctypes.create_string_buffer(size.value)
            code = call(buf, ctypes.byref(size))
            if code == 0:
                return buf
        return None

    def _tcp_rows(family, row_type):
        """The rows of the system's table of listening TCP sockets of one address family, or
        None when it could not be read."""
        buf = _sized(lambda b, size: _iphlp.GetExtendedTcpTable(
            b, size, False, family, _LISTENERS_WITH_PID, 0))
        if buf is None:
            return None
        count = wintypes.DWORD.from_buffer(buf).value
        return (row_type * count).from_buffer(buf, ctypes.sizeof(wintypes.DWORD))

    def listeners(port):
        """The "address:port" of every TCP socket listening on `port`, or None when no table
        could be read."""
        found, read_any = [], False
        for family, row_type, address in ((_AF_INET, _Tcp4Row, ipaddress.IPv4Address),
                                          (_AF_INET6, _Tcp6Row, ipaddress.IPv6Address)):
            rows = _tcp_rows(family, row_type)
            if rows is None:
                continue
            read_any = True
            for row in rows:
                # The port is in network byte order in the low 16 bits.
                if socket.ntohs(row.local_port & 0xFFFF) == port:
                    found.append(_listen_text(address(bytes(row.local_addr)), port))
        return found if read_any else None

    def _address(sockaddr):
        """The IP address in a SOCKADDR the system handed out, or None."""
        if not sockaddr:
            return None
        family = ctypes.c_ushort.from_address(sockaddr).value
        if family == _AF_INET:           # sockaddr_in: family, port, 4 address bytes
            return ipaddress.IPv4Address(ctypes.string_at(sockaddr + 4, 4))
        if family == _AF_INET6:          # sockaddr_in6: family, port, flow, 16 address bytes
            return ipaddress.IPv6Address(ctypes.string_at(sockaddr + 8, 16))
        return None

    def _networks(adapter):
        nets, node = [], adapter.unicast
        while node:
            ip = _address(node.contents.address.sockaddr)
            if ip is not None:
                try:
                    net = ipaddress.ip_network(f"{ip}/{node.contents.prefix_length}",
                                               strict=False)
                except ValueError:
                    net = None
                if net is not None and str(net) not in nets:
                    nets.append(str(net))
            node = node.contents.next
        return nets

    def _adapters():
        """[{"name", "guid", "index", "networks", "gateway", "dhcp"}] of every adapter, or
        None when they could not be read."""
        buf = _sized(lambda b, size: _iphlp.GetAdaptersAddresses(0, _GAA_FLAGS, None, b, size))
        if buf is None:
            return None
        found, node = [], ctypes.cast(buf, ctypes.POINTER(_Adapter))
        while node:
            a = node.contents
            found.append({"name": a.friendly_name or "", "index": a.index or a.ipv6_index,
                          "guid": (a.name or b"").decode("ascii", "replace").upper(),
                          "networks": _networks(a), "gateway": bool(a.gateway),
                          "dhcp": bool(a.flags & _DHCP_ENABLED)})
            node = a.next
        return found

    def _hardware(index=0, luid=0):
        """Whether the interface with this index (or LUID) is a hardware device, or None when
        the system has no such interface."""
        row = _IfRow()
        row.index, row.luid = index, luid
        if _iphlp.GetIfEntry2(ctypes.byref(row)) != 0:
            return None
        return bool(row.flags & _HARDWARE)

    def _hardware_guid(guid):
        """_hardware() of the interface whose GUID is `guid` ("{...}")."""
        try:
            raw = uuid.UUID(guid).bytes_le
        except ValueError:
            return None
        luid = ctypes.c_ulonglong()
        if _iphlp.ConvertInterfaceGuidToLuid(ctypes.c_char_p(raw), ctypes.byref(luid)) != 0:
            return None
        return _hardware(luid=luid.value)

    def _lower_layers():
        """{interface index: [the indexes right under it]} from the system's interface stack
        (the filters and switches an interface sits on), or None when it could not be read."""
        table = ctypes.c_void_p()
        if _iphlp.GetIfStackTable(ctypes.byref(table)) != 0 or not table:
            return None
        try:
            count = wintypes.ULONG.from_address(table.value).value
            rows = (_StackRow * count).from_address(table.value + ctypes.sizeof(wintypes.ULONG))
            lowers = {}
            for row in rows:
                lowers.setdefault(row.higher, []).append(row.lower)
            return lowers
        finally:
            _iphlp.FreeMibTable(table)

    def _under(index, lowers):
        """Every interface index under `index` in the stack, at any depth."""
        seen, todo = set(), [index]
        while todo:
            for lower in lowers.get(todo.pop(), ()):
                if lower not in seen:
                    seen.add(lower)
                    todo.append(lower)
        return seen

    def _switch_nics():
        """{adapter GUID: (switch id, NicType)} of every adapter the Hyper-V switch driver
        lists; {} where there is no such driver; None when its list could not be read."""
        try:
            root = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, _NIC_LIST)
        except FileNotFoundError:
            return {}
        except OSError:
            return None
        found = {}
        try:
            with root:
                for i in range(winreg.QueryInfoKey(root)[0]):
                    with winreg.OpenKey(root, winreg.EnumKey(root, i)) as nic:
                        device = winreg.QueryValueEx(nic, "DeviceGuid")[0]
                        switch = winreg.QueryValueEx(nic, "SwitchName")[0]
                        kind = winreg.QueryValueEx(nic, "NicType")[0]
                    if not isinstance(device, str) or not isinstance(switch, str):
                        return None
                    guid = device[len(_DEVICE_PREFIX):] if device.startswith(_DEVICE_PREFIX) \
                        else device
                    found[guid.upper()] = (switch.upper(), kind)
        except OSError:
            return None
        return found

    def _host_only(adapter, nics, lowers):
        """Whether the virtual switch behind host adapter `adapter` provably reaches nothing
        but this machine: every sign that it reaches a network, and every fact that could not
        be read, says no (module docstring)."""
        if lowers is None or adapter["gateway"] or adapter["dhcp"]:
            return False
        switch, kind = nics[adapter["guid"]]
        if kind != _HOST_NIC:
            return False
        for guid, (other_switch, other_kind) in nics.items():
            if other_switch != switch or guid == adapter["guid"]:
                continue
            if other_kind != _HOST_NIC or _hardware_guid(guid) is not False:
                return False
        own = _hardware(index=adapter["index"])
        below = [_hardware(index=i) for i in _under(adapter["index"], lowers)]
        return own is False and all(h is False for h in below)

    def interfaces():
        """Every interface's bridge flag, external flag and networks (module docstring), or
        None when the adapters could not be read."""
        adapters = _adapters()
        if adapters is None:
            return None
        nics, lowers = _switch_nics(), _lower_layers()
        out = {}
        for a in adapters:
            bridge = bool(nics) and a["guid"] in nics
            if bridge:
                external = not _host_only(a, nics, lowers)
            else:
                under = _under(a["index"], lowers or {})
                external = any(_hardware(index=i) for i in {a["index"], *under})
            out[a["name"]] = {"bridge": bridge, "external": external,
                              "networks": a["networks"]}
        return out
else:
    def listeners(port):
        """The "address:port" of every TCP socket listening on `port`, or None when no table
        could be read."""
        return proc_listeners(port)

    def interfaces():
        """Every interface's bridge flag, external flag and networks (module docstring), or
        None when they could not be read."""
        return sysfs_interfaces()
