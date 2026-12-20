"""Whether something listens on a loopback TCP port, answered at a hook's speed.

  port_open(port)      True when a connection to this machine's loopback `port` would be
                       accepted, False when not; never slower than PROBE_TIMEOUT_S
  is_loopback(host)    whether a host name or address is this machine's loopback
  tcp_table(family)    Windows only: the system's table of listening TCP sockets, raw

"Is the daemon up" is asked by every Claude Code hook that is about to steer Claude to
IgorLM, so the answer has to cost about a millisecond whether the port is open or closed.

  Linux    a connection attempt. A closed loopback port refuses in a tenth of a millisecond
           and an open one accepts as fast, so the attempt itself is the cheap answer.
  Windows  the system's table of listening sockets (GetExtendedTcpTable), half a millisecond
           either way. A connection attempt is the wrong tool there: Windows spends two
           seconds refusing a closed loopback port, and an attempt with a timeout waits for
           the next 15.6 ms timer tick even when the port is open (both measured on Windows
           11). A listener on 127.x.x.x or on 0.0.0.0 answers True; no listener on the port
           at all answers False. Whatever is left (a table that cannot be read, a listener on
           IPv6 only or on another address of this machine) falls back to the bounded
           connection attempt, so the answer is never a guess.

The table answers for this machine's loopback only (is_loopback: 127.0.0.0/8, ::1 and the
name localhost, as a caller's URL may carry any of them): a port no socket listens on at all
is closed for each of them at once; an IPv4 loopback listener answers True for 127.0.0.1 and
for localhost, an IPv6 one for ::1 and for localhost. Any other host is the connection
attempt. "Is it down" is this function's "no": there is no second probe (hostos.net's
loopback_down() is port_open() for the address in a URL).

This module is kept apart from hostos.net (which re-exports port_open) because the hooks pay
its import on every firing: importing it loads nothing else, and a probe loads `socket` on
Linux and `ctypes` on Windows. Stdlib only. Nothing is written and nothing is sent.
"""
from igorlm.hostos import WINDOWS

PROBE_TIMEOUT_S = 0.25
LOOPBACK = "127.0.0.1"
LOCALHOST, LOOPBACK6 = "localhost", "::1"
AF_INET, AF_INET6 = 2, 23         # Windows' numbers for the two address families


def is_loopback(host):
    """Whether `host` (as a URL carries it) is this machine's loopback: the name localhost,
    ::1, or an address in 127.0.0.0/8. Pure: nothing is looked up, and no module is loaded."""
    if not isinstance(host, str):
        return False
    host = host.lower()
    if host in (LOCALHOST, LOOPBACK6):
        return True
    parts = host.split(".")
    return len(parts) == 4 and parts[0] == "127" and \
        all(p.isdigit() and int(p) < 256 for p in parts)


def _connects(port, host, timeout):
    """Whether a TCP connection to `host`:`port` is accepted within `timeout` seconds. A
    refusal, a timeout and an unusable port are all False. Closed at once; nothing is sent."""
    import socket
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except (OSError, OverflowError, TypeError, ValueError):
        return False


if WINDOWS:
    _LISTENERS = 3                    # TCP_TABLE_OWNER_PID_LISTENER (IPv6 has no plainer class)
    _TOO_SMALL = (111, 122)           # ERROR_BUFFER_OVERFLOW, ERROR_INSUFFICIENT_BUFFER
    _TRIES = 4                        # the table can grow between the size call and the read
    _COUNT = 4                        # the table starts with its row count, a DWORD
    # (row size, offset of the local address, its length, offset of the local port) of
    # MIB_TCPROW_OWNER_PID and MIB_TCP6ROW_OWNER_PID. The port is in network byte order.
    _LAYOUT = {AF_INET: (24, 4, 4, 8), AF_INET6: (56, 0, 16, 20)}
    _ANY4, _LOOP4 = b"\0\0\0\0", 127
    _ANY6, _LOOP6 = b"\0" * 16, b"\0" * 15 + b"\1"

    def tcp_table(family):
        """The system's table of listening TCP sockets of one address family (AF_INET or
        AF_INET6) as GetExtendedTcpTable fills it, in a ctypes buffer; None when it could
        not be read."""
        import ctypes
        try:
            call = ctypes.WinDLL("iphlpapi").GetExtendedTcpTable
        except (OSError, AttributeError):
            return None
        call.argtypes = (ctypes.c_void_p, ctypes.POINTER(ctypes.c_ulong), ctypes.c_int,
                         ctypes.c_ulong, ctypes.c_int, ctypes.c_ulong)
        call.restype = ctypes.c_ulong
        size = ctypes.c_ulong(0)
        code = call(None, ctypes.byref(size), False, family, _LISTENERS, 0)
        for _ in range(_TRIES):
            if code not in _TOO_SMALL or not size.value:
                break
            buf = ctypes.create_string_buffer(size.value)
            code = call(buf, ctypes.byref(size), False, family, _LISTENERS, 0)
            if code == 0:
                return buf
        return None

    def _addresses(family, port):
        """The local address (raw bytes) of every listener on `port` in one family's table,
        or None when the table could not be read."""
        buf = tcp_table(family)
        if buf is None:
            return None
        raw = buf.raw
        size, addr_at, addr_len, port_at = _LAYOUT[family]
        want = port.to_bytes(2, "big")
        found = []
        for row in range(_COUNT, _COUNT + int.from_bytes(raw[:_COUNT], "little") * size, size):
            if raw[row + port_at:row + port_at + 2] == want:
                found.append(raw[row + addr_at:row + addr_at + addr_len])
        return found

    def _listening(port, host):
        """True when the table shows a listener a connection to the loopback `host` reaches,
        False when it shows none on `port` at all, None when the table does not settle it
        (it could not be read, `host` is not this machine's loopback, or the only listeners
        are on addresses `host` may not reach)."""
        if isinstance(port, bool) or not isinstance(port, int) or not 0 < port < 65536:
            return False
        if not is_loopback(host):
            return None
        v4 = _addresses(AF_INET, port)
        if v4 is None:
            return None
        name = host.lower()
        if name in (LOOPBACK, LOCALHOST) and any(a == _ANY4 or a[0] == _LOOP4 for a in v4):
            return True
        v6 = _addresses(AF_INET6, port)
        if v6 is None:
            return None
        if name in (LOOPBACK6, LOCALHOST) and any(a in (_ANY6, _LOOP6) for a in v6):
            return True
        return False if not v4 and not v6 else None

    def port_open(port, host=LOOPBACK, timeout=PROBE_TIMEOUT_S):
        """Whether something accepts a TCP connection on `host`:`port` (default: this
        machine's loopback), answered within `timeout` seconds. An unusable port is False."""
        known = _listening(port, host)
        return _connects(port, host, timeout) if known is None else known
else:
    def port_open(port, host=LOOPBACK, timeout=PROBE_TIMEOUT_S):
        """Whether something accepts a TCP connection on `host`:`port` (default: this
        machine's loopback), answered within `timeout` seconds. An unusable port is False."""
        return _connects(port, host, timeout)
