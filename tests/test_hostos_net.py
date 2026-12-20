#!/usr/bin/env python3
"""Tests for igorlm/hostos/net.py: who listens on a port, this machine's interfaces and the
bounded loopback probe, one contract on Linux and Windows.

Every `t_` test runs on both systems against the real machine and asserts the same thing on
both. Pinned:

  * listeners(port) names a socket this test listens with, as "127.0.0.1:<port>" and as
    "[::]:<port>" / "[::1]:<port>", says [] once it is closed, and never lists a socket that
    is merely bound or connected;
  * interfaces() describes the real machine: every entry has the three keys, every network
    parses, at least one interface carries a network, and two reads agree;
  * port_open() is True for a listening loopback port and False for a closed one, and the
    closed answer comes back within the bound on both systems (Windows takes 2 s to refuse a
    loopback connection; the probe must not).

The `linux_` tests pin the Linux tables' parsers and readers over text and trees the test
writes; they are pure, so they run on Windows too.

Real sockets on the loopback interface, real system tables; nothing is mocked.

Run: python3 tests/test_hostos_net.py
"""
import ipaddress
import os
import socket
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from igorlm.hostos import net  # noqa: E402

PROBE_SLACK_S = 1.0        # a loaded machine may add this to the probe's own bound


def _listening(family=socket.AF_INET, host="127.0.0.1"):
    sock = socket.socket(family, socket.SOCK_STREAM)
    sock.bind((host, 0))
    sock.listen(1)
    return sock, sock.getsockname()[1]


def _has_ipv6():
    if not socket.has_ipv6:
        return False
    try:
        with socket.socket(socket.AF_INET6, socket.SOCK_STREAM) as s:
            s.bind(("::1", 0))
        return True
    except OSError:
        return False


def t01_a_listening_socket_is_listed_and_a_closed_one_is_not():
    sock, port = _listening()
    try:
        assert net.listeners(port) == [f"127.0.0.1:{port}"], net.listeners(port)
    finally:
        sock.close()
    assert net.listeners(port) == [], "closed: nothing listens there"


def t02_ipv6_listeners_are_bracketed():
    if not _has_ipv6():
        print("   (no IPv6 on this host: skipped)")
        return
    for host in ("::1", "::"):
        sock, port = _listening(socket.AF_INET6, host)
        try:
            got = net.listeners(port)
            assert f"[{host}]:{port}" in got, (host, got)
            assert all(a.endswith(f":{port}") for a in got), got
        finally:
            sock.close()


def t03_only_listening_sockets_count():
    bound = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    bound.bind(("127.0.0.1", 0))
    try:
        assert net.listeners(bound.getsockname()[1]) == [], "bound, not listening"
    finally:
        bound.close()
    server, port = _listening()
    client = socket.create_connection(("127.0.0.1", port), timeout=5)
    try:
        # The client's own port carries a connection, not a listener.
        assert net.listeners(client.getsockname()[1]) == [], "a connected socket is no listener"
        assert net.listeners(port) == [f"127.0.0.1:{port}"]
    finally:
        client.close()
        server.close()


def t04_the_real_interfaces():
    got = net.interfaces()
    assert isinstance(got, dict) and got, got
    networks = []
    for name, iface in got.items():
        assert isinstance(name, str) and name, name
        assert set(iface) == {"bridge", "external", "networks"}, (name, iface)
        assert isinstance(iface["bridge"], bool) and isinstance(iface["external"], bool), iface
        networks += [ipaddress.ip_network(n) for n in iface["networks"]]      # each one parses
    assert networks, "at least one interface carries a network"
    assert net.interfaces() == got, "the same machine reads the same twice"


def t05_the_probe_answers_open_and_closed_within_its_bound():
    sock, port = _listening()
    try:
        assert net.port_open(port) is True
    finally:
        sock.close()
    started = time.monotonic()
    assert net.port_open(port) is False, "nothing listens there any more"
    took = time.monotonic() - started
    assert took < net.PROBE_TIMEOUT_S + PROBE_SLACK_S, f"a closed port took {took:.2f} s"
    for junk in (0, -1, 70000, None):
        assert net.port_open(junk) is False, junk


# ---- the Linux tables: pure parsers and readers over files the test writes -----------------
HEADER = ("  sl  local_address rem_address   st tx_queue rx_queue tr tm->when retrnsmt   uid  "
          "timeout inode\n")
_TAIL = " 00000000:00000000 00:00000000 00000000  1000 0 "
LOOPBACK_LISTEN = "   0: 0100007F:04D2 00000000:0000 0A" + _TAIL + "1\n"
ANY_LISTEN = "   1: 00000000:04D2 00000000:0000 0A" + _TAIL + "2\n"
ESTABLISHED = "   2: 0100007F:04D2 0100007F:A1B2 01" + _TAIL + "3\n"
OTHER_PORT = "   3: 00000000:1F90 00000000:0000 0A" + _TAIL + "4\n"
TCP6_LOOP = ("   0: 00000000000000000000000001000000:04D2 00000000000000000000000000000000:0000 0A "
             "00000000:00000000 00:00000000 00000000  1000 0 6\n")


def linux_01_proc_listeners_reads_the_tables_it_is_given():
    if sys.byteorder != "little":
        return                         # the fixture's hex is a little-endian kernel's
    with tempfile.TemporaryDirectory() as d:
        tcp, tcp6 = os.path.join(d, "tcp"), os.path.join(d, "tcp6")
        with open(tcp, "w", encoding="ascii") as f:
            f.write(HEADER + LOOPBACK_LISTEN + ESTABLISHED + OTHER_PORT)
        with open(tcp6, "w", encoding="ascii") as f:
            f.write(HEADER + TCP6_LOOP)
        assert net.proc_listeners(1234, (tcp, tcp6)) == ["127.0.0.1:1234", "[::1]:1234"]
        assert net.proc_listeners(8080, (tcp, tcp6)) == ["0.0.0.0:8080"]
        assert net.proc_listeners(9, (tcp, tcp6)) == []
        assert net.proc_listeners(1234, (tcp, os.path.join(d, "absent"))) == ["127.0.0.1:1234"]
        assert net.proc_listeners(1234, (os.path.join(d, "absent"),)) is None, \
            "no table could be read: not known, never 'nothing listens'"
    assert net.parse_listeners(HEADER + ANY_LISTEN, 1234) == ["0.0.0.0:1234"]
    assert net.parse_listeners("garbage\n  0: zz:zz 0 0A\n", 1234) == []


def linux_02_sysfs_interfaces_reads_the_tree_it_is_given():
    with tempfile.TemporaryDirectory() as root:
        assert net.sysfs_interfaces(os.path.join(root, "absent"), root) is None
        sys_net = os.path.join(root, "net")
        os.makedirs(os.path.join(sys_net, "docker0", "bridge"))
        os.makedirs(os.path.join(sys_net, "eth0", "device"))
        got = net.sysfs_interfaces(sys_net, os.path.join(root, "no-proc"))
    assert got == {"docker0": {"bridge": True, "external": False, "networks": []},
                   "eth0": {"bridge": False, "external": True, "networks": []}}, got
    assert net.parse_route("garbage\nonly one line") == {}
    assert net.parse_if_inet6("zz 01 80 10 80 lo\n") == {}


TESTS = [t01_a_listening_socket_is_listed_and_a_closed_one_is_not,
         t02_ipv6_listeners_are_bracketed, t03_only_listening_sockets_count,
         t04_the_real_interfaces, t05_the_probe_answers_open_and_closed_within_its_bound,
         linux_01_proc_listeners_reads_the_tables_it_is_given,
         linux_02_sysfs_interfaces_reads_the_tree_it_is_given]

if __name__ == "__main__":
    failed = 0
    for t in TESTS:
        try:
            t()
            print(f"PASS {t.__name__}")
        except Exception as e:                           # report every failure, keep going
            failed += 1
            print(f"FAIL {t.__name__}: {type(e).__name__}: {e}")
    print(f"{len(TESTS) - failed}/{len(TESTS)} passed")
    sys.exit(1 if failed else 0)
