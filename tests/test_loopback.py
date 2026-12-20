#!/usr/bin/env python3
"""feature_settings_peer_guard: igorlm/loopback.py, the one module that owns every locality
rule (NFR-1): the Settings peer rule (FR-2), the primary-LAN-address lookup, the doctor bind
line (FR-5) and the bind allow-list (FR-6).

Covers T-01, T-02, T-03, T-11 (Phase 1), T-08 (Phase 2), and T-09, T-10, the FR-7 warning
and Task 3.3's unit-template check, T-12 (Phase 3).

HERMETIC: the functions are pure, apart from primary_lan_ipv4(), which connects a UDP socket
to a TEST-NET-1 address (a UDP connect sends no packet) and reads the address the kernel chose.
Nothing here binds a port or reads real state.

MOCKING (RULE 5): none.

Run: python3 tests/test_loopback.py (stdlib only)
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))
import balancer_stage as st  # noqa: E402

try:
    from igorlm import loopback as lb  # noqa: E402
except ImportError as _exc:                    # the red phase: every test fails on its own
    print(f"igorlm.loopback not importable: {_exc}")
    lb = None


# ---- T-01..T-03: the peer rule (FR-2, NFR-2) ------------------------------------------------
def t01_loopback_peers_are_accepted():
    for host in ("127.0.0.1", "127.5.6.7", "127.255.255.254", "::1", "::ffff:127.0.0.1",
                 "::FFFF:127.0.0.2"):
        assert lb.is_loopback_peer(host) is True, host


def t02_other_addresses_are_refused():
    for host in ("10.20.30.40", "10.0.0.1", "203.0.113.5", "0.0.0.0", "::", "::ffff:10.0.0.1",
                 "fe80::1", "fe80::1%lo", "2001:db8::1"):
        assert lb.is_loopback_peer(host) is False, host


def t03_names_and_garbage_are_refused_without_raising():
    for host in (None, "", "testclient", "localhost", "127.0.0.1:1236", "[::1]", "999.1.1.1",
                 "127.0.0.1%lo", 2130706433, b"127.0.0.1"):
        assert lb.is_loopback_peer(host) is False, host


# ---- T-11: the primary LAN address ----------------------------------------------------------
def t11_primary_lan_ipv4_is_none_or_a_non_loopback_address():
    addr = lb.primary_lan_ipv4()
    assert addr is None or (isinstance(addr, str) and not lb.is_loopback_peer(addr)), addr
    if addr is not None:
        assert addr.count(".") == 3 and addr != "0.0.0.0", addr


# ---- T-08: the doctor bind line (FR-5, FR-7) ----------------------------------------------
BIND = "bind       : "                         # doctor's `name       : value` column


def t08_the_bind_line_is_ok_only_for_a_loopback_bind():
    for host in lb.BIND_NAMES:
        line = lb.bind_line(host, False)
        assert line.startswith(BIND + "OK"), line
        assert host in line, line
    for host in ("0.0.0.0", "10.20.30.40", "::", "127.0.0.2"):
        line = lb.bind_line(host, False)
        assert line.startswith(BIND + "WARN"), line
        assert host in line and "--allow-remote-bind" in line, line
        assert "Settings refuses" in line and "MCP tools" in line, line
    line = lb.bind_line(None, True)
    assert line.startswith(BIND + "WARN") and "--allow-remote-bind" in line, line
    line = lb.bind_line(None, True, lan="10.20.30.40", port=40123)
    assert line.startswith(BIND + "WARN") and "10.20.30.40:40123" in line, line
    for lan in (None, "10.20.30.40"):
        line = lb.bind_line(None, False, lan=lan, port=40123)
        assert line.startswith(BIND + "OK"), line
        assert "primary LAN address only" in line, line
    assert "10.20.30.40" in lb.bind_line(None, False, lan="10.20.30.40", port=40123)
    assert "\n" not in lb.bind_line("0.0.0.0", False), "one doctor line"
    line = lb.bind_line(None, True, lan="10.20.30.40", port=40123)
    assert "another program" in line, "the probe cannot tell which process answered"
    line = lb.bind_unknown_line("Port out of range 0-65535")
    assert line.startswith(BIND + "WARN") and "nothing was probed" in line, line
    assert "Port out of range" in line, line


# ---- T-09, T-10: the bind allow-list (FR-6), and the FR-7 warning -------------------------
def t09_the_three_names_bind_without_a_flag():
    assert lb.BIND_NAMES == ("127.0.0.1", "localhost", "::1"), lb.BIND_NAMES
    for host in lb.BIND_NAMES:
        assert lb.bind_problem(host) is None, host


def t10_everything_else_is_refused_with_the_way_out():
    for host in ("0.0.0.0", "::", "10.20.30.40", "127.0.0.2", "LOCALHOST", "[::1]", "",
                 "example.com"):
        text = lb.bind_problem(host)
        assert isinstance(text, str), host
        assert (host or '""') in text, (host, text)
        assert "--allow-remote-bind" in text and "ssh -L" in text, text
        assert "\n" not in text, "one stderr line"


def t10_the_remote_bind_warning_names_the_host_and_the_risk():
    text = lb.remote_bind_warning("0.0.0.0")
    assert "0.0.0.0" in text and "--allow-remote-bind" in text, text
    assert "no authentication" in text, text
    assert "\n" not in text, "one journal line"


# ---- T-12 (Task 3.3, FR-8): the shipped unit ------------------------------------------------
UNIT = os.path.join(ROOT, "systemd", "igorlm.service")
HOST_INSTALL = os.path.join(ROOT, "igorlm", "hostos", "install.py")


def t12_the_unit_binds_loopback_and_does_not_restart_on_a_refusal():
    with open(UNIT) as f:
        lines = [ln.strip() for ln in f]
    service = lines[lines.index("[Service]") + 1:]
    service = service[:next((i for i, ln in enumerate(service) if ln.startswith("[")),
                            len(service))]
    assert "RestartPreventExitStatus=2" in service, service
    exec_start = [ln for ln in service if ln.startswith("ExecStart=")]
    assert len(exec_start) == 1, exec_start
    assert " --transport http --host 127.0.0.1 " in exec_start[0], exec_start
    assert "--allow-remote-bind" not in exec_start[0], exec_start
    with open(HOST_INSTALL, encoding="utf-8") as f:
        install = f.read()
    # The installer's daemon unit is this template on both systems: the unit file with the
    # tree filled in (Linux), and the scheduled task read from the same file (Windows).
    assert '_units(repo, sc.daemon_unit(), ("igorlm.service",))' in install \
        and "template(repo, name).replace(TEMPLATE_ROOT, repo)" in install \
        and "hostservices.daemon_spec(repo, python)" in install, \
        "the installer renders the user unit from this template"


TESTS = [t01_loopback_peers_are_accepted, t02_other_addresses_are_refused,
         t03_names_and_garbage_are_refused_without_raising,
         t11_primary_lan_ipv4_is_none_or_a_non_loopback_address,
         t08_the_bind_line_is_ok_only_for_a_loopback_bind,
         t09_the_three_names_bind_without_a_flag,
         t10_everything_else_is_refused_with_the_way_out,
         t10_the_remote_bind_warning_names_the_host_and_the_risk,
         t12_the_unit_binds_loopback_and_does_not_restart_on_a_refusal]

if __name__ == "__main__":
    st.run(TESTS)
