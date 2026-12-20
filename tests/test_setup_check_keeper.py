#!/usr/bin/env python3
"""feature_shared_lmstudio_keeper Phase 5 and the deferred T-K23: the setup checklist on a
shared LM Studio.

Why this exists: on a host whose LM Studio another system owns and binds to a bridge address
(the docker bridge, so containers can reach it), the checklist warned that LM Studio "listens
beyond this machine", said nothing about who owns LM Studio or whether IgorLM's keeper keeps
the chat model loaded, and called JIT loading harmless where it races the keeper.

Pinned:
  * T-K29 (FR-K21, Task 5.1): `_bind_scope(addr, interfaces)` classifies a listen address as
    loopback, bridge, lan or all; a bridge counts only when no physical device sits under it
    (a LAN bridge for virtual machines is the LAN). net_interfaces.read_interfaces() is
    igorlm.hostos.net.interfaces(): its Linux reader takes /sys/class/net and /proc/net as
    arguments and is tested here over temp-dir fixture trees (on either system), and the
    real machine's interfaces are read once and classified. S8 is ok for a
    loopback-and-bridge listener and keeps today's warning for anything else.
  * T-K30 (FR-K21, Task 5.2): S10 in the shared role warns when JIT is on and is ok when it is
    off; the own role keeps its texts exactly.
  * T-K23 (FR-K16): S17 "LM Studio's owner" and S18 "Model keeper" over plain facts (the real
    keeper.setup_fact() assembles them from real Role/Config values), never blocking, and n/a
    on an own host without an [lmstudio] table, so that host's "N of M checks ok" does not
    change.

  * bug_cli_help_keeper_tick_lows: RT-B3 S18 while a keeper load runs ("Loading the chat model
    now: ... since HH:MM:SS", the same detail a minute later), after it (Loaded / Reloaded) and
    after a failed attempt (WARN "The last load failed"); RT-K1 a gpu-busy stand-down's S18
    detail is a fixed text with no live MiB figure (the fingerprint does not churn), while
    status_lines keeps the figure.
  * bug_keeper_tick_not_recorded: RT-08 S18 says "no keeper runs" or "first check by
    HH:MM:SS" from the keeper's start record and its liveness, never the inferred "checks
    every 60 s"; a recorded failed check warns.
  * feature_shared_lmstudio_keeper Phase 8: T-K45 S18 with the keeper lease (FR-K33): a
    partner deferring is OK, waiting is OK "waiting", a timed-out claim, a stale ack, one not
    deferring and a lease write error warn with the reason, in words with no age.

The wiring half of T-K23 (server._setup_owner_facts over a real temp backends.toml and the
keeper's real state file, and the Panel carrying it) is in test_keeper.py: it needs server.py.

HERMETIC: test_setup_check's staging (temp HOME, closed ports, no lms). The /sys and /proc
readers only read temp trees built here. MOCKING (RULE 5): none. Every fact is plain data and
every function called is the real one.

Run: python3 tests/test_setup_check_keeper.py
"""
import ipaddress
import os
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tests"))
import test_setup_check as base  # noqa: E402  (stages HOME and the env before any import)
from igorlm import lmstudio_owner as lo  # noqa: E402

from igorlm import keeper as kp  # noqa: E402
from igorlm import keeper_lease as kl  # noqa: E402
from igorlm.hostos import net as hostnet  # noqa: E402

sc = base.sc
try:
    from igorlm import net_interfaces as ni  # noqa: E402
except ImportError as _exc:                       # the red phase: each test fails on its own
    print(f"Phase 5 module not importable: {_exc}")
    ni = None

NOW = 1_800_000_000.0
SYSTEM_UNIT = "system:lmstudio.service"
TIMER = "system:lmstudio-health.timer"
LISTEN_SHIM = ["127.0.0.1:1234", "172.17.0.1:1234"]
INTERFACES = {
    "lo": {"bridge": False, "external": False, "networks": ["::1/128"]},
    "docker0": {"bridge": True, "external": False, "networks": ["172.17.0.0/16"]},
    "br-0a1b2c": {"bridge": True, "external": False, "networks": ["172.18.0.0/16"]},
    "enp4s0": {"bridge": False, "external": True, "networks": ["192.0.2.0/24"]},
    "br0": {"bridge": True, "external": True, "networks": ["10.0.0.0/24"]},
}


# ---- fact builders -------------------------------------------------------------------------
def owner_fact(role=lo.SHARED, owner=SYSTEM_UNIT, detected=None, table=True, problems=(),
               owner_state="active", keeper="auto", conflicting_units=(), conflicting=None,
               state=None, now=NOW, configured_owner=None, **extra):
    """S17/S18's fact through the real assembler (keeper.setup_fact); `extra` passes its
    further keyword arguments (the keeper's liveness: bug_keeper_tick_not_recorded)."""
    why = {lo.OWN: "IgorLM starts and stops LM Studio here",
           lo.SHARED: f'configured: [lmstudio] owner = "{owner}"',
           lo.VIEW_ONLY: "no engine URL names this machine's LM Studio"}[role]
    cfg = lo.Config(owner=configured_owner or owner, keeper=keeper,
                    conflicting_units=tuple(conflicting_units), present=table,
                    problems=tuple(problems))
    ok, keeper_why = kp.eligible(role, keeper, problems)
    return kp.setup_fact(lo.Role(role, owner, why, detected), cfg, owner_state=owner_state,
                         eligible=ok, why=keeper_why, state=state or kp.fresh_state(),
                         conflicting=conflicting, now=now, **extra)


def own_fact(table=False, keeper="auto", state=None):
    return owner_fact(role=lo.OWN, owner=lo.OWNER_IGORLM, table=table, owner_state=None,
                      keeper=keeper, state=state)


def tick(verdict, detail="", rule=None, would="", age=30.0, streak=0):
    """A keeper state file's content after one tick `age` seconds before NOW."""
    return dict(kp.fresh_state(), verdict=verdict, rule=rule, detail=detail, would=would,
                tick=NOW - age, since=NOW - age, streak=streak)


def facts_with(owner=None, server=None, interfaces=None):
    """test_setup_check's ready() facts with S17/S18's owner fact, S8/S10's server settings
    and S8's interfaces."""
    over = {}
    if server is not None:
        over["server_settings"] = server
    facts = base.ready(**over)
    facts["setup"] = dict(facts["setup"], owner=owner, interfaces=interfaces)
    return facts


def server(local_network=None, jit=None, ttl=None, listen=(), source="listener"):
    return {"local_network": local_network, "jit": jit, "jit_ttl_s": ttl, "listen": list(listen),
            "source": source, "problem": None}


def judged(facts, check_id):
    return base.checks(facts)[check_id]


def expect(facts, check_id, status, *texts):
    got = judged(facts, check_id)
    assert got["status"] == status, (check_id, status, got)
    for text in texts:
        assert text in got["detail"], (check_id, text, got["detail"])
    return got


# ---- T-K29: the bind scope -----------------------------------------------------------------
def t_k29_bind_scope_classifies_each_address():
    cases = [("127.0.0.1:1234", "loopback"), ("127.0.1.1:1234", "loopback"),
             ("[::1]:1234", "loopback"), ("[::ffff:127.0.0.1]:1234", "loopback"),
             ("172.17.0.1:1234", "bridge"), ("172.18.0.1:1234", "bridge"),
             ("192.0.2.51:1234", "lan"), ("0.0.0.0:1234", "all"), ("[::]:1234", "all"),
             ("10.0.0.5:1234", "lan"),          # a bridge with a physical port is the LAN
             ("203.0.113.9:1234", "lan"),       # on no interface known here
             ("not-an-address:1234", "lan")]
    for addr, want in cases:
        assert sc._bind_scope(addr, INTERFACES) == want, (addr, want)
    # Every IPv6 interface carries fe80::/64: a link-local address counts as a bridge only when
    # its scope names a host-only bridge; a tie between interfaces is the LAN (the warning).
    linked = dict(INTERFACES, enp4s0=dict(INTERFACES["enp4s0"], networks=["fe80::/64"]),
                  virbr0={"bridge": True, "external": False, "networks": ["fe80::/64"]})
    assert sc._bind_scope("[fe80::1234%enp4s0]:1234", linked) == "lan"
    assert sc._bind_scope("[fe80::1234]:1234", linked) == "lan"
    assert sc._bind_scope("[fe80::1234%virbr0]:1234", linked) == "bridge"
    assert sc._bind_scope("169.254.1.1:1234", linked) == "lan"
    tied = dict(INTERFACES, br1={"bridge": True, "external": False,
                                 "networks": ["172.17.0.0/16"]})
    assert sc._bind_scope("172.17.0.1:1234", tied) == "lan", "two interfaces claim it"
    # Without the interface facts (they could not be read) a bridge address cannot be told
    # apart: the warning.
    assert sc._bind_scope("172.17.0.1:1234", None) == "lan"
    assert sc._bind_scope("127.0.0.1:1234", None) == "loopback"
    assert sc._bind_scope("0.0.0.0:1234", None) == "all"


def _tree(root, ifaces, route, inet6):
    """A /sys/class/net and /proc/net fixture: `ifaces` {name: {"bridge": [ports] | None,
    "device": bool, "lower": [names]}}."""
    sys_net, proc_net = os.path.join(root, "sys", "class", "net"), os.path.join(root, "proc")
    os.makedirs(proc_net)
    for name, spec in ifaces.items():
        d = os.path.join(sys_net, name)
        os.makedirs(d)
        if spec.get("bridge") is not None:
            os.makedirs(os.path.join(d, "bridge"))
            os.makedirs(os.path.join(d, "brif"))
            for port in spec["bridge"]:
                os.makedirs(os.path.join(d, "brif", port))
        if spec.get("device"):
            os.makedirs(os.path.join(d, "device"))
        for lower in spec.get("lower", ()):
            os.makedirs(os.path.join(d, f"lower_{lower}"))
    with open(os.path.join(proc_net, "route"), "w") as f:
        f.write(route)
    with open(os.path.join(proc_net, "if_inet6"), "w") as f:
        f.write(inet6)
    return sys_net, proc_net


# The header and rows as the kernel prints them on a little-endian host.
ROUTE = ("Iface\tDestination\tGateway \tFlags\tRefCnt\tUse\tMetric\tMask\t\tMTU\tWindow\tIRTT\n"
         "enp4s0\t00000000\t010200C0\t0003\t0\t0\t100\t00000000\t0\t0\t0\n"
         "docker0\t000011AC\t00000000\t0001\t0\t0\t0\t0000FFFF\t0\t0\t0\n"
         "br0\t0000000A\t00000000\t0001\t0\t0\t0\t00FFFFFF\t0\t0\t0\n"
         "enp4s0\t000200C0\t00000000\t0001\t0\t0\t100\t00FFFFFF\t0\t0\t0\n")
INET6 = ("00000000000000000000000000000001 01 80 10 80       lo\n"
         "fd000000000000000000000000000001 05 40 00 80  docker0\n")


def t_k29_read_interfaces_over_a_fixture_tree():
    if sys.byteorder != "little":
        return                         # the fixture's hex is a little-endian kernel's
    with tempfile.TemporaryDirectory() as root:
        sys_net, proc_net = _tree(root, {
            "lo": {}, "enp4s0": {"device": True}, "eno2": {"device": True},
            "docker0": {"bridge": []},                               # no container yet
            "br-0a1b2c": {"bridge": ["veth1"], "lower": ["veth1"]}, "veth1": {},
            "bond0": {"lower": ["eno2"]},
            "br0": {"bridge": ["bond0"], "lower": ["bond0"]},        # a LAN bridge, via a bond
        }, ROUTE, INET6)
        got = hostnet.sysfs_interfaces(sys_net, proc_net)
    assert got["docker0"] == {"bridge": True, "external": False,
                              "networks": ["172.17.0.0/16", "fd00::/64"]}, got["docker0"]
    assert got["br-0a1b2c"] == {"bridge": True, "external": False, "networks": []}, got
    assert got["br0"] == {"bridge": True, "external": True, "networks": ["10.0.0.0/24"]}, got
    assert got["enp4s0"] == {"bridge": False, "external": True,
                             "networks": ["192.0.2.0/24"]}, "the default route is no network"
    assert got["bond0"]["external"] is True and got["veth1"]["external"] is False, got
    assert got["lo"]["networks"] == ["::1/128"], got["lo"]
    assert sc._bind_scope("172.17.0.1:1234", got) == "bridge"
    assert sc._bind_scope("[fd00::1]:1234", got) == "bridge"
    assert sc._bind_scope("10.0.0.2:1234", got) == "lan"
    assert sc._bind_scope("192.0.2.51:1234", got) == "lan"


def t_k29_read_interfaces_off_linux_and_with_unreadable_tables():
    with tempfile.TemporaryDirectory() as root:
        assert hostnet.sysfs_interfaces(os.path.join(root, "absent"), root) is None, \
            "no /sys: None"
        sys_net = os.path.join(root, "net")
        os.makedirs(os.path.join(sys_net, "docker0", "bridge"))
        got = hostnet.sysfs_interfaces(sys_net, os.path.join(root, "no-proc"))
    assert got == {"docker0": {"bridge": True, "external": False, "networks": []}}, got
    assert hostnet.parse_route("garbage\nonly one line") == {}, "an odd table is no networks"
    assert hostnet.parse_if_inet6("zz 01 80 10 80 lo\n") == {}


def t_k29_the_real_interfaces_classify_this_machines_addresses():
    """read_interfaces() on the real machine, Linux or Windows: plain data in the one shape,
    and _bind_scope() over it never calls an address of a physical interface, or one on no
    interface at all, a bridge (a doubt is the LAN, the warning)."""
    got = ni.read_interfaces()
    assert isinstance(got, dict) and got, got
    for name, iface in got.items():
        assert set(iface) == {"bridge", "external", "networks"}, (name, iface)
    assert sc._bind_scope("127.0.0.1:1234", got) == "loopback"
    assert sc._bind_scope("0.0.0.0:1234", got) == "all"
    assert sc._bind_scope("203.0.113.9:1234", got) == "lan", "on no interface here"
    for name, iface in got.items():
        for text in iface["networks"]:
            net = ipaddress.ip_network(text)
            if net.version != 4 or net.is_loopback or net.is_link_local or net.num_addresses < 4:
                continue
            scope = sc._bind_scope(f"{net.network_address + 1}:1234", got)
            host_only = iface["bridge"] and not iface["external"]
            assert scope in ("bridge", "lan"), (name, text, scope)
            assert scope != "bridge" or host_only, (name, iface, "only a host-only bridge")


def t_k29_s8_is_ok_for_a_loopback_and_bridge_listener():
    ok = expect(facts_with(server=server(True, listen=LISTEN_SHIM), interfaces=INTERFACES),
                "S8", "ok", "docker0", "127.0.0.1:1234, 172.17.0.1:1234", "containers")
    assert ok["fix"] is None, ok
    expect(facts_with(server=server(True, listen=["172.17.0.1:1234"]), interfaces=INTERFACES),
           "S8", "ok", "the bridge docker0", "172.17.0.1:1234")
    expect(facts_with(server=server(True, listen=["172.17.0.1:1234", "172.18.0.1:1234"]),
                      interfaces=INTERFACES), "S8", "ok", "docker0", "br-0a1b2c")
    today = ('"Serve on Local Network" is on: LM Studio\'s server listens on '
             "{}, so other devices on your network can reach it")
    for listen in (LISTEN_SHIM + ["192.0.2.51:1234"], ["0.0.0.0:1234"], ["10.0.0.5:1234"]):
        got = expect(facts_with(server=server(True, listen=listen), interfaces=INTERFACES),
                     "S8", "warn")
        assert got["detail"] == today.format(", ".join(listen)), got["detail"]
        assert got["fix"]["kind"] == "guide", got
    got = expect(facts_with(server=server(True, listen=LISTEN_SHIM), interfaces=None), "S8",
                 "warn")
    assert got["detail"] == today.format(", ".join(LISTEN_SHIM)), "no interface facts: today's"
    # The loopback-only answer and the unknown one are unchanged.
    got = expect(facts_with(server=server(False, listen=["127.0.0.1:1234"]),
                            interfaces=INTERFACES), "S8", "ok")
    assert got["detail"] == "LM Studio's server listens on this machine only (127.0.0.1:1234)"
    expect(facts_with(server=server(None), interfaces=INTERFACES), "S8", "unknown")


# ---- T-K30: S10 in the shared role ---------------------------------------------------------
def t_k30_s10_warns_about_jit_on_a_shared_lm_studio():
    shared = owner_fact()
    got = expect(facts_with(owner=shared, server=server(False, jit=True, ttl=3600)), "S10",
                 "warn", "JIT model loading is on", "shared", "default context", "keeper",
                 "3600 s")
    assert got["fix"]["kind"] == "guide", got
    expect(facts_with(owner=shared, server=server(False, jit=False)), "S10", "ok",
           "JIT model loading is off")
    expect(facts_with(owner=shared, server=server(False, jit=None)), "S10", "unknown")


def t_k30_s10_is_unchanged_on_an_own_host():
    on = ("JIT model loading is on: a request for a model that is not loaded loads it "
          "(a model it loads unloads after 3600 s idle)")
    off = "JIT model loading is off: LM Studio answers only for loaded models"
    for owner in (None, own_fact(), own_fact(table=True, keeper="on"),
                  owner_fact(role=lo.VIEW_ONLY, owner=lo.OWNER_IGORLM, table=False)):
        got = judged(facts_with(owner=owner, server=server(False, jit=True, ttl=3600)), "S10")
        assert (got["status"], got["detail"]) == ("ok", on), (owner, got)
        got = judged(facts_with(owner=owner, server=server(False, jit=False)), "S10")
        assert (got["status"], got["detail"]) == ("ok", off), (owner, got)


# ---- T-K23: S17 "LM Studio's owner" --------------------------------------------------------
def t_k23_s17_and_s18_are_registered_and_never_block():
    ids = [c.id for c in sc.CHECKS]
    assert ids[-2:] == ["S17", "S18"], ids
    by = {c.id: c for c in sc.CHECKS}
    assert by["S17"].title == "LM Studio's owner" and by["S18"].title == "Model keeper"
    assert by["S17"].blocking is False and by["S18"].blocking is False
    assert by["S17"].needs == ("S0",) and by["S18"].needs == ("S0",)


def t_k23_s17_over_each_owner_case():
    cases = [
        (None, "n/a", "not read"),
        (own_fact(), "n/a", "IgorLM starts and stops LM Studio here"),
        (own_fact(table=True, keeper="on"), "ok", "IgorLM starts and stops LM Studio here"),
        (owner_fact(role=lo.VIEW_ONLY, owner=lo.OWNER_IGORLM, table=False, owner_state=None),
         "n/a", "only calls"),
        (owner_fact(), "ok", "lmstudio.service", "active", "never starts or stops"),
        (owner_fact(detected=SYSTEM_UNIT), "ok", "lmstudio.service", "runs in it"),
        (owner_fact(owner_state="activating"), "warn", "activating", "no lms"),
        (owner_fact(owner_state="inactive"), "warn", "inactive", "does not start"),
        (owner_fact(owner_state="failed"), "warn", "failed"),
        (owner_fact(owner_state=None), "unknown", "lmstudio.service", "not known"),
        (owner_fact(owner="user:llm.service"), "ok", "the user unit llm.service"),
        (owner_fact(owner=lo.OWNER_EXTERNAL, owner_state=None), "ok", "another program"),
        (owner_fact(owner=lo.OWNER_EXTERNAL, owner_state=None, detected="system:x.service"),
         "ok", "x.service"),
        (owner_fact(owner="system:x.service", configured_owner=lo.OWNER_IGORLM,
                    detected="system:x.service", owner_state="active"),
         "warn", "x.service", 'owner = "system:x.service"', "no owner is configured"),
        (owner_fact(detected="system:other.service"), "warn", "lmstudio.service",
         "other.service"),
        (owner_fact(owner=lo.OWNER_EXTERNAL, owner_state=None,
                    problems=("[lmstudio] owner must be ...",)), "warn", "invalid",
         "owner must be"),
        (owner_fact(role=lo.VIEW_ONLY), "ok", "lmstudio.service", "view-only"),
        (owner_fact(role=lo.VIEW_ONLY, owner=lo.OWNER_IGORLM, table=False, owner_state=None,
                    detected="user:llm.service"), "n/a", "only calls", "runs in user:llm.service"),
    ]
    for owner, status, *texts in cases:
        got = expect(facts_with(owner=owner), "S17", status, *texts)
        assert got["blocking"] is False, got
        if status in ("ok", "n/a"):
            assert got["fix"] is None, (owner, got)
        if status == "warn":
            assert got["fix"]["kind"] == "guide" and "shared-lmstudio.md" in got["fix"]["text"]


# ---- T-K23: S18 "Model keeper" -------------------------------------------------------------
def t_k23_s18_over_each_keeper_case():
    healthy = tick(kp.HEALTHY, "chat-model is loaded (context 172032, parallel 1)", "ok")
    cases = [
        (None, "n/a", "not read"),
        (own_fact(), "n/a", "The keeper is off", "opt in", "when a call needs it"),
        (owner_fact(keeper="off"), "n/a", 'keeper = "off"'),
        (owner_fact(role=lo.VIEW_ONLY), "n/a", "view-only"),
        (owner_fact(owner=lo.OWNER_EXTERNAL, problems=("[lmstudio] bad",)), "n/a", "invalid"),
        (owner_fact(), "unknown", "no keeper runs"),
        (owner_fact(state=healthy), "ok", "Healthy", "chat-model is loaded"),
        (own_fact(table=True, keeper="on", state=healthy), "ok", "Healthy"),
        (owner_fact(state=dict(healthy, tick=NOW - 3600)), "warn", "has not checked since",
         "daemon"),
        (owner_fact(conflicting_units=[TIMER], conflicting=TIMER,
                    state=tick(kp.STAND_DOWN, "lmstudio-health.timer is active", "conflicting",
                               would="healthy")),
         "warn", "lmstudio-health.timer is active", "stands down", "would: healthy"),
        (owner_fact(conflicting_units=[TIMER], conflicting=TIMER), "warn",
         "lmstudio-health.timer is active"),
        (owner_fact(state=tick(kp.STAND_DOWN, "LM Studio is held by the user (gaming) until "
                                              "21:30", "held")),
         "ok", "Standing down", "held by the user"),
        (owner_fact(state=tick(kp.STAND_DOWN, kp.FREED_TEXT, "freed", would="load")),
         "ok", "Free until needed", "would: load"),
        (owner_fact(state=tick(kp.STAND_DOWN, "LM Studio is not answering (owner system:"
                                              "lmstudio.service); the keeper never starts it",
                               "api-down")),
         "warn", "not answering"),
        (owner_fact(state=tick(kp.STAND_DOWN, "the GPU is busy: 6000 MiB", "gpu-busy",
                               streak=kp.STREAK_WARN)),
         "warn", "GPU is busy", f"{kp.STREAK_WARN} or more ticks in a row"),
        (owner_fact(state=tick(kp.LOAD, "loaded chat-model (context 172032, parallel 1)",
                               "load")), "ok", "Loaded the chat model: loaded chat-model"),
        (owner_fact(state=tick(kp.RELOAD, "reloaded chat-model (context 172032, parallel 1)",
                               "reload")), "ok", "Reloaded the chat model: reloaded"),
        (owner_fact(state=tick(kp.BACKOFF, "the last load failed; next try after 10:15",
                               "backoff")), "warn", "last load failed"),
        (owner_fact(state=tick(kp.FAULT, "3 loads in the last hour (cap 3)", "cap")), "warn",
         "cap 3"),
        (owner_fact(state=tick(kp.OFF, "no chat model is configured for autoload",
                               "no-target")), "n/a", "no chat model is configured"),
    ]
    for owner, status, *texts in cases:
        got = expect(facts_with(owner=owner), "S18", status, *texts)
        assert got["blocking"] is False, got
        if status in ("ok", "n/a", "unknown"):
            assert got["fix"] is None, (owner, got)
        if status == "warn":
            assert got["fix"]["kind"] == "guide" and "igorlmctl lmstudio keeper" in \
                got["fix"]["text"], got


def t_k23_s18_text_does_not_change_while_the_keeper_stays_healthy():
    """The checklist's fingerprint marks a change in what it says: a healthy keeper ticking
    every minute must not make S18's detail (so the fingerprint) change on every read."""
    a = judged(facts_with(owner=owner_fact(state=tick(kp.HEALTHY, "x is loaded", "ok", age=5))),
               "S18")
    b = judged(facts_with(owner=owner_fact(state=tick(kp.HEALTHY, "x is loaded", "ok",
                                                      age=95))), "S18")
    assert a["detail"] == b["detail"], (a, b)


def t_k23_an_own_host_keeps_its_count_and_readiness():
    """The new rows are n/a on an own host without a table: "N of M checks ok", readiness and
    the exit code are what they were without S17 and S18."""
    for owner in (None, own_fact()):
        result = sc.evaluate(facts_with(owner=owner), "Linux")
        by = {c["id"]: c for c in result["checks"]}
        assert by["S17"]["status"] == by["S18"]["status"] == "n/a", (by["S17"], by["S18"])
        assert result["summary"]["text"] == "16 of 18 checks ok", result["summary"]
        assert result["ready"] is True and sc.exit_code(result) == 0, sc.render_text(result)
    brief = sc.render_text(sc.evaluate(facts_with(owner=own_fact()), "Linux"), brief=True)
    assert "S17" not in brief and "S18" not in brief, brief


def t_k23_a_shared_host_shows_both_rows_and_stays_ready():
    healthy = tick(kp.HEALTHY, "chat-model is loaded (context 172032, parallel 1)", "ok")
    result = sc.evaluate(facts_with(owner=owner_fact(state=healthy),
                                    server=server(True, jit=False, listen=LISTEN_SHIM),
                                    interfaces=INTERFACES), "Linux")
    by = {c["id"]: c for c in result["checks"]}
    assert [by[i]["status"] for i in ("S8", "S10", "S17", "S18")] == ["ok"] * 4, by
    assert result["ready"] is True and result["summary"]["text"] == "20 of 20 checks ok", \
        result["summary"]
    text = sc.render_text(result)
    assert "S17  LM Studio's owner" in text and "S18  Model keeper" in text, text


def t_k23_setup_fact_is_plain_data():
    fact = owner_fact(detected=SYSTEM_UNIT, conflicting_units=[TIMER], conflicting=TIMER,
                      state=tick(kp.HEALTHY, "x", "ok"))
    assert fact == {
        "role": "shared", "owner": SYSTEM_UNIT, "configured_owner": SYSTEM_UNIT,
        "why": 'configured: [lmstudio] owner = "system:lmstudio.service"',
        "detected": SYSTEM_UNIT, "configured": True, "problems": [], "owner_state": "active",
        "conflicting_units": [TIMER], "conflicting_active": TIMER,
        "keeper": {"eligible": True, "why": "auto: a shared host", "verdict": "healthy",
                   "rule": "ok", "detail": "x", "would": "", "tick": NOW - 30.0, "streak": 0,
                   "until": None, "started": 0.0, "unit": "", "since": NOW - 30.0,
                   "keeper_pid": 0, "keeper_started": 0.0, "first_by": 0.0, "alive": None,
                   "error": ""},
        "now": NOW}, fact


# ---- bug_cli_help_keeper_tick_lows: S18 during and after a keeper load, gpu-busy text -------
IDENT = "chat-model"


def _loading(rule=kp.LOAD, age=6.0):
    """The keeper's state file while its load runs (keeper.loading's record), `age` s old."""
    word = "reloading" if rule == kp.RELOAD else "loading"
    return dict(kp.fresh_state(), verdict=kp.LOADING, rule=rule,
                detail=f"{word} {IDENT} (context 172032, parallel 1)", tick=NOW - age,
                started=NOW - age, since=NOW - age)


def rt_b3_s18_during_a_load_says_loading_now_and_stays_still():
    """FR-7: ok "Loading the chat model now: ... since HH:MM:SS"; no age, so two reads 60 s
    apart give the same detail (and fingerprint)."""
    import time
    since = time.strftime("%H:%M:%S", time.localtime(NOW - 6.0))
    got = expect(facts_with(owner=owner_fact(state=_loading())), "S18", "ok",
                 f"Loading the chat model now: loading {IDENT} (context 172032, parallel 1) "
                 f"since {since}")
    assert got["fix"] is None, got
    later = judged(facts_with(owner=owner_fact(state=_loading(), now=NOW + 60)), "S18")
    assert later["detail"] == got["detail"] and later["status"] == "ok", (later, got)
    expect(facts_with(owner=owner_fact(state=_loading(kp.RELOAD))), "S18", "ok",
           "Reloading the chat model now: reloading")                      # EC-9


def rt_b3_s18_after_a_load_says_loaded_or_that_it_failed():
    """FR-7: a finished LOAD/RELOAD reads Loaded/Reloaded; a finished attempt that failed
    (until > 0) is a WARN "The last load failed"."""
    failed = dict(tick(kp.LOAD, "load of chat-model failed: out of memory; next try after "
                                "10:15", "load"), until=NOW + 60)
    got = expect(facts_with(owner=owner_fact(state=failed)), "S18", "warn",
                 "The last load failed: load of chat-model failed: out of memory")
    assert got["fix"]["kind"] == "guide", got
    refailed = dict(tick(kp.RELOAD, "reload of chat-model failed: x; next try after 10:15",
                         "reload"), until=NOW + 60)
    expect(facts_with(owner=owner_fact(state=refailed)), "S18", "warn",
           "The last reload failed: reload of chat-model failed")
    expect(facts_with(owner=owner_fact(state=tick(kp.LOAD, "loaded chat-model (context 172032, "
                                                           "parallel 1)", "load"))),
           "S18", "ok", "Loaded the chat model: loaded chat-model")


def rt_k1_gpu_busy_stand_down_text_does_not_carry_the_live_mib():
    """FR-8: S18's gpu-busy detail is a fixed text (no MiB figure), so the checklist's
    fingerprint does not churn; doctor/Home/CLI (status_lines) keep the live figure."""
    def busy(mib):
        return tick(kp.STAND_DOWN, f"the GPU is busy: {mib} MiB in use by something that is not "
                                   f"LM Studio (over {kp.GPU_BUSY_MIB}) and {IDENT} is not "
                                   "loaded", "gpu-busy", would="load")
    a, b = owner_fact(state=busy(1500)), owner_fact(state=busy(1720))
    assert a["keeper"]["detail"] == b["keeper"]["detail"] == kp.GPU_BUSY_SETUP, (a, b)
    assert kp.GPU_BUSY_SETUP == ("the GPU is busy (something that is not LM Studio holds over "
                                 f"{kp.GPU_BUSY_MIB} MiB) and the chat model is not loaded")
    fa, fb = facts_with(owner=a), facts_with(owner=b)
    got = expect(fa, "S18", "warn", f"Standing down: {kp.GPU_BUSY_SETUP}", "would: load")
    assert "1500" not in got["detail"], got
    assert sc.evaluate(fa, "Linux")["fingerprint"] == sc.evaluate(fb, "Linux")["fingerprint"]
    lines = [kp.status_lines(busy(m), role="shared", owner=SYSTEM_UNIT, eligible=True, why="",
                             now=NOW, load="")[0] for m in (1500, 1720)]
    assert "1500 MiB" in lines[0] and "1720 MiB" in lines[1], lines


def rt_b3_s18_during_a_load_ignores_the_stand_down_streak_before_it():
    """Gate H1: loading() keeps the streak of the stand-downs before the load (FR-5); S18 must
    still say ok "Loading the chat model now", as status_lines does, not the streak WARN."""
    streaky = dict(_loading(), streak=kp.STREAK_WARN + 2)
    got = expect(facts_with(owner=owner_fact(state=streaky)), "S18", "ok",
                 "Loading the chat model now: loading")
    assert "stood down" not in got["detail"], got


def rt_b3_s18_a_load_that_never_finished_says_so():
    """EC-7k (gate L1): a loading record older than STALE_TICKS ticks reads as a load that has
    not finished, with the daemon question, in status_lines' words."""
    got = expect(facts_with(owner=owner_fact(state=_loading(age=200.0))), "S18", "warn",
                 "the load has not finished and the keeper has not checked since",
                 "is the IgorLM daemon running?")
    assert "it said loading" not in got["detail"], got


def t_setup_fact_tolerates_odd_started_and_until():
    """Gate L2: a hand-edited state file with non-numeric started/until degrades (0.0 / None)
    instead of raising, as read_state degrades for the keys it validates."""
    odd = dict(_loading(), started="soon", until="later")
    fact = owner_fact(state=odd)
    assert fact["keeper"]["started"] == 0.0 and fact["keeper"]["until"] is None, fact["keeper"]
    judged(facts_with(owner=fact), "S18")
    lines = kp.status_lines(odd, role="shared", owner=SYSTEM_UNIT, eligible=True, why="",
                            now=NOW, load="")
    assert lines[0].startswith("keeper     : loading chat-model"), lines


# ---- bug_keeper_tick_not_recorded: S18 says what was verified, not what is inferred --------
def rt_08_s18_says_whether_a_keeper_runs():
    """RT-08: an eligible keeper with no start record is UNKNOWN "no keeper runs", never "the
    daemon's keeper checks every 60 s"; a live start record (this process) names the first
    check; a recorded failure warns; the conflicting WARN names when the record agreed."""
    got = expect(facts_with(owner=owner_fact()), "S18", "unknown", "no keeper runs",
                 "igorlmctl restart")
    assert "checks every" not in got["detail"], got
    started = time.time()
    live = kp.started(kp.fresh_state(), os.getpid(), started, started + 60)
    alive = kp.keeper_alive(live)
    assert alive is True, alive
    got = expect(facts_with(owner=owner_fact(state=live, alive=alive)), "S18", "unknown",
                 f"first check by {kp.hhmmss(started + 60)}")
    assert "no keeper runs" not in got["detail"] and "checks every" not in got["detail"], got
    gone = dict(live, keeper_pid=os.getpid(), keeper_started=started)
    expect(facts_with(owner=owner_fact(state=gone, alive=False)), "S18", "unknown",
           "no keeper runs")
    bad = kp.failed(live, "RuntimeError: x", NOW)
    expect(facts_with(owner=owner_fact(state=bad, alive=True)), "S18", "warn",
           "last check failed", "RuntimeError: x")
    expect(facts_with(owner=owner_fact(state=bad, alive=False)), "S18", "unknown",
           "no keeper runs")                    # a keeper that failed, then went: restart it
    sd = dict(tick(kp.STAND_DOWN, f"{TIMER} is active", "conflicting", would="healthy"),
              unit=TIMER)
    expect(facts_with(owner=owner_fact(conflicting_units=[TIMER], conflicting=TIMER, state=sd)),
           "S18", "warn", "lmstudio-health.timer is active",
           f"(recorded at {sc.lmstudio_jobs.hhmm(NOW - 30)})")
    other = dict(sd, unit="system:other.timer")
    got = judged(facts_with(owner=owner_fact(conflicting_units=[TIMER], conflicting=TIMER,
                                             state=other)), "S18")
    assert "recorded at" not in got["detail"], "only when the record agrees"


# ---- T-K45 (feature_shared_lmstudio_keeper Phase 8, FR-K33): S18 with the keeper lease -------
LEASE_CFG = lo.LeaseConfig(ack_file="/run/test-keeper-ack.json", partners=(TIMER,))
CLAIM = "9f2c4e7a1b3d5f60"


def lease_doc(state="keeping", in_charge=True, reason="keeper healthy", **kw):
    return {"schema": 1, "kind": "igorlm-keeper-lease", "claim": CLAIM, "seq": 3,
            "written_at": NOW - 20, "expires_at": NOW + 226, "in_charge": in_charge,
            "state": state, "reason": reason, "models": [], "claimed_at": None, "unit": "", **kw}


def ack(age=40.0, **kw):
    return {"schema": 1, "kind": "igorlm-keeper-lease-ack", "written_at": NOW - age,
            "claim": CLAIM, "seq": 3, "deferring": True, "lease_status": "FRESH", "reason": "",
            "unit": "lmstudio-health.timer", **kw}


def lease_fact(doc, the_ack, error="", now=NOW):
    return kl.view_fact(kl.lease_view((doc, "no lease file"), the_ack, LEASE_CFG, now, error),
                        LEASE_CFG)


def t_k45_s18_with_the_keeper_lease():
    """T-K45: a partner deferring gives OK; waiting under ack_ttl_s gives OK "waiting"; a
    claim timed out, a stale ack or one not deferring gives WARN with the reason; a lease
    write error gives WARN. The details carry no age, so the fingerprint stays still."""
    healthy = tick(kp.HEALTHY, "chat-model is loaded (context 172032, parallel 1)", "ok")
    waiting_state = tick(kp.STAND_DOWN, f"{TIMER} is active and has not acknowledged the keeper "
                                        "lease", "conflicting", would="healthy")
    claiming = lease_doc(state="claiming", unit=TIMER, claimed_at=NOW - 30)
    partner = {"conflicting_units": [TIMER]}
    cases = [
        (owner_fact(state=healthy, lease=lease_fact(lease_doc(), ack()), **partner),
         "ok", "Healthy", f"partner {TIMER} deferring"),
        (owner_fact(state=waiting_state, conflicting=TIMER,
                    lease=lease_fact(claiming, None), **partner),
         "ok", f"Waiting for {TIMER} to acknowledge the keeper lease"),
        (owner_fact(state=waiting_state, conflicting=TIMER,
                    lease=lease_fact(claiming, ack(claim="0" * 16)), **partner),
         "ok", "Waiting for"),
        (owner_fact(state=waiting_state, conflicting=TIMER,
                    lease=lease_fact(lease_doc(state="released", in_charge=False,
                                               reason=f"{TIMER} has not acknowledged the keeper "
                                                      "lease within 300 s; the next claim at "
                                                      "10:15"), None), **partner),
         "warn", "released", "within 300 s"),
        (owner_fact(state=waiting_state, conflicting=TIMER,
                    lease=lease_fact(claiming, ack(deferring=False,
                                                   reason="lease stale since 10:00")),
                    **partner),
         "warn", "says it is not deferring: lease stale since 10:00"),
        (owner_fact(state=waiting_state, conflicting=TIMER,
                    lease=lease_fact(claiming, ack(age=400.0)), **partner),
         "warn", "older than 300 s"),
        (owner_fact(state=healthy, lease=lease_fact(lease_doc(), ack(),
                                                    error="[Errno 13] Permission denied"),
                    **partner),
         "warn", "not written", "Permission denied"),
    ]
    for owner, status, *texts in cases:
        got = expect(facts_with(owner=owner), "S18", status, *texts)
        assert got["blocking"] is False, got
    # the partner idle, no ack: judged by the last tick alone, no lease problem invented
    expect(facts_with(owner=owner_fact(state=healthy, lease=lease_fact(lease_doc(), None),
                                       **partner)), "S18", "ok", "Healthy")
    a = judged(facts_with(owner=owner_fact(state=waiting_state, conflicting=TIMER,
                                           lease=lease_fact(claiming, None), **partner)), "S18")
    later = lease_fact(dict(claiming, written_at=NOW + 40), None, now=NOW + 60)
    b = judged(facts_with(owner=owner_fact(state=waiting_state, conflicting=TIMER, now=NOW + 60,
                                           lease=later, **partner)), "S18")
    assert a["detail"] == b["detail"], (a, b)
    plain = owner_fact(state=healthy)
    assert "lease" not in plain, "without [lmstudio.lease] the fact is unchanged (RT-K7)"


TESTS = [t_k29_bind_scope_classifies_each_address,
         t_k29_read_interfaces_over_a_fixture_tree,
         t_k29_read_interfaces_off_linux_and_with_unreadable_tables,
         t_k29_the_real_interfaces_classify_this_machines_addresses,
         t_k29_s8_is_ok_for_a_loopback_and_bridge_listener,
         t_k30_s10_warns_about_jit_on_a_shared_lm_studio,
         t_k30_s10_is_unchanged_on_an_own_host,
         t_k23_s17_and_s18_are_registered_and_never_block,
         t_k23_s17_over_each_owner_case,
         t_k23_s18_over_each_keeper_case,
         t_k23_s18_text_does_not_change_while_the_keeper_stays_healthy,
         t_k23_an_own_host_keeps_its_count_and_readiness,
         t_k23_a_shared_host_shows_both_rows_and_stays_ready,
         t_k23_setup_fact_is_plain_data,
         rt_b3_s18_during_a_load_says_loading_now_and_stays_still,
         rt_b3_s18_after_a_load_says_loaded_or_that_it_failed,
         rt_k1_gpu_busy_stand_down_text_does_not_carry_the_live_mib,
         rt_b3_s18_during_a_load_ignores_the_stand_down_streak_before_it,
         rt_b3_s18_a_load_that_never_finished_says_so,
         t_setup_fact_tolerates_odd_started_and_until,
         rt_08_s18_says_whether_a_keeper_runs,
         t_k45_s18_with_the_keeper_lease]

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
