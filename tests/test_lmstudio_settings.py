#!/usr/bin/env python3
"""Tests for igorlm/lmstudio_settings.py, the one reader of LM Studio's server settings
(plan feature_lmstudio_management, Phase 1 Task 1.5: T-29, EC-4; Phase 0 V-2's key).

What is verified and what is not:
  * Phase 0 V-2 (laptop, 2026-11-23) printed http-server-config.json with Just-in-Time Model
    Loading on: "justInTimeModelLoading": true. That one key is confirmed (CONFIRMED_KEYS), so
    S10 reads it (tests/fixtures/lmstudio_mgmt/server_facts.json). Its "networkInterface"
    was "127.0.0.1" with Serve on Local Network off; its value when on was not observed, so it
    is not read, and S8 stays on the listener.
  * "Serve on Local Network" moves LM Studio's listener from 127.0.0.1:1234 to 0.0.0.0:1234
    (laptop, 2026-11-18, `ss -ltn` before and after): that is a recorded fact, so the
    listening address answers S8 while the key is not confirmed.
  * settings.json's jitModelTTL.ttlSeconds (3600 on the laptop) was logged by a grep, one
    level below the top under a parent key the grep did not show: it is found at any depth.

  * The listening sockets are read through igorlm.hostos.net (the kernel's tables on Linux,
    the IP Helper API on Windows); the Linux table's parser lives there too and is called
    from there. t29e reads the real table for a port this test listens on, on either system.

HERMETIC: temp LM Studio homes, /proc/net/tcp text written by the test (the kernel's format,
with the laptop's two addresses), and one loopback socket of the test's own. No test double,
no LM Studio. Stdlib only.

Run: python3 tests/test_lmstudio_settings.py (from the repo root)
"""
import json
import os
import socket
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIXTURES = os.path.join(ROOT, "tests", "fixtures")
sys.path.insert(0, ROOT)
from igorlm.hostos import net as hostnet  # noqa: E402
try:
    from igorlm import lmstudio_settings as ls  # noqa: E402
except ImportError as _exc:                    # the red phase: every test fails on its own
    print(f"lmstudio_settings not importable: {_exc}")
    ls = None

API = "http://127.0.0.1:1234"
HEADER = ("  sl  local_address rem_address   st tx_queue rx_queue tr tm->when retrnsmt   uid  "
          "timeout inode\n")
# The laptop's two listeners as /proc/net/tcp writes them: 127.0.0.1:1234 and 0.0.0.0:1234.
_TAIL = " 00000000:00000000 00:00000000 00000000  1000 0 "
LOOPBACK_LISTEN = "   0: 0100007F:04D2 00000000:0000 0A" + _TAIL + "1\n"
ANY_LISTEN = "   1: 00000000:04D2 00000000:0000 0A" + _TAIL + "2\n"
ESTABLISHED = "   2: 0100007F:04D2 0100007F:A1B2 01" + _TAIL + "3\n"
OTHER_PORT = "   3: 00000000:1F90 00000000:0000 0A" + _TAIL + "4\n"
TCP6_ANY = ("   0: 00000000000000000000000000000000:04D2 00000000000000000000000000000000:0000 0A "
            "00000000:00000000 00:00000000 00000000  1000 0 5\n")
TCP6_LOOP = ("   0: 00000000000000000000000001000000:04D2 00000000000000000000000000000000:0000 0A "
             "00000000:00000000 00:00000000 00000000  1000 0 6\n")


def _laptop():
    with open(os.path.join(FIXTURES, "lmstudio_mgmt", "app_facts.json")) as f:
        return json.load(f)


def _home(d, config=None, settings=None):
    home = os.path.join(d, "lmhome")
    os.makedirs(os.path.join(home, ".internal"))
    if config is not None:
        with open(os.path.join(home, ".internal", "http-server-config.json"), "w") as f:
            f.write(config if isinstance(config, str) else json.dumps(config))
    if settings is not None:
        with open(os.path.join(home, "settings.json"), "w") as f:
            json.dump(settings, f)
    return home


def t29a_the_listener_answers_local_network_with_the_laptops_addresses():
    """T-29 (FR-19), the recorded half: LISTEN rows on the API's port decide it."""
    laptop = _laptop()
    parse = hostnet.parse_listeners       # the Linux table's parser, in the host layer
    before = parse(HEADER + LOOPBACK_LISTEN + ESTABLISHED + OTHER_PORT, 1234)
    after = parse(HEADER + ANY_LISTEN + OTHER_PORT, 1234)
    assert before == [laptop["listen_before"]], before
    assert after == [laptop["listen_after"]], after
    assert parse(HEADER + TCP6_ANY, 1234) == ["[::]:1234"]
    assert parse(HEADER + TCP6_LOOP, 1234) == ["[::1]:1234"]
    assert parse("garbage\n  0: zz:zz 0 0A\n", 1234) == []
    with tempfile.TemporaryDirectory() as d:
        home = _home(d)
        on = ls.server_settings(home, API, listen=after)
        off = ls.server_settings(home, API, listen=before)
        assert on.local_network is True and on.source == ls.SOURCE_LISTENER, on
        assert off.local_network is False and off.listen == ("127.0.0.1:1234",), off
        down = ls.server_settings(home, API, listen=[])
        assert down.local_network is None and "not listening" in down.problem, down
        assert ls.server_settings(home, None, listen=None).local_network is None


def t29v2_the_confirmed_jit_key_reads_the_laptops_file():
    """Phase 0 V-2: "justInTimeModelLoading" is the JIT toggle (true on the laptop). It is the
    one confirmed key: S10 reads on and off from it, a non-bool is not trusted, and a healthy
    file leaves no problem (S8 comes from the listener)."""
    assert ls.CONFIRMED_KEYS == {"jit": ("justInTimeModelLoading",)}, ls.CONFIRMED_KEYS
    with open(os.path.join(FIXTURES, "lmstudio_mgmt", "server_facts.json")) as f:
        config = json.load(f)["http_server_config"]
    with tempfile.TemporaryDirectory() as d:
        home = _home(d, config=config)
        s = ls.server_settings(home, API, listen=["127.0.0.1:1234"])
        assert s.jit is True and s.local_network is False, s
        assert s.source == ls.SOURCE_LISTENER and s.problem is None, s
        for value, want in ((False, False), ("yes", None), (None, None), (1, None)):
            with open(os.path.join(home, ".internal", "http-server-config.json"), "w") as f:
                json.dump(dict(config, justInTimeModelLoading=value), f)
            got = ls.server_settings(home, API, listen=["127.0.0.1:1234"])
            assert got.jit is want, (value, got)
            assert (got.problem is None) == (want is not None), (value, got)
        with open(os.path.join(home, ".internal", "http-server-config.json"), "w") as f:
            json.dump({k: v for k, v in config.items() if k != "justInTimeModelLoading"}, f)
        gone = ls.server_settings(home, API, listen=["127.0.0.1:1234"])
        assert gone.jit is None and "jit" in gone.problem, gone


def t29b_the_config_file_is_read_only_through_confirmed_keys():
    """T-29 (FR-19), the file half: with no confirmed key the file is "not known" and its keys
    are named; with a key map (how Phase 0's answers are added) each value reads."""
    with tempfile.TemporaryDirectory() as d:
        home = _home(d, config={"networkInterface": "0.0.0.0", "jit": True})
        s = ls.server_settings(home, API, keys={}, listen=[])
        assert s.local_network is None and s.jit is None, s
        assert "not confirmed" in s.problem and "jit" in s.problem, s
        keys = {"local_network": ("a", "serveOnLan"), "jit": ("a", "jitOn")}
        for lan, jit in ((True, False), (False, True)):
            with open(os.path.join(home, ".internal", "http-server-config.json"), "w") as f:
                json.dump({"a": {"serveOnLan": lan, "jitOn": jit}}, f)
            got = ls.server_settings(home, API, keys=keys, listen=["127.0.0.1:1234"])
            assert (got.local_network, got.jit) == (lan, jit), got
            assert got.source == ls.SOURCE_CONFIG, got
        with open(os.path.join(home, ".internal", "http-server-config.json"), "w") as f:
            json.dump({"a": {"serveOnLan": "yes"}}, f)
        odd = ls.server_settings(home, API, keys=keys, listen=[])
        assert odd.local_network is None and odd.jit is None, "a non-bool value is not trusted"


def t29c_the_jit_ttl_is_read_from_settings_json_at_any_depth():
    """settings.json's jitModelTTL.ttlSeconds, nested as the laptop's grep showed it."""
    with tempfile.TemporaryDirectory() as d:
        home = _home(d, settings=_laptop()["settings_jit_excerpt"])
        assert ls.server_settings(home, API, listen=[]).jit_ttl_s == 3600
        with open(os.path.join(home, "settings.json"), "w") as f:
            json.dump({"jitModelTTL": {"ttlSeconds": "soon"}}, f)
        assert ls.server_settings(home, API, listen=[]).jit_ttl_s is None


def ec4_no_config_file_means_not_known_as_today():
    """EC-4: LM Studio never opened its server settings: both settings not known."""
    with tempfile.TemporaryDirectory() as d:
        home = _home(d)
        s = ls.server_settings(home, API, keys={"jit": ("j",)}, listen=[])
        assert s.local_network is None and s.jit is None and s.jit_ttl_s is None, s
        assert "http-server-config.json" in s.problem, s
        corrupt = ls.server_settings(_home(os.path.join(d, "b"), config="{nope"), API,
                                     keys={"jit": ("j",)}, listen=[])
        assert corrupt.jit is None and corrupt.problem, corrupt
        nohome = ls.server_settings(None, API, listen=[])
        assert nohome.local_network is None and nohome.problem, nohome
        assert set(s.as_facts()) >= {"local_network", "jit", "jit_ttl_s", "listen", "source",
                                     "problem"}


def t29e_the_real_listening_sockets_answer_on_this_system():
    """S8's recorded half against the real system table, on Linux and on Windows alike: a
    server listening on this machine's loopback address only reads "Serve on Local Network"
    off, with the address it listens on; nothing listening on the port reads not known."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    sock.listen(1)
    port = sock.getsockname()[1]
    api = f"http://127.0.0.1:{port}/v1"
    with tempfile.TemporaryDirectory() as d:
        home = _home(d)
        try:
            assert ls.read_listeners(port) == [f"127.0.0.1:{port}"], ls.read_listeners(port)
            up = ls.server_settings(home, api)
            assert up.local_network is False and up.source == ls.SOURCE_LISTENER, up
            assert up.listen == (f"127.0.0.1:{port}",), up
        finally:
            sock.close()
        down = ls.server_settings(home, api)
        assert down.local_network is None and down.listen == (), down
        assert f"not listening on port {port}" in down.problem, down


TESTS = [t29a_the_listener_answers_local_network_with_the_laptops_addresses,
         t29e_the_real_listening_sockets_answer_on_this_system,
         t29v2_the_confirmed_jit_key_reads_the_laptops_file,
         t29b_the_config_file_is_read_only_through_confirmed_keys,
         t29c_the_jit_ttl_is_read_from_settings_json_at_any_depth,
         ec4_no_config_file_means_not_known_as_today]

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
