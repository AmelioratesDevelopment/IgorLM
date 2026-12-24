#!/usr/bin/env python3
"""igorlm/selfcheck.py: one real question through an IgorLM's MCP endpoint, the installer's
proof that what it installed answers.

judge() is pure and is asked directly. check() and the command are run against a real MCP
server over HTTP: a stand-in started here on a free loopback port (the mcp package's own
MCPServer, served as the daemon serves its own, with a `digest` tool that reads the file it
is given), never the daemon on :1236 and
never a model. The stand-in answers right, wrong, with IgorLM's error line, or has no digest
tool at all; a closed port is the daemon that is not there.

Both systems. Needs the mcp package (the venv's Python): SKIP without it.

Run: python tests/test_selfcheck.py (from the repo root)
"""
import contextlib
import json
import os
import socket
import subprocess
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(1, os.path.join(ROOT, "tests"))
import bench_fixture as fx  # noqa: E402
from igorlm import selfcheck  # noqa: E402
from igorlm.hostos import ports as hostports  # noqa: E402

STUB = r'''
import re, sys
import uvicorn
from mcp.server.mcpserver import MCPServer
port, mode = int(sys.argv[1]), sys.argv[2]
server = MCPServer(name="stand-in")
if mode != "no-tool":
    @server.tool()
    def digest(paths: list[str], question: str) -> str:
        with open(paths[0], encoding="utf-8") as f:
            text = f.read()
        if mode == "error":
            return "IGORLM ERROR: no engine answered - do the work yourself instead"
        if mode == "wrong":
            return "The word is OSPREY-7."
        return "The word is " + re.search(r"word is (\S+)\.", text).group(1)
@server.tool()
def other(text: str) -> str:
    return text
# The same app and settings the daemon serves (igorlm/server.py).
uvicorn.run(server.streamable_http_app(stateless_http=True, host="127.0.0.1"),
            host="127.0.0.1", port=port, log_level="error")
'''


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _need_mcp():
    try:
        import mcp.server.mcpserver  # noqa: F401
        import uvicorn  # noqa: F401
    except ImportError as e:
        raise fx.Skip(f"mcp and uvicorn are not in this Python: {e}") from None


@contextlib.contextmanager
def _server(mode):
    """A stand-in MCP server in `mode`; yields its URL."""
    _need_mcp()
    port = _free_port()
    with tempfile.TemporaryDirectory() as tmp:
        script = os.path.join(tmp, "stub.py")
        with open(script, "w", encoding="utf-8") as f:
            f.write(STUB)
        proc = subprocess.Popen([sys.executable, script, str(port), mode],
                                stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                stderr=subprocess.DEVNULL)
        try:
            deadline = time.monotonic() + 60
            while not hostports.port_open(port):
                assert proc.poll() is None, "the stand-in server ended at once"
                assert time.monotonic() < deadline, "the stand-in server never listened"
                time.sleep(0.1)
            yield f"http://127.0.0.1:{port}/mcp"
        finally:
            proc.kill()
            proc.wait(timeout=30)


def t1_judge_says_what_the_answer_shows():
    tools = ["digest", "search"]
    assert selfcheck.judge(tools, f"It is {selfcheck.WORD}.") == (True, "digest named the check word")
    ok, why = selfcheck.judge(["search"], None)
    assert not ok and "no digest tool" in why and "1 tools" in why, why
    ok, why = selfcheck.judge(tools, None)
    assert not ok and "not asked" in why, why
    ok, why = selfcheck.judge(tools, "some lines\nIGORLM ERROR: no engine answered\nmore")
    assert not ok and why == "IGORLM ERROR: no engine answered", why
    ok, why = selfcheck.judge(tools, "The word is OSPREY-7.")
    assert not ok and "not with the check word" in why and "OSPREY-7" in why, why
    # An error line wins over the word: an answer that quotes the file and then fails is a failure.
    assert not selfcheck.judge(tools, f"{selfcheck.WORD}\nIGORLM ERROR: truncated")[0]


def t2_a_right_answer_through_a_real_mcp_endpoint_is_ok():
    with _server("right") as url:
        result = selfcheck.check(url, 60)
    assert result["ok"] is True and result["tools"] == 2, result
    assert result["detail"] == "digest named the check word" and result["seconds"] >= 0, result


def t3_a_wrong_answer_an_error_line_and_a_missing_tool_are_each_named():
    for mode, said in (("wrong", "OSPREY-7"), ("error", "IGORLM ERROR: no engine answered"),
                       ("no-tool", "no digest tool")):
        with _server(mode) as url:
            result = selfcheck.check(url, 60)
        assert result["ok"] is False and said in result["detail"], (mode, result)


def t4_no_daemon_is_a_plain_no_in_a_few_seconds_and_leaves_no_file():
    """Without the mcp package the check says so (the installer runs it on the venv's Python,
    which has it): here that is a SKIP, the case is about a daemon that is not there."""
    _need_mcp()
    before = {n for n in os.listdir(tempfile.gettempdir()) if n.startswith("igorlm-selfcheck-")}
    start = time.monotonic()
    result = selfcheck.check(f"http://127.0.0.1:{_free_port()}/mcp", 60)
    took = time.monotonic() - start
    assert result["ok"] is False and result["tools"] == 0, result
    assert "no MCP answer from http://127.0.0.1:" in result["detail"], result
    assert took < 30, took
    after = {n for n in os.listdir(tempfile.gettempdir()) if n.startswith("igorlm-selfcheck-")}
    assert after <= before, after - before


def t5_the_command_prints_one_json_line_and_its_exit_code_is_the_answer():
    _need_mcp()

    def run(url):
        r = subprocess.run([sys.executable, "-m", "igorlm.selfcheck", "--url", url,
                            "--timeout", "60"], cwd=ROOT, capture_output=True, text=True,
                           encoding="utf-8", stdin=subprocess.DEVNULL, timeout=180)
        lines = r.stdout.strip().splitlines()
        assert len(lines) == 1, (r.stdout, r.stderr[-400:])
        return r.returncode, json.loads(lines[0])
    with _server("right") as url:
        rc, said = run(url)
    assert rc == 0 and said["ok"] is True and set(said) == {"ok", "tools", "seconds", "detail"}, said
    rc, said = run(f"http://127.0.0.1:{_free_port()}/mcp")
    assert rc == 1 and said["ok"] is False, said


TESTS = [t1_judge_says_what_the_answer_shows,
         t2_a_right_answer_through_a_real_mcp_endpoint_is_ok,
         t3_a_wrong_answer_an_error_line_and_a_missing_tool_are_each_named,
         t4_no_daemon_is_a_plain_no_in_a_few_seconds_and_leaves_no_file,
         t5_the_command_prints_one_json_line_and_its_exit_code_is_the_answer]

if __name__ == "__main__":
    fx.run(TESTS)
