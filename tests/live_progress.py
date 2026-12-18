#!/usr/bin/env python3
"""IT-C1 (manual, live HTTP; not in run-tests.sh): do the heartbeats reach an HTTP client
over the daemon's own transport? (feature_igorlm_share_boost Phase C, C.3.)

It starts a THROWAWAY server in a subprocess, on an ephemeral loopback port, with the
daemon's exact transport settings (`run("streamable-http", stateless_http=True)`), and the
TM-C1 test-only slow tool registered through server._tool() with a 1 s interval. Nothing
live is touched: not the daemon on 1236, not the balancer, not LM Studio, not the user's
state (HOME and IGORLM_BACKENDS point at a temp dir). Three clients call it:

  1. a raw HTTP JSON-RPC client speaking the handshake-era protocol Claude Code 2.1.247
     sends (protocolVersion 2025-11-25, `_meta.progressToken` on tools/call, Accept:
     application/json, text/event-stream). It records when each SSE event ARRIVES, so the
     check is that progress notifications come while the call is still running, before
     its result, which is what resets Claude Code's 300 s idle clock;
  2. the same call without a progress token: no progress event, the same result;
  3. the SDK's own streamable-HTTP Client with a progress callback.

Run: .venv/bin/python tests/live_progress.py [seconds]      (default 3.5 s per call)
Exit 0 when every check passes; the printed record is what goes into the plan.
"""
import asyncio
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROTOCOL = "2025-11-25"          # the newest handshake-era version in Claude Code 2.1.247
CONFIG = ('[engine.local]\nurl = "http://127.0.0.1:9"\nmodel = "unused"\n'
          "context_budget = 8192\n")


def serve(port):
    """The throwaway server (run in the subprocess)."""
    sys.path.insert(0, ROOT)
    from igorlm import server
    from mcp.server.mcpserver import MCPServer

    def slow_tool(seconds: float) -> str:
        """TM-C1: a test-only slow tool."""
        time.sleep(seconds)
        return f"slept {seconds}s"

    srv = MCPServer(name="live-progress")
    server._tool(srv, interval=1.0)(slow_tool)
    srv.run("streamable-http", host="127.0.0.1", port=port, stateless_http=True)


def _free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    assert port not in (1234, 1235, 1236), port
    return port


def _post(url, body, t0):
    """[(seconds since t0, message)] of one JSON-RPC POST, SSE events as they arrive."""
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={
        "Content-Type": "application/json", "Accept": "application/json, text/event-stream",
        "MCP-Protocol-Version": PROTOCOL})
    out = []
    with urllib.request.urlopen(req, timeout=60) as r:
        if "text/event-stream" not in r.headers.get("Content-Type", ""):
            raw = r.read()
            return [(time.monotonic() - t0, json.loads(raw))] if raw.strip() else []
        for line in r:
            text = line.decode("utf-8", "replace").strip()
            if text.startswith("data:"):
                out.append((time.monotonic() - t0, json.loads(text[5:].strip())))
    return out


def raw_call(url, seconds, token):
    """Initialize, then one tools/call (with `token` as its progressToken, or none)."""
    t0 = time.monotonic()
    _post(url, {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {
        "protocolVersion": PROTOCOL, "capabilities": {},
        "clientInfo": {"name": "live-progress", "version": "0"}}}, t0)
    _post(url, {"jsonrpc": "2.0", "method": "notifications/initialized"}, t0)
    params = {"name": "slow_tool", "arguments": {"seconds": seconds}}
    if token is not None:
        params["_meta"] = {"progressToken": token}
    t0 = time.monotonic()
    return _post(url, {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": params}, t0)


def _split(events):
    progress = [(t, m["params"]) for t, m in events
                if m.get("method") == "notifications/progress"]
    results = [(t, m["result"]) for t, m in events if "result" in m]
    return progress, results


def check_raw(url, seconds):
    progress, results = _split(raw_call(url, seconds, "tok-1"))
    assert results, "no result"
    t_result, result = results[-1]
    text = result["content"][0]["text"]
    print(f"  raw {PROTOCOL}, token tok-1: {len(progress)} progress events at "
          f"{[round(t, 1) for t, _ in progress]} s, result at {t_result:.1f} s: {text!r}")
    for _, p in progress:
        print(f"    {json.dumps(p)}")
    assert len(progress) >= 2 and all(p["progressToken"] == "tok-1" for _, p in progress)
    assert all(t < t_result for t, _ in progress), "progress must arrive before the result"
    return text


def check_raw_no_token(url, seconds, want):
    progress, results = _split(raw_call(url, seconds, None))
    text = results[-1][1]["content"][0]["text"]
    print(f"  raw {PROTOCOL}, no token: {len(progress)} progress events, result {text!r}")
    assert not progress and text == want


def check_sdk(url, seconds):
    from mcp.client import Client
    got = []

    async def on_progress(progress, total, message):
        got.append((progress, message))

    async def main():
        async with Client(url) as c:
            return await c.call_tool("slow_tool", {"seconds": seconds},
                                     progress_callback=on_progress)
    res = asyncio.run(main())
    print(f"  SDK Client: {len(got)} progress callbacks {got}, result {res.content[0].text!r}")
    assert len(got) >= 2 and not res.is_error


def main():
    seconds = float(sys.argv[1]) if len(sys.argv) > 1 else 3.5
    port = _free_port()
    with tempfile.TemporaryDirectory() as home:
        config = os.path.join(home, "backends.toml")
        with open(config, "w") as f:
            f.write(CONFIG)
        env = dict(os.environ, HOME=home, IGORLM_BACKENDS=config, IGORLM_AUTORESOLVE="0")
        log = open(os.path.join(home, "server.log"), "w+")     # a file: a pipe could fill
        proc = subprocess.Popen([sys.executable, os.path.abspath(__file__), "--serve",
                                 str(port)], env=env, stdout=log, stderr=log)
        try:
            _wait_listening(port, proc, log)
            url = f"http://127.0.0.1:{port}/mcp"
            print(f"IT-C1 live progress check, {time.strftime('%Y-%m-%d %H:%M:%S')}, "
                  f"throwaway server {url} (stateless streamable HTTP), {seconds} s calls, "
                  f"1 s heartbeat")
            text = check_raw(url, seconds)
            check_raw_no_token(url, seconds, text)
            check_sdk(url, seconds)
            print("IT-C1: PASS")
        finally:
            proc.terminate()
            proc.wait(10)
            log.close()


def _wait_listening(port, proc, log, timeout=30):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            log.seek(0)
            raise SystemExit(f"server exited: {log.read()[-2000:]}")
        with socket.socket() as s:
            if s.connect_ex(("127.0.0.1", port)) == 0:
                return
        time.sleep(0.2)
    raise SystemExit("server did not listen")


if __name__ == "__main__":
    if sys.argv[1:2] == ["--serve"]:
        serve(int(sys.argv[2]))
    else:
        main()
