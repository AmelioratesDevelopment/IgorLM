#!/usr/bin/env python3
"""python -m igorlm.selfcheck: one real question through an installed IgorLM, the way Claude
Code asks it.

An install that started its services has not shown that it works. This asks: it connects to
the daemon's MCP endpoint, lists the tools, and has `digest` read a small file written for the
purpose and name the word in it. A right answer took every part of the stack: the daemon, the
balancer, LM Studio, the chat model loaded and answering. The installer runs it (its third
layer, before Claude Code is pointed at IgorLM), and so can anyone:

    python -m igorlm.selfcheck [--url URL] [--timeout SECONDS]

It prints ONE line of JSON and exits 0 when the answer was right, 1 when it was not:

    {"ok": true, "tools": 11, "seconds": 2.4, "detail": "digest named the check word"}

`detail` says what went wrong in a few words otherwise (no connection, no digest tool, the
tool's own error, a wrong answer). It needs the `mcp` package, so it runs on the venv's
Python; the installer starts it there. Nothing is changed: the file it writes is its own, in
the temp directory, and is removed.
"""
import argparse
import json
import os
import sys
import tempfile
import time

URL = "http://127.0.0.1:1236/mcp"
TIMEOUT_S = 300.0               # the first question may wait for the model to load
WORD = "HERON-41"
TEXT = (f"IgorLM install check.\nThe install check word is {WORD}.\n"
        "Nothing else in this file matters.\n")
QUESTION = "What is the install check word in this file? Answer with the word only."
TOOL = "digest"
ERROR_MARK = "IGORLM ERROR"


def judge(tools, answer):
    """(ok, detail) for what the daemon said: the tool names it lists and digest's answer
    (None when the tool was not asked). Pure."""
    if TOOL not in tools:
        return False, f"the daemon lists no {TOOL} tool ({len(tools)} tools)"
    if answer is None:
        return False, f"{TOOL} was not asked"
    if ERROR_MARK in answer:
        line = next((ln.strip() for ln in answer.splitlines() if ERROR_MARK in ln), ERROR_MARK)
        return False, line[:300]
    if WORD not in answer:
        return False, f"{TOOL} answered, but not with the check word: {answer.strip()[:200]!r}"
    return True, f"{TOOL} named the check word"


def ask(url, timeout_s, path):
    """(tool names, digest's answer about `path`) from the daemon at `url`. Raises what the
    connection raises."""
    from datetime import timedelta

    import anyio
    from mcp.client.session import ClientSession
    try:                                        # the symbol was renamed across SDK versions
        from mcp.client.streamable_http import streamable_http_client as _shc
    except ImportError:
        from mcp.client.streamable_http import streamablehttp_client as _shc

    async def go():
        try:
            client = _shc(url, timeout=timedelta(seconds=30),
                          sse_read_timeout=timedelta(seconds=timeout_s))
        except TypeError:                       # older SDK signature
            client = _shc(url)
        async with client as streams:
            async with ClientSession(streams[0], streams[1]) as session:
                await session.initialize()
                tools = [t.name for t in (await session.list_tools()).tools]
                if TOOL not in tools:
                    return tools, None
                with anyio.fail_after(timeout_s):
                    res = await session.call_tool(TOOL, {"paths": [path], "question": QUESTION})
                return tools, "\n".join(c.text for c in res.content if getattr(c, "text", None))
    return anyio.run(go)


def check(url=URL, timeout_s=TIMEOUT_S):
    """The whole check; the dict main() prints."""
    start = time.monotonic()
    fd, path = tempfile.mkstemp(prefix="igorlm-selfcheck-", suffix=".txt")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
            f.write(TEXT)
        try:
            tools, answer = ask(url, timeout_s, path)
        except BaseException as e:              # a connection error arrives wrapped in a group
            if isinstance(e, KeyboardInterrupt):
                raise
            ok, detail, tools = False, _why(e, url, timeout_s), []
        else:
            ok, detail = judge(tools, answer)
    finally:
        try:
            os.unlink(path)
        except OSError:
            pass
    return {"ok": ok, "tools": len(tools), "seconds": round(time.monotonic() - start, 1),
            "detail": detail}


def _why(error, url, timeout_s):
    """A few words for an error from the connection or the call."""
    inner = error
    while getattr(inner, "exceptions", None):   # an exception group: its first cause
        inner = inner.exceptions[0]
    if isinstance(inner, TimeoutError):
        return f"no answer within {timeout_s:g} s"
    if isinstance(inner, ImportError):
        return f"the mcp package is not in this Python ({sys.executable}): {inner}"
    text = str(inner).strip() or type(inner).__name__
    return f"no MCP answer from {url}: {type(inner).__name__}: {text}"[:300]


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m igorlm.selfcheck", description=__doc__.split(
        "\n\n")[0])
    ap.add_argument("--url", default=URL, help=f"the daemon's MCP endpoint (default {URL})")
    ap.add_argument("--timeout", type=float, default=TIMEOUT_S,
                    help=f"seconds to wait for the answer (default {TIMEOUT_S:g})")
    args = ap.parse_args(argv)
    result = check(args.url, args.timeout)
    print(json.dumps(result), flush=True)
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
