"""heartbeat — keeps a slow MCP tool call alive with progress notifications
(feature_igorlm_share_boost Phase C, C.2; FR-22, NFR-7, D-12).

WHY THIS EXISTS. Claude Code drops an http MCP call that sends neither a response nor a
progress notification for 300 s (its idle timeout; a progress notification resets the clock),
so a digest that was queued, then prefilling a large input, was aborted while it was working
(40 such aborts in the 30 days to 2026-10-19). Every IgorLM tool is a sync function, which
the SDK runs on its worker pool with no way to report progress. adapter() wraps one such
function in the async function the SDK registers instead:

  * the unchanged sync body runs on the same anyio worker pool, through the same
    `anyio.to_thread.run_sync` call the SDK's own sync path makes, so contextvars, threads
    and cancellation (the worker is waited for, never abandoned) behave exactly as before;
  * meanwhile one task on the event loop (no thread) calls Context.report_progress every
    interval_s() seconds with the elapsed time, until the body returns or the call passes its
    deadline horizon (D-12: a call stuck past its own deadline stops heartbeating, so the
    client's idle timeout can still end it);
  * a heartbeat never changes the result and never fails the call: every exception from
    report_progress is swallowed (it is a no-op when the client sent no progress token);
  * the adapter's signature is the body's plus one keyword-only Context parameter, which the
    SDK detects and leaves out of the schema, so names, descriptions and input and output
    schemas stay byte-identical (tests/fixtures/tool_schemas.json).

The interval is IGORLM_HEARTBEAT_S (default 15 s), clamped to 5-60 s.
"""
import functools
import inspect
import math
import os
import time
import typing

import anyio
import anyio.to_thread
from mcp.server.mcpserver import Context

ENV = "IGORLM_HEARTBEAT_S"
DEFAULT_S, MIN_S, MAX_S = 15.0, 5.0, 60.0
CTX_PARAM = "igorlm_ctx"             # the adapter's Context parameter (never in a schema)
MARK = "__igorlm_heartbeat__"        # set on every adapter, for the "all wrapped" test


def interval_s(env=None):
    """Seconds between heartbeats: IGORLM_HEARTBEAT_S clamped to MIN_S-MAX_S, DEFAULT_S
    when it is unset or not a finite number."""
    raw = (os.environ if env is None else env).get(ENV, "")
    try:
        value = float(raw)
    except ValueError:
        return DEFAULT_S
    return min(MAX_S, max(MIN_S, value)) if math.isfinite(value) else DEFAULT_S


def progress_message(tool, elapsed):
    """The text a heartbeat carries: which tool, and for how long it has run."""
    return f"{tool}: running {int(elapsed)}s"


async def _beat(ctx, tool, interval, horizon, started):
    """Report progress every `interval` s until cancelled, or until `horizon` s have passed
    (None: no horizon). Progress is the elapsed time, so it always rises."""
    while True:
        await anyio.sleep(interval)
        elapsed = time.monotonic() - started
        if horizon is not None and elapsed > horizon:
            return
        try:
            await ctx.report_progress(round(elapsed, 1), None, progress_message(tool, elapsed))
        except Exception:      # a closed stream, or no request: the call itself must not fail
            pass


async def _run(fn, kwargs, ctx, interval, horizon):
    """fn(**kwargs) on the SDK's worker pool, heartbeating from the event loop meanwhile. The
    body's own exception is re-raised outside the task group, so it reaches the SDK as it
    would have without the adapter (never wrapped in an exception group)."""
    outcome = []
    async with anyio.create_task_group() as tg:
        if ctx is not None:
            tg.start_soon(_beat, ctx, fn.__name__, interval, horizon, time.monotonic())
        try:
            outcome.append((True, await anyio.to_thread.run_sync(functools.partial(fn, **kwargs))))
        except Exception as e:
            outcome.append((False, e))
        finally:
            tg.cancel_scope.cancel()
    ok, value = outcome[0]
    if not ok:
        raise value
    return value


def _signature(fn):
    """fn's signature with the Context parameter appended, and the matching annotations."""
    signature = inspect.signature(fn, eval_str=True)
    context = inspect.Parameter(CTX_PARAM, inspect.Parameter.KEYWORD_ONLY, annotation=Context)
    hints = dict(typing.get_type_hints(fn), **{CTX_PARAM: Context})
    return signature.replace(parameters=[*signature.parameters.values(), context]), hints


def adapter(fn, interval=None, horizon=None):
    """The async function to register for the sync tool `fn`: same name, docstring and
    parameters (plus the Context the SDK injects), running `fn` with a heartbeat.

    interval: seconds between heartbeats (None: interval_s() at call time).
    horizon: a function of the call's arguments giving the seconds after which the heartbeat
    stops (D-12), or None for no horizon."""
    signature, hints = _signature(fn)

    async def run_tool(**kwargs):
        ctx = kwargs.pop(CTX_PARAM, None)
        limit = horizon(kwargs) if horizon else None
        return await _run(fn, kwargs, ctx, interval or interval_s(), limit)

    run_tool.__name__, run_tool.__qualname__ = fn.__name__, fn.__qualname__
    run_tool.__doc__, run_tool.__module__ = fn.__doc__, fn.__module__
    run_tool.__signature__, run_tool.__annotations__ = signature, hints
    run_tool.__igorlm_body__ = fn
    setattr(run_tool, MARK, True)
    return run_tool
