"""The http daemon's bounded exit on SIGTERM (bug_daemon_slow_stop H2, Tasks 2.1 and 2.2).

uvicorn shuts down in three steps: it closes the listeners, waits for connections and tasks
(bounded by timeout_graceful_shutdown), then runs the lifespan shutdown with no bound at all. The
MCP session manager's lifespan cancels its task group, and that cancel waits for every in-flight
synchronous tool call, because mcp runs sync tools through a run_sync that cannot be abandoned.
A digest still waiting on the LLM therefore kept a stopping daemon alive past the unit's
TimeoutStopSec=10, and systemd SIGKILLed it (measured: 17.1 s for a call with 17 s left).

BoundedServer is uvicorn's Server with two additions:

  * a watchdog thread, started before the signal handlers are installed, wakes on the first
    SIGTERM or SIGINT: when the process is still alive HARD_S later, it runs the cleanup and
    calls os._exit(0). A second signal cuts that wait short (EC-8);
  * the cleanup also runs when serve() ends normally, before uvicorn re-raises the signal under
    the default handler (which is why atexit handlers never ran on SIGTERM).

The signal handler itself starts no thread, takes no lock that the main thread could already
hold, and prints nothing: it counts the signal and sets one Event the first time. Starting a
thread from a handler could deadlock on threading's own lock when the signal lands inside
another Thread.start() (an anyio worker for a sync tool call), leaving no bound at all.

Cleanup runs best-effort steps (the history-scan child, a clew build, the own vision engine)
side by side, once, within one shared budget: a step that blocks is abandoned, a step that fails
is logged, and neither holds up the exit.

handle_exit() calls super() first, so sse_starlette's class-level patch of uvicorn's
Server.handle_exit and its signal-handler introspection (which ends open SSE streams on
should_exit) keep working.
"""
from __future__ import annotations

import contextlib
import math
import os
import sys
import threading
import time
from collections.abc import Callable, Generator, Mapping, Sequence
from types import FrameType

import uvicorn

GRACE_S = 2.0          # uvicorn's timeout_graceful_shutdown: the connection and task wait
HARD_S = 4.0           # SIGTERM to os._exit at the latest (NFR-1: <= 5 s, below TimeoutStopSec)
CLEANUP_S = 0.5        # the cleanup steps' shared budget
MAX_HARD_S = 8.0       # the largest override; systemd's TimeoutStopSec=10 must stay above it
HARD_ENV = "IGORLM_SHUTDOWN_HARD_S"
PREFIX = "igorlm: shutdown"
POLL_S = 0.05          # how often the armed watchdog looks for a second signal

Step = tuple[str, Callable[[], object]]


def _log(message: str) -> None:
    print(f"{PREFIX}: {message}", file=sys.stderr, flush=True)


def hard_seconds(environ: Mapping[str, str]) -> float:
    """The watchdog's delay: IGORLM_SHUTDOWN_HARD_S when it is a finite number in
    (0, MAX_HARD_S], else HARD_S."""
    try:
        value = float(environ.get(HARD_ENV, ""))
    except ValueError:
        return HARD_S
    return value if math.isfinite(value) and 0 < value <= MAX_HARD_S else HARD_S


class Cleanup:
    """Best-effort steps that run once, side by side, within one budget.

    Attributes:
        budget_s: How long run() waits for the steps, all together.
    """

    def __init__(self, steps: Sequence[Step], budget_s: float = CLEANUP_S) -> None:
        self.budget_s = budget_s
        self._steps = tuple(steps)
        self._lock = threading.Lock()
        self._done = False

    def run(self) -> None:
        """Run every step once (later calls do nothing) and return within about budget_s. A
        call made while another one runs waits for it, at most budget_s."""
        if not self._lock.acquire(timeout=self.budget_s):
            return
        try:
            if self._done:
                return
            self._done = True
            threads = [threading.Thread(target=self._step, args=(name, fn), daemon=True,
                                        name=f"shutdown-{name}") for name, fn in self._steps]
            for t in threads:
                t.start()
            deadline = time.monotonic() + self.budget_s
            for (name, _fn), t in zip(self._steps, threads):
                t.join(max(0.0, deadline - time.monotonic()))
                if t.is_alive():
                    _log(f"{name} did not finish within {self.budget_s:g} s; exiting without it")
        finally:
            self._lock.release()

    @staticmethod
    def _step(name: str, fn: Callable[[], object]) -> None:
        try:
            fn()
        except Exception as e:      # any failure: one journal line, not a thread traceback
            _log(f"{name} failed: {type(e).__name__}: {e}")


class BoundedServer(uvicorn.Server):
    """uvicorn's Server whose exit after a signal is bounded (module docstring)."""

    def __init__(self, config: uvicorn.Config, cleanup: Cleanup, hard_s: float = HARD_S,
                 exit_now: Callable[[int], object] = os._exit) -> None:
        super().__init__(config)
        self._cleanup = cleanup
        self._hard_s = hard_s
        self._exit_now = exit_now
        self._signals = 0                     # written only by the handler, in the main thread
        self._armed = threading.Event()
        self._watchdog: threading.Thread | None = None

    def start_watchdog(self) -> None:
        """Start the watchdog thread (once). capture_signals() calls it before uvicorn installs
        its handlers, so a handler never has to start a thread."""
        if self._watchdog is None:
            self._watchdog = threading.Thread(target=self._watch, name="shutdown-watchdog",
                                              daemon=True)
            self._watchdog.start()

    def handle_exit(self, sig: int, frame: FrameType | None) -> None:
        """uvicorn's graceful shutdown (through super(), sse_starlette's patch included), then
        wake the watchdog. Signal-handler safe: a count and, the first time, one Event.set()."""
        super().handle_exit(sig, frame)
        self._signals += 1
        if self._signals == 1:
            self._armed.set()

    def _watch(self) -> None:
        self._armed.wait()
        deadline = time.monotonic() + self._hard_s
        while self._signals < 2 and time.monotonic() < deadline:
            time.sleep(POLL_S)
        why = ("a second signal" if self._signals >= 2 else
               f"still running {self._hard_s:g} s after the signal (a tool call in flight)")
        try:
            _log(f"{why}: exiting now")
            self._cleanup.run()
        finally:
            self._exit_now(0)

    @contextlib.contextmanager
    def capture_signals(self) -> Generator[None, None, None]:
        """uvicorn's, with the watchdog started first and the cleanup run before uvicorn
        re-raises the captured signal."""
        self.start_watchdog()
        with super().capture_signals():
            try:
                yield
            finally:
                self._cleanup.run()
